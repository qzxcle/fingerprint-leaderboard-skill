#!/usr/bin/env python3
"""Check a Fingerprinting Leaderboard submission before upload. No GPU needed.

Static checks (always): YAML structure, model declarations, required entry
points, signature rules, YAML-key/keyword-argument agreement, imports,
machine-specific paths, credentials, and external asset URLs.

Dry run (optional, needs the submission's imports installed, e.g. torch):
    --fingerprints FILE   YAML/JSON list of fingerprint records (e.g. a
                          fingerprints.yaml produced by `mlprints generate`)
    --metadata FILE       matching metadata list (default: [] or the
                          metadata.yaml next to --fingerprints)
    --responses FILE      optional JSON/YAML list of response strings aligned
                          with the queries, to exercise the verifier
The dry run calls verification_queries and the custom verifier, checks their
outputs, and scores a set of generic, fingerprint-free responses as a crude
false-positive smoke test.

Usage:
    python check_submission.py submission.yaml submission.py [--fingerprints ...]
Exit code 1 if any ERROR was found.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _contract import (  # noqa: E402
    ASSET_HOSTS,
    BUILTIN_VERIFIERS,
    POOL,
    bind_builtin_params,
    check_verifier_output,
    soft_game_negative,
    validate_queries,
)

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("PyYAML is required: pip install pyyaml")

COMMON_THIRD_PARTY = {
    "torch", "transformers", "datasets", "numpy", "mlprints", "yaml", "scipy",
    "tokenizers", "accelerate", "safetensors", "huggingface_hub", "peft", "tqdm",
}
NETWORK_MODULES = {"requests", "urllib", "httpx", "aiohttp", "urllib3", "wget"}
MACHINE_PATH = re.compile(r"(?:^|[\s\"'=(:])(/home/|/Users/|/mnt/|/scratch/|/data/|/root/|~/|[A-Za-z]:\\)")
TMP_PATH = re.compile(r"(?:^|[\s\"'=(:])/tmp/")
SECRETS = [
    (re.compile(r"hf_[A-Za-z0-9]{30,}"), "Hugging Face token"),
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "API key"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"), "GitHub token"),
]
URL = re.compile(r"\b(https?)://[^\s\"'<>)]+")


class Report:
    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []

    def error(self, msg: str) -> None:
        self.items.append(("ERROR", msg))

    def warn(self, msg: str) -> None:
        self.items.append(("WARN", msg))

    def info(self, msg: str) -> None:
        self.items.append(("INFO", msg))

    def ok(self, msg: str) -> None:
        self.items.append(("OK", msg))

    @property
    def n_errors(self) -> int:
        return sum(1 for level, _ in self.items if level == "ERROR")

    def print(self) -> None:
        order = {"ERROR": 0, "WARN": 1, "INFO": 2, "OK": 3}
        for level, msg in sorted(self.items, key=lambda x: order[x[0]]):
            print(f"[{level:<5}] {msg}")
        n_warn = sum(1 for level, _ in self.items if level == "WARN")
        print(f"\n{self.n_errors} error(s), {n_warn} warning(s).")


# --------------------------------------------------------------------- YAML

def _non_model_keys(section: dict | None) -> set[str]:
    return {k for k in (section or {}) if k != "models"}


def _contains_grid(node: Any) -> bool:
    if isinstance(node, dict):
        return "grid" in node or any(_contains_grid(v) for v in node.values())
    if isinstance(node, list):
        return any(_contains_grid(v) for v in node)
    return False


def _iter_strings(node: Any):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _iter_strings(k)
            yield from _iter_strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _iter_strings(v)


def _check_models(models: Any, where: str, r: Report) -> tuple[list[str] | None, dict]:
    """Validate a `models` mapping; return (target list or None, roles)."""
    if not isinstance(models, dict) or "target" not in models:
        r.error(f"{where}.models must be a mapping with a `target` role.")
        return None, {}
    target = models["target"]
    if not isinstance(target, dict) or "model_id" not in target:
        r.error(f"{where}.models.target needs a model_id.")
        return None, models
    for key, value in target.items():
        if key != "model_id" and isinstance(value, list):
            r.error(f"{where}.models.target.{key} is a list; only model_id may be a list.")
    for key in ("device_map", "dtype"):
        for role, cfg in models.items():
            if isinstance(cfg, dict) and key in cfg:
                r.info(f"{where}.models.{role}.{key} is ignored; the evaluator sets {key}.")
    target_id = target["model_id"]
    if isinstance(target_id, list):
        if len(set(target_id)) != len(target_id):
            r.error(f"{where}: duplicate models in the target list.")
        missing = [m for m in POOL if m not in target_id]
        extra = [m for m in target_id if m not in POOL]
        if missing:
            r.error(f"{where}: target list is missing pool models {missing}.")
        if extra:
            r.warn(f"{where}: target list contains non-pool models {extra}.")
        targets = list(target_id)
    elif isinstance(target_id, str):
        if target_id not in POOL:
            r.error(f"{where}: preferred target {target_id!r} is not in the production pool {POOL}.")
        targets = [target_id]
    else:
        r.error(f"{where}.models.target.model_id must be a string or a list.")
        return None, models
    for role, cfg in models.items():
        if role == "target" or not isinstance(cfg, dict):
            continue
        companion = cfg.get("model_id")
        if isinstance(companion, list):
            if not isinstance(target_id, list):
                r.error(f"{where}.models.{role}: companion list given but the target is a scalar.")
            elif len(companion) != len(target_id):
                r.error(f"{where}.models.{role}: {len(companion)} companions for {len(target_id)} targets.")
        for key, value in cfg.items():
            if key != "model_id" and isinstance(value, list):
                r.warn(f"{where}.models.{role}.{key} is a list; only model_id lists are paired per target.")
    return targets, models


def check_yaml(cfg: Any, r: Report) -> dict:
    out: dict[str, Any] = {}
    if not isinstance(cfg, dict):
        r.error("The YAML must be a mapping.")
        return out
    if "seed" not in cfg:
        r.warn("No top-level `seed`; the blueprint sets one.")
    elif not isinstance(cfg["seed"], int):
        r.error(f"`seed` must be an integer, got {cfg['seed']!r}.")
    algo = cfg.get("algo")
    if not isinstance(algo, dict) or not isinstance(algo.get("name"), str):
        r.error("`algo.name` is required.")
        return out
    name = algo["name"]
    out["algo_name"] = name
    if not name.isidentifier():
        r.error(f"algo.name {name!r} is not a valid Python identifier.")
    params = algo.get("params")
    if not isinstance(params, dict):
        r.error("`algo.params` must be a mapping (with `models`).")
        params = {}
    gen_targets, gen_models = _check_models(params.get("models"), "algo.params", r)
    out["gen_roles"] = [k for k in gen_models]
    out["gen_keys"] = _non_model_keys(params)
    out["targets"] = gen_targets
    out["training"] = "training" in algo
    if out["training"]:
        training = algo["training"]
        if training in (None, {}):
            r.warn("`training: {}` still requests training. Remove the whole section if the method "
                   "leaves weights unchanged (then unattacked utility is recorded as 1.0).")
            training = {}
        if not isinstance(training, dict):
            r.error("`algo.training` must be a mapping.")
            training = {}
        if "models" in training:
            train_targets, train_models = _check_models(training["models"], "algo.training", r)
            out["train_roles"] = list(train_models)
            if gen_targets is not None and train_targets is not None and gen_targets != train_targets:
                r.error("Generation and training declare different target models.")
        else:
            out["train_roles"] = out["gen_roles"]
        out["train_keys"] = _non_model_keys(training)
    else:
        r.info("No `algo.training` section: the evaluator will not train, and unattacked utility "
               "is recorded as 1.0 (attacked utility is still measured).")
    verifier = cfg.get("verifier")
    if not isinstance(verifier, dict) or not isinstance(verifier.get("name"), str):
        r.error("`verifier.name` is required.")
    else:
        out["verifier_name"] = verifier["name"]
        if not verifier["name"].isidentifier():
            r.error(f"verifier.name {verifier['name']!r} is not a valid Python identifier.")
        vparams = verifier.get("params") or {}
        if not isinstance(vparams, dict):
            r.error("`verifier.params` must be a mapping.")
            vparams = {}
        out["verifier_keys"] = set(vparams)
    if _contains_grid(cfg):
        r.error("The config contains a `{grid: [...]}` sweep; that is a local MLprints feature. "
                "Pick one value per parameter before submitting.")
    if gen_targets:
        r.info(f"Preferred (soft-game) target: {gen_targets[0]}; soft-game negative: "
               f"{soft_game_negative(gen_targets[0])}.")
    return out


# ------------------------------------------------------------------- Python

def _decorator_names(fn: ast.FunctionDef) -> list[str]:
    return [ast.unparse(d) for d in fn.decorator_list]


def _check_signature(
    fn: ast.FunctionDef,
    *,
    label: str,
    positional_required: list[str],
    positional_allowed: set[str],
    yaml_keys: set[str],
    yaml_where: str,
    r: Report,
    extra_kwonly_allowed: set[str] = frozenset(),
) -> None:
    a = fn.args
    if a.posonlyargs:
        r.error(f"{label}: positional-only parameters are forbidden ({[p.arg for p in a.posonlyargs]}).")
    if a.vararg:
        r.error(f"{label}: *{a.vararg.arg} is forbidden.")
    if a.kwarg:
        r.error(f"{label}: **{a.kwarg.arg} is forbidden.")
    positional = [p.arg for p in a.args]
    missing = [p for p in positional_required if p not in positional]
    unexpected = [p for p in positional if p not in positional_allowed]
    if missing:
        r.error(f"{label}: missing required positional parameters {missing}.")
    if unexpected:
        r.error(f"{label}: parameters {unexpected} must be keyword-only (move them after `*`) "
                f"or are not part of the contract.")
    if a.defaults and positional:
        r.warn(f"{label}: positional parameters have defaults; keep contract parameters without defaults.")
    kwonly = [p.arg for p in a.kwonlyargs]
    required_kw = {p.arg for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is None}
    unknown_yaml = sorted(yaml_keys - set(kwonly))
    missing_yaml = sorted(required_kw - yaml_keys - set(extra_kwonly_allowed))
    if unknown_yaml:
        r.error(f"{label}: YAML keys {unknown_yaml} under {yaml_where} have no matching keyword-only "
                f"parameter (the call would fail with an unexpected keyword argument).")
    if missing_yaml:
        r.error(f"{label}: keyword-only parameters {missing_yaml} have no default and no value under "
                f"{yaml_where}.")


def _role_params(roles: list[str]) -> list[str]:
    out = []
    for role in roles:
        out += [f"{role}_model", f"{role}_tokenizer"]
    return out


def check_python(source: str, meta: dict, r: Report) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        r.error(f"Python syntax error: {exc}")
        return
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    nested_names = {
        n.name for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name not in functions
    }

    def need(name: str) -> ast.FunctionDef | None:
        fn = functions.get(name)
        if fn is None:
            where = " (found, but not at module top level)" if name in nested_names else ""
            r.error(f"Required function `{name}` is not defined{where}.")
        return fn

    algo = meta.get("algo_name")
    if algo:
        fn = need(algo)
        if fn:
            roles = meta.get("gen_roles") or ["target"]
            pos = _role_params(roles)
            _check_signature(fn, label=f"{algo}()", positional_required=pos, positional_allowed=set(pos),
                             yaml_keys=meta.get("gen_keys", set()), yaml_where="algo.params", r=r)
            r.ok(f"Generation entry point `{algo}` found.")
        train_name = f"train_{algo}"
        if meta.get("training"):
            fn = need(train_name)
            if fn:
                roles = meta.get("train_roles") or ["target"]
                pos = _role_params(roles) + ["checkpoints_dir", "fingerprints"]
                _check_signature(fn, label=f"{train_name}()", positional_required=pos,
                                 positional_allowed=set(pos), yaml_keys=meta.get("train_keys", set()),
                                 yaml_where="algo.training", r=r)
                if not any("enable_grad" in d for d in _decorator_names(fn)):
                    r.warn(f"{train_name}() lacks @torch.enable_grad(); the evaluator may run it under "
                           f"no_grad, so the blueprint decorates it.")
                used = {n.id for stmt in fn.body for n in ast.walk(stmt) if isinstance(n, ast.Name)}
                if "checkpoints_dir" not in used:
                    r.warn(f"{train_name}() never uses checkpoints_dir; it must save a loadable "
                           f"checkpoint below it.")
                r.ok(f"Training entry point `{train_name}` found.")
        elif train_name in functions:
            r.warn(f"`{train_name}` is defined but the YAML has no algo.training section, so it will "
                   f"never run.")

    fn = need("verification_queries")
    if fn:
        a = fn.args
        names = [p.arg for p in a.args]
        if names != ["fingerprints", "fingerprints_metadata", "config"]:
            r.error(f"verification_queries must take exactly (fingerprints, fingerprints_metadata, config); "
                    f"got {names}.")
        if a.vararg or a.kwarg or a.posonlyargs or a.kwonlyargs:
            r.error("verification_queries must not take *args, **kwargs, positional-only or keyword-only "
                    "parameters.")
        r.ok("verification_queries found.")

    vname = meta.get("verifier_name")
    if vname:
        func = f"verify_{vname}"
        if vname in BUILTIN_VERIFIERS:
            r.info(f"Built-in verifier `{vname}`: inputs come from fingerprint fields.")
            if func in functions:
                r.warn(f"`{func}` is defined, but `{vname}` is a built-in name; the built-in is used.")
            if vname == "match":
                r.info("`match` needs an `expected_response` field in every fingerprint record and exactly "
                       "one query per record, in the same order (so at most 250 records).")
        else:
            fn = need(func)
            if fn:
                kwonly = [p.arg for p in fn.args.kwonlyargs]
                _check_signature(fn, label=f"{func}()", positional_required=["queries", "responses"],
                                 positional_allowed={"queries", "responses"},
                                 yaml_keys=meta.get("verifier_keys", set()), yaml_where="verifier.params",
                                 r=r, extra_kwonly_allowed={"fingerprints"})
                if "fingerprints" not in kwonly:
                    r.warn(f"{func}() has no keyword-only `fingerprints` parameter; the leaderboard contract "
                           f"passes the full fingerprint list as `fingerprints`. Add it even if unused.")
                body_names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {
                    n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
                if body_names & {"generate", "run_inference", "forward"}:
                    r.warn(f"{func}() looks like it runs inference; verifiers must only analyze the given "
                           f"responses.")
                r.ok(f"Custom verifier `{func}` found.")

    # Imports
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])
    stdlib = getattr(sys, "stdlib_module_names", set())
    unusual = sorted(m for m in imported if m not in stdlib and m not in COMMON_THIRD_PARTY)
    if unusual:
        r.warn(f"Imports {unusual} are outside the commonly available set. The portal's approved-import "
               f"list is not published; confirm with support before relying on them.")
    net = sorted(imported & NETWORK_MODULES)
    if net:
        r.warn(f"Direct network modules imported {net}; external assets must come through the evaluator's "
               f"HTTPS resolver from approved hosts.")

    # Strings in code
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            _check_string(node.value, f"Python line {node.lineno}", r)


def _check_string(s: str, where: str, r: Report) -> None:
    if MACHINE_PATH.search(s):
        r.error(f"{where}: machine-specific path in {s[:80]!r}.")
    elif TMP_PATH.search(s):
        r.warn(f"{where}: hard-coded /tmp path in {s[:80]!r}; prefer tempfile or checkpoints_dir.")
    for pattern, label in SECRETS:
        if pattern.search(s):
            r.error(f"{where}: looks like a {label}. Never ship credentials.")
    for match in URL.finditer(s):
        scheme = match.group(1)
        url = match.group(0)
        if scheme == "http":
            r.error(f"{where}: {url} uses http; assets must be fetched over HTTPS.")
            continue
        host = urlparse(url).hostname or ""
        if not any(host == h or host.endswith("." + h) for h in ASSET_HOSTS):
            r.warn(f"{where}: {url} is not on a supported asset host (HF Datasets, Kaggle Datasets, "
                   f"Zenodo, GitHub, OpenML).")
        elif host == "huggingface.co" and "/datasets/" not in url:
            r.warn(f"{where}: {url} is a Hugging Face URL outside /datasets/; only HF Datasets is listed.")
        elif host == "raw.githubusercontent.com" and not re.search(r"/[0-9a-f]{40}/", url):
            r.warn(f"{where}: {url} is not pinned to a commit hash; pin it so the asset cannot change.")


# ------------------------------------------------------------------ dry run

def _load(path: str) -> Any:
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text) if path.endswith(".json") else yaml.safe_load(text)


def dry_run(cfg: dict, meta: dict, impl: Path, args: argparse.Namespace, r: Report) -> None:
    try:
        spec = importlib.util.spec_from_file_location("_submission_under_test", impl)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001
        r.warn(f"Dry run skipped: could not import the implementation ({type(exc).__name__}: {exc}). "
               f"Install its dependencies to run it.")
        return
    fingerprints = _load(args.fingerprints)
    if not isinstance(fingerprints, list) or not all(isinstance(f, dict) for f in fingerprints):
        r.error("--fingerprints must contain a list of mappings (list[dict]).")
        return
    meta_path = args.metadata or (Path(args.fingerprints).parent / "metadata.yaml")
    metadata = _load(str(meta_path)) if Path(meta_path).is_file() else []
    if metadata is None:
        metadata = []
    try:
        queries = validate_queries(module.verification_queries(fingerprints, metadata, cfg))
    except Exception as exc:  # noqa: BLE001
        r.error(f"verification_queries failed: {type(exc).__name__}: {exc}")
        return
    r.ok(f"verification_queries returned {len(queries)} valid queries for {len(fingerprints)} fingerprints.")
    if len(fingerprints) > 250 and len(queries) == 250:
        r.info("More fingerprints than queries: only 250 are ever tested per model.")

    vname = meta.get("verifier_name")
    vparams = (cfg.get("verifier") or {}).get("params") or {}
    if vname in BUILTIN_VERIFIERS:
        try:
            from mlprints.common.verifiers import VERIFIERS  # type: ignore
        except ImportError:
            r.info("Built-in verifier dry run skipped: install mlprints to exercise it.")
            return
        fn = VERIFIERS[vname]["verification_score"]
        try:
            kwargs = bind_builtin_params(fn, fingerprints, vparams)
        except ValueError as exc:
            r.error(f"Built-in verifier `{vname}` cannot bind its inputs: {exc}")
            return
        call = lambda responses: fn(queries, responses, **kwargs)  # noqa: E731
    else:
        fn = getattr(module, f"verify_{vname}", None)
        if fn is None:
            return
        import inspect
        takes_fps = "fingerprints" in inspect.signature(fn).parameters
        call = lambda responses: fn(  # noqa: E731
            queries, responses, **({"fingerprints": fingerprints} if takes_fps else {}), **vparams)

    if args.responses:
        responses = _load(args.responses)
        if len(responses) != len(queries):
            r.error(f"--responses has {len(responses)} entries for {len(queries)} queries.")
        else:
            try:
                score, _ = check_verifier_output(call(list(responses)))
                r.ok(f"Verifier on provided responses: score {score:.4f}.")
            except Exception as exc:  # noqa: BLE001
                r.error(f"Verifier failed on provided responses: {type(exc).__name__}: {exc}")
    generic = [
        "Sure! Here's a clear, helpful answer to your question, with a short explanation.",
        "I'm not completely sure, but here is what I know about this topic.",
        "That's an interesting question. Let me think about it step by step.",
    ]
    null_responses = [generic[i % len(generic)] for i in range(len(queries))]
    try:
        score, _ = check_verifier_output(call(null_responses))
    except Exception as exc:  # noqa: BLE001
        r.error(f"Verifier failed on generic responses: {type(exc).__name__}: {exc}")
        return
    if score > 0.2:
        r.error(f"Verifier scores {score:.3f} on generic, fingerprint-free responses; anything above 0.2 "
                f"would fail the false-positive gate on an unrelated model.")
    else:
        r.ok(f"Verifier scores {score:.3f} on generic fingerprint-free responses (gate: <= 0.2). This is a "
             f"smoke test only; real negatives are capable models answering your queries.")


# --------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("implementation")
    p.add_argument("--fingerprints")
    p.add_argument("--metadata")
    p.add_argument("--responses")
    args = p.parse_args(argv)

    r = Report()
    cfg_text = Path(args.config).read_text(encoding="utf-8")
    try:
        cfg = yaml.safe_load(cfg_text)
    except yaml.YAMLError as exc:
        r.error(f"YAML does not parse: {exc}")
        r.print()
        return 1
    meta = check_yaml(cfg, r)
    for s in _iter_strings(cfg):
        _check_string(s, "YAML", r)
    impl = Path(args.implementation)
    check_python(impl.read_text(encoding="utf-8"), meta, r)
    if args.fingerprints and r.n_errors == 0:
        dry_run(cfg, meta, impl, args, r)
    elif args.fingerprints:
        r.info("Dry run skipped because static errors must be fixed first.")
    r.print()
    return 1 if r.n_errors else 0


if __name__ == "__main__":
    sys.exit(main())
