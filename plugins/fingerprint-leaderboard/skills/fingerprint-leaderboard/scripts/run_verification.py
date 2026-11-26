#!/usr/bin/env python3
"""Measure a verification score the way the leaderboard does. Needs a GPU and mlprints.

Why not `mlprints verify`? Its CLI takes queries from each fingerprint's
`query` field instead of calling the submission's `verification_queries`,
and it does not pass `fingerprints=` to custom verifiers (it uses the older
field-binding contract). This helper follows the leaderboard contract:

  1. load fingerprints.yaml (+ metadata.yaml) from a `mlprints generate` run;
  2. queries = verification_queries(fingerprints, metadata, config), 1..250;
  3. one sampled response per query: chat template on, temperature 0.7,
     256 new tokens, batch 32, seed 42;
  4. score with the submission's verifier (custom: verify_<name>(queries,
     responses, fingerprints=..., **verifier.params); built-in: fields bound
     from the fingerprint records as MLprints does).

Run it three times for a soft-game replica:
  --model <fingerprinted checkpoint, or the HF id if the method does not train>
  --model <attack directory from `mlprints attack`>
  --model <the soft-game negative pool model>

Example:
  python run_verification.py --config sub.yaml --implementation sub.py \
      --fingerprints-dir $EXP/soft/fingerprints/my_fp/<run> \
      --model $EXP/soft/fingerprints/my_fp/<run>/trained/<run>/checkpoints \
      --label target --out results/target.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _contract import (  # noqa: E402
    BUILTIN_VERIFIERS,
    VERIFY_SETTINGS,
    bind_builtin_params,
    check_verifier_output,
    validate_queries,
)


def _yaml_load(path: Path) -> Any:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_fingerprints(fp_dir: Path) -> tuple[list[dict], list[dict]]:
    fp_path = fp_dir / "fingerprints.yaml" if fp_dir.is_dir() else fp_dir
    if not fp_path.is_file():
        raise FileNotFoundError(f"no fingerprints.yaml at {fp_path}")
    fingerprints = _yaml_load(fp_path)
    meta_path = fp_path.parent / "metadata.yaml"
    metadata = _yaml_load(meta_path) if meta_path.is_file() else []
    return fingerprints, metadata or []


def generate_responses(model, tokenizer, queries, settings, run_inference) -> list[str]:
    responses: list[str] = []
    bs = settings["batch_size"]
    for start in range(0, len(queries), bs):
        batch = queries[start : start + bs]
        out = run_inference(
            model=model,
            tokenizer=tokenizer,
            prompt_or_messages=batch,
            apply_chat_template=settings["apply_chat_template"],
            max_new_tokens=settings["max_new_tokens"],
            do_sample=settings["do_sample"],
            temperature=settings["temperature"],
            num_return_sequences=1,
            output_scores=False,
        )
        responses.extend(out)
    if len(responses) != len(queries):
        raise RuntimeError(f"got {len(responses)} responses for {len(queries)} queries")
    return responses


def score_responses(config, module, queries, responses, fingerprints) -> tuple[float, dict]:
    verifier_cfg = config["verifier"]
    name = verifier_cfg["name"]
    params = dict(verifier_cfg.get("params") or {})
    if name in BUILTIN_VERIFIERS:
        from mlprints.common.verifiers import VERIFIERS

        fn = VERIFIERS[name]["verification_score"]
        kwargs = bind_builtin_params(fn, fingerprints, params)
        return check_verifier_output(fn(queries, responses, **kwargs))
    fn = getattr(module, f"verify_{name}")
    if "fingerprints" in inspect.signature(fn).parameters:
        params["fingerprints"] = fingerprints
    return check_verifier_output(fn(queries, responses, **params))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="Submission YAML")
    p.add_argument("--implementation", required=True, help="Submission Python file")
    p.add_argument("--fingerprints-dir", required=True, help="Directory with fingerprints.yaml")
    p.add_argument("--model", required=True, help="HF id, checkpoint/training dir, or MLprints attack dir")
    p.add_argument("--checkpoint", default="latest", help="Checkpoint selector for training dirs")
    p.add_argument("--label", default="target", help="e.g. target, attacked, negative")
    p.add_argument("--out", help="Write a JSON result here")
    for key, value in VERIFY_SETTINGS.items():
        if isinstance(value, bool):
            continue
        p.add_argument(f"--{key.replace('_', '-')}", type=type(value), default=value)
    args = p.parse_args(argv)

    from mlprints.common.utils import load_implementation, set_seeds
    from mlprints.inference import run_inference
    from mlprints.loading import load_model_and_tokenizer
    from mlprints.scripts.utils import resolve_checkpoint_path

    settings = dict(VERIFY_SETTINGS)
    settings.update(max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                    temperature=args.temperature, seed=args.seed)

    config = _yaml_load(Path(args.config))
    module = load_implementation(args.implementation)
    fingerprints, metadata = load_fingerprints(Path(args.fingerprints_dir))
    queries = validate_queries(module.verification_queries(fingerprints, metadata, config))

    model_path = resolve_checkpoint_path(args.model, checkpoint=args.checkpoint)
    set_seeds(settings["seed"])
    loaded = load_model_and_tokenizer(
        {"model_id": model_path, "device_map": "auto", "dtype": "auto"}, role="verification"
    )
    t0 = time.time()
    responses = generate_responses(loaded["model"], loaded["tokenizer"], queries, settings, run_inference)
    gen_seconds = time.time() - t0
    score, metadata_out = score_responses(config, module, queries, responses, fingerprints)

    result = {
        "label": args.label,
        "model": model_path,
        "verification_score": score,
        "num_queries": len(queries),
        "num_fingerprints": len(fingerprints),
        "settings": settings,
        "generation_seconds": round(gen_seconds, 1),
        "examples": [{"query": q, "response": r} for q, r in list(zip(queries, responses))[:8]],
        "verifier_metadata": {k: v for k, v in metadata_out.items() if k not in ("queries", "responses")},
    }
    print(f"[{args.label}] verification_score = {score:.4f}  ({len(queries)} queries, model {model_path})")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
