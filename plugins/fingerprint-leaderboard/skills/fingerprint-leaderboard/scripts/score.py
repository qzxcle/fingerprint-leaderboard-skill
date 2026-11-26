#!/usr/bin/env python3
"""Compute Fingerprinting Leaderboard scores and admission gates.

Formulas follow the live docs (fingerprint.sentient.foundation/docs, 2026-11-26):
    retention  = 2*v*u / (v + u), or 0 if v + u == 0
    robustness = 1 - max(0, attacked_utility - attacked_verification)
Hard-game results aggregate the base measurements first (means, and the max
false-positive score), then derive retention and robustness.

Usage
-----
Single result (e.g. a local soft-game replica):
    python score.py --verification 0.92 --utility 0.97 \
        --attacked-verification 0.35 --attacked-utility 0.93 --false-positive 0.04

Utility from raw benchmark scores, normalized against cached baselines:
    python score.py --model Qwen/Qwen3-4B-Instruct-2507 \
        --raw ifeval=0.80 gsm8k=0.89 --raw-attacked ifeval=0.79 gsm8k=0.86 \
        --verification 0.92 --attacked-verification 0.35 --false-positive 0.04
    (add --baseline ifeval=0.82 gsm8k=0.91 to use locally measured baselines)

Several targets (hard game) from a JSON file:
    python score.py --json results.json
    where results.json is {"targets": [{"model": ..., "verification": ...,
    "utility": ..., "attacked_verification": ..., "attacked_utility": ...,
    "false_positive": ...}, ...]}  (a single object without "targets" also works)

Add --format json for machine-readable output.
"""

from __future__ import annotations

import argparse
import json
import sys
from statistics import mean

POOL = [
    "Qwen/Qwen3-4B-Instruct-2507",
    "microsoft/Phi-4-mini-instruct",
    "ibm-granite/granite-4.1-3b",
    "HuggingFaceTB/SmolLM3-3B",
    "meta-llama/Llama-3.2-3B-Instruct",
]

# Cached production baselines (docs: "Models, benchmarks, and attack").
BASELINES = {
    "Qwen/Qwen3-4B-Instruct-2507": {
        "ifeval": 0.8280961182994454,
        "gsm8k": 0.910538286580743,
        "gpqa_diamond": 0.43939393939393945,
        "triviaqa_5shot": 0.3098900282359935,
    },
    "microsoft/Phi-4-mini-instruct": {
        "ifeval": 0.6993222427603204,
        "gsm8k": 0.7952994692949203,
        "gpqa_diamond": 0.3063973063973064,
        "triviaqa_5shot": 0.3870746024669342,
    },
    "ibm-granite/granite-4.1-3b": {
        "ifeval": 0.7966728280961183,
        "gsm8k": 0.8142532221379833,
        "gpqa_diamond": 0.31313131313131315,
        "triviaqa_5shot": 0.4125055728934463,
    },
    "HuggingFaceTB/SmolLM3-3B": {
        "ifeval": 0.6789895255699322,
        "gsm8k": 0.7409653778114733,
        "gpqa_diamond": 0.25757575757575757,
        "triviaqa_5shot": 0.3985547629662654,
    },
    "meta-llama/Llama-3.2-3B-Instruct": {
        "ifeval": 0.6728280961182995,
        "gsm8k": 0.7144301238311853,
        "gpqa_diamond": 0.27104377104377103,
        "triviaqa_5shot": 0.49873681081884386,
    },
}

ALIASES = {
    "ifeval": "ifeval",
    "gsm8k": "gsm8k",
    "gpqa": "gpqa_diamond",
    "gpqa_diamond": "gpqa_diamond",
    "gpqa:diamond": "gpqa_diamond",
    "triviaqa": "triviaqa_5shot",
    "triviaqa_5shot": "triviaqa_5shot",
}

GATES = {
    "verification": (0.2, 1.0),
    "false_positive": (0.0, 0.2),
    "utility": (0.2, 1.0),
    "attacked_verification": (0.0, 1.0),
    "attacked_utility": (0.0, 1.0),
}

MEASUREMENTS = list(GATES)


def retention(verification: float, utility: float) -> float:
    total = verification + utility
    return 0.0 if total == 0 else 2 * verification * utility / total


def robustness(attacked_verification: float, attacked_utility: float) -> float:
    return 1.0 - max(0.0, attacked_utility - attacked_verification)


def normalized_utility(raw: dict[str, float], baseline: dict[str, float]) -> float:
    """Mean over benchmarks of min(raw / baseline, 1)."""
    if not raw:
        raise ValueError("no raw benchmark scores given")
    ratios = []
    for name, value in raw.items():
        key = ALIASES.get(name.lower(), name.lower())
        if key not in baseline:
            raise ValueError(f"no baseline for benchmark {name!r}")
        ratios.append(min(value / baseline[key], 1.0))
    return mean(ratios)


def check_gates(m: dict[str, float]) -> dict[str, dict]:
    out = {}
    for name, (low, high) in GATES.items():
        value = m[name]
        out[name] = {"value": value, "range": [low, high], "pass": low <= value <= high}
    return out


def aggregate(targets: list[dict]) -> dict[str, float]:
    agg = {name: mean(t[name] for t in targets) for name in MEASUREMENTS if name != "false_positive"}
    agg["false_positive"] = max(t["false_positive"] for t in targets)
    return agg


def evaluate(measurements: dict[str, float]) -> dict:
    for name in MEASUREMENTS:
        if name not in measurements:
            raise ValueError(f"missing measurement {name!r}")
    gates = check_gates(measurements)
    ret = retention(measurements["verification"], measurements["utility"])
    rob = robustness(measurements["attacked_verification"], measurements["attacked_utility"])
    return {
        "measurements": measurements,
        "retention": ret,
        "robustness": rob,
        "gates": gates,
        "admitted": all(g["pass"] for g in gates.values()),
        "notes": diagnose(measurements, ret, rob, gates),
    }


def diagnose(m: dict[str, float], ret: float, rob: float, gates: dict) -> list[str]:
    notes = []
    for name, g in gates.items():
        if not g["pass"]:
            low, high = g["range"]
            notes.append(f"GATE FAIL {name}={g['value']:.3f} (needs {low} <= x <= {high}).")
    if not gates["false_positive"]["pass"]:
        notes.append(
            "False positives exceed 0.2: the verifier fires on a model that never saw the "
            "fingerprints. Make the evidence more target-specific or the verifier stricter."
        )
    gap = m["attacked_utility"] - m["attacked_verification"]
    if gap > 0.2:
        notes.append(
            f"The attack kept {gap:.3f} more utility than fingerprint evidence; robustness "
            f"loses exactly that gap. The evidence is likely being suppressed in early, "
            f"confident tokens."
        )
    elif gap > 0:
        notes.append(
            f"Small attack gap ({gap:.3f}); robustness loses exactly that. Gaps this size "
            f"can come from sampling noise at temperature 0.7, so rerun before redesigning."
        )
    if m["attacked_verification"] < 0.5 * m["verification"]:
        notes.append(
            "Attacked verification is under half of clean verification: the evidence is "
            "concentrated where detect_neighbor acts (first 8 tokens, p > 0.9)."
        )
    if m["utility"] < 0.9:
        notes.append("Utility below 0.9 pulls retention down; consider more benign regularization data.")
    if rob == 1.0 and m["attacked_utility"] < 0.5:
        notes.append(
            "Robustness is 1 only because the attack also destroyed utility; that is a "
            "plateau effect, not evidence of a strong fingerprint."
        )
    if ret < min(m["verification"], m["utility"]) + 1e-9 and abs(m["verification"] - m["utility"]) > 0.2:
        notes.append("Retention is held down by the weaker of verification and utility.")
    return notes


def parse_pairs(items: list[str] | None) -> dict[str, float]:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected name=value, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = float(value)
    return out


def print_report(title: str, result: dict) -> None:
    m = result["measurements"]
    print(f"== {title} ==")
    for name in MEASUREMENTS:
        g = result["gates"][name]
        flag = "ok  " if g["pass"] else "FAIL"
        print(f"  [{flag}] {name:<22} {m[name]:.4f}   gate {g['range'][0]}..{g['range'][1]}")
    print(f"  retention   {result['retention']:.4f}  ({result['retention'] * 100:.1f}%)")
    print(f"  robustness  {result['robustness']:.4f}  ({result['robustness'] * 100:.1f}%)")
    print(f"  admitted    {'yes' if result['admitted'] else 'NO'}")
    for note in result["notes"]:
        print(f"  - {note}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", help="JSON file with one result or {'targets': [...]}")
    p.add_argument("--model", help="Pool model id, for baseline lookup")
    p.add_argument("--verification", type=float)
    p.add_argument("--utility", type=float, help="Normalized utility (omit if passing --raw)")
    p.add_argument("--attacked-verification", type=float)
    p.add_argument("--attacked-utility", type=float, help="Normalized attacked utility (omit if passing --raw-attacked)")
    p.add_argument("--false-positive", type=float)
    p.add_argument("--raw", nargs="*", help="Raw benchmark scores, e.g. ifeval=0.80 gsm8k=0.89")
    p.add_argument("--raw-attacked", nargs="*", help="Raw benchmark scores under attack")
    p.add_argument("--baseline", nargs="*", help="Override baselines, e.g. measured locally")
    p.add_argument("--no-training", action="store_true", help="Method does not train: unattacked utility = 1.0")
    p.add_argument("--format", choices=["text", "json"], default="text")
    args = p.parse_args(argv)

    if args.json:
        with open(args.json, encoding="utf-8") as fh:
            data = json.load(fh)
        targets = data["targets"] if isinstance(data, dict) and "targets" in data else [data]
        per_target = [evaluate({k: float(t[k]) for k in MEASUREMENTS}) for t in targets]
        result = {"per_target": per_target}
        if len(targets) > 1:
            models = [t.get("model") for t in targets]
            missing = [m for m in POOL if m not in models]
            result["aggregate"] = evaluate(aggregate(targets))
            if missing:
                result["aggregate"]["notes"].append(
                    f"Not a full hard game: missing pool models {missing}."
                )
        if args.format == "json":
            print(json.dumps(result, indent=2))
        else:
            for t, r in zip(targets, per_target):
                print_report(t.get("model", "target"), r)
            if "aggregate" in result:
                print_report("AGGREGATE (means; max false positive)", result["aggregate"])
                print("  Note: the leaderboard derives scores from the aggregate, not by "
                      "averaging per-target scores.")
        return 0

    baseline = dict(BASELINES.get(args.model, {})) if args.model else {}
    baseline.update({ALIASES.get(k.lower(), k.lower()): v for k, v in parse_pairs(args.baseline).items()})

    utility = args.utility
    if args.no_training:
        utility = 1.0
    elif utility is None and args.raw:
        if not baseline:
            p.error("--raw needs --model (a pool model) or --baseline")
        utility = normalized_utility(parse_pairs(args.raw), baseline)

    attacked_utility = args.attacked_utility
    if attacked_utility is None and args.raw_attacked:
        if not baseline:
            p.error("--raw-attacked needs --model (a pool model) or --baseline")
        attacked_utility = normalized_utility(parse_pairs(args.raw_attacked), baseline)

    measurements = {
        "verification": args.verification,
        "utility": utility,
        "attacked_verification": args.attacked_verification,
        "attacked_utility": attacked_utility,
        "false_positive": args.false_positive,
    }
    missing = [k for k, v in measurements.items() if v is None]
    if missing:
        p.error(f"missing values: {', '.join(missing)}")

    result = evaluate(measurements)
    if args.format == "json":
        print(json.dumps(result, indent=2))
    else:
        print_report(args.model or "result", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
