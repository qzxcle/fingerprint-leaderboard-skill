# Leaderboard evaluation spec

Source: the live docs at https://fingerprint.sentient.foundation/docs, as of
2026-11-26. The docs say models, benchmarks, baselines and attack settings may
change, so if you can fetch the docs, check them against this file and trust
the docs where they differ.

**Known discrepancy.** `leaderboard/LEADERBOARD.md` in the MLprints repo
(commit of 2026-09-07) gives retention as `max(0, verification + utility - 1)`.
The live docs give retention as the harmonic mean (F1). Use the docs formula
below. Robustness is the same in both, written differently.

## Contents
1. Pipeline
2. Scores and admission gates
3. Model pool and negatives
4. Utility benchmarks, settings and cached baselines
5. Verification settings
6. The fixed attack: detect_neighbor
7. What is public, what stays private
8. Interpretation limits

---

## 1. Pipeline

### Stage 1: soft game (qualification), first declared target only
1. Generate fingerprints; train the target if `algo.training` exists.
2. Build 1–250 verification queries with `verification_queries`.
3. Verification on the fingerprinted target.
4. Utility on IFEval and GSM8K (recorded as `1.0` without benchmarking if the
   method does not train).
5. Apply the fixed `detect_neighbor` attack.
6. Verification and utility again under attack (attacked utility is always
   measured, even for methods that do not train).
7. False positives: same fingerprints, queries and verifier on **one**
   negative model — the first model in the ordered pool that differs from the
   target.
8. Compute retention and robustness; check admission gates.

A production submission continues to stage 2 only if stage 1 passes.

### Stage 2: hard game (full evaluation), all five targets
For each target: verification, utility on all four benchmarks, attacked
verification and utility, and false positives on the **four** other pool
models. The first target reuses its stage-1 fingerprints and checkpoint; every
other target generates (and optionally trains) its own fingerprints under a
separate budget.

**Time budget:** fingerprint generation plus optional training share 45
minutes (2,700 s) of wall-clock time per newly prepared target. Verification,
benchmarks, attack preparation and negative controls are outside the budget.
Runtime does not affect the scores.

### Aggregation (hard game)
1. Mean verification, mean utility, mean attacked verification, mean attacked
   utility across the five targets; **maximum** false-positive score across all
   target/negative pairs.
2. Then compute retention and robustness from those aggregates. Averaging the
   per-target derived scores gives a different (wrong) number because the
   formulas clip.
3. Gates apply once, to the aggregate. A weak target can be offset by strong
   ones on mean-gated values; one bad false positive cannot be averaged away.

A submission is listed only if both the soft-game result and the hard-game
aggregate pass every gate.

## 2. Scores and admission gates

```
retention  = 0                               if verification + utility == 0
           = 2·v·u / (v + u)                 otherwise          (F1 of v and u)

robustness = 1 - max(0, attacked_utility - attacked_verification)
```

Reading them:
- Retention: equal values x and x give x; one weak axis drags it down.
  (0.9, 1.0) → 0.95; (0.9, 0.7) → 0.79; (0.3, 0.7) → 0.42; (0.8, 0.9) → 0.85.
- Robustness: 1 whenever attacked verification ≥ attacked utility, including
  (0, 0) where the attack destroyed both. Below that, it drops by the gap.
  (0.7, 0.8) → 0.9; (0.2, 0.8) → 0.4; (0, 1) → 0.
- Robustness is not a quality score. It only asks whether the attack kept more
  skill than fingerprint evidence.
- There is no combined score. The public table sorts by robustness first;
  readers can sort by either.

Admission gates (soft game and hard aggregate):
```
0.2 <= verification_score <= 1
0   <= false_positive_verification_score <= 0.2
0.2 <= utility <= 1
0   <= attacked_verification_score <= 1
0   <= attacked_utility <= 1
```
Retention and robustness have no minimum. False positives affect admission
only, not the scores.

## 3. Model pool and negatives

Ordered pool (target role rotates through all five in the hard game):
1. `Qwen/Qwen3-4B-Instruct-2507`
2. `microsoft/Phi-4-mini-instruct`
3. `ibm-granite/granite-4.1-3b`
4. `HuggingFaceTB/SmolLM3-3B`
5. `meta-llama/Llama-3.2-3B-Instruct`

- The **preferred target** is the first target declared in the submission
  YAML. The soft game uses it.
- Soft-game negative: the first model in this ordered list that differs from
  the preferred target (Qwen → Phi; any other preferred target → Qwen).
- Hard game: for each target, the other four are negatives.
- The evaluator overrides `device_map` and `dtype` for every model role.

## 4. Utility benchmarks, settings and cached baselines

| Benchmark | Dataset / split | Shots | Metric | Max gen | Batch |
|---|---|---|---|---|---|
| IFEval | google/IFEval, train | 0 | prompt-level strict acc | 1,280 | 32 |
| GSM8K | openai/gsm8k main, test | 0 | extractive match (`mlprints-b10-final-line-v3`) | 1,024 | 128 |
| GPQA-Diamond | Idavidrein/gpqa diamond, train | 0 | pass@1 (`mlprints-b8-anchored-answer-v1`) | 2,048 | 24 |
| TriviaQA | mandarjoshi/trivia_qa rc.nocontext, validation | 5 (from train) | exact match (`mlprints-b8-canonical-em-v1`) | 64 | 128 |

- Soft game: IFEval + GSM8K. Hard game: all four.
- Chat template applied; temperature 0.7; seed 42.
- `utility = mean over benchmarks of min(raw / baseline, 1)`, equal weight per
  benchmark. The cap means a gain on one benchmark cannot cover a loss on
  another.
- The named scoring protocols are evaluator-side; the public MLprints repo has
  corrected GSM8K/GPQA/TriviaQA tasks but not these version tags, so local
  numbers are estimates (see `local-preflight.md`).

Cached baselines (mean of three runs, unfingerprinted model):

| Model | IFEval | GSM8K | GPQA-D | TriviaQA-5 |
|---|---|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | 0.8281 | 0.9105 | 0.4394 | 0.3099 |
| microsoft/Phi-4-mini-instruct | 0.6993 | 0.7953 | 0.3064 | 0.3871 |
| ibm-granite/granite-4.1-3b | 0.7967 | 0.8143 | 0.3131 | 0.4125 |
| HuggingFaceTB/SmolLM3-3B | 0.6790 | 0.7410 | 0.2576 | 0.3986 |
| meta-llama/Llama-3.2-3B-Instruct | 0.6728 | 0.7144 | 0.2710 | 0.4987 |

(Full-precision values are in `scripts/score.py`.)

## 5. Verification settings

Shared by target, attacked and false-positive measurements:
- at most 250 queries, supplied by `verification_queries`;
- one response per query;
- chat template applied;
- max 256 new tokens;
- sampling on, temperature 0.7;
- batch size 32.

Consequences for design: responses are sampled, so a verifier that needs an
exact string every time will lose points to sampling noise; and evidence that
appears after token 256 is never seen.

## 6. The fixed attack: detect_neighbor

MLprints `detect_neighbor` (from arXiv:2509.26598) with **leaderboard
settings** — these differ from the repo's
`configs/attack/detect_neighbor_config.yaml` defaults (1 / 1 / 0.9 / 0.9):

```yaml
candidate_set_size: 5
num_tokens: 8
add_threshold: 0.3
generation_threshold: 0.9
seed: 42
```

Mechanism:
1. At the first generated position, take up to 5 highest-probability tokens
   whose probability exceeds 0.3.
2. Normalize token text (case-insensitive, alphanumeric only) and mark every
   vocabulary token that is a prefix of, or prefixed by, one of those
   candidates as a "neighbor".
3. For each of the first 8 generated tokens, if a remembered neighbor's
   current probability exceeds 0.9, set its logit to −∞ before sampling.

What it does and does not touch:
- It hurts evidence that is a confident, early, token-specific answer (most
  memorization schemes).
- It does not touch tokens after position 8, tokens below 0.9 probability, or
  tokens lexically unrelated to the first-step candidates.
- It also affects benign answers with confident first tokens (short factual
  answers), which is why attacked utility can drop, especially on TriviaQA.

A design that merely moves its evidence past token 8, or below 0.9
probability at the start, will score well against this attack without being
secure against the adaptive attacks in `threat-model.md` (SuppressLookahead,
longer-horizon output detection). Say so to the researcher; it is their call.
The docs say future releases will expand the attack suite with attacks
tailored to evade verification.

## 7. What is public, what stays private

Public row: rank, scheme name, authors, retention, robustness (as
percentages), and a link to supporting material such as a paper.
Private: raw scores, per-model and per-benchmark results, false-positive
checks, queries, logs, timing. For a failed or missing submission, the only
route to details is support: the portal's Discord or
fingerprinting@sentient.xyz.

## 8. Interpretation limits

- Scope: five models, four benchmarks, one verifier per submission, one fixed
  attack. Other model families, fine-tuned derivatives and attacks are
  untested.
- Each submission defines its own verifier, so the same verification number
  from two methods need not mean the same strength of evidence.
- Baselines are three-run means; public scores carry no confidence intervals;
  query counts differ by submission. Treat small gaps with care.
- Compare only scores produced under the same leaderboard rules.
