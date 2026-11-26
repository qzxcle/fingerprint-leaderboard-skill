---
name: fingerprint-leaderboard
description: Design, implement, pre-test and submit an LLM fingerprinting scheme for Sentient's Fingerprinting Leaderboard (fingerprint.sentient.foundation) with the MLprints framework. Use this whenever someone wants to build, adapt, review, debug, score or submit a model-fingerprinting or watermark-as-fingerprint method; mentions MLprints, the fingerprinting leaderboard, retention or robustness scores, the soft or hard game, detect_neighbor, or the leaderboard blueprint; asks whether a fingerprint idea would survive attacks or pass admission; or wants to reproduce a published scheme (Perinucleus, Chain & Hash, Instructional FP, RoFL, ProFLingo, MergePrint, domain-specific watermarks) for the leaderboard — even if they never name the leaderboard itself.
---

# Fingerprinting Leaderboard

Help a researcher take a model-fingerprinting idea to an admitted leaderboard
submission: understand the threat model, design against known attacks,
implement the two-file submission, replay the evaluation locally, and submit.

The leaderboard scores two things separately. **Retention** is the F1 of
fingerprint verification and preserved utility before attack. **Robustness**
asks whether a fixed attack can remove the evidence while keeping the model
useful. Admission also requires low false positives on four unrelated models.
Most submissions that fail do so for reasons visible before upload, and the
portal reports only the final public row, so the work here is front-loaded.

## Sources of truth

1. The live docs, https://fingerprint.sentient.foundation/docs. If you can
   fetch them, skim the pages behind any number you rely on; rules, models and
   attack settings can change.
2. This skill's references (snapshot of the docs as of 2026-11-26).
3. The MLprints repo (https://github.com/sentient-agi/mlprints). It is the
   implementation, but in places it lags the docs. Known mismatches:
   - `leaderboard/LEADERBOARD.md` gives an older retention formula
     (`max(0, v + u - 1)`); the docs use F1, `2vu / (v + u)`.
   - `configs/attack/detect_neighbor_config.yaml` defaults are not the
     leaderboard's attack settings; use `assets/detect_neighbor_leaderboard.yaml`.
   - The `mlprints verify` CLI follows an older verifier contract (no
     `fingerprints=` argument, queries from each record's `query` field), so a
     leaderboard-style verifier can fail or be mis-measured there; use
     `scripts/run_verification.py`.

When sources disagree, follow the docs and tell the researcher about the
mismatch in one sentence.

## Workflow

Work out where the researcher is and start there. Someone with a finished
implementation goes straight to stage 4; someone with only an idea starts at 1.

### 1. Understand the idea
Get enough to classify it: what is embedded or measured, how it is verified,
whether weights change, how many fingerprints, which models. Ask only what you
cannot infer, one question at a time. Classify it as intrinsic, memorization,
statistical, or new, using `references/threat-model.md` §1.

### 2. Design review — before any code
Read `references/threat-model.md` in full and the attack section of
`references/leaderboard-spec.md` (§6). Then write the review using the
checklist in threat-model §6: nine short headings, each with a verdict
(fine / risk / likely failure) and one concrete change for each risk; then a
predicted range for retention and robustness and what it rests on.

Be direct about likely failures. A researcher who learns from the review that
exact-match verification of a memorized answer will be suppressed by
`detect_neighbor` saves a day of GPU time. Ground predictions in the evidence:
the ten-scheme study, the first leaderboard round, and the attack's mechanics.

Two judgment calls come up often:
- **Designs shaped around the fixed attack.** `detect_neighbor` only acts on
  the first 8 tokens and on tokens above 0.9 probability. A design can score
  well by moving its evidence out of that window. Say plainly that this likely
  raises the score, that the adaptive attacks in arXiv:2509.26598 (lookahead
  suppression, longer-horizon output detection) would likely still beat it,
  and that the docs say tailored attacks are coming. Then help with whichever
  path the researcher chooses, and suggest they describe the limitation in
  their supporting material.
- **False positives.** The gate (≤ 0.2) is measured on capable 3–4B instruct
  models answering the researcher's actual queries with sampling at
  temperature 0.7. Ask what an unrelated model would score, not just a random
  string generator.

### 3. Implement
Read `references/submission-contract.md`. Start from the repo's
`leaderboard/blueprint/_blueprint.py` and `_blueprint_config.yaml`. The
closest existing scheme under `src/mlprints/fingerprint/` is a good source of
training loops and data handling, but its verifier follows the older local
contract; adapt it to the leaderboard signature.

Principles that keep submissions out of trouble:
- Read everything target-specific from the `target_model` and
  `target_tokenizer` received; the evaluator swaps the target five times.
- Every non-model YAML key becomes a keyword argument, and vice versa.
- Omit `algo.training` entirely if weights do not change.
- Keep generation plus training within 45 minutes per target, including
  loading any auxiliary models.
- Assets only over HTTPS from Hugging Face Datasets, Kaggle, Zenodo, GitHub or
  OpenML; pin GitHub assets to a commit.
- Verifiers analyze responses; they never run inference. Return a score that
  stays low on models that never saw the fingerprints.

Run the Tier 0 checker after every substantive edit:
```bash
python <skill>/scripts/check_submission.py submission.yaml submission.py
```

### 4. Preflight
Follow `references/local-preflight.md`:
- **Tier 0** (CPU, always): static checks, then a dry run once fingerprints
  exist.
- **Tier 1** (one GPU): replay the soft game on the preferred target — timed
  generation and training, target / attacked / negative verification,
  utility on IFEval and GSM8K, then `scripts/score.py`.
- **Tier 2** (optional, several GPU-hours): replay the hard game across all
  five targets.

If the environment has no GPU (for example a chat sandbox), do Tier 0 here,
then hand the researcher the exact Tier 1 commands to run on their machine and
offer to interpret the outputs they paste back.

Report preflight results as: the five measurements, retention, robustness,
each gate's pass/fail, the score notes, and two or three example
query/response pairs with and without the attack. Say which numbers are
estimates (local baselines, sampling noise, unknown evaluator hardware).

### 5. Submit
The portal takes exactly two files plus public metadata: scheme name,
authors, and supporting material (a paper link if one exists). After upload:
validation → soft game → hard game → publication of rank, scheme, authors,
retention and robustness. Detailed results stay private; for failed or
missing submissions, point to the portal's Discord or
fingerprinting@sentient.xyz.

## Writing about results

Whenever you draft text the researcher will publish (paper paragraphs,
submission descriptions, READMEs), follow threat-model §7: tie claims to the
conditions tested, separate ordinary-modification results from attack
results, write "robust to the leaderboard's detect-neighbor attack" rather
than "robust", and treat a fingerprint match as evidence of ancestry, not
proof of ownership.

## Files

- `references/threat-model.md`: concepts, adversary, the four vulnerability
  families, first-round lessons, design-review checklist, claim wording.
- `references/leaderboard-spec.md`: pipeline, formulas, gates, model pool,
  benchmarks and baselines, verification settings, the fixed attack.
- `references/submission-contract.md`: YAML and Python contract, signature
  rules, model roles, built-in verifiers, portal constraints.
- `references/local-preflight.md`: Tier 0/1/2 commands and how to read them.
- `scripts/check_submission.py`: static and dry-run checker (CPU).
- `scripts/run_verification.py`: leaderboard-faithful verification (GPU).
- `scripts/score.py`: retention, robustness, gates, hard-game aggregation.
- `assets/`: leaderboard-matched attack and utility configs.
