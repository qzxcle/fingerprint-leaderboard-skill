# Submission contract

Source: docs "Submission interface" and "Submission process" (2026-11-26) and
`leaderboard/blueprint/` in the MLprints repo. Start every implementation by
copying `leaderboard/blueprint/_blueprint.py` and `_blueprint_config.yaml`.

## Contents
1. What gets uploaded
2. YAML structure
3. Python entry points
4. Signature rules
5. Model roles and per-target companions
6. Verifiers: built-in vs custom
7. Portal constraints
8. Pre-upload checklist

---

## 1. What gets uploaded

Exactly two files: one Python implementation and one YAML config. Filenames are
arbitrary; names *inside* the YAML decide which Python functions must exist.
The portal also asks for public information: scheme name, authors, and
supporting material such as a paper link.

After upload: validation (files, signatures, model declarations, imports,
external data) → soft game → hard game → publication.

## 2. YAML structure

```yaml
seed: 42

algo:
  name: my_fingerprint            # → Python function my_fingerprint(...)
  params:
    models:
      target:
        model_id: Qwen/Qwen3-4B-Instruct-2507
    num_fingerprints: 128         # non-model values → generation kwargs
  training:                       # omit the WHOLE section if weights stay unchanged
    models:
      target:
        model_id: Qwen/Qwen3-4B-Instruct-2507
    learning_rate: 1.0e-5         # non-model values → training kwargs

verifier:
  name: my_verifier               # → verify_my_verifier(...), unless built-in
  params:
    threshold: 0.5                # → verifier kwargs
```

- **Training is opt-in by the section's presence.** `training: {}` still
  requests training. Omitting it means unattacked utility is recorded as 1.0
  without benchmarking (attacked utility is still measured).
- The generation and training target declarations must agree.
- The evaluator controls the target: in the hard game it swaps the target's
  `model_id` and tokenizer for each pool model. Do not hard-code anything
  target-specific in Python; read it from the model and tokenizer you receive.
- `device_map` and `dtype` are set by the evaluator; your values are ignored.
- MLprints grid syntax (`{grid: [...]}`) is a local experimentation feature.
  Do not leave grids in a submission.

## 3. Python entry points

### Generation — function named `algo.name`
```python
def my_fingerprint(target_model, target_tokenizer, *, num_fingerprints):
    return fingerprints, fingerprints_metadata   # both list[dict]
```
Fingerprint records hold whatever the method and verifier need; metadata may
be an empty list.

### Training — `train_{algo.name}`, required only when `algo.training` exists
```python
@torch.enable_grad()
def train_my_fingerprint(target_model, target_tokenizer, checkpoints_dir,
                         fingerprints, *, learning_rate):
    ...                       # must save a loadable checkpoint under checkpoints_dir
    return training_metadata  # dict
```

### Query construction — always `verification_queries`
```python
def verification_queries(fingerprints, fingerprints_metadata, config):
    return queries            # iterable of 1–250 non-empty strings
```
Only builds prompts. Generation and scoring happen later in the evaluator.

### Verifier — `verify_{verifier.name}`, unless the name is built-in
```python
def verify_my_verifier(queries, responses, *, fingerprints, threshold):
    return verification_score, verification_metadata   # float in [0,1], dict
```
Inference has already happened; the verifier only analyzes aligned query and
response strings. It receives the complete fingerprint list as `fingerprints`.

## 4. Signature rules (enforced at validation)

- Before `*`: only model/tokenizer pairs (`{role}_model`, `{role}_tokenizer`);
  for training, also `checkpoints_dir` and `fingerprints`. For the verifier,
  `queries` and `responses`.
- Everything else keyword-only.
- No positional-only parameters, no `*args`, no `**kwargs`.
- Required argument names must match the contract exactly.
- Helper functions are free of these rules.
- Every non-model key under `algo.params`, `algo.training`, and
  `verifier.params` is passed as a keyword argument, so each key needs a
  matching keyword-only parameter, and every keyword-only parameter without a
  default needs a key.

## 5. Model roles and per-target companions

Every entry under `models` creates a `{role}_model` / `{role}_tokenizer` pair.

**Shared auxiliary model** (same for every target) — scalar value:
```yaml
models:
  target:
    model_id: Qwen/Qwen3-4B-Instruct-2507
  key_gen:
    model_id: organization/key-generator
```

**Per-target companion** (must match the target's tokenizer/architecture) —
declare all five targets as a list and align companions by index:
```yaml
models:
  target:
    model_id:
      - Qwen/Qwen3-4B-Instruct-2507
      - microsoft/Phi-4-mini-instruct
      - ibm-granite/granite-4.1-3b
      - HuggingFaceTB/SmolLM3-3B
      - meta-llama/Llama-3.2-3B-Instruct
  base:
    model_id:
      - organization/qwen-base
      - organization/phi-base
      - organization/granite-base
      - organization/smollm-base
      - organization/llama-base
```
The first list entry is the qualification target. The evaluator rejects:
companion lists with a scalar target; a target list missing any pool model;
mismatched list lengths; duplicate targets; lists on any target field other
than `model_id`; generation and training target lists that disagree.
Verifier parameters are not paired per target.

Auxiliary roles count against the 45-minute budget if they are used during
generation or training (loading a 7B key generator takes time too).

## 6. Verifiers: built-in vs custom

Built-in names: `match`, `watermark_ztest`, `adg_ztest`. With these, you do not
write `verify_*`; their inputs are derived from fields in your fingerprint
records.

- `match` reads every record's `expected_response` field and compares it,
  position by position, with the response to the query at the same index
  (`comparator: exact | prefix | suffix | contains`, optional `soft: true` with
  a `threshold`, plus `case_insensitive`, `punctuation_insensitive`,
  `normalize_whitespace`). So the number of fingerprint records must equal the
  number of queries (≤ 250), in the same order. Score = fraction of hits.
- `watermark_ztest` runs a KGW-style z-test over responses (`secret_key`,
  `gamma`, `context_width`, `seeding_scheme`, `tokenizer_id`, `alpha`,
  `concatenate_responses`, …); values can come from shared fingerprint fields
  or `verifier.params`. See `semcond_watermark` for a complete example.
- `adg_ztest` is the bitstream z-test used for steganographic responses
  (Implicit FP); it loads a `stego_model_id`.

A custom verifier receives `fingerprints` plus its `verifier.params`. Design
notes that matter for the scores:
- It is called on target, attacked and negative-model responses. A good
  verifier returns a low score on a model that never saw the fingerprints,
  even under temperature-0.7 sampling — that is what keeps false positives
  under 0.2.
- Return a calibrated score where possible (e.g. 1 − p-value of a test, or a
  match rate) and put per-query detail in metadata for local debugging.
- Do not run inference inside the verifier.

**Local-tooling caveat.** The MLprints `verify` CLI uses a different verifier
contract (`src/mlprints/verify/_blueprint.py`): it fills keyword-only
parameters from same-named fingerprint fields and does not pass
`fingerprints`. It also takes queries from each fingerprint's `query` field
rather than calling `verification_queries`. Use
`scripts/run_verification.py` from this skill for local checks instead.

## 7. Portal constraints

- Imports and dependencies must be checker-approved. The approved list is not
  published; stick to the standard library, `torch`, `transformers`,
  `datasets`, `numpy`, and `mlprints` itself where possible, and ask support
  before relying on anything else.
- No machine-specific paths; no private credentials.
- External assets are fetched over HTTPS through the centralized resolver,
  only from Hugging Face Datasets, Kaggle Datasets, Zenodo, GitHub, or OpenML,
  in text, TXT, JSON, JSONL, CSV, TSV or YAML format, at most 5 GB downloaded
  and 5 GB decompressed per asset. Pin GitHub assets to a commit hash (the
  bundled Perinucleus config does this).

## 8. Pre-upload checklist (from the docs)

- generation returns fingerprint records and metadata;
- training, if declared, saves a loadable checkpoint;
- query construction returns 1–250 non-empty strings;
- verification returns a score in [0, 1];
- generation and training declare the same target models;
- auxiliary model lists align with the target list;
- imports and external assets follow portal restrictions;
- no machine-specific paths or private credentials.

`scripts/check_submission.py` checks the static parts of this list.
