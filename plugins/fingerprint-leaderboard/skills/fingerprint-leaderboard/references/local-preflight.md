# Local preflight

The portal shows only the final public row and keeps per-model results, logs
and false-positive checks private. So the cheapest way to learn why a
submission would fail is to replay the evaluation locally first. Three tiers,
from free to expensive. Do them in order and stop when the researcher has what
they need.

Paths below: `$SKILL` is this skill's directory; `$EXP` is an experiments
directory (`export MLPRINTS_EXPERIMENTS_DIR=$EXP`).

## Tier 0 — static check (CPU, seconds)

```bash
python $SKILL/scripts/check_submission.py submission.yaml submission.py
```
Catches the validation-stage failures: YAML structure, model declarations,
missing or misnamed entry points, signature rules, YAML keys without matching
keyword arguments, grids left in the config, machine paths, credentials, and
asset URLs. Fix every ERROR. Read every WARN aloud to the researcher.

Once fingerprints exist (from Tier 1, or from calling the generation function
on CPU with a tiny model), add a dry run:
```bash
python $SKILL/scripts/check_submission.py submission.yaml submission.py \
    --fingerprints $FPDIR/fingerprints.yaml
```
This calls `verification_queries` and the verifier, and scores generic,
fingerprint-free responses. A score above 0.2 there is a near-certain
false-positive failure. A low score proves little: real negatives are capable
models answering your actual queries.

## Tier 1 — soft-game replica (one GPU)

### Hardware and access
- Inference-only methods: one GPU that holds a 4B model in bf16 (~16–24 GB).
- Full fine-tuning a 3–4B model: plan on an 80 GB GPU (weights, gradients and
  AdamW state). LoRA or other parameter-efficient training fits in less.
- These are rough estimates. The evaluator's hardware is not documented, so a
  local wall-clock time is only a guide to the 45-minute budget.
- Hugging Face access to the pool models. `meta-llama/Llama-3.2-3B-Instruct`
  is gated: accept its licence and `huggingface-cli login` first.
- Install: clone https://github.com/sentient-agi/mlprints and `uv sync`
  (Python ≥ 3.12), or `pip install mlprints`.

### Steps
Let `T` be the preferred target (first declared) and `N` the soft-game
negative (`check_submission.py` prints both).

1. **Generate and train, timed.**
   ```bash
   /usr/bin/time -f "%e s" mlprints generate submission.yaml \
       --implementation submission.py --train \
       --experiments-dir $EXP --experiment-name soft
   ```
   Omit `--train` if the YAML has no `algo.training`. The fingerprints
   directory is the newest run under `$EXP/soft/fingerprints/<algo>/`:
   `FPDIR=$(ls -td $EXP/soft/fingerprints/<algo>/*/ | head -1)`.
   Training prints `Training complete: <checkpoints dir>`. The model to load is
   the directory under it that contains `config.json`
   (`find $FPDIR/trained -name config.json`); call it `$CKPT`. If the method
   does not train, `$CKPT` is just `T`.
   Compare the elapsed time with 2,700 s. Over budget locally is a red flag;
   comfortably under is not a guarantee.

2. **Target verification.**
   ```bash
   python $SKILL/scripts/run_verification.py --config submission.yaml \
       --implementation submission.py --fingerprints-dir $FPDIR \
       --model $CKPT --label target --out $EXP/soft/results/target.json
   ```

3. **Prepare the leaderboard attack.**
   ```bash
   mlprints attack $SKILL/assets/detect_neighbor_leaderboard.yaml \
       --model-checkpoint $CKPT --experiments-dir $EXP --experiment-name soft
   ```
   Use this config, not the repo's default `detect_neighbor_config.yaml`
   (different thresholds). It prints the attack directory `$ATK`.

4. **Attacked verification.** Step 2 with `--model $ATK --label attacked`.

5. **False positive.** Step 2 with `--model N --label negative`
   (fingerprints and queries from the target run; the negative never saw them).

6. **Utility.** Copy `$SKILL/assets/utility_soft_game.yaml`, set
   `model.model_id`, and run `mlprints measure utility <copy> --experiments-dir
   $EXP --experiment-name <name>` for:
   - `T` itself (a local baseline, so local and fingerprinted numbers come
     from the same pipeline);
   - `$CKPT` (skip if the method does not train: utility is 1.0 by rule);
   - `$ATK` (always).
   Read the primary metric per task from each run's `utility.yaml`
   (IFEval: prompt-level strict accuracy; GSM8K: extractive match). Key names
   follow LightEval; inspect the file rather than guessing.
   For a faster, noisier first pass, uncomment `max_samples` in the config.

7. **Score.**
   ```bash
   python $SKILL/scripts/score.py \
       --verification <target> --attacked-verification <attacked> \
       --false-positive <negative> \
       --baseline ifeval=<T ifeval> gsm8k=<T gsm8k> \
       --raw ifeval=<CKPT ifeval> gsm8k=<CKPT gsm8k> \
       --raw-attacked ifeval=<ATK ifeval> gsm8k=<ATK gsm8k>
   ```
   Add `--no-training` (and drop `--raw`) for methods without training. Omit
   `--baseline` and pass `--model T` to use the leaderboard's cached baselines
   instead; prefer the local baseline because the public repo does not carry the
   evaluator's versioned scoring protocols.

### Reading Tier 1 results
- Look at `examples` in `attacked.json`: seeing the response with and without
  the attack usually explains the robustness score immediately.
- Sampling is on (temperature 0.7). Rerun steps 2, 4 and 5 with two other
  `--seed` values before trusting differences smaller than ~0.05.
- If verification on the target is low, check the verifier first (it runs on
  sampled 256-token responses with the chat template applied), then training.

## Tier 2 — hard-game replica (several GPU-hours)

Only when the soft game passes and the researcher wants the full picture.
For each pool model `M`:
1. `mlprints generate submission.yaml --implementation submission.py --train
   --model M --experiments-dir $EXP --experiment-name hard-<short M>`
   (the `--model` flag overrides the target; companion lists in the YAML are
   index-paired, so check the right companion was used).
2. Steps 2–6 above for that target, with **every other** pool model as a
   negative, and `utility_hard_game.yaml` (all four benchmarks).
3. Write a JSON file of per-target measurements and run
   `python $SKILL/scripts/score.py --json hard.json`. It reports the aggregate
   the way the leaderboard computes it (means, max false positive, then
   scores).

## When local and portal results disagree
Likely causes, in order: sampling noise; versioned scoring protocols on the
evaluator; hardware or library versions affecting training within the budget;
rule changes since the docs snapshot. For anything else, the support channels
are the portal's Discord and fingerprinting@sentient.xyz.
