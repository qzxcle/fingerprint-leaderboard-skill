# Fingerprint Leaderboard skill

An agent skill that helps researchers take a model-fingerprinting idea to an
admitted submission on Sentient's
[Fingerprinting Leaderboard](https://fingerprint.sentient.foundation).

Ask your coding agent something like *"I want to submit a fingerprint that
does X"* and, with this skill installed, it will:

1. **Review the design** against the known attacks on LLM fingerprints
   (from Sentient's provenance report and
   [arXiv:2509.26598](https://arxiv.org/abs/2509.26598)) before any code is
   written, and predict retention and robustness.
2. **Write the two submission files** (Python + YAML) to the leaderboard
   contract, starting from the
   [MLprints](https://github.com/sentient-agi/mlprints) blueprint.
3. **Check them** for the mistakes that get submissions rejected.
4. **Replay the evaluation locally** (qualification round on one GPU, or the
   full five-model run) and score it the way the leaderboard does.
5. **Walk through submitting** and how to read the result.

## Install

### Claude Code (recommended)

Inside Claude Code:

```
/plugin marketplace add YOUR-GITHUB-USERNAME/fingerprint-leaderboard-skill
/plugin install fingerprint-leaderboard@sentient-fingerprinting
```

Or from your shell:

```bash
claude plugin marketplace add YOUR-GITHUB-USERNAME/fingerprint-leaderboard-skill
claude plugin install fingerprint-leaderboard@sentient-fingerprinting
```

The skill loads automatically when a request matches. You can also call it
directly with `/fingerprint-leaderboard:fingerprint-leaderboard`.
Get updates later with `/plugin marketplace update sentient-fingerprinting`.

### Claude app (claude.ai, desktop, mobile)

1. Download `fingerprint-leaderboard.zip` from the
   [latest release](../../releases/latest).
2. In Claude, make sure code execution / file creation is enabled in
   Settings → Capabilities.
3. Go to **Customize → Skills**, click **+**, choose **Create skill → Upload
   a skill**, and upload the zip.

In the app the skill can do the design review, write the files and run the
static checks. GPU steps run on your own machine; the skill gives you the
commands and interprets the output you paste back.

### Other coding agents (Cursor, Codex, and others)

Copy `plugins/fingerprint-leaderboard/skills/fingerprint-leaderboard/` into
your project (for example as `tools/fingerprint-leaderboard/`) and add this
to your project's `AGENTS.md`:

```markdown
For any work on a Fingerprinting Leaderboard submission, read
tools/fingerprint-leaderboard/SKILL.md first and follow its workflow.
```

### Manual install for Claude Code

Copy the same folder to `~/.claude/skills/fingerprint-leaderboard/` (all
your projects) or `.claude/skills/fingerprint-leaderboard/` inside one
project.

## What's inside

```
plugins/fingerprint-leaderboard/skills/fingerprint-leaderboard/
├── SKILL.md                         workflow the agent follows
├── references/
│   ├── threat-model.md              attacks, lessons, design-review checklist
│   ├── leaderboard-spec.md          scoring, gates, models, benchmarks, attack
│   ├── submission-contract.md       YAML + Python contract, portal rules
│   └── local-preflight.md           how to replay the evaluation locally
├── scripts/
│   ├── check_submission.py          static + dry-run checker (CPU)
│   ├── run_verification.py          leaderboard-faithful verification (GPU)
│   └── score.py                     retention, robustness, admission gates
├── assets/                          leaderboard-matched attack/utility configs
└── evals/                           test prompts for the skill itself
```

The checker also works on its own:

```bash
pip install pyyaml
python plugins/fingerprint-leaderboard/skills/fingerprint-leaderboard/scripts/check_submission.py \
    my_submission.yaml my_submission.py
```

## Requirements

- Static checks and scoring: Python 3.10+ and PyYAML.
- Local evaluation replay: [MLprints](https://github.com/sentient-agi/mlprints)
  (Python ≥ 3.12), a GPU, and Hugging Face access to the five leaderboard
  models (Llama 3.2 is gated: accept its licence first).

## Scope

The references are a snapshot of the leaderboard docs as of 2026-11-26. The
live docs at https://fingerprint.sentient.foundation/docs win if anything
differs, and the skill tells the agent to check them.

## Links

- Leaderboard: https://fingerprint.sentient.foundation
- Docs: https://fingerprint.sentient.foundation/docs
- MLprints: https://github.com/sentient-agi/mlprints
- Support: the leaderboard Discord, or fingerprinting@sentient.xyz
