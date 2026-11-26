# Threat model and design review

Distilled from Sentient Foundation's provenance report *Can You Prove Where an AI
Model Came From?* (Nov 2026) and Nasery et al., *Are Robust LLM Fingerprints
Adversarially Robust?* (arXiv:2509.26598). Read this before writing any code for
a new scheme, and use the checklist at the end to produce the design review.

## Contents
1. Core concepts
2. The adversary the leaderboard cares about
3. The four known vulnerability families
4. What the first leaderboard round showed
5. Design principles that follow
6. Design-review checklist
7. How to word claims

---

## 1. Core concepts

**Provenance / ancestry.** Evidence about which earlier model a model derives
from. A fingerprint is *evidence* of ancestry. It never proves legal ownership
or authorization on its own, and it says nothing about safety or quality.

**Fingerprint vs watermark.** A watermark marks *generated text* (it lives in
the sampler, so stolen weights run with an ordinary sampler produce unmarked
text). A fingerprint marks *the model* and travels with the weights. Some
fingerprints borrow watermarking: they train the model so its *responses* on a
domain carry a statistical signal (e.g. `semcond_watermark`).

**Intrinsic vs injected (invasive).**
- *Intrinsic*: use characteristics the model already has. No weight change, so
  zero utility cost, but the evidence must distinguish the target from
  unrelated models. Black-box intrinsic schemes in the literature (ProFLingo,
  RoFL, MergePrint) find queries via GCG-style optimization.
- *Injected*: train identifying behavior in. Families:
  - *memorization-based*: secret (query, response) pairs, verified by string
    match (Instructional FP, Chain & Hash, Perinucleus, Implicit FP, and the
    knowledge-editing variants FPEdit and EditMF);
  - *statistical*: a watermark-like signal over many tokens, verified by a
    hypothesis test (Domain-Specific Watermarks / `semcond_watermark`).

**Access.** White-box auditors can read weights; black-box auditors can only
query. The leaderboard is black-box: the evaluator sends your queries and your
verifier only sees text responses.

**Three properties that are easy to conflate:**
- *Capacity*: how many fingerprints you can embed.
- *Persistence*: whether they survive benign changes (fine-tuning, merging,
  quantization).
- *Adversarial robustness*: whether verification still succeeds when the host
  actively tries to defeat it.

Perinucleus shows the gap: 24,576 fingerprints in Llama-3.1-8B with little
utility loss, more than 60% of 8,192 surviving SFT, and still fully evaded by
adaptive attacks. **A fingerprint can remain inside the model while the
verification protocol fails around it** — the attacker need not erase anything,
only stop the evidence from reaching the auditor.

## 2. The adversary the leaderboard cares about

From arXiv:2509.26598, the adversarial host:
- has the fingerprinted weights and serves them through an API;
- knows the fingerprinting *algorithm* (it is public), but not the secret
  randomness used to generate your fingerprints;
- cannot afford a different model of equal quality (otherwise why steal);
- can do anything offline with the weights: inspect logits, filter inputs,
  rewrite decoding, fine-tune.

The host wins by keeping the model useful while making verification fail. That
is exactly what the leaderboard's robustness score penalizes:
`robustness = 1 - max(0, attacked_utility - attacked_verification)`.

## 3. The four known vulnerability families

For each: why it exists, how it is attacked, and what it implies for design.

### 3.1 Verbatim verification → output suppression
- **Why:** memorization schemes check whether the response *matches* a stored
  string (prefix, substring, or keyword).
- **Attack:** perturb decoding so the exact string is not produced.
  *SuppressTop-k* bans the top-k tokens for the first n steps.
  *SuppressNeighbor* also bans lexical neighbors (case/whitespace variants,
  sub-words, prefixes) of the top candidates. *SuppressLookahead* samples
  several short continuations, finds tokens that keep recurring with high
  probability (the keyword), and down-weights them.
- **Implication:** lenient matching (substring/keyword) raises the bar but
  does not remove the vulnerability; the strongest suppression attacks reached
  near-100% evasion even against keyword matching.

### 3.2 Overconfidence → output detection
- **Why:** memorized responses are emitted with abnormally high probability
  compared with ordinary answers.
- **Attack:** apply suppression *only* when the top token's probability is
  above a threshold. Benign traffic is barely touched, so utility stays high.
  The leaderboard's fixed attack, `detect_neighbor`, is this pattern.
- **Implication:** you cannot simply train fingerprints more weakly — weakly
  learned fingerprints are forgotten after benign SFT. Confidence must look
  normal *and* the evidence must persist; schemes that spread the signal across
  many tokens avoid a single overconfident spike. Knowledge-editing schemes
  (FPEdit) were less spiky and harder to detect this way, at some utility cost.

### 3.3 Unnatural queries → input detection
- **Why:** GCG-optimized queries are strings of odd tokens.
- **Attack:** score each incoming prompt's perplexity under a small LM
  (GPT-2 or Llama-3.2-1B) and refuse high-perplexity prompts. Separation from
  real user traffic (WildChat) was almost perfect, so evasion was ~100% with no
  utility loss.
- **Implication:** queries must be indistinguishable from real user prompts.
  "Looks natural to a human" is not enough; check perplexity against a small LM.

### 3.4 Statistical signatures and shared responses → learning the fingerprint
- **Why:** if fingerprints share structure (same response token, same n-gram
  bias, same watermark green lists), the signature leaks into ordinary outputs.
- **Attack:** prompt the model with benign or near-empty inputs, compare token
  or bigram statistics against a calibration model, infer the signal, and
  suppress it. Against Domain-Specific Watermarks this reached ~65% evasion at
  ~92% relative utility (weakened, not broken). Unigram analysis exposed
  over-produced Perinucleus response tokens.
- **Implication:** fingerprints should be independent of one another, and the
  signal should not be recoverable by prompting the model generically.

### Results summary (arXiv:2509.26598, Table 1)
ASR = fraction of fingerprints that failed to verify under attack.

| Scheme | Vulnerabilities exploited | ASR |
|---|---|---|
| ChainHash | verbatim, overconfidence | 100% |
| FPEdit | verbatim | 100% |
| ImF | verbatim, overconfidence | 100% |
| EditMF | verbatim | 94% |
| Perinucleus | verbatim, overconfidence, statistical | 100% |
| InstrFP | all four | 100% |
| MergePrint | verbatim, overconfidence, unnatural queries | 100% |
| ROFL | unnatural queries | 100% |
| ProfLingo | unnatural queries | 100% |
| DSWatermark | statistical | 65% |

## 4. What the first leaderboard round showed

From the report (initial evaluation of fifteen schemes, one attack). This round
reported verification, utility and robustness as separate columns; the live
leaderboard now publishes **retention** and **robustness** (see
`leaderboard-spec.md`), so do not compare these numbers with current rows.

- **Verification and utility must be read together.** `instructional_fp`
  verified at 100% but kept only 72.3% utility; `chain_hash` kept 32.1%.
- **What the attack targets decides the score.** The attack suppresses the
  opening tokens of confident responses. Perinucleus verified at 98.8% but
  scored 45.7% robustness (its evidence is a single early token). The
  semantic-conditional watermark spreads its signal across the whole response
  and scored 100% robustness.
- **Surviving one attack is not general security.** Instructional FP and
  Chain & Hash scored well on robustness in this round yet were fully evaded by
  the adaptive attacks in arXiv:2509.26598.

## 5. Design principles that follow

The paper's four recommendations, plus what the leaderboard adds:
1. Queries indistinguishable from natural user prompts.
2. Responses that are not stealth-breaking in the logits (no abnormal
   confidence spikes).
3. Verification that does not depend on exact memorization and regurgitation;
   prefer evidence aggregated over many tokens or many queries with a
   statistical test.
4. Fingerprints independent of each other; nothing discoverable by generic
   prompting.
5. (Leaderboard) Low false positives on *other* capable 3–4B instruct models,
   under temperature-0.7 sampling: your verifier must not fire on Qwen, Phi,
   Granite, SmolLM or Llama variants that never saw your fingerprints.
6. (Leaderboard) Utility retention on IFEval, GSM8K, GPQA-Diamond and
   TriviaQA; regularize training with benign data.
7. (Leaderboard) Fit generation + training in 45 minutes per target model.

## 6. Design-review checklist

Produce the review as short prose under these headings, each ending with a
verdict (fine / risk / likely failure) and, where it is a risk, one concrete
change. Then give a predicted range for retention and robustness and say what
the prediction rests on.

1. **Family.** Intrinsic, memorization, statistical, or something new? Which
   existing scheme is closest, and what happened to it in §3–4?
2. **Query naturalness.** Would a perplexity filter on a 1B model separate
   these queries from real chat traffic? Template-like or obviously synthetic
   queries count as a risk, not only GCG strings.
3. **Response confidence.** Will the fingerprinted model emit the evidence
   with probability above ~0.9 at some early position? If yes, the leaderboard
   attack (`detect_neighbor`, first 8 tokens) will suppress it.
4. **Verifier strictness.** Exact/prefix/keyword match, or an aggregate
   statistic? What does the verifier return when the first tokens are
   perturbed?
5. **Leakage and independence.** Do fingerprints share tokens, n-grams or a
   key? Could someone recover the signal by prompting with generic inputs?
6. **False positives.** Why would an unrelated 3–4B instruct model score low?
   What is the expected verifier score on a model that never saw the
   fingerprints, under sampling at temperature 0.7? It must be ≤ 0.2.
7. **Utility.** Does the method train? On what regularization data? Which of
   the four benchmarks is most at risk (TriviaQA is the most sensitive to
   early-token interference; IFEval to formatting drift)?
8. **Budget.** Can generation + training finish in 45 minutes per target on a
   single modern GPU, at the fingerprint count you need?
9. **Beyond the fixed attack.** Name the adaptive attack from §3 most likely to
   beat this design even if it scores well on `detect_neighbor`.

## 7. How to word claims

The report's standard, which the skill should apply to anything it writes for
the researcher (paper text, submission description, README):
- Tie every result to its conditions: models, fingerprint count, verifier and
  threshold, attacks tested, auditor access, utility benchmarks.
- Separate ordinary-modification results from deliberate-attack results.
- Say "robust to the leaderboard's detect-neighbor attack", never "robust".
- A fingerprint match is technical evidence of ancestry, not proof of
  ownership or of unauthorized use.
