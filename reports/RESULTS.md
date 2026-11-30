# Clinically Grounded LLMs: results, outcomes and lessons

**Last updated:** 2026-11-30 · **Repository:** `bbarathsrinivasan/clinically-grounded-llms` · **Figures:** [`reports/poster/`](poster/)

This document records what the capstone has tried, what each attempt measured, and why the current approaches are not working. It also covers what the evidence does and does not support. It is a research record, not a clinical claim: nothing here is a diagnostic or validated risk tool. PHQ-4 combines depression and anxiety symptoms, and every target here is the PHQ-4 band: minimal (0–2), mild (3–5), moderate (6–8) or severe (9–12).

**Provenance labels used below**
- **[measured]** was computed in this repository from saved run outputs. Commits and scripts are listed in §9.
- **[prior notes]** comes from earlier project records and was not rerun for this document: the GRPO handoff (`claude/session-handoff-2026-10-27.md` in the project), the data audit (`data-audits/anchored_globem_hrv-batch1.md`), and the experiment log (`progress.md` in `clinically-grounded-llm-experiments`).

---

## 1. Summary

1. **A zero-shot 14B LLM reasoner did not beat a simple classical baseline.** On the locked test set, TF-IDF logistic regression over a deterministic fact template (E1) was the best system (macro-F1 0.305). Qwen3-14B reached 0.249 with the same facts (E3) and 0.227 with the Gemma 4 summary added (E4). E4 is significantly worse than E1 (McNemar p = 0.001). [measured]
2. **The fine-tuned Gemma 4 12B summarizer made downstream prediction worse, not better.** Replacing the fact template with the summary hurt the classical classifier on both validation and test (test p = 0.014). An apparent validation gain for the LLM did not replicate on test. [measured]
3. **No system ever predicts moderate or severe.** Across validation and test, every system (classical, LLM, with or without summaries) outputs only minimal or mild. All 9 severe windows were missed. This is the main safety finding. [measured]
4. **The earlier SFT + GRPO pipeline improved over its own SFT starting point but never reached the classical floor.** Qwen3-4B went from 11.6% to 18.8% accuracy against 27.4% for logistic regression, and still missed 16 of 19 severe cases. [prior notes]
5. **The summaries are faithful but selective, and the selection explains the accuracy loss.** The team's audit found no factual errors or unsupported claims in any evaluated GLOBEM or LifeSnaps summary, with high coverage of the facts marked important. [team report; LifeSnaps figures re-derived here]. Those MUST and SHOULD facts are only about 30% of a window's facts, though. Restricting the classifier to them drops validation macro-F1 from 0.281 to 0.217, matching the summary's 0.210. [measured]
6. **The root problem is the data's signal, not model capacity.** Earlier experiments found cold-start sensor-only prediction near chance (AUC about 0.57 on CED). A person's own prior PHQ-4 score dominates, and summaries or embeddings never beat raw features. A summarizer cannot add information the sensors do not carry. [prior notes]

---

## 2. Research question and design (round 1, November 2026)

**Question.** Does a fine-tuned behavioral summarizer improve downstream PHQ-4 screening compared with deterministic facts? Does a zero-shot reasoning LLM do better than a classical text classifier?

**Pipeline**
```
28-day passive-sensing window (21-day personal baseline + final 7 days)
  → deterministic fact sheet (sleep, mobility, phone use; reliability and data-gap flags)
  → [optional] Gemma 4 12B-it + QLoRA v6 summary (cached, label-blind at the top level)
  → predictor: TF-IDF logistic regression, or Qwen3-14B zero-shot reasoner
  → PHQ-4 band + cited evidence IDs + bounded wellness guidance
```

**Experiment matrix**

| ID | Representation | Predictor |
|---|---|---|
| E0 | none | always predict the training majority class (minimal) |
| E1 | deterministic all-facts template | TF-IDF logistic regression (variant selected on validation macro-F1) |
| E2 | Gemma 4 SFT summary | same logistic regression procedure |
| E3 | fact template + supporting facts | Qwen3-14B, NF4, greedy, thinking off |
| E4 | Gemma 4 SFT summary + same supporting facts | same Qwen3-14B setup |

E1 vs E2 and E3 vs E4 isolate the summary. Comparisons across predictor families also change what the model sees, because the LLM gets cited facts in addition to text.

**Data** [measured]. GLOBEM, 28-day windows, measured PHQ-4 labels, with participant-disjoint splits (no participant appears in more than one split).

| Split | Windows | Participants | Minimal | Mild | Moderate | Severe |
|---|---|---|---|---|---|---|
| Train | 822 | 416 | 418 | 258 | 98 | 48 |
| Validation | 104 | 52 | 50 | 38 | 12 | 4 |
| Test | 111 | 53 | 64 | 31 | 11 | 5 |

**Protocol.** All selection (classifier variant, LLM prompt protocol) used validation only. Configurations were then frozen and scored once on the locked test set. The evaluator refuses a test run whose configuration differs from the frozen validation run.

---

## 3. Round 1 results [measured]

### 3.1 Locked test (n = 111, 53 participants) — Figure 1, Figure 2

| | Setup | Accuracy | Macro-F1 (95% CI) | Balanced acc. | Severe caught | Predictions (min/mild/mod/sev/invalid) |
|---|---|---|---|---|---|---|
| E0 | always minimal | 0.577 | 0.183 (0.156–0.205) | 0.250 | 0/5 | 111/0/0/0/0 |
| **E1** | **fact template → LR** | **0.595** | **0.305 (0.247–0.355)** | **0.333** | 0/5 | 71/40/0/0/0 |
| E2 | Gemma 4 summary → LR | 0.441 | 0.218 (0.167–0.267) | 0.237 | 0/5 | 69/42/0/0/0 |
| E3 | fact template → Qwen3-14B | 0.523 | 0.249 (0.197–0.296) | 0.264 | 0/5 | 81/25/0/0/5 |
| E4 | Gemma 4 summary + facts → Qwen3-14B | 0.405 | 0.227 (0.183–0.266) | 0.259 | 0/5 | 43/60/0/0/8 |

The CIs come from a participant-cluster bootstrap with 4,000 resamples: whole participants are resampled, so each person's repeated windows stay together.

**Paired comparisons on the same 111 windows**

| Comparison | Δ macro-F1 (95% CI) | Δ accuracy (95% CI) | McNemar: first-only / second-only correct, p |
|---|---|---|---|
| E2 vs E1 (summary effect, classifier) | −0.086 (−0.156, −0.011) | −0.153 (−0.274, −0.035) | 30 / 13, p = 0.014 |
| E4 vs E3 (summary effect, LLM) | −0.023 (−0.064, +0.020) | −0.117 (−0.205, −0.028) | 24 / 11, p = 0.041 |
| E4 vs E1 (best LLM vs best classical) | −0.078 (−0.133, −0.019) | −0.189 (−0.288, −0.086) | 30 / 9, p = 0.001 |
| E3 vs E1 | −0.055 (−0.112, +0.002) | −0.072 (−0.165, +0.019) | 19 / 11, p = 0.200 |
| E1 vs E0 (vs always minimal) | +0.122 (+0.061, +0.176) | +0.018 (−0.097, +0.139) | 16 / 18, p = 0.864 |

These tests are exploratory and not corrected for multiple comparisons.

### 3.2 Validation (n = 104) and replication — Figure 3

| | Validation macro-F1 | Test macro-F1 | Held up? |
|---|---|---|---|
| E0 | 0.162 | 0.183 | — |
| E1 | 0.281 | 0.305 | Yes: best on both splits |
| E2 | 0.210 | 0.218 | Yes: below E1 on both (validation p = 0.049, test p = 0.014) |
| E3 | 0.200 | 0.249 | — |
| E4 | 0.252 | 0.227 | **No**: beat E3 on validation (+0.052, CI 0.004–0.100), fell below it on test |

### 3.3 Reasoner protocol: why forced choice

In the original protocol (v1), the model could answer "abstain". It abstained on 4 of 5 smoke-test windows, then on 71 (E3) and 54 (E4) of 104 validation windows, giving 32% and 48% coverage. The prompt told it to abstain when evidence was inadequate and called behavioral changes nonspecific, which is true of every passive-sensing window. Protocol v2 (forced choice) requires a band plus a separate `insufficient_evidence` true/false flag. v2 is the primary protocol, and v1 stays reproducible with `--protocol abstain`. The decision was made from coverage and format on 5 smoke-test cases, not from accuracy.

### 3.4 Diagnostics

- **No upper bands, anywhere.** Across validation and test, the systems made at most 1 moderate prediction (out of 104) and 0 severe. Every system works as a minimal-vs-mild classifier.
- **Qwen's "insufficient evidence" flag carries little information.** On validation it fired on about 40% of windows in every true class. On test it fired on 6 of 9 valid severe windows versus 30–45% elsewhere. That could be a weak signal, but 9 cases cannot support a claim.
- **Evidence selection is not discriminating.** Qwen cited 45–65% of the available reliable facts on average, and 25–45% of windows cited at least 90% of them, even when asked for the most influential facts.
- **Invalid outputs** (3–8 per run) were all violations of the output rules: guidance whose source fact wasn't cited, or nonexistent evidence IDs. None were malformed JSON or truncated.
- **Speed and memory.** Qwen3-14B in NF4 on one A10G: about 12 GB peak memory, about 4.5 s per window at batch size 2, and about 10 minutes per full split including model load.

### 3.5 Summarizer (Gemma 4 12B-it + QLoRA v6) — Figure 4

- **Training:** 822 training windows, 2 epochs, 206 steps, LoRA r = 16 (alpha 32) on the language-model projections, loss on completion tokens only, no input truncation. Training loss fell from 1.60 to 0.08 (mean 0.19), with a transient spike at step 55. **No validation loss was logged.**
- **Generation:** all 1,037 summaries succeeded. The median input of about 11.2k tokens became about 118 output tokens (about 76 words), roughly 95× compression. Median generation time was 22 s per summary (greedy, max 512 new tokens; 1 of 1,037 hit the cap).
- **Label blindness:** the generation scripts remove the PHQ fields and IDs at the top level before prompting. Nested fields have not been independently audited.
- **Data issue found:** the generation scripts wrote `"split": "test"` on every output row, including train and validation. The data alignment itself is unaffected (IDs match the per-split manifests exactly). The cache converter takes the split from the manifest and records the mislabel in its provenance file.
- **Downstream:** low training loss does not show the summaries carry predictive information. E2 < E1 on both splits says they carry less than the fact template does.

### 3.6 Summarizer faithfulness: team evaluation on GLOBEM, LifeSnaps and HRV

Source: `SFT_Summary_Generation_Results.docx` and `gemma4_lifesnaps_hrv_v6_complete.zip` (shared by the team, 2026-11-30). The judge was Amazon Nova Pro (`amazon.nova-pro-v1:0`, temperature 0), plus manual review. The three datasets were evaluated with different procedures, so their scores are not comparable with each other.

| Dataset | Windows | Factual fidelity | Unsupported interpretation | MUST coverage | SHOULD coverage | Other findings |
|---|---|---|---|---|---|---|
| GLOBEM (test subset) | 57 of 111 | 57/57 pass | 57/57 pass | 49/49 applicable | — | Strict overall: 44 pass, 13 partial, 0 fail. The partials were optional or should-level content choices. |
| LifeSnaps (external) | 49 (31 participants) | 49/49 pass | 49/49 pass | Automated 51/59 (86.4%); report after manual review 57/59 (96.6%) | Automated 124/130 (95.4%); report 128/130 (98.5%) | Optional facts represented: 8/564 (1.4%) |
| HRV (external) | 49 | Manual review: generally grounded | — | Manual review: generally represented | — | 49/49 generated. 0 label or diagnostic leakage. 1 forbidden term. Low-reliability wording not preserved in the 3 affected windows. |

**GLOBEM, Gemma 4 vs MedGemma** (same 57 windows, strict overall pass): 44/57 vs 41/57. Paired: 8 improved, 5 regressed, 44 unchanged. A sign test on 8 vs 5 gives p ≈ 0.58, so there's **no detectable difference**.

**Checks against the raw files** [measured]:
- **LifeSnaps fidelity:** the file confirms 49/49 pass on both fidelity checks.
- **MUST and SHOULD coverage:** the raw Nova fact-match file gives the lower automated figures above. The report's 57/59 and 128/130 match its statement that manual review found only 2 MUST and 2 SHOULD omissions, but that reconciliation isn't documented. The report itself says not to replace automated scores with manually adjusted ones without a documented protocol, so **report both numbers**.
- **GLOBEM audit:** its per-window files weren't included, so the 57-window figures couldn't be checked, and the report doesn't say how the 57 windows were chosen.

**Limits of what this audit measures:**
- **Faithfulness to the fact sheet,** not to the raw sensor data or to clinical reality.
- **MUST and SHOULD importance comes from the deterministic fact-sheet rules.** "Coverage" therefore means following those rules, not covering what's clinically or predictively important.
- **Automated judging:** one LLM judge, with manual review on part of the data.

### 3.7 Why faithful summaries still hurt prediction: the importance filter [measured, validation only]

A GLOBEM window has a median of **14 facts: 1 MUST, 2–3 SHOULD and about 10 OPTIONAL**. Across splits, 68–71% of all facts are optional. The summarizer is trained to cover MUST and SHOULD facts. On LifeSnaps it represented only 24% of all facts (183/753), a median of 4 of 15 per window.

| Validation (n = 104), same logistic regression procedure | Facts available | Accuracy | Macro-F1 | Balanced acc. |
|---|---|---|---|---|
| E1: all-facts template | all (median 14) | 0.529 | **0.281** | 0.307 |
| E1p: MUST + SHOULD-only template | about 30% (median 3–4) | 0.413 | **0.217** | 0.237 |
| E2: Gemma 4 summary | mostly MUST + SHOULD | 0.394 | **0.210** | 0.229 |

Dropping the optional facts alone reproduces nearly all of the summary's loss: 0.281 → 0.217, against 0.210 for the summary. The summary isn't losing information through errors. It's faithfully keeping the facts the importance rules prioritize, and those rules weren't designed around what predicts PHQ-4. The "optional" facts (mostly "stable" or regular patterns) carry much of the signal the classifier uses. This test is exploratory: validation only, with no paired test run, and the test set was not used.

---

## 4. The earlier approach: SFT + GRPO pipeline (September–October 2026) [prior notes]

### 4.1 Design
Based on TimeSRL (arXiv:2605.21295) and GRPO (DeepSeekMath, arXiv:2402.03300). TimeSRL's own ablation found that a two-stage summarize-then-predict design without RL hurts performance (on GLOBEM, MAE worsened by about 18–21%), which was the motivation for making the RL stage central.

1. **Zero-shot check** that the pretrained model can emit a parseable `Risk score: N` line.
2. **SFT** (LoRA r = 16, alpha 32, on q/k/v/o projections) to teach the output format. Some stated scores were deliberately mislabeled at a 20% rate so GRPO would still have work to do. This "cold-start" step was needed because GRPO gets no gradient when no rollout parses.
3. **GRPO.** Sample a group of completions per prompt and score each with a safety-shaped reward: Gaussian decay around the true band (sigma 1.2), plus a 0.15× multiplier when a true-severe case is predicted minimal or mild (this project's own construction). The advantage is each reward relative to its group, (r − group mean) / (group std + eps). The KL penalty uses the k3 estimator against the same model with the adapter disabled. Only the LoRA adapter trains.
4. **Before/after evaluation** on held-out subjects not used in either stage (greedy decoding).
5. **Logging** to Weights & Biases (project "Capstone Implementation").

**Data:** tier-1 GLOBEM, 480 weekly windows, class-balanced at exactly 120 per class (almost certainly curated, not natural prevalence). Subject-grouped split: 411 train / 69 evaluation.

### 4.2 Result (the one validated run)
Qwen3-4B, 40 GRPO steps, group size 4, 4 prompts per step, learning rate 5e-6 — **Figure 5**:

| | SFT only | SFT + GRPO | Classical floor (subject-grouped CV, all 480 rows) |
|---|---|---|---|
| Exact-match accuracy | 11.6% (8/69) | 18.8% (13/69) | Logistic regression 27.4% · XGBoost 24.9% · majority 24.9% |
| MAE (bands) | 1.39 | 1.12 | — |
| Mean reward | 0.487 | 0.586 | — |
| Critical miss rate (severe → minimal/mild) | 89.5% (17/19) | 84.2% (16/19) | Logistic regression severe recall 0.35 |

GRPO improved on its own SFT starting point but stayed below chance (25%) and below the classical floor. The safety penalty barely moved critical misses: the model clustered on mild and moderate whatever the true label was.

### 4.3 Engineering history (all fixed; listed for the cost they imposed)
1. **GRPO collapse:** reward and parse rate went to 0 from step 2. Gradient checkpointing in train mode disabled the KV cache and silently broke incremental decoding; fixed by resetting `policy.eval()` before generation.
2. **SFT consistency:** summary text was keyed to the true label while the stated score was independently noised.
3. **Training pool:** widened from 24 hand-picked examples to the full 411.
4. **Checkpoints:** GRPO never saved one, which had blocked the before/after comparison.
5. **Logging and sampling:** added W&B logging, a cycling epoch sampler, held-out probing and best-checkpoint selection, confusion matrices and critical-miss reporting.
6. **Mac folder mix-up:** edits went to a stale duplicate folder instead of the real repo.
7. **Wrong default model:** Qwen3-0.6B, which failed SFT format learning.
8. **CUDA out-of-memory errors:** two, one during SFT and one in GRPO's log-softmax, which built a second vocabulary-sized tensor.
9. **Repetition setting:** `no_repeat_ngram_size=3` permanently banned the phrase "Risk score:", which appears in the prompt, so the parse rate went to exactly 0.
10. **Never rerun:** the clean rerun with fixes 9 and 10 was never completed. 18.8% remains the only validated GRPO number.

### 4.4 Why the project stepped back from GRPO
The best GRPO result sat below a simple classical model. The data audit then found problems that made it unclear whether any model could extract signal (§5). The decision was to establish what the data can predict, and whether summaries help, before spending more compute on RL. Round 1 (§3) is the outcome of that decision, using a stronger summarizer and a larger zero-shot reasoner.

---

## 5. Earlier data audit and classical experiments (October–November 2026) [prior notes]

**Data audit findings**
- **A leaking field:** `hrs` mirrored the label (0/−1/−2/−3 for minimal → severe, with 5 of 598 rows off by one). Including it pushed severe recall to 0.99–1.00, so it was excluded everywhere.
- **Augmented rows:** in the pooled export, all 653 augmented rows were moderate or severe. That created a label shortcut, and sensor coverage alone identified the data source perfectly.
- **Splitting:** random row splits leaked subjects (77.6% of test rows had a subject in training), so subject-grouped evaluation was adopted throughout. 55% of subjects with several windows changed band across their own windows.
- **Unclear fields:** `bt_unique_devices` (implausible counts) and `bedtime_min` (values above 1440) have unconfirmed definitions.

**Classical experiments 1–11** (pooled export and CED; balanced accuracy unless noted)

| Experiment | Result |
|---|---|
| Clean classical baselines | Logistic regression about 35%; cross-source transfer about 24–26% (chance) |
| Deterministic summaries + TF-IDF | 29.9–33.2%, vs 32.0% for matched raw features |
| Frozen MiniLM summary encoder | 31.3–31.5% |
| Raw features + summary embeddings; nested tuning | Tuned raw 34.1% beat the hybrids (33.6%, 32.6%) |
| Sensor-outage masking; dropout training (4 split seeds) | Dropout helped (robustness macro-F1 0.235 → 0.286); hybrid's extra +0.003 inconclusive (CI −0.012 to +0.018) |
| Re-scoring on original (non-augmented) rows | Most models dropped 3–6 points; tuned raw's interval included chance |
| Predicting the next score from history | Prior score cut error about 25% (MAE 3.05 → 2.2); sensors added no measurable value |

**CED** (6,204 four-week windows, 216 people, natural prevalence 61/28/7/4%; people held out of training)

| Setting | Model | MAE | AUC (PHQ-4 > 2) |
|---|---|---|---|
| Cold start | Guess the mean | 2.07 | 0.50 |
| Cold start | Sensors (ridge) | 2.04 | 0.57 |
| With prior label | Last label | 1.43 | 0.82 |
| With prior label | Prior labels (ridge) | 1.38 | 0.85 |
| With prior label | Prior labels + sensors | 1.37 | 0.86 |

Week-4-versus-first-3-weeks deviation features scored AUC 0.555, the same as plain sensors (0.557). Within-person associations point the expected way (less walking or sleep, more home or screen time go with higher PHQ-4) but are tiny (Spearman 0.05–0.10). About half the score variance is stable per person (ICC 0.48), and PHQ-4 runs higher during COVID (2.85 vs 2.17).

---

## 6. Why things are not working

Each reason below is backed by evidence from §3–5. They compound.

**1. Passive sensing carries little between-person signal for PHQ-4.** Cold-start sensor-only prediction reaches AUC about 0.57 on CED. That matches the roughly 0.55 the GLOBEM benchmark reports across years, and sits close to chance across sources. Round 1's best system beats always-minimal by 0.12 macro-F1 but not on accuracy (p = 0.86). Every downstream model is limited by this ceiling, and no summarizer or reasoner can add information the sensors do not contain.

**2. The label is noisy and partly a stable trait.** PHQ-4 is a self-report covering two weeks, predicted from 28 days of nonspecific behavior. About half its variance is stable per person (ICC 0.48), and 55% of people with several windows change band. That is why a person's own previous score predicts far better than sensors (AUC 0.82–0.85 vs 0.57). A screening setting with no history removes the strongest predictor.

**3. Severe cases are rare, and every objective used rewards ignoring them.** Severe is 5.8% of training windows (48 of 822). Logistic regression trained on cross-entropy, a variant chosen by macro-F1, and an LLM asked for the most likely band all favor minimal and mild. The one cost-sensitive variant degenerated: it predicted moderate for everyone. Class weighting caught 2 of 4 severe validation cases, but at an 18–23% severe false-positive rate. GRPO's 0.15× penalty was too weak to overcome the model's hedging. No method so far has optimized the clinically relevant trade-off directly.

**4. The summary is faithful but filters by importance rules, not by predictive value.** The summarizer compresses about 11.2k tokens to about 118 (about 95×). It was trained to cover the facts the fact sheet marks MUST or SHOULD, and the team's audit shows it does that well, with no factual errors or unsupported claims found (§3.6). Those facts are only about 30% of each window, though. A classifier given only them does as badly as one given the summary (validation macro-F1 0.217 vs 0.210, against 0.281 with all facts; §3.7). So the loss comes from the importance rules dropping predictive facts, not from errors in the summaries. Training loss and faithfulness scores both reward following those rules, which is why neither predicts downstream usefulness. Earlier, deterministic summaries, MiniLM embeddings and hybrids never beat raw features either.

**5. A zero-shot LLM has no grounding in this population's base rates or scales.** Qwen3-14B has never seen how these features relate to PHQ-4 in this cohort. Its predictions follow the prompt framing more than the data:
- With an abstain option it abstained on most windows.
- Under forced choice it chose minimal or mild almost always.
- Adding a summary shifted it toward mild (E4: 60 of 111 mild) without improving accuracy.
- Its uncertainty flag and evidence citations didn't distinguish cases.
Benchmarks on general reasoning don't transfer to this task.

**6. The GRPO pipeline had a weak starting point and a short run.** Accuracy was below chance after SFT (11.6%), and the 20% label noise in SFT put the model in a hedging regime. When a group's completions cluster on the same band, the group-relative advantage is small, so gradients are weak. 40 steps on a 4B model is a small budget, the evaluation set had only 19 severe cases, and the KL anchor was the raw base model rather than the SFT checkpoint. Much of the time went to infrastructure bugs (§4.3), and the clean rerun never happened. The class-balanced training data also differs from natural prevalence.

**7. Evaluation has little power where it matters most.** Round 1 has 4 severe validation and 5 severe test cases, so one case moves severe recall by 20–25 points. The validation-to-test reversal of E4 vs E3 shows how far validation noise can mislead selection with about 100 windows.

---

## 7. What the evidence supports

**Supported**
- With a fact-sheet representation, zero-shot LLM reasoning (Qwen3-14B) does not outperform a TF-IDF logistic regression baseline on GLOBEM 28-day PHQ-4 band prediction. Adding a fine-tuned Gemma 4 summary makes the LLM no better and the classifier significantly worse.
- None of the evaluated systems can separate the upper PHQ-4 bands from passive sensing in this setup (0/9 severe across validation and test).
- An abstain option without calibration leads a zero-shot LLM to refuse on most passive-sensing cases.
- The Gemma 4 summaries are faithful to their fact sheets on the audited windows: no factual errors or unsupported claims in 57 GLOBEM or 49 LifeSnaps windows, with no diagnostic leakage on HRV. This rests on an LLM judge plus partial manual review (§3.6).
- Faithful summarization and predictive usefulness are different properties here. The accuracy loss from summaries is reproduced by dropping the optional facts alone (validation, exploratory; §3.7).

**Not supported**
- Any clinical utility, diagnostic ability or safety for real users.
- That larger models or more RL would fix the problem. The ceiling evidence (§5–6) points the other way, though it has not been tested directly.
- That Gemma 4 summaries are better than MedGemma's (8 vs 5 paired changes, p ≈ 0.58).
- That the summaries are faithful to the raw sensor data or clinically complete. The audit measures faithfulness to the fact sheet and to its importance rules.
- That the cited evidence IDs reflect clinically meaningful reasoning. A valid ID only means it exists.

---

## 8. Recommended next steps

1. **Fix severe detection before changing models.** Pre-register one objective, for example minimizing critical misses subject to a severe false-positive rate at or below a fixed cap. Select by participant-grouped cross-validation on train (48 severe windows), not on validation (4). Candidates: class-weighted or cost-sensitive logistic regression, ordinal or regression targets on the raw PHQ-4 score with a tuned threshold, and a binary "any elevated distress" target (PHQ-4 ≥ 3 or ≥ 6).
2. **Report the locked-test reuse.** The test set has been scored once. Any follow-up evaluated on it must be labeled as a second use.
3. **Match the use case to the signal.** Cold-start screening has a ceiling of about AUC 0.55–0.6. Monitoring with history is far stronger (about 0.85), but there sensors add nothing measurable. A defensible contribution is the signal-preservation question: does a constrained summary keep the weak sensor signal, stay faithful, and hold up under missing sensors and the COVID-era shift?
4. **Redefine "important" by predictive value, not just rules.** The faithfulness audit is done and the summaries pass it. The open problem is that the MUST/SHOULD rules drop predictive facts. Options:
   - choose the summary's facts by predictive value on train (participant-grouped CV)
   - feed the predictor all facts plus the summary, rather than the summary alone
   - train the summarizer to cover the facts that predict PHQ-4

   Separately, document the LifeSnaps manual-review reconciliation (51/59 automated → 57/59 reviewed), and have a human audit whether the evidence the LLM cites is relevant.
5. **Return to RL only with measured headroom.** If a pre-registered classical model shows sensor lift, revisit GRPO with a stronger safety term, an SFT-anchored KL, natural prevalence and a held-out severe set large enough to measure.

---

## 9. Reproducibility, limitations and data governance

**Code and runs** [measured]
- **Team-shared evaluation inputs (not in Git):** `SFT_Summary_Generation_Results.docx`, `gemma4_lifesnaps_hrv_v6_complete.zip`. The importance-filter test (§3.7) is `python classifier.py --archive <data dir> --template priority --out <dir>`, run on validation only.
- **Code:** `classifier.py` (E0–E2), `experiments/evaluate_reasoner.py` (E3/E4, `--protocol forced|abstain`, `--test --frozen-dev-report`), `data_source.py` (tarball or directory input), `experiments/canonicalize_gemma4_cache.py`, `experiments/analyze_validation.py`, `experiments/analyze_test.py`, `reports/poster/make_charts.py`.
- **Decision log and run records:** `docs/IMPLEMENTATION.md` (D18–D24, R01–R06).
- **Summary cache protocol:** `google/gemma-4-12b-it+qlora_v6;adapter=3b34d9bf0b29d413;gen=e437627895d47b99;greedy;max_new=512`. The base model's Hub revision was not recorded.
- **Reasoner:** Qwen/Qwen3-14B, NF4 (bitsandbytes), batch 2, max 384 new tokens, greedy, thinking disabled, on one AWS g5.xlarge (A10G 24 GB).

**Limitations**
- One dataset and one cohort for round 1.
- Small severe counts (4 validation, 5 test).
- Window-level metrics with participant-cluster CIs only for the main comparisons.
- No correction for multiple comparisons.
- Zero-shot LLM only, with no few-shot prompting or fine-tuning of the reasoner.
- The earlier GRPO results are a single run on a different, class-balanced data slice, and are not comparable with round 1.

**Data governance**
- GLOBEM is PhysioNet credentialed data under a data use agreement.
- **Where processing ran:** all per-window processing ran on the team's own machines (Barath's Mac and the project's EC2 instance). Only aggregate results are in this repository, and participant-level files (`runs/`, caches, raw data) are gitignored.
- **Open question:** confirm the agreement permits publishing aggregate results before the poster is printed.
