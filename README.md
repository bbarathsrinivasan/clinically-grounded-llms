# Clinically Grounded LLMs

A research prototype for grounded behavioral summaries, experimental PHQ-4 distress screening, evidence-linked general wellness guidance, and synthetic feedback. Not a diagnostic device or a clinically validated risk predictor. PHQ-4 combines depression and anxiety symptoms.

The 28-day dataset and the deterministic fact sheets are built by the scripts in [`dataset/`](dataset/README.md), which contains no data.

## Architecture and contracts

```
28-day sensor window + original deterministic fact sheet
       -> Gemma 4 base/SFT summarizer (freeze)
       -> reasoning LLM (summary + source facts) -> validated JSON
          -> experimental risk band (offline only)
          -> selected fact IDs, allowed wellness actions, limitations
       -> synthetic-only Streamlit demo -> local synthetic feedback
Parallel baseline: text-only ML classifier + deterministic guidance
```

The new Gemma 4 adapter, exact model architecture, tokenizer/chat template, prompt and training artifacts were not provided. The generic inference interface is implemented but has not been run on Gemma 4; configure it using the actual training code before generating research results. The v6 reference prompt is provided for comparison only, not assumed to match Gemma 4. The original exported fact sheets are used for research. `facts.demo_sheet` is a deliberately small illustrative 21/7 heuristic for **synthetic data only**, not a replacement for the team's fact-sheet algorithm. No original dataset, checkpoints, personal identifiers, caches or private data are included in this Git repository.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

The app demonstrates 28 days of fictional observations, template summaries, evidence-linked guidance, gaps and opt-in synthetic feedback. It is not live Gemma inference, and it intentionally does not expose unvalidated classifier scores. Streamlit was not installed in the build environment; the browser UI is untested. Module logic was tested.

## 1. Research data and classifier

Use your existing `medgemma_sft_handoff_v6.tar.gz` (only if the new Gemma 4 run uses the same manifest and label source); keep it outside Git. The scripts assume the archive manifest is `globem_prepared/all_manifest.jsonl` and the measured PHQ-4 labels use the original four severity bands. The loader checks IDs and subject-disjoint splits. The old archive's 822 train, 104 validation, and 111 locked-test windows are not automatically assumed to be the new Gemma 4 splits. If the new splits/data differ, adapt the loader and regenerate **all** comparator results on the new splits.

```bash
export ARCHIVE=/absolute/path/medgemma_sft_handoff_v6.tar.gz
python classifier.py --archive "$ARCHIVE" --template all --out runs/template_all
python classifier.py --archive "$ARCHIVE" --template priority --out runs/template_priority
```

Standard/balanced TF-IDF logistic regression, argmax and asymmetric ordinal expected-cost rules. The selector uses validation macro-F1 then balanced accuracy, NOT safety; safety alternatives are reported separately. If safety is the primary goal, pre-specify a validation objective (e.g. reduce critical misses subject to an acceptable severe false-positive rate) before selecting. Probabilities are uncalibrated. The result is offline research only.

## 2. Connect Gemma 4 and generate matched development caches

On a machine with the appropriate accelerator, install the model-specific dependencies from your training environment (the GPU requirements here are generic). Extract the original handoff into a private data directory after verifying archive contents. Use the **exact training-time** system prompt and user template, with `{{RAW_JSON}}` and `{{FACT_JSON}}` placeholders; configure the correct Transformers model class and chat content format. If your training requires a custom processor or chat rendering, adapt `Summarizer.generate()` to your actual inference script first. Smoke-test one example in the actual training environment. Do not truncate a long prompt silently. Top-level fields are allowlisted; independently review nested data and text for identifiers, label leakage, source metadata, and questionnaire values. Match base/SFT decoding and use immutable checkpoint paths/revisions; the cache protocol hashes configuration, not weight bytes.

```bash
pip install -r requirements-gpu.txt
export ROOT=/absolute/path/to/extracted_handoff
export GEMMA_MODEL=/path/to/actual/base_model
export GEMMA_ADAPTER=/path/to/actual/sft_adapter
export SYSTEM_PROMPT=/path/to/exact/system_prompt.txt
export USER_TEMPLATE=/path/to/exact/user_template.txt
# Change model-class and chat-format if actual training uses a different interface.
python summarizer.py --root "$ROOT" --model "$GEMMA_MODEL" --mode base \
  --system-prompt "$SYSTEM_PROMPT" --user-template "$USER_TEMPLATE" --out runs/base_dev.jsonl
python summarizer.py --root "$ROOT" --model "$GEMMA_MODEL" --mode sft --adapter "$GEMMA_ADAPTER" \
  --system-prompt "$SYSTEM_PROMPT" --user-template "$USER_TEMPLATE" --out runs/sft_dev.jsonl
python classifier.py --archive "$ARCHIVE" --summaries runs/base_dev.jsonl --out runs/base_classifier
python classifier.py --archive "$ARCHIVE" --summaries runs/sft_dev.jsonl --out runs/sft_classifier
```

The cache contract is JSONL with `sample_id`, `split`, `summary`, `status`, `mode` and `protocol`. Use `mode=base|sft` and an identical stable protocol ID for development and test outputs from the same checkpoint and decoding configuration. The classifier rejects missing, duplicate, failed or mismatched samples and mixed provenance. A matching ID does not itself prove label-blind generation. Existing caches can be converted only after checking their provenance. The model never receives labels as classification input. Only load trusted local joblib artifacts.

## 3. Evaluation and ablations

```bash
python experiments/run_ablation.py --root "$ROOT" \
  --base-summaries runs/base_dev.jsonl --sft-summaries runs/sft_dev.jsonl \
  --out runs/representation_ablation.json
python experiments/audit_summaries.py --root "$ROOT" --base runs/base_dev.jsonl \
  --sft runs/sft_dev.jsonl --out runs/audit --n 30
```

Compare coverage-only, raw aggregates, numeric facts, priority templates, all-facts templates, base Gemma and SFT Gemma. The ablation is development-only with grouped CV and fixed validation. Optional `--xgboost` requires xgboost. Numeric columns are constructed from training records; all imputation/scaling/vocabulary fitting is fold-local. This exploratory script is not a nested model selection procedure.

The audit emits paired blinded summary/fact review rows and a separate key. Reviewers fill out faithfulness, coverage, direction, missingness and unsupported claims (yes/no or N/A where appropriate) using source evidence; define scoring rules before unblinding. Lexical flags/length are automatically computed but do not establish semantic accuracy. No automated semantic score is claimed. Use de-identified review artifacts and do not publish participant data.

Freeze the representation, classifier and decision rule before final test. Generate the corresponding cache with `summarizer.py ... --test --out runs/sft_test.jsonl`, matching all model/prompt/generation settings, then:

```bash
python classifier.py --archive "$ARCHIVE" --summaries runs/sft_test.jsonl \
  --out runs/sft_classifier --test
```

The CLI test flag never fits. Report macro-F1, balanced accuracy, ordinal MAE, confusion matrix, severe recall, critical miss (true severe predicted minimal/mild), and severe false positive rate. Wilson intervals treat windows as independent and are descriptive; participant-cluster intervals would be preferable. The previous test has only 5 severe windows. Avoid selecting on test; do not compare across different manifests as if directly comparable.

## 4. Results reproduced in this repository

`reports/template_all_validation.json` was produced by actually running the template classifier against the supplied v6 archive. The locked test was not scored. Standard LR argmax macro-F1 0.1623; balanced LR argmax 0.2679 and balanced accuracy 0.3446. Balanced argmax detected 2 of 4 severe cases, with 1 of 4 dangerously underestimated. The highest validation macro-F1 variant (unweighted expected-cost rule: 0.28125) missed all 4 severe cases; therefore it must NOT be described as safer. A high critical-miss cost can favor Moderate over Severe; report all metrics jointly. `reports/prior_representation_ablation.json` contains historical CPU development results from the previous ablation, not new Gemma 4 results. No clinical performance or cross-dataset transfer is established.

## 5. Application, feedback and future learning

`pipeline.compose` integrates summaries with facts and guidance; `pipeline.research_predict` supports offline classifier integration only. Use the existing SFT inference output for research when available. The demo uses synthetic data with deterministic text fallback so it can run without a checkpoint. For actual model integration, connect `Summarizer.generate` to the verified original fact builder, then call `compose`; do not silently substitute fictional data for a real inference result. The current demo does not accept real data or run live inference. `feedback.save_demo` stores consented synthetic ratings and categorical correction signals in local SQLite. It is not a real participant data collection system. Real collection requires institutional/ethics approval as applicable, security, consent, data retention/deletion, and reliable label provenance. The revised plan instead optimizes the reasoning LLM directly against measured screening outcomes and independently validated grounding/safety criteria; the summarizer remains frozen. The ML classifier is a baseline, not a required reward model. GRPO training is not implemented here.

## 6. GitHub and EC2

The delivered ZIP contains the committed source tree, including `.git`. Alternatively clone the supplied Git bundle with `git clone clinically-grounded-llms.bundle`. There is no GitHub remote yet. Create an empty private repository named `clinically-grounded-llms` in your account, then from the extracted repo on Mac:

```bash
git status
git log -1 --oneline
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/clinically-grounded-llms.git
git push -u origin main
# Subsequent changes:
git add <specific-source-files>
git commit -m "Update Gemma 4 integration"
git push
```

EC2 (first checkout and subsequent updates):

```bash
git clone https://github.com/YOUR_USERNAME/clinically-grounded-llms.git
cd clinically-grounded-llms
git pull
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Keep model, data and generated output paths local and out of version control. Follow sections 1–3 for experiments. Avoid exposing the demo publicly with research data.

## 7. Reasoning LLM (revised architecture)

`reasoning.py` builds a single label-blind prompt from a frozen summary and source fact statements (local fact IDs; no manifest labels or participant IDs), with permitted deterministic guidance options. The experimental LLM predicts a PHQ-4 distress band or abstains, selects evidence, selects optional guidance, and identifies all missing or unreliable evidence. The validator rejects nonexistent or duplicate IDs, missing limitations, non-abstain without evidence, unexpected fields and advice not linked to selected facts. Invalid output abstains, never silently becomes Minimal. User-facing evidence is rendered verbatim from source facts, and wellness text is drawn from the reviewed rule catalog rather than generated freely. This is deliberately constrained for the first prototype. Citation validity does **not** establish that the selected facts justify a PHQ-4 band. Audit statements/summary text for accidental label leakage. The LLM receives the source facts as well as a summary, so classification comparisons against text-only LR are system comparisons; use the all-facts LR baseline to reduce representation mismatch. Guidance quality and rationale relevance need separate blinded human review.

### Run the first reasoning experiment (GPU)

Set the actual **instruction-tuned** model identifier and correct architecture/chat settings from your training environment. The generic Transformers backend has not been executed on the new Gemma checkpoint. Use the original data only if the updated Gemma 4 summarizer used these same participant splits. If the model requires a processor, reasoning/thinking-token stripping or a different message schema, adapt `HFReasoner` and validate a smoke test before a full run. The summarizer and reasoner may share a base model family but they are separate policy roles; do not load the summarizer's SFT adapter into the reasoning policy by default.

```bash
export ARCHIVE=/absolute/path/to/medgemma_sft_handoff_v6.tar.gz
export REASONER_MODEL=/absolute/path/to/instruction_tuned_base_model
# Optional --quantize for CUDA, --model-class / --chat-format when necessary.
python experiments/evaluate_reasoner.py --archive "$ARCHIVE" --template all \
  --model "$REASONER_MODEL" --limit 5 --out runs/reasoner_smoke
# Once smoke test passes, evaluate all 104 validation windows (old manifest).
python experiments/evaluate_reasoner.py --archive "$ARCHIVE" --template all \
  --model "$REASONER_MODEL" --out runs/reasoner_template_val
# Reuse actual frozen Gemma 4 SFT cache; see section 2 for generation contract.
python experiments/evaluate_reasoner.py --archive "$ARCHIVE" \
  --summaries runs/sft_dev.jsonl --model "$REASONER_MODEL" --out runs/reasoner_sft_val
# Compare to existing ML baselines.
python classifier.py --archive "$ARCHIVE" --template all --out runs/ml_template
python classifier.py --archive "$ARCHIVE" --summaries runs/sft_dev.jsonl --out runs/ml_sft
```

Use fresh output directories. The experiment saves research predictions and metrics without raw prompt text. The full validation reports include accuracy, macro-F1, balanced accuracy, ordinal MAE conditional on coverage, abstention/invalid rates, severe recall, critical miss, severe abstentions and severe false positives. Abstention is counted as incorrect for overall accuracy and recalls, with severe low-or-abstain reported separately. Wilson intervals are descriptive window-level estimates. No reasoner performance results have been fabricated; only the old archive input compatibility and CPU tests have been checked.

After choosing a fixed protocol using the development set, use `--test --frozen-dev-report runs/reasoner_sft_val/report.json --summaries runs/sft_test.jsonl --out runs/reasoner_sft_test` plus the same `--archive`, `--model` and model options. A limited smoke run cannot unlock test evaluation. The report checks protocol equality (not weight identity; use immutable model paths/revisions and preserve matching manifests). Avoid test-driven changes. Keep these results private. The prior handoff test has only five Severe samples.

### Future SFT and GRPO

`reasoning_reward.py` provides a tested offline reward prototype: ordinal agreement with measured PHQ-4 bands, an asymmetric severe-to-low cost, and penalties for invalid JSON/citations and abstention. It is not a GRPO trainer. For future reasoning SFT, obtain reviewed structured outputs; never use gold severity as a prompt field. Start from an instruction model, SFT on training subjects only, then sample multiple reasoning completions from the resulting policy, use measured PHQ-4 labels for classification reward, and keep the fact-sheet generator and Gemma 4 summarizer frozen. Additional reward signals for appropriateness/faithfulness of evidence selection and guidance require independent reviewed targets or consented feedback. Do not equate PHQ-4 agreement with guidance quality. Compare ordinary vs safety-aware RL and report risk/coverage trade-offs, including whether the model exploits abstention. Do not optimize against the locked test. The numerical reward constants are illustrative and must be validated/pre-specified.

### Optional live reasoning demo on fictional data only

```bash
export REASONER_MODEL=/absolute/path/to/instruction_tuned_base_model
# Set REASONER_MODEL_CLASS, REASONER_CHAT_FORMAT, REASONER_QUANTIZE if required.
streamlit run app.py
```

Click the reasoning button to run the LLM on the built-in fictional template summary. The live Gemma 4 summarizer is not wired to this demo, and the app does not show unvalidated risk scores. No real participant data collection or clinical deployment. The UI and GPU backend are untested in this environment.

For the deadline-oriented workflow, see [ONE_DAY.md](ONE_DAY.md).
