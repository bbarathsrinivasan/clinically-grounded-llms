# Clinically Grounded LLMs — living implementation record

**Version:** 0.1 · 2026-11-30  
**Status:** Offline development evaluation first; live deployment deferred.  
**Scope:** Research prototype for behavioral screening of combined depression/anxiety distress (PHQ-4), evidence-linked insights, and bounded wellness guidance. Not diagnosis, a clinical risk score, or a validated medical device.

This document records decisions, evidence, errors, outstanding checks and reproducible commands. Update it in the same Git commit as consequential code/configuration changes. Keep `docs/IMPLEMENTATION.md` in the private code repository; keep participant data and per-case outputs outside Git.

## 1. Current state and sources of truth

| Component | Status / evidence |
|---|---|
| GitHub | `bbarathsrinivasan/clinically-grounded-llms`; as of 2026-11-30 remote `main` = `8fcd131` (initial commit only). Reasoner commits `de7063e`, `6317694` existed only in the one-day zip; merge + push pending (see D18). |
| Code | Inspected local `clinically-grounded-one-day.zip`, including `run_one_day.sh`, `reasoning.py`, `classifier.py`, `summarizer.py`, `app.py`, and evaluator/report scripts. Commands below refer to this snapshot; confirm remote matches. |
| Compute | User reported successful EC2 `g5.xlarge` in us-east-1; 1 A10G 24 GB, 4 vCPU, 16 GiB RAM, requested 300 GiB gp3. Instance launch and SSH/extraction succeeded per terminal transcript; CUDA runtime not yet verified. |
| GPU quota | 8 On-Demand G/VT vCPUs per reported error; capacity failures across zones for several G5/G6/G6e sizes. |
| Summarizer | Gemma 4 12B SFT already trained by team; final LoRA adapter exists according to EC2 listing. Exact base revision, training/inference prompts and metrics still need verification. |
| Cached summaries | Train, validation and test JSONL files present per listing. Schema, generation success, label blindness and alignment not yet verified. |
| Reference archive | `medgemma_sft_handoff_v6.tar.gz` (older preprocessing handoff); not a source of Gemma 4 performance claims. Confirm uploaded on EC2. |
| Reasoner | Qwen3-14B is current default; no verified live GPU results yet. Larger candidates below. |
| Evaluation | CPU baseline and mock tests previously reported; rerun from actual Git commit. No new measured accuracy, runtime, or safety results claimed. |
| App | Existing Streamlit app uses fictional data, deterministic summary, optional reasoner; live Gemma and arbitrary conversation are not implemented. |

### Code map (inspected snapshot)

- `facts.py`: source fact sheets, template, sanitization and demo inputs.
- `summarizer.py`: configurable HF base/LoRA generator and offline cache writer; not connected to app.
- `classifier.py`: TF-IDF logistic regression, majority baseline, validation-selected class weighting/cost rule, frozen test evaluation.
- `reasoning.py`: context construction, structured prompt, HF backend (NF4/BF16 compute, greedy decoding, left padding), JSON validation and safe abstention.
- `guidance.py`, `pipeline.py`: bounded guidance and evidence-linked composition.
- `experiments/evaluate_reasoner.py`: split-controlled evaluation, resume metadata, predictions and metrics; locked test requires matching development report.
- `experiments/one_day_report.py`, `run_one_day.sh`: orchestration and validation report.
- `app.py`, `feedback.py`: synthetic UI and consent-gated demo feedback.

## 2. Track A — Offline experimental design (current priority)

### A1. Scientific question

Does adding a fine-tuned behavioral summarizer improve downstream screening compared with deterministic facts? Does a zero-shot instruction/reasoning LLM yield better predictions or useful grounded evidence selection relative to a classical text classifier? A larger model is a separate experimental factor, not a guaranteed improvement.

### A2. Data and split contract

Reference design: 28-day windows (21-day personal baseline + final 7-day observation); passive sleep, mobility/proximity and screen-use features. Older v6 archive reported 822 train, 104 validation, 111 test windows, with 416/52/53 participants. Verify new manifests against actual reference before adopting these counts. Target is measured PHQ-4 total: minimal 0–2, mild 3–5, moderate 6–8, severe 9–12. No label, score, participant ID or target-derived data may enter the model context. Confirm participant-disjoint splits; compare IDs, preprocessing, fact-sheet lineage, time windows and labels. Never use locked test for model/prompt selection. Existing generation of test summaries is not itself test scoring, but prior human/test inspections must be disclosed; if test informed development, report it as previously inspected rather than untouched.

EC2 paths:

```bash
export ARCHIVE="$HOME/medgemma_sft_handoff_v6.tar.gz"
export DATA_DIR="$HOME/models/gemma4_sft/globem_prepared"
export ADAPTER="$HOME/models/gemma4_sft/gemma4_12b_28day_qlora_v6/final_adapter"
```

Cache source files: `gemma4_12b_28day_{train,validation,test}_outputs_v6.jsonl`. Corresponding `train_manifest.jsonl`, `validation_manifest.jsonl`, `test_manifest.jsonl`.

Canonical cache row required by existing evaluator:

```json
{"sample_id":"<real ID>","split":"val","status":"success","mode":"sft","protocol":"<verified generation provenance>","summary":"<actual generated text>"}
```

No invented success, placeholder text, or invented protocol. Inspect schema and count failures first; check unique IDs and exact matching per split. Use one honest provenance identifier across splits based on actual model/adapter, prompts and generation config; record missing metadata explicitly. Preserve originals and hash input/cache files. Construct train+validation cache for E2/E4, separate test cache for final runs. If schemas differ, implement a checked adapter; do not silently drop or replace failed examples. Report failure/coverage and use a predeclared matched-cohort sensitivity analysis if full coverage is not possible.

### A3. Experiment matrix

| ID | Representation | Predictor | Status |
|---|---|---|---|
| E0 | None | Train-majority class | Existing CPU code |
| E1 | All-facts deterministic template | TF-IDF logistic regression | Existing CPU code |
| E2 | Cached Gemma 4 12B SFT | Same ML procedure | Pending cache mapping |
| E3 | All-facts template + supporting facts | Qwen3-14B zero-shot | Pending GPU smoke/full run |
| E4 | Cached Gemma 4 SFT + same supporting facts | Same Qwen3-14B config | Pending cache mapping |
| E5 (optional) | Same E4 inputs | One larger candidate | Only after core results or successful time-budgeted pilot |

E1 vs E2 and E3 vs E4 are the main representation comparisons. E1 vs E3 or E2 vs E4 changes model AND access to evidence (ML is text only); not a pure classifier effect. Current ML template renderer and `facts.template()` may not be byte-identical: verify/unify before claiming identical representations. Add a facts-only LLM or summary-only LLM ablation later if needed. Base vs SFT Gemma is a separate matched generation/faithfulness experiment; no base cache confirmed. Do not claim SFT gain without a base comparator.

### A4. Reasoning model decision and alternatives

Primary: `Qwen/Qwen3-14B` if download has begun. Existing backend supports its text chat template and explicitly disables extended thinking. Four-bit ideal weight payload ~7 GB (not measured runtime), ~28 GB original BF16 download. Use batch 2 initially; batch 1 if OOM. Avoid model-switch churn during the deadline.

| Candidate | Reason for considering | Main constraint |
|---|---|---|
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | Larger non-thinking MoE; ~3B active per token | ~15 GB ideal weight payload, all experts stored; ~60 GB unquantized download, host RAM and MoE quantization compatibility |
| `google/gemma-4-26B-A4B-it` | 26B MoE; 4B active; Google static Q4_0 estimate 14.4 GB | Different architecture/chat template; NF4 footprint may differ; verify exact checkpoint and backend |
| `Qwen/Qwen3.6-27B` | Newer dense reasoning candidate | ~13.5 GB ideal weight payload; newer architecture and chat template may require changes |
| `google/gemma-4-31B-it` | Larger dense Gemma | Official static Q4_0 estimate 17.5 GB; context/runtime headroom tight |
| `openai/gpt-oss-20b` | ~21B total/3.6B active; native MXFP4, vendor ~16 GB memory target | Different quantization and Harmony output handling; cannot just pass existing NF4 flag; verify Ampere kernels/fallback |
| `Qwen/Qwen3.5-9B` | Newer, smaller alternative | New model class/template support; not necessarily compatible with existing text-only backend |
| `Qwen/Qwen3-8B` | Low-risk fallback | Reduced capacity; rerun both E3/E4 at same config |

Estimates use decimal GB and exclude KV cache, activations, runtime and possibly unquantized layers. No candidate has measured PHQ-4 superiority. Prequantized models need compatible formats, not a second generic NF4 conversion. Pin model revision, package versions and quantization; current code does not explicitly pin Hub revisions. For new candidates verify class, chat format, reasoning mode, quantization kernels and no unexpected CPU offload. Do not assume any candidate fits based on parameter count alone.

Selection gate: complete five-case smoke run (distinct directory); measure valid output, max VRAM, seconds/window excluding download/load, and projected two full validation runs. Use at most 10–15 minutes for a new model pilot after weights are available; if failing or too slow, return to working default. Do not use tiny smoke accuracy to select model. If comparing E5, use same full development cohort/config as feasible and report model-specific differences. Freeze selection before test.

### A5. Reproducible execution

On EC2 in cloned repository (verify actual commit matches snapshot):

```bash
cd ~/clinically-grounded-llms
git log -1 --oneline
nvidia-smi
# Verify the AMI environment path before sourcing; do not assume it exists.
source /opt/pytorch/bin/activate
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -m pip install -r requirements-gpu.txt
export HF_HOME="$HOME/hf_cache"
export ARCHIVE="$HOME/medgemma_sft_handoff_v6.tar.gz"
export DATA_DIR="$HOME/models/gemma4_sft/globem_prepared"
export MODEL="Qwen/Qwen3-14B"
export BATCH=2
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" ~/capstone-private
python -m unittest discover -s tests -v
hf download "$MODEL"
LIMIT=5 RUN_DIR=runs/smoke bash run_one_day.sh
```

If smoke succeeds, run core template comparison; no test set used by default:

```bash
RUN_DIR=runs/qwen14b_dev bash run_one_day.sh
```

After verified canonical train+validation cache exists:

```bash
export SFT_CACHE="$HOME/capstone-private/gemma4_train_val.jsonl"
TRAIN_CACHE_CLASSIFIER=1 RUN_DIR=runs/qwen14b_dev bash run_one_day.sh
```

Script reuses completed identical LLM runs; changing batch size/model/settings/cache for a given run needs a separate directory. `LIMIT=5` still runs full CPU baseline; report excludes limited LLM runs. Current script always uses NF4, 384 max new tokens, 16384 max input, greedy generation; `--disable-thinking` is applied for `Qwen/Qwen3-*`. `MODEL_CLASS` and `CHAT_FORMAT` are overrides, not guaranteed compatibility. Newer checkpoints need explicit backend review. If choosing the larger Qwen MoE after compatibility review, test with `MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 BATCH=1 LIMIT=5 RUN_DIR=runs/qwen30b_smoke bash run_one_day.sh` (this is a pilot command, not a tested configuration). Download only one model at a time if bandwidth constrained. Record environment (`pip freeze`), Git SHA, model/adapter revision, inputs/prompt hashes and run settings in private run provenance. Use tmux with exported variables available in its session.

Outputs: `ml_template/validation.json`, `ml_sft/validation.json`, `llm_template/report.json`, `llm_sft/report.json`, corresponding `predictions.jsonl`, `run_config.json`, `comparison.md` and `comparison.csv`. Store privately; copy only approved aggregate results into report. Automated comparison omits some metrics; pull MAE, invalid rate and confusion matrices from detailed reports.

### A6. Metrics and safety gates

- Accuracy, macro F1, balanced accuracy, per-class support/recall, confusion matrix; ordinal MAE (LLM conditional on classified cases), coverage and invalid-output rate. Compare conditional MAE on a common accepted subset, or clearly state denominator.
- Severe recall = severe predicted severe / measured severe. Critical miss = severe predicted minimal/mild / measured severe. Report severe abstention and severe low-or-abstain separately. Severe false-positive rate = nonsevere predicted severe / nonsevere. Abstention counts as accuracy error, not a low-risk label.
- Small severe counts: reference validation 4, test 5 if unchanged. Report numerators/denominators, uncertainty and no claims of clinical reliability. Existing Wilson intervals are window-level descriptive, not participant-cluster-adjusted; cluster bootstrap if feasible.
- Audit 10–20 matched development cases with predeclared sampling including rare classes, missingness, and invalid cases. Assess summary factual support, direction, missing important facts/limitations, selected evidence semantic relevance, guidance appropriateness, and unsupported medical claims. Use human audit independent of the model when possible; report rubric, rater count, denominators and disagreements. Evidence-ID validity alone is not semantic grounding. PHQ-4 accuracy does not establish advice quality.
- Report per-window latency excluding load, peak GPU/CPU memory, batch size, model loading/download time. Current evaluator progress includes model load; separate timing must be measured or instrumented. Current saved prediction rows omit raw generated text and resolved explanations; audit can reconstruct evidence from facts/IDs, but malformed-text analysis requires a secure local raw-output audit facility.

### A7. Locked test and stop conditions

Once development complete, freeze prompt/code/model revision/config and E1/E2 variants. For E3/E4, invoke `experiments/evaluate_reasoner.py --test --frozen-dev-report <full matching validation report>` with identical config, a new output directory and corresponding test cache for E4. E1/E2 use `classifier.py --test` with their frozen classifier directory and matching representation/cache provenance. Inspect CLI help and exact run config first. Existing evaluator matches config but does not enforce identical archive digest across dev/test or pin checkpoint revision; explicitly verify both. Do not retune after seeing test outcomes. If time runs out, report development-only results and outstanding work, not fabricated or silently extrapolated test results.

## 3. Track B — Live deployment (deferred, separate from evaluation)

### B1. Intended architecture

New authorized behavioral window → production-equivalent feature preprocessing and deterministic fact sheet → exact Gemma 4 12B base + frozen final LoRA adapter → cached summary keyed by user/window/input hash + preprocessing/model/prompt versions → evaluated reasoner receives summary and supporting facts → deterministic schema/grounding validator → evidence-linked insights and vetted guidance → optional consented feedback. Conversation follow-ups reuse summary; regenerate on data/version change, never on every prompt by default. Free-form user chat is a new capability, not tested by offline PHQ-4 prediction. Arbitrary chat alone must not trigger a sensor-based screening label.

### B2. Implementation sequence

1. Read adapter config and recover exact base revision, actual training/inference prompts and preprocessing contract from team. Verify tokenizer, model class and PEFT loading. Do not use old MedGemma prompts as a silent substitute.
2. Implement real preprocessing and robust missingness handling for new windows, matching the offline 28-day feature definitions. Existing app is fictional demo only.
3. Connect live summarizer via `Summarizer` or architecture-specific adapter; test on synthetic/authorized fixtures and compare with cached behavior. No diagnostic labels in the summary prompt/input.
4. Serve the selected reasoner with the same tested generation settings; validate JSON, evidence IDs, limitations and permitted guidance. Fail closed on malformed output or unavailable backend. Keep unvalidated predicted distress bands hidden in user-facing demo. Use a questionnaire/qualified professional pathway rather than claiming sensor diagnosis.
5. Add session isolation and versioned summary cache; implement narrow query handling and independent safety routes for urgent distress, including crisis support where applicable. Do not infer crisis from PHQ-4 or passive sensors alone. No medication/treatment recommendations.
6. Benchmark end-to-end latency, peak VRAM, concurrency and failure recovery using synthetic cases. Test repeated queries, changed window, insufficient data, prompt injection, incorrect facts, backend failures and cache isolation. Only then decide whether more GPU capacity is needed.
7. Real-user deployment requires applicable research/IRB and data-use approvals, explicit consent, least privilege, encryption, retention/deletion controls, redacted logs and independent clinical/safety review. Current SQLite feedback is synthetic-only. No collection of actual participant/user health data by default.

### B3. Deployment hardware choices

- A10G 24 GB: run Gemma and reasoner sequentially; persist summary, release model/process before next load. Suitable for a proof of concept if load latency acceptable; not proven dual-resident.
- L40S 48 GB: preferred next step for keeping Gemma 12B + evaluated 14B reasoner resident; measure actual memory under target context/concurrency. AWS g6e.xlarge uses 4 vCPU; g6e.2xlarge 8; capacity remains unknown. Check quota and regional AMI/key/subnet rules.
- A100/H100 80 GB or separate GPUs/services: if larger model, concurrency or latency requires it. Do not provision until measured need and approved budget/data environment. A larger reasoner is a model change requiring re-evaluation, not merely an infrastructure upgrade.

Existing synthetic demo only (do not run concurrently with evaluation):

```bash
REASONER_MODEL="$MODEL" REASONER_QUANTIZE=1 \
  streamlit run app.py --server.address 127.0.0.1
# Mac: SSH port forwarding to localhost:8501, using existing key and VM address.
```

### B4. Future learning (not completed)

Freeze summarizer. Train reasoning policy using SFT on verified structured decisions; consider GRPO with ordinal target and asymmetric safety losses plus independently evaluated grounding and guidance rewards. Include abstention handling, severe false positives, and reward-hacking audits. PHQ-4 labels cannot supervise advice quality on their own. Collect feedback only with approval and consent; version provenance; evaluate on disjoint participants. No new SFT/GRPO result is claimed.

## 4. Decision, mistake and blocker log

| ID | Observation / mistake / decision | Correction / status |
|---|---|---|
| D01 | Original direct classification/RL direction and older MedGemma findings were discussed alongside current Gemma 4. | Separate model generations and datasets. No transfer of old metrics; current reasoner is zero-shot. |
| D02 | Initially proposed RL on summarizer, then teacher/student and multiple model sizes despite deadline. | Freeze summarizer; prioritize inference, defer RL and model scaling until core evidence exists. |
| D03 | Provisioning 48 GB L40S failed across supported AZs; 16-vCPU fallback exceeded 8-vCPU quota. | A10G `g5.xlarge` launched; do not repeat provisioning during experiments. |
| D04 | Launch script failed with `KEY_NAME: unbound variable`. | Exported correct SSH key name and relaunched. Improve preflight checks and skip unsupported AZs next time. |
| D05 | SSH timed out initially; exact cause not independently established. | Subsequent SSH and archive extraction reported successful. Keep SSH IP-restricted; do not open globally. |
| D06 | Initially planned to regenerate all summaries / download Gemma during offline experiments. | Reuse already generated caches; download exact base later for deployment. |
| D07 | Suggested simultaneous loading based on rough memory estimates. | Treat memory as unmeasured; offline single model, deployment sequential first, measure before scaling. |
| D08 | Cache schema and old/new dataset compatibility assumed in some earlier commands. | Block E2/E4 until verified; avoid guessed field mapping and fabricated provenance. |
| D09 | 2×2 described as fully controlled although LLM sees extra facts. | State asymmetric inputs; compare representation within each predictor, add matched-input ablation later. |
| D10 | Validation-selected ML metrics could be confused with test results; older test audit may compromise untouched claim. | Clearly label development and previously inspected test, freeze protocol and report actual access history. |
| D11 | Earlier proposed live app as already connected; inspected app explicitly has template fallback only. | Mark live Gemma, actual new-data preprocessing, and chat as not implemented. |
| D12 | Qwen3-14B chosen for speed, not evidence of superiority. | Record rationale; optional larger candidate pilot; no claim about clinical performance from general benchmarks. |
| D13 | Earlier claimed live runtime and timeline feasibility without benchmark. | Measure smoke throughput; stop optional work if full core runs threatened. |
| D14 | Unpinned deps/model revisions, weak resume identity for remote checkpoints, report lacks several metrics. | Capture resolved revisions and environment; add strict provenance and detailed metric export. Pending. |
| D15 | Evidence-reference validation is not semantic grounding; risk labels not clinical diagnosis. | Separate blinded human audit and safety reporting; keep unvalidated score out of user UI. |
| D16 | GitHub remote content and EC2 environment not inspected from chat; earlier commands assume `/opt/pytorch/bin/activate`. | Confirm remote SHA and environment path on VM; no remote write claimed. |
| D17 | Current evaluator may abort whole run on backend/overlong prompt errors rather than writing a per-case abstention. | Smoke first; later implement explicit per-case error accounting without silently changing evaluation cohort. |
| D18 | 2026-11-30: GitHub/local repo lacked `reasoning.py`, `run_one_day.sh`, `experiments/evaluate_reasoner.py`, `one_day_report.py`, `tests/test_reasoning.py`; the zip contained a git repo two commits ahead of `8fcd131`. | Fast-forward merge zip history into the real repo and push before any EC2 run; EC2 must `git pull` and verify SHA. |
| D19 | `predictions.jsonl` did not store raw model text, and `validate()` rejects anything but bare JSON (e.g. markdown-fenced JSON becomes abstain). Invalid-rate causes would be undiagnosable. | Added `raw` field to prediction rows (validation/parsing unchanged; `policy_sha256` unchanged). Inspect smoke-run raw outputs before deciding on any parser change; a parser change is a protocol change requiring full rerun. |
| D20 | Reasoner = `Qwen/Qwen3-14B` (NF4, BATCH=2, thinking off) for E3/E4. Gemma 4 26B-A4B is the E5 candidate on a separate g6e/L40S instance (team member with GLOBEM access), inference-only, same inputs/config. | Verify experts actually quantized after load (~29 GB at 8-bit / ~15 GB at 4-bit; ~50 GB means not). Gemma 4 may need `MODEL_CLASS`/`CHAT_FORMAT` overrides; smoke + 10–15 min time cap per §A4. |
| D21 | 2026-11-30: Gemma 4 package (`gemma4_12b_28day_v6_complete.zip`, = EC2 `~/models/gemma4_sft`) has adapter, checkpoints, per-split manifests (822/104/111 windows; 416/52/53 participants; 0 participant overlap) and outputs (all `success`, IDs = manifest), but NOT the per-case `globem/globem/*` raw/fact-sheet JSON the manifests reference. Evaluator needs them (fact sheets = evidence; raw = PHQ-4 labels). v6 tarball not on EC2. | Added `data_source.py`: `ARCHIVE` may be the v6 `.tar.gz` or a directory (`globem_prepared/` + referenced files); loaders fail on any missing file; directory digest hashes manifests + every referenced file. Tests confirm identical rows vs tarball. Blocker: locate `globem/globem/` files and place beside `globem_prepared/` on EC2. |
| D22 | Gemma 4 v6 generation scripts hardcode `"split": "test"` in every output row (train/validation outputs included). Data alignment is unaffected (IDs match per-split manifests exactly). | `experiments/canonicalize_gemma4_cache.py` takes split from the manifest, records the as-written field in `<out>.provenance.json`, verifies the three scripts are identical apart from split constants, and emits one protocol ID (`google/gemma-4-12b-it+qlora_v6;adapter=3b34d9bf0b29d413;gen=e437627895d47b99;greedy;max_new=512`). Base-model Hub revision unrecorded. |
| D23 | Label blindness of summaries: generation scripts drop top-level `label_context`, `label_source`, `phq4_band`, `phq4_score`, `sample_id`, `subject_*` before prompting. Nested fields not independently audited. | Treat as top-level label-blind; nested audit still outstanding (README §2). |
| D24 | Smoke run (R02) under the original prompt abstained on 4/5 validation cases (coverage 0.20); prompt says "Choose abstain if the evidence is inadequate" and "Behavioral changes are nonspecific", which applies to every passive-sensing case. Some outputs cited all 14 facts as evidence (non-discriminative selection). | Added `--protocol forced` (v2): risk must be one of four bands; separate boolean `insufficient_evidence`; prompt asks for the facts that most influenced the band. Original `--protocol abstain` (v1, default) kept and reproducible. Decided from coverage/format behaviour on 5 smoke cases, not accuracy. Both protocols to be reported on full validation; protocol frozen before test. |

## 4b. Results log

### R01 · 2026-11-30 · CPU baselines E0/E1/E2 (validation only)
Commit: working tree after D21–D23 (pre-push). Data: `ARCHIVE` = prepared directory (`globem_prepared/` per-split manifests + `globem/globem/*` from `medgemma_sft_handoff_v6.tar.gz`; all 2,074 referenced files present, old/new manifests identical in IDs, splits, paths, participants). Run on Mac Cowork VM; aggregate JSON copied to `runs/cpu_mac_2026-11-30/` (gitignored). Validation n=104 (minimal 50 / mild 38 / moderate 12 / severe 4); train 822.

| Exp | Representation | Selected variant | Acc | Macro-F1 | Bal. acc | MAE | Severe recall | Critical miss | Severe FPR |
|---|---|---|---|---|---|---|---|---|---|
| E0 | — | train majority (minimal) | 0.481 | 0.162 | 0.250 | 0.712 | 0/4 | 4/4 | 0.000 |
| E1 | deterministic all-facts template | unweighted, cost 2 | 0.529 | 0.281 | 0.307 | 0.596 | 0/4 | 4/4 | 0.000 |
| E2 | Gemma 4 12B SFT summary | unweighted, cost 2 | 0.394 | 0.210 | 0.229 | 0.740 | 0/4 | 4/4 | 0.000 |

Notes: selection is by validation macro-F1 (not safety). Non-selected `balanced, cost 0` variant reaches severe recall 2/4, critical miss 1/4 at severe FPR 0.18 (E1) / 0.23 (E2). `balanced, cost 2` is degenerate (predicts moderate for all; critical miss 0 is an artifact). With 4 severe validation cases, one case moves severe recall by 0.25; treat all severe metrics as exploratory. E2 < E1 on every aggregate metric here: on this text-only classifier, Gemma 4 SFT summaries carry less linearly-separable signal than the deterministic fact template. Not yet tested whether this holds for the LLM reasoner (E3 vs E4).

### R02 · 2026-11-30 · Qwen3-14B smoke, protocol v1 (abstain), 5 validation cases
EC2 g5.xlarge A10G; commit `668d18a`; NF4, batch 2, max_new 384, thinking off, greedy; `policy_sha256` 6857f0fe…. All 5 outputs valid bare JSON (no fences). Predictions: 4 abstain, 1 mild; coverage 0.20, invalid 0.00. Peak GPU memory 11,983 MiB. Download+load ≈ 6 min; generation ≈ 9 s per batch of 2 (≈4.5 s/window), so a full 104-window validation ≈ 8 min + load. Smoke accuracy not used for selection.

### R03 · 2026-11-30 · Qwen3-14B smoke, protocol v2 (forced), same 5 validation cases
5/5 valid; all five predicted minimal (smoke support: 3 minimal, 2 mild); `insufficient_evidence` true on 1/5. Evidence selection still largely non-discriminative (14, 13, 3, 11, 14 IDs cited) despite the "most influenced" instruction. A second identical invocation without `--resume` was correctly refused by the evaluator (existing-run guard); first invocation's outputs used. Gate passed (≥4/5 valid, not all abstain) → proceed to full validation. Watch in full run: collapse to minimal (majority-class behaviour) and evidence-ID breadth.

### R04 · 2026-11-30 · Full validation E0–E4, both reasoner protocols
EC2 A10G; Qwen3-14B NF4, batch 2, max_new 384, thinking off, greedy; `runs/run_all.sh`; four LLM runs 17:42–18:26 UTC (~10–11 min each incl. load). Validation n=104, severe n=4. Runs: `runs/qwen14b_forced/` (v2), `runs/qwen14b_validation/` (v1).

| Exp | Input → predictor | Protocol | Acc | Macro-F1 | Bal. acc | Coverage | Severe recall | Critical miss | Severe abstain |
|---|---|---|---|---|---|---|---|---|---|
| E0 | majority | — | 0.481 | 0.162 | 0.250 | 1.000 | 0/4 | 4/4 | — |
| E1 | facts template → TF-IDF LR | — | **0.529** | **0.281** | **0.307** | 1.000 | 0/4 | 4/4 | — |
| E2 | Gemma 4 summary → TF-IDF LR | — | 0.394 | 0.210 | 0.229 | 1.000 | 0/4 | 4/4 | — |
| E3 | facts template → Qwen3-14B | v2 forced | 0.413 | 0.200 | 0.226 | 0.971 | 0/4 | 4/4 | 0/4 |
| E4 | Gemma 4 summary + facts → Qwen3-14B | v2 forced | 0.452 | 0.252 | 0.268 | 0.952 | 0/4 | 4/4 | 0/4 |
| E3 | facts template → Qwen3-14B | v1 abstain | 0.087 | 0.071 | 0.056 | 0.317 | 0/4 | 1/4 | 3/4 |
| E4 | Gemma 4 summary + facts → Qwen3-14B | v1 abstain | 0.192 | 0.115 | 0.132 | 0.481 | 0/4 | 3/4 | 1/4 |

Headline (validation, exploratory): no LLM configuration beats the classical E1 template baseline, and only E4-v2 beats majority on macro-F1/balanced accuracy while trailing it on accuracy. No configuration detects any of the 4 severe windows. Under v2 the Gemma 4 summary helps the LLM (E4 > E3 on all three aggregate metrics) but hurts the text-only classifier (E2 < E1): representation effect depends on predictor. v1 abstains on 52–68% of windows; abstention is scored as error. Pending: per-class confusion, insufficient-evidence rates, evidence breadth, invalid-output causes, paired E3-vs-E4 significance (n=104, likely underpowered).

### R05 · 2026-11-30 · Validation diagnostics and paired comparisons
`experiments/analyze_validation.py` (output: `runs/validation_analysis_2026-11-30.txt`, gitignored). E1/E2 per-window predictions refit deterministically (saved joblib incompatible across sklearn versions) and asserted equal to saved validation accuracy. 52 validation participants; paired tests on the same 104 windows: exact McNemar on correctness; participant-cluster bootstrap 95% CI (4,000 resamples, seed 0). No multiplicity correction; exploratory.

Prediction distributions (validation truth: 50 minimal / 38 mild / 12 moderate / 4 severe):
- No system predicts severe for any window; at most 1/104 moderate predictions (E3v2, E4v2). Every system is effectively a minimal-vs-mild classifier, so severe recall is structurally 0. This is the dominant finding, independent of model and representation.
- E3v2 leans minimal (74 min / 26 mild); E4v2 leans mild (46 / 52). v1 abstains on 71 (E3) and 54 (E4) of 104.
- `insufficient_evidence` (v2) is flagged on ~40% of windows in every true class (minimal 20/48, mild 16/37 or 14/36, moderate 4/12 or 5/11, severe 1/4): uninformative as an uncertainty signal.
- Evidence breadth: Qwen cites a mean 65% (E3v2) / 48% (E4v2) of available reliable facts; 45% / 25% of windows cite ≥90%. Evidence selection is weakly discriminative, more so with summaries.
- Invalid outputs (3–7 per run) are all contract violations, not parse failures: guidance whose source fact was not cited, or nonexistent evidence IDs. No markdown fences or truncation.

Paired comparisons (Δ = second minus first):

| Comparison | Δ macro-F1 (cluster 95% CI) | Δ accuracy (cluster 95% CI) | McNemar discordant (first-only / second-only right), p |
|---|---|---|---|
| E4v2 vs E3v2 (summary effect, LLM) | +0.052 (0.004, 0.100) | +0.039 (−0.058, 0.137) | 11 / 15, p=0.56 |
| E2 vs E1 (summary effect, LR) | −0.072 (−0.139, −0.006) | −0.135 (−0.26, −0.01) | 29 / 15, p=0.049 |
| E4v2 vs E1 (best LLM vs best classical) | −0.029 (−0.096, 0.036) | −0.077 (−0.20, 0.045) | 22 / 14, p=0.24 |
| E3v2 vs E1 | −0.081 (−0.145, −0.019) | −0.115 (−0.234, −0.009) | 25 / 13, p=0.07 |
| E4v2 vs E0 (majority) | +0.090 (0.026, 0.153) | −0.029 (−0.18, 0.135) | 24 / 21, p=0.77 |

Interpretation: the Gemma 4 summary measurably hurts the text-only classifier and weakly helps the LLM on macro-F1 (CI barely excludes 0; accuracy not significant). The best LLM (E4v2) is statistically indistinguishable from the classical baseline E1, and beats majority only on macro-F1. Validation severe n=4 cannot support any severe-detection claim or selection.

### R06 · 2026-11-30 · Locked test, frozen E0–E4 (v2 forced) — single evaluation
Frozen before test: E1/E2 = validation-selected LR variant (unweighted, cost 2); E3/E4 = Qwen3-14B v2 forced, config identical to the full validation reports (enforced by `--frozen-dev-report`). Test n=111 (minimal 64 / mild 31 / moderate 11 / severe 5), 53 participants, 0 overlap with train/val. Access history: test summaries were generated earlier by the team (not scored); test was scored once here. E4 ran in two invocations (first stopped after 72/111 when a tracked re-run was started; resumed with identical config/inputs; evaluator verified the prediction prefix); E3 completed in one. No retuning after viewing any test number. Analysis: `experiments/analyze_test.py` → `runs/test_analysis_2026-11-30.txt`; LR per-window predictions refit deterministically and asserted equal to `locked_test.json`.

| Exp | Acc | Macro-F1 | Bal. acc | Severe hit | Critical miss | Predictions (min/mild/mod/sev/abstain) |
|---|---|---|---|---|---|---|
| E0 majority | 0.577 | 0.183 | 0.250 | 0/5 | 5/5 | 111/0/0/0/0 |
| **E1 template → LR** | **0.595** | **0.305** | **0.333** | 0/5 | 5/5 | 71/40/0/0/0 |
| E2 Gemma 4 summary → LR | 0.441 | 0.218 | 0.237 | 0/5 | 5/5 | 69/42/0/0/0 |
| E3 template → Qwen3-14B | 0.523 | 0.249 | 0.264 | 0/5 | 4/5 (1 invalid→abstain) | 81/25/0/0/5 |
| E4 Gemma 4 summary + facts → Qwen3-14B | 0.405 | 0.227 | 0.259 | 0/5 | 5/5 | 43/60/0/0/8 |

| Comparison | Δ macro-F1 (cluster 95% CI) | Δ accuracy (cluster 95% CI) | McNemar (first-only / second-only right), p |
|---|---|---|---|
| E4 vs E3 | −0.023 (−0.064, +0.020) | −0.117 (−0.205, −0.028) | 24 / 11, p=0.041 |
| E2 vs E1 | −0.086 (−0.156, −0.011) | −0.153 (−0.274, −0.035) | 30 / 13, p=0.014 |
| E4 vs E1 | −0.078 (−0.133, −0.019) | −0.189 (−0.288, −0.086) | 30 / 9, p=0.001 |
| E3 vs E1 | −0.055 (−0.112, +0.002) | −0.072 (−0.165, +0.019) | 19 / 11, p=0.200 |
| E1 vs E0 | +0.122 (+0.061, +0.176) | +0.018 (−0.097, +0.139) | 16 / 18, p=0.864 |

Replicated validation → test: (1) no system ever predicts moderate or severe (0/111 on test for every system), so severe recall is 0 everywhere; (2) Gemma 4 SFT summaries hurt the text-only classifier (E2 < E1, significant on both splits); (3) the classical template baseline E1 is the best system and the only one clearly above majority on macro-F1. NOT replicated: the validation gain of E4 over E3 (+0.052 macro-F1) — on test E4 is worse than E3 (accuracy significantly, macro-F1 n.s.); E4 shifts predictions toward mild. Treat "summaries help the LLM" as refuted for this setup. `insufficient_evidence` was flagged on 3/4 and 3/5 valid severe test windows vs ~30–45% elsewhere — a possible weak signal, but n=5 test + 4 validation; not a claim. Invalid outputs 5/111 and 8/111, all contract violations.

### R07 · 2026-11-30 · Team summarizer-faithfulness report + importance-filter ablation (validation only)
Inputs shared by the team: `SFT_Summary_Generation_Results.docx` and `gemma4_lifesnaps_hrv_v6_complete.zip` (LifeSnaps 49 windows / 31 participants, HRV 49; Nova Pro judge, temperature 0). Report: GLOBEM 57/111 test summaries audited, fidelity 57/57, unsupported 57/57, MUST 49/49, strict overall 44 pass / 13 partial / 0 fail (MedGemma 41/57; paired 8 better / 5 worse, sign test p≈0.58). Re-derived from the zip: LifeSnaps fidelity 49/49 and unsupported 49/49 confirmed; **automated** Nova MUST coverage 51/59 (86.4%) and SHOULD 124/130 (95.4%) vs the report's manually reviewed 57/59 and 128/130 (reconciliation undocumented — report both); OPTIONAL 8/564 (1.4%); all facts 183/753 (24.3%). GLOBEM audit per-window files not provided (not verified; subset selection unstated).
Ablation: GLOBEM windows have median 14 facts (1 MUST, 2–3 SHOULD, ~10 OPTIONAL; 68–71% optional). `classifier.py --template priority` (MUST+SHOULD only) on validation: acc 0.413, macro-F1 0.217, bal 0.237, vs all-facts E1 0.529 / 0.281 / 0.307 and Gemma summary E2 0.394 / 0.210 / 0.229. Dropping OPTIONAL facts reproduces nearly all of E2's loss → summaries are faithful to the fact-sheet salience rules, and those rules discard predictive facts. Exploratory; no paired test; test not used.

## 4c. Conclusions from Track A round 1 (2026-11-30)
1. On GLOBEM 28-day passive sensing with PHQ-4 bands, a zero-shot 14B LLM reasoner did not outperform a TF-IDF logistic regression over deterministic fact templates; with Gemma 4 summaries it was significantly worse.
2. The fine-tuned Gemma 4 12B summarizer, as an intermediate representation, reduced downstream performance for the classical classifier on both splits and did not robustly help the LLM. The team's audit finds the summaries faithful; the loss is reproduced by restricting to MUST+SHOULD facts (R07), i.e. it comes from the salience rules, not from summary errors.
3. No configuration separates the upper bands: every system predicts only minimal/mild, so severe recall is 0/9 across validation+test. This is the primary safety finding and the main target for further work; model scaling alone is unlikely to address it.
4. Next work should be pre-registered and selected by participant-grouped cross-validation on train (48 severe windows), not on validation (4 severe), e.g. a safety-objective decision rule (minimize critical misses subject to a severe-FPR cap) and/or ordinal/regression targets on PHQ-4 score; the locked test has now been used once and any further test use must be reported as such.

## 5. Next steps and maintenance

- [ ] Verify remote commit, environment path, CUDA and archive.
- [ ] Start/finish primary model download; inspect train/validation schema and manifest match in parallel.
- [ ] Run tests and five-case smoke; record throughput/memory.
- [ ] Finish E0/E1/E3; construct verified cache; run E2/E4.
- [ ] Audit summaries and evidence/guidance; generate aggregate comparison with denominators.
- [ ] Freeze protocol and evaluate test if justified and time permits; otherwise explicitly report validation-only.
- [ ] Optional larger model comparison only if core evaluation safe.
- [ ] Begin live track separately after offline outputs are saved.

For each update append date, commit SHA, run ID, hypothesis/decision, actual result (or failure), evidence path, corrective action and remaining blocker. Do not store personal IDs, raw summaries, credentials, private IPs or model weights in this document. No background edits or remote commits occur automatically; update with each requested implementation iteration.

## 6. Model references (checked 2026-11-30)

- Qwen3-14B: https://huggingface.co/Qwen/Qwen3-14B
- Qwen3-30B-A3B-Instruct-2507: https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507
- Qwen3.6-27B: https://huggingface.co/Qwen/Qwen3.6-27B
- Qwen3.5 architecture: https://huggingface.co/docs/transformers/en/model_doc/qwen3_5
- Gemma 4 static memory and MoE details: https://gemma.ai/models/gemma-4/
- GPT-OSS-20B: https://huggingface.co/openai/gpt-oss-20b
- GPT-OSS Transformers runtime: https://developers.openai.com/cookbook/articles/gpt-oss/run-transformers

These sources describe general capabilities and memory estimates, not validated performance for this research task.
