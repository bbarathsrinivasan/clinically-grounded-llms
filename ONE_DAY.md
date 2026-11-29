# One-day experiment protocol

**Goal:** complete a defensible screening research demo and report, not SOTA or a new GRPO training run. The latest Gemma 4 summarizer checkpoint/cache and training protocol were not provided, so this version uses the existing v6 manifest for evaluation and accepts a matching SFT cache. Do not substitute the old MedGemma results for Gemma 4 results. If the new manifest changed, adapt the loader first.

## EC2
Use one NVIDIA L40S (48 GB), e.g. g6e.2xlarge, 200–300 GiB encrypted gp3. Use an AWS PyTorch GPU AMI and verify CUDA with `nvidia-smi` and `python -c 'import torch; print(torch.cuda.is_available())'`. Use tmux. Keep SSH restricted to your IP. Use only approved research data. Avoid committing model weights, credentials or private records.

From the extracted repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-gpu.txt
export ARCHIVE="$HOME/medgemma_sft_handoff_v6.tar.gz"
export MODEL=Qwen/Qwen3-14B
export BATCH=4
bash run_one_day.sh
```

This trains CPU TF-IDF LR and evaluates 104 development samples using the all-facts template as an independent reasoner test. It uses 4-bit weight loading, batched greedy generation, left padding and Qwen3 non-thinking mode. It writes each batch to disk, refuses mismatched resume configuration, and exports `runs/one_day/comparison.md` and CSV. The report excludes limited runs. The model is loaded once per evaluation; two representations use two sequential processes to release GPU memory. No new model training is required. GPU performance and compatibility are not verified locally. Start the run early, observe seconds/sample after initial loading, and decide based on actual throughput. If OOM, use BATCH=1 or 2 and a NEW RUN_DIR; batch size is part of the recorded protocol. A 31B model is optional, but verify its model class/chat format and use the smoke test before relying on it. Bigger is not automatically more accurate or safer.

Optional five-case smoke test, separate from the full comparison:

```bash
LIMIT=5 RUN_DIR=runs/smoke bash run_one_day.sh
```

## Use existing Gemma 4 summaries (preferred over regenerating)

Supply a JSONL with unique sample IDs, split (`val` or `validation`), `status: success`, `mode: sft`, a common nonempty `protocol` identifier and the actual generated `summary`. It must cover every evaluation ID in the manifest; never insert placeholder summaries or mix models. The protocol should identify the real checkpoint, prompts, generation settings and preprocessing. Example schema (illustrative, not a real sample):

```json
{"sample_id":"<actual manifest ID>","split":"val","status":"success","mode":"sft","protocol":"<checkpoint-and-prompt-fingerprint>","summary":"<actual generated summary>"}
```

```bash
export SFT_CACHE=/path/to/actual_gemma4_sft.jsonl
bash run_one_day.sh
```

Completed template runs are resumed without GPU inference. Set `TRAIN_CACHE_CLASSIFIER=1` only if the cache also contains all 822 training summaries. If no Gemma 4 output is available, use the exact actual training/inference code to generate only the 104 validation summaries first; do not substitute the old v6 prompt without checking compatibility. The SFT cache comparison isolates the impact of adding the generated summary versus a template while keeping the original facts available to the reasoner. It is not a test of a strict semantic bottleneck.

## App and report

```bash
# EC2, same environment; avoid running alongside GPU evaluation
REASONER_MODEL="$MODEL" REASONER_QUANTIZE=1 streamlit run app.py --server.address 127.0.0.1
# Mac, separate terminal:
ssh -i ~/Downloads/capstone-key.pem -L 8501:localhost:8501 ubuntu@YOUR_IP
# Open http://localhost:8501 in your browser.
```

The application uses a fictional case and a deterministic template fallback. Live reasoner selects allowed evidence and guidance; experimental risk is withheld from the user. The actual Gemma 4 live summarizer is not integrated. Show measured model evaluation in the report, not as patient diagnosis. Collect only synthetic demonstration feedback until institutional approvals, consent and privacy controls are in place.

## One-day priority

1. First hours: launch machine, run ML + template reasoner, save development report.
2. In parallel: locate existing Gemma 4 validation output and audit a small matched subset (10–20 cases, blinded) for evidence accuracy, direction, omitted limitations and recommendation relevance; report the count and audit method. Lexical checks/ID validity are not clinical ground truth.
3. Run the SFT-cache reasoner if available. Freeze model/prompt/config before any final locked test. The evaluator's `--test --frozen-dev-report <full validation report>` requires the identical model and settings, a new output directory and a matching test cache for SFT. Do not tune on test. If unable to finish, label the paper results as validation-only.
4. Demonstrate synthetic app and document limitations; future SFT/GRPO of reasoning model requires independently verified targets/rewards for advice quality. PHQ-4 is combined anxiety/depression distress, not a diagnosis. No recommendation-quality claim follows from PHQ-4 accuracy.

No actual GPU inference was run when preparing this bundle. No new clinical performance results are claimed.
