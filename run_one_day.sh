#!/usr/bin/env bash
# Research validation only; no clinical deployment and no locked test by default.
set -euo pipefail
cd "$(dirname "$0")"
: "${ARCHIVE:?Set ARCHIVE to the v6 handoff .tar.gz OR a prepared data dir containing globem_prepared/ and the manifest-referenced globem/ files}"
MODEL=${MODEL:-Qwen/Qwen3-14B}
BATCH=${BATCH:-4}
RUN_DIR=${RUN_DIR:-runs/one_day}
mkdir -p "$RUN_DIR"
python -m unittest discover -s tests -v
python classifier.py --archive "$ARCHIVE" --template all --out "$RUN_DIR/ml_template" > "$RUN_DIR/ml_template.log"
opts=(--archive "$ARCHIVE" --model "$MODEL" --quantize --max-new 384 --batch-size "$BATCH" --resume)
if [[ "$MODEL" == Qwen/Qwen3-* ]]; then opts+=(--disable-thinking); fi
# Optional override for architecture-specific HF support (verify the model card).
if [[ -n "${MODEL_CLASS:-}" ]]; then opts+=(--model-class "$MODEL_CLASS"); fi
if [[ -n "${CHAT_FORMAT:-}" ]]; then opts+=(--chat-format "$CHAT_FORMAT"); fi
if [[ -n "${LIMIT:-}" ]]; then opts+=(--limit "$LIMIT"); fi
if [[ -n "${PROTOCOL:-}" ]]; then opts+=(--protocol "$PROTOCOL"); fi
python experiments/evaluate_reasoner.py "${opts[@]}" --template all --out "$RUN_DIR/llm_template"
python experiments/one_day_report.py "$RUN_DIR"
if [[ -n "${SFT_CACHE:-}" ]]; then
  python experiments/evaluate_reasoner.py "${opts[@]}" --summaries "$SFT_CACHE" --out "$RUN_DIR/llm_sft"
  # ML cache needs the entire training + validation set, unlike LLM evaluation.
  if [[ "${TRAIN_CACHE_CLASSIFIER:-0}" == 1 ]]; then
    python classifier.py --archive "$ARCHIVE" --summaries "$SFT_CACHE" --out "$RUN_DIR/ml_sft" > "$RUN_DIR/ml_sft.log"
  fi
fi
python experiments/one_day_report.py "$RUN_DIR"
