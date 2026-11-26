#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${RANKING_PYTHON:-.venv/bin/python}"
case "${1:-}" in
    ""|--submit|--no-submit) ;;
    *) echo "Usage: bash run_ranking.sh [--submit|--no-submit]" >&2; exit 2 ;;
esac
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
"$python_bin" prepare_retrieval.py bm25
"$python_bin" prepare_retrieval.py dense
"$python_bin" train_retrieval.py
"$python_bin" finetune_encoder.py
"$python_bin" finetune_encoder.py --category
"$python_bin" finetune_encoder.py --mine-dense
"$python_bin" tune_context.py
"$python_bin" evaluate_ranking.py
if [[ "${1:-}" == "--submit" || ( -z "${1:-}" && -f outputs/kaggle/enabled ) ]]; then
    "$python_bin" submit_kaggle.py
fi
