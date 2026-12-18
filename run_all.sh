#!/usr/bin/env bash
# Reproduces the final Kaggle submission from the released data.
#
#   bash run_all.sh                      # one GPU
#   GPUS="0 1 2 3" bash run_all.sh       # training runs and scoring shards in parallel on the listed GPUs
#   ABLATION=1 bash run_all.sh           # also writes the extra Kaggle files of the results table
#
# Input : data/catalog.json, data/train_gold.json, data/test_queries.json
# Output: outputs/exp/final/2023250160_final.csv   (logs: outputs/logs/<step>.log)
# A finished step leaves outputs/exp/<step>/done and is skipped when the script is started again.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python}
read -r -a GPU <<< "${GPUS:-0}"
N=${#GPU[@]}
EXP=outputs/exp
LOG=outputs/logs
mkdir -p "$EXP" "$LOG"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

pids=()
cpu() {         # cpu <step> <command ...>
    local step=$1; shift
    [ -e "$EXP/$step/done" ] && return 0
    echo "[$(date +%H:%M:%S)] $step"
    "$@" > "$LOG/$step.log" 2>&1
    touch "$EXP/$step/done"
}
gpu() {         # gpu <slot> <step> <command ...>: runs on GPU[slot mod N]; with one GPU the steps run one after another
    local slot=$1 step=$2; shift 2
    [ -e "$EXP/$step/done" ] && return 0
    echo "[$(date +%H:%M:%S)] $step (GPU ${GPU[$((slot % N))]})"
    if [ "$N" -eq 1 ]; then
        CUDA_VISIBLE_DEVICES=${GPU[0]} "$@" > "$LOG/$step.log" 2>&1
        touch "$EXP/$step/done"
    else
        ( CUDA_VISIBLE_DEVICES=${GPU[$((slot % N))]} "$@" > "$LOG/$step.log" 2>&1 && touch "$EXP/$step/done" ) &
        pids+=($!)
    fi
}
join() { for pid in "${pids[@]:-}"; do [ -z "$pid" ] || wait "$pid"; done; pids=(); }
score() {       # score <step> <arguments ...>: reranker scores of the top-50 candidates, one shard per GPU
    local step=$1; shift
    [ -e "$EXP/$step/done" ] && return 0
    echo "[$(date +%H:%M:%S)] $step ($N shard(s))"
    for i in "${!GPU[@]}"; do
        CUDA_VISIBLE_DEVICES=${GPU[$i]} $PY crossenc.py --name "$step" --shard "$i/$N" "$@" > "$LOG/${step}_$i.log" 2>&1 &
        pids+=($!)
    done
    join
    touch "$EXP/$step/done"
}

# 1. Sparse retriever: tuned BM25 over title / store / features / description
cpu bm25 $PY sparse_retrieval.py

# 2. Dense retriever (bi-encoder, e5-large): list-wise loss with in-batch and hard negatives + consistency loss
#    be_dev: 17,000 labelled instances (3,000 held out);  be_all: all 20,000 labelled instances
gpu 0 be_dev $PY biencoder.py --name be_dev --grad-ckpt
gpu 1 be_all $PY biencoder.py --name be_all --protocol all --grad-ckpt
join

# 3. First stage: dense + BM25 + evidence from the reviews of labelled products
#    fs_dev tunes the fusion weights on held-out data; fs_all reuses them and adds the test-set terms
cpu fs_dev $PY first_stage.py --dense be_dev --name fs_dev
cpu fs_all $PY first_stage.py --protocol all --dense be_all --weights fs_dev --name fs_all \
    --match 0.02,8,0.25,0.5,0.04 --leaf-prior 0,0,-3 --excl 2,1

# 4. Reranker (cross-encoder, ModernBERT-large): list-wise loss over the gold product and 11 first-stage negatives
gpu 0 ce_dev $PY crossenc.py --name ce_dev --cands fs_dev --resume
gpu 1 ce_all $PY crossenc.py --name ce_all --cands fs_all --protocol all --resume
join

# 5. Reranker scores of the top-50 candidates: held-out sets (to tune the final fusion) and the test set (both rerankers)
score ce_dev_held --load ce_dev --cands fs_dev --score seen3,dev3,val3,dev5,val5
score ce_all_test --load ce_all --cands fs_all --protocol all --score test
score ce_dev_test --load ce_dev --cands fs_all --score test

# 6. Final fusion: weights from the held-out sets, then the submission file
cpu ff_dev $PY final_fuse.py --cands fs_dev --ce ce_dev_held --name ff_dev
cpu final $PY final_fuse.py --protocol all --cands fs_all --ce ce_all_test,ce_dev_test --weights ff_dev --excl 2,1 --name final
echo "submission file: $EXP/final/2023250160_final.csv"

# Optional: Kaggle files of the other rows of the results table (see README.md)
if [ "${ABLATION:-0}" = 1 ]; then
    gpu 0 be_zero $PY biencoder.py --name be_zero --protocol all --epochs 0
    join
    cpu final_single $PY final_fuse.py --protocol all --cands fs_all --ce ce_all_test --weights ff_dev --excl 2,1 --name final_single
fi
