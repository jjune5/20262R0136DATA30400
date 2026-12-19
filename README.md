# Which Product Are These Reviews About?

DATA304 (2026 Fall) final project. Multi-stage ranking pipeline: tuned BM25 + fine-tuned bi-encoder
(`intfloat/e5-large`) → cross-encoder reranker (ModernBERT-large). Kaggle public Recall@10: **0.90472**.

## How to reproduce

Requirements: Linux, Python 3.11, an NVIDIA GPU, about 40 GB of free disk space. The two pretrained models are downloaded from the Hugging Face Hub on first use.

```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. data: put catalog.json, train_gold.json and test_queries.json of the course release into data/
mkdir -p data

# 3. run everything (training + inference)
bash run_all.sh
```

- Output: `outputs/exp/final/2023250160_final.csv` (the Kaggle file). Logs: `outputs/logs/`.
- A finished step leaves `outputs/exp/<step>/done` and is skipped when the script is started again, so an
  interrupted run continues where it stopped.
- Seeds are fixed to 42. GPU training is not bit-exact, so a retrained pipeline differs slightly from the
  submitted file (two full runs scored 0.90210 and 0.90472).

### Without training (trained models)

Trained model weights (Google Drive): https://drive.google.com/file/d/1nYMZvEnc3AysmSc04nWWugljDMVP1oOP/view?usp=sharing

Download `trained_models.tar` from the link above
(3.6 GB; the two fine-tuned cross-encoders and the embeddings of the fine-tuned bi-encoders), unpack it and run
the same script. The training steps are then skipped and only inference runs.

```bash
mkdir -p outputs/exp && tar -xf trained_models.tar -C outputs/exp
bash run_all.sh
```

sha256: `d4f54d4977b6d102944225e59edb6572fedaab18c7bfebf0ceccabe08ae43154`

## Files

| File | Step |
|---|---|
| `run_all.sh` | runs the whole pipeline |
| `sparse_retrieval.py` | tuned BM25 |
| `biencoder.py` | bi-encoder fine-tuning (list-wise loss + consistency loss) and embeddings |
| `first_stage.py` | fusion of dense, BM25 and known-review scores → candidates |
| `crossenc.py` | cross-encoder fine-tuning and scoring of the top-50 candidates |
| `final_fuse.py` | final fusion, writes the Kaggle file |
| `matchlib.py` | shared code (data, splits, metrics) |
| `EXPERIMENT_LOG.md` | record of the experiments |

## Pretrained models

Both are public and, according to their papers and model cards, not fine-tuned on Amazon product data:
[`intfloat/e5-large`](https://huggingface.co/intfloat/e5-large) (v1) and
[`tomaarsen/reranker-ModernBERT-large-gooaq-bce`](https://huggingface.co/tomaarsen/reranker-ModernBERT-large-gooaq-bce).

Only the provided data is used; no external API or LLM is called.
