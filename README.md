# Which Product Are These Reviews About?

DATA304 (2026 Fall) final project. Five reviews of one unknown product are matched to one of the 50,000
products of the catalog; the metric is Recall@10 over 19,858 test instances.

This repository holds the code of the final submission: a multi-stage ranking pipeline
(BM25 + fine-tuned bi-encoder → cross-encoder reranker).

## Pipeline

```
five reviews ─┬─ BM25 (tuned)                         product text  ─┐
              ├─ bi-encoder (e5-large, fine-tuned)    product text  ─┼─ first stage: fused top-100
              └─ same bi-encoder                      reviews of labelled products ("twin") ─┘
                                                                         │ top-50
                               cross-encoder reranker (ModernBERT-large, fine-tuned)
                               input: query reviews | product text | known reviews of the product
                                                                         │
                               final fusion with the first-stage scores ─┴─ 10 product ids
```

| Step | Script | What it does |
|---|---|---|
| 1 | `sparse_retrieval.py` | BM25 over title / store / features / description: field weights, bigrams, stemming, saturated query term frequency (chosen on the dev split). |
| 2 | `biencoder.py` | Fine-tunes `intfloat/e5-large` with a list-wise softmax loss (in-batch negatives + 7 hard negatives, re-mined every epoch) and a consistency loss between two review subsets of the same instance (uses the unlabelled test reviews too). |
| 3 | `first_stage.py` | Fuses z-scored dense and BM25 scores with a "twin" bonus (the known-review bonus of the report): about 45% of the test products also have a labelled training instance, so a query that is close to the stored reviews of a labelled product (and close in review date) supports that product. |
| 4 | `crossenc.py` | Fine-tunes a cross-encoder with a list-wise loss over the gold product and 11 first-stage negatives. The input also contains the known reviews of the candidate product, with the month of every review. |
| 5 | `final_fuse.py` | Adds the first-stage features to the reranker score of the top-50 candidates (weights tuned on held-out data) and writes the Kaggle file. |

`matchlib.py` holds the shared code (data loading, splits, token caches, metrics, submission writer).

## How to reproduce

Requirements: Linux, Python 3.11, an NVIDIA GPU with at least 50 GB of memory (developed on A100 80 GB),
about 40 GB of free disk space. The two pretrained models are downloaded from the Hugging Face Hub on first use.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

mkdir -p data        # put catalog.json, train_gold.json and test_queries.json of the course release here

bash run_all.sh                     # one GPU
GPUS="0 1 2 3" bash run_all.sh      # or: several GPUs (training runs and scoring shards in parallel)
```

A full run from a fresh clone took 5 h 50 min on four A100 GPUs (bi-encoders 1.3 h, cross-encoders 1.9 h,
reranker scoring 2.5 h). The submission file is written to `outputs/exp/final/2023250160_final.csv`; logs are in
`outputs/logs/`.
Every finished step leaves `outputs/exp/<step>/done` and is skipped when the script is started again, so
an interrupted run continues where it stopped.

`ABLATION=1 bash run_all.sh` additionally writes the Kaggle files of the other rows of the results table
of the report (see the table below).

## Results (Kaggle public leaderboard, Recall@10)

| System | Kaggle file written by `run_all.sh` | Recall@10 |
|---|---|---:|
| BM25, default parameters | `bm25/default/` | 0.42008 |
| BM25, tuned | `bm25/` | 0.60761 |
| Bi-encoder, pretrained only (no fine-tuning) | `be_zero/` | 0.49974 |
| Bi-encoder fine-tuned with the list-wise loss (dense retrieval) | `be_all/` | 0.77480 |
| + BM25 (hybrid first stage) | `fs_all/no_twin/` | 0.78799 |
| + twin bonus without the review-date penalty | `fs_all/twin_nodate/` | 0.80612 |
| + twin bonus with the date penalty, weights tuned on held-out data | `fs_all/hinge/` | 0.82807 |
| twin bonus as mutual matching | `fs_all/match/` | 0.83865 |
| + category prior | `fs_all/match_prior/` | 0.84510 |
| + one-to-one term over all products (final first stage) | `fs_all/` | 0.85507 |
| + cross-encoder reranker on the top-50 | `final_single/` | 0.90170 |
| + second reranker, scores averaged | `final/` | 0.90210 |
| same system, full run of `run_all.sh` from a fresh clone (**final submission**) | `final/` | **0.90472** |

Every file is `outputs/exp/<folder>/2023250160_final.csv`. `final_single/` (and `be_zero/`, the pretrained
bi-encoder without fine-tuning) are written only with `ABLATION=1`.
The last row is the submitted file; the rows above it are files of an earlier development run with the same recipe and
seeds. GPU training is not bit-exact, so the tuned fusion weights and the file differ slightly from run to run.

## Pretrained models

Both models are public and, according to their papers and model cards, not fine-tuned on Amazon product data.

| Role | Model | Training data |
|---|---|---|
| bi-encoder | [`intfloat/e5-large`](https://huggingface.co/intfloat/e5-large) (v1) | CCPairs (Reddit, StackExchange, Wikipedia, S2ORC, Common Crawl, news, ...), then MS MARCO, NQ and NLI |
| cross-encoder | [`tomaarsen/reranker-ModernBERT-large-gooaq-bce`](https://huggingface.co/tomaarsen/reranker-ModernBERT-large-gooaq-bce) | `answerdotai/ModernBERT-large` (masked-language-model pre-training) fine-tuned on GooAQ question-answer pairs |

## Notes

- Only the provided data is used. No external API or LLM is called; review text never leaves the machine,
  and the scripts print ids, counts and scores only.
- Random seeds are fixed to 42 (Python, NumPy, PyTorch). BM25 and the fusion steps are deterministic;
  GPU training is not bit-exact, so a re-trained pipeline differs slightly from the submitted file.
- Two splits of the 20,000 labelled instances are used (`matchlib.Protocol`): `dev` holds out 3,000 instances
  and 2,000 simulated "seen-product" queries to choose epochs and fusion weights; `all` trains the final
  models on every label with those choices.
- Three terms of the first stage (`first_stage.py --match --leaf-prior --excl`) exist only on the test set
  and cannot be tuned on held-out data; their settings were chosen with the public leaderboard.
