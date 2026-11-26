"""리뷰 5개로 상품을 검색하고, 정답 상품이 상위 몇 위에 드는지 평가한다."""

import argparse
import csv
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


ROOT = Path(__file__).resolve().parent
PRODUCT_FIELDS = ("title", "store", "features", "description")
SEED = 42
VALIDATION_SIZE = 2_000


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


class BM25Index:
    def __init__(self, catalog, k1=1.5, b=0.75):
        products = sorted(catalog, key=lambda product: product["item_id"])
        self.item_ids = [product["item_id"] for product in products]
        # 상품마다 네 필드를 한 문서로 묶고, 소문자 단어와 숫자의 등장 횟수를 센다.
        texts = (" ".join(product[field] for field in PRODUCT_FIELDS) for product in products)
        self.vectorizer = CountVectorizer(
            token_pattern=r"[^\W_]+", stop_words="english", dtype=np.float64
        )
        doc_terms = self.vectorizer.fit_transform(texts)
        doc_lengths = np.asarray(doc_terms.sum(axis=1)).ravel()

        # 행은 단어, 열은 상품이다. 단어가 실제로 등장한 상품의 점수만 저장한다.
        term_docs = doc_terms.T.tocsr()
        doc_freq = np.diff(term_docs.indptr)
        # 적은 수의 상품에서 발견되는 단어일수록 구별력이 커서 높은 가중치(IDF)를 준다.
        idf = np.log((len(products) - doc_freq + 0.5) / (doc_freq + 0.5))
        # 절반 넘는 상품에 등장해 음수가 된 IDF에는 P4b의 기본 보정값을 쓴다.
        idf[idf < 0] = 0.25 * idf.mean()

        # 긴 상품 설명에서 단어가 여러 번 나와도 점수가 과하게 커지지 않게 한다.
        length_penalty = k1 * (1 - b + b * doc_lengths / doc_lengths.mean())
        tf = term_docs.data
        tf_weight = (k1 + 1) * tf / (tf + length_penalty[term_docs.indices])
        term_docs.data = np.repeat(idf, doc_freq) * tf_weight
        self.term_weights = term_docs

    def search(self, queries, top_k):
        # 한 번에 32개씩 계산해 전체 질의 × 상품 점수표를 메모리에 올리는 일을 피한다.
        batch_size = 32
        for start in range(0, len(queries), batch_size):
            batch = queries[start : start + batch_size]
            texts = (" ".join(review["text"] for review in q["reviews"]) for q in batch)
            query_terms = self.vectorizer.transform(texts)
            # 리뷰에 나온 단어별 상품 점수를 합산한다. 반복된 단어는 횟수만큼 반영한다.
            batch_scores = (query_terms @ self.term_weights).toarray()
            for scores in batch_scores:
                # 상품을 ID순으로 색인했으므로 동점이면 작은 ID가 먼저 온다.
                best = np.argsort(-scores, kind="stable")[:top_k]
                yield [self.item_ids[i] for i in best]


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / path.name
        with temp_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
        temp_path.replace(path)


def evaluate(index, train_queries, output_path):
    # 같은 2,000개 질의를 재사용해야 다음 실험과 점수를 직접 비교할 수 있다.
    queries = random.Random(SEED).sample(train_queries, VALIDATION_SIZE)
    hits_at_10 = hits_at_100 = 0
    rows = []
    for query, ranked in zip(queries, index.search(queries, top_k=100)):
        gold = query["item_id"]
        rank = None
        if gold in ranked:
            rank = ranked.index(gold) + 1
            hits_at_100 += 1
            hits_at_10 += rank <= 10
        rows.append((query["query_id"], gold, ranked[0], rank))

    header = ["query_id", "gold_item_id", "top1_item_id", "gold_rank_in_top100"]
    write_csv(output_path, header, rows)
    total = len(queries)
    print(f"Recall@10   {hits_at_10 / total:.4f} ({hits_at_10:,}/{total:,})")
    print(f"Recall@100  {hits_at_100 / total:.4f} ({hits_at_100:,}/{total:,})")
    print(f"검증 순위 저장  {output_path}")


def predict(index, test_queries, output_path):
    # 배포된 노트북과 같은 질의 순서로, 점수가 높은 상품 ID 10개를 기록한다.
    header = ["query_id"] + [f"item_id_{rank}" for rank in range(1, 11)]
    ranked = index.search(test_queries, top_k=10)
    rows = ([query["query_id"], *items] for query, items in zip(test_queries, ranked))
    write_csv(output_path, header, rows)
    print(f"테스트 예측 {len(test_queries):,}건 저장  {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="과제 데이터 폴더")
    parser.add_argument("--submission", type=Path, metavar="CSV", help="테스트 예측도 저장할 CSV 경로")
    args = parser.parse_args()

    print("상품 카탈로그를 색인하는 중...", flush=True)
    index = BM25Index(load_json(args.data_dir / "catalog.json"))
    print(f"상품 {len(index.item_ids):,}개에서 검증 질의를 검색하는 중...", flush=True)
    validation_path = ROOT / "outputs" / "bm25_validation.csv"
    evaluate(index, load_json(args.data_dir / "train_gold.json"), validation_path)
    if args.submission:
        print("테스트 질의를 검색하는 중...", flush=True)
        predict(index, load_json(args.data_dir / "test_queries.json"), args.submission)


if __name__ == "__main__":
    main()
