"""P4b의 BM25 후보와 Contriever 벡터를 동일한 상품 순서로 저장한다."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from bm25_baseline import BM25Index, PRODUCT_FIELDS, ROOT, SEED, load_json

OUT = ROOT / 'outputs' / 'ranking'
MODEL = 'facebook/contriever-msmarco'
REVISION = 'abe8c1493371369031bcb1e02acb754cf4e162fa'


def data():
    catalog = sorted(load_json(ROOT / 'data/catalog.json'), key=lambda p: p['item_id'])
    train = load_json(ROOT / 'data/train_gold.json')
    test = load_json(ROOT / 'data/test_queries.json')
    return catalog, train, test


def splits(n):
    # 기존 BM25의 2,000건은 마지막 비교에만 쓴다. 별도 1,000건으로 설정을 고른다.
    validation = random.Random(SEED).sample(range(n), 2000)
    remaining = sorted(set(range(n)) - set(validation))
    dev = random.Random(43).sample(remaining, 1000)
    fit = sorted(set(remaining) - set(dev))
    return tuple(np.asarray(ids) for ids in (fit, dev, validation))


def stamp(catalog, queries):
    ids = [p['item_id'] for p in catalog] + [q['query_id'] for q in queries]
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def save_arrays(name, **arrays):
    temp = OUT / (name + '.tmp.npz')
    np.savez(temp, **arrays)
    temp.replace(OUT / (name + '.npz'))


def lexical(catalog, queries):
    items = {p['item_id']: i for i, p in enumerate(catalog)}
    index = BM25Index(catalog)
    result = np.empty((len(queries), 100), dtype=np.int32)
    for i, ranked in enumerate(index.search(queries, 100)):
        result[i] = [items[item] for item in ranked]
        if (i + 1) % 5000 == 0:
            print('BM25', i + 1, '/', len(queries), flush=True)
    save_arrays('bm25', ranks=result, stamp=stamp(catalog, queries))


def spread(parts, budget):
    # 각 리뷰에 같은 토큰 수를 먼저 배분하고, 짧은 리뷰의 남는 몫을 재분배한다.
    caps = [min(len(p), budget // len(parts)) for p in parts]
    remaining = budget - sum(caps)
    while remaining and any(k < len(p) for k, p in zip(caps, parts)):
        for i, part in enumerate(parts):
            if remaining and caps[i] < len(part):
                caps[i] += 1
                remaining -= 1
    return [token for part, cap in zip(parts, caps) for token in part[:cap]]


def tokenize_reviews(tokenizer, queries, budget):
    texts = [r['text'] for q in queries for r in q['reviews']]
    pieces = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=budget)['input_ids']
    return [spread(pieces[i:i + 5], budget) for i in range(0, len(pieces), 5)]


def frozen_vectors(tok, encoder, rows, is_query, limit):
    import torch
    vectors = []
    for start in range(0, len(rows), 96):
        batch = rows[start:start + 96]
        if is_query:
            ids = tokenize_reviews(tok, batch, limit - 2)
            ids = [tok.build_inputs_with_special_tokens(seq) for seq in ids]
            tokens = tok.pad({'input_ids': ids}, padding=True, pad_to_multiple_of=8, return_tensors='pt')
        else:
            texts = [' '.join(p[f] for f in PRODUCT_FIELDS) for p in batch]
            tokens = tok(texts, max_length=limit, truncation=True, padding=True,
                         pad_to_multiple_of=8, return_tensors='pt')
        tokens = tokens.to('cuda')
        hidden = encoder(**tokens).last_hidden_state.float()
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        vectors.append(torch.nn.functional.normalize(pooled).half().cpu().numpy())
        if start % (96 * 100) == 0:
            print('query' if is_query else 'product', start, '/', len(rows), flush=True)
    return np.concatenate(vectors)



def dense(catalog, queries):
    import torch
    from transformers import AutoModel, AutoTokenizer
    assert torch.cuda.is_available(), 'Run dense encoding in the CUDA environment.'
    revision = REVISION
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    encoder = AutoModel.from_pretrained(MODEL, revision=revision).to('cuda', dtype=torch.float16).eval()
    limit = 160
    print('Dense encoder', MODEL, revision, torch.cuda.get_device_name(), flush=True)


    with torch.inference_mode():
        docs = frozen_vectors(tok, encoder, catalog, False, limit)
        reviews = frozen_vectors(tok, encoder, queries, True, limit)
    save_arrays('dense', docs=docs, queries=reviews, revision=revision, stamp=stamp(catalog, queries))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['bm25', 'dense'])
    args = parser.parse_args()
    catalog, train, test = data()
    OUT.mkdir(parents=True, exist_ok=True)
    (lexical if args.method == 'bm25' else dense)(catalog, train + test)
    print('Complete:', args.method, flush=True)
