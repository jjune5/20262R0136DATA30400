"""Shared utilities for the multi-stage review-to-product matching pipeline.

Privacy rule of the course: review text is processed only on this machine.
Nothing in this module prints or logs review text; only ids, counts and scores.
"""
import json
import os
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'outputs' / 'exp'
CACHE = EXP / 'cache'
# Keep downloaded checkpoints inside the (git-ignored) outputs folder so they survive a notebook stop.
os.environ.setdefault('HF_HOME', str(ROOT / 'outputs' / 'hf_cache'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

SEED = 42
STUDENT_ID = '2023250160'
CONTRIEVER = 'facebook/contriever-msmarco'
CONTRIEVER_REVISION = 'abe8c1493371369031bcb1e02acb754cf4e162fa'
PRODUCT_FIELDS = ('title', 'store', 'features', 'description')
FIELD_CAPS = {'title': 128, 'store': 24, 'features': 400, 'description': 400}
REVIEW_CAP = 512
KS = (1, 5, 10, 20, 50, 100, 200)


def seed_all(seed=SEED):
    """Seeds requested by the project guideline (Python, NumPy, PyTorch)."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision('high')


def load_json(path):
    with open(path, encoding='utf-8') as file:
        return json.load(file)


def load_data():
    """Catalog sorted by item_id (index = product row), training and test instances in release order."""
    catalog = sorted(load_json(ROOT / 'data' / 'catalog.json'), key=lambda p: p['item_id'])
    train = load_json(ROOT / 'data' / 'train_gold.json')
    test = load_json(ROOT / 'data' / 'test_queries.json')
    return catalog, train, test


def splits(n):
    """Same fit / dev / validation split as the earlier single-model experiments (17,000 / 1,000 / 2,000)."""
    validation = random.Random(SEED).sample(range(n), 2000)
    remaining = sorted(set(range(n)) - set(validation))
    dev = random.Random(43).sample(remaining, 1000)
    fit = sorted(set(remaining) - set(dev))
    return np.asarray(fit), np.asarray(dev), np.asarray(validation)


def gold_rows(catalog, train):
    lookup = {p['item_id']: i for i, p in enumerate(catalog)}
    return np.asarray([lookup[q['item_id']] for q in train], dtype=np.int64)


# ---------------------------------------------------------------------------
# Token caches (ragged arrays: flat token ids + offsets)
# ---------------------------------------------------------------------------
class Ragged:
    def __init__(self, flat, offsets):
        self.flat, self.offsets = flat, offsets

    def __getitem__(self, i):
        return self.flat[self.offsets[i]:self.offsets[i + 1]]

    def __len__(self):
        return len(self.offsets) - 1

    def lengths(self):
        return np.diff(self.offsets)


def _tokenize_ragged(tokenizer, texts, cap, chunk=20000):
    flats, lens = [], []
    for start in range(0, len(texts), chunk):
        enc = tokenizer(texts[start:start + chunk], add_special_tokens=False, truncation=True,
                        max_length=cap)['input_ids']
        lens.extend(len(x) for x in enc)
        flats.append(np.fromiter((t for x in enc for t in x), dtype=np.int32))
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    return Ragged(np.concatenate(flats) if flats else np.zeros(0, np.int32), offsets)


def _cached(path, build):
    if path.exists():
        with np.load(path) as z:
            return Ragged(z['flat'], z['offsets'])
    ragged = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez(tmp, flat=ragged.flat, offsets=ragged.offsets)
    tmp.replace(path)
    return ragged


def tok_tag(name):
    return re.sub(r'[^A-Za-z0-9]+', '_', name)


def review_tokens(tokenizer, tag, train, test):
    """Token ids of every review (train instances first, then test; 5 reviews per instance)."""
    def build():
        texts = [r['text'] for q in train + test for r in q['reviews']]
        return _tokenize_ragged(tokenizer, texts, REVIEW_CAP)
    ragged = _cached(CACHE / f'reviews_{tag}.npz', build)
    assert len(ragged) == 5 * (len(train) + len(test)), 'review token cache does not match the data'
    return ragged


def product_tokens(tokenizer, tag, catalog):
    """Token ids of each product field, one ragged array per field."""
    fields = {}
    for field in PRODUCT_FIELDS:
        fields[field] = _cached(CACHE / f'product_{field}_{tag}.npz',
                                lambda f=field: _tokenize_ragged(tokenizer, [p[f] for p in catalog], FIELD_CAPS[f]))
        assert len(fields[field]) == len(catalog)
    return fields


def spread_caps(lengths, budget):
    """Water-filling: short reviews are kept whole, the long ones share what is left equally."""
    caps = [0] * len(lengths)
    remaining = budget
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    for k, i in enumerate(order):
        share = remaining // (len(order) - k)
        caps[i] = min(int(lengths[i]), share)
        remaining -= caps[i]
    return caps


def pack_query(reviews, qi, budget, sep_id, keep=(0, 1, 2, 3, 4)):
    """Content tokens of one instance: r1 [SEP] r2 [SEP] ... r5, at most `budget` tokens.

    `keep` selects a subset of the five reviews (used by the split-review probe)."""
    parts = [reviews[5 * qi + j] for j in keep]
    caps = spread_caps([len(p) for p in parts], budget - (len(parts) - 1))
    out = []
    for j, (part, cap) in enumerate(zip(parts, caps)):
        if j:
            out.append(sep_id)
        out.extend(part[:cap].tolist())
    return out


def pack_product(fields, pi, budget, sep_id, title_cap=96, store_cap=16):
    """Content tokens of one product: title [SEP] store [SEP] features description, at most `budget` tokens."""
    out = fields['title'][pi][:title_cap].tolist()
    store = fields['store'][pi][:store_cap].tolist()
    if store:
        out += [sep_id] + store
    rest = budget - len(out) - 1
    if rest > 0:
        body = fields['features'][pi][:rest].tolist()
        body += fields['description'][pi][:rest - len(body)].tolist()
        if body:
            out += [sep_id] + body
    return out[:budget]


def pad_batch(seqs, pad_id, device, multiple=8, type_ids=None):
    import torch
    longest = max(len(s) for s in seqs)
    longest = (longest + multiple - 1) // multiple * multiple
    ids = np.full((len(seqs), longest), pad_id, dtype=np.int64)
    for i, seq in enumerate(seqs):
        ids[i, :len(seq)] = seq
    ids = torch.from_numpy(ids).to(device, non_blocking=True)
    if type_ids is None:
        return ids, ids != pad_id
    types = np.zeros((len(seqs), longest), dtype=np.int64)
    for i, seq in enumerate(type_ids):
        types[i, :len(seq)] = seq
    return ids, ids != pad_id, torch.from_numpy(types).to(device, non_blocking=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def recall_table(ranked, gold, ks=KS):
    """ranked: [n, K] product rows by decreasing score. gold: [n]."""
    match = np.asarray(ranked) == np.asarray(gold)[:, None]
    return {f'R@{k}': float(match[:, :k].any(1).mean()) for k in ks if k <= match.shape[1]}


def gold_rank(ranked, gold):
    """1-based rank of the gold product, or 0 when it is outside the list."""
    match = np.asarray(ranked) == np.asarray(gold)[:, None]
    return np.where(match.any(1), match.argmax(1) + 1, 0)


def fmt(metrics):
    return ' '.join(f'{k}={v:.4f}' for k, v in metrics.items())


def write_submission(path, test, ranked_rows, item_ids):
    """Kaggle format: query_id + 10 distinct product ids, test order preserved."""
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    known = set(item_ids)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['query_id'] + [f'item_id_{i}' for i in range(1, 11)])
        assert len(ranked_rows) == len(test)
        for query, rows in zip(test, ranked_rows):
            ids = [item_ids[int(r)] for r in rows[:10]]
            assert len(ids) == 10 and len(set(ids)) == 10 and all(i in known for i in ids)
            writer.writerow([query['query_id'], *ids])
    tmp.replace(path)
    return path
