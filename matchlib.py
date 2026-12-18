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
# "Seen product" simulation
# ---------------------------------------------------------------------------
# Part of the test queries describe a product that also owns a labelled training instance (other
# reviews of the same product). dev / validation never contain such a query, because every training
# instance has a distinct product. To measure that case locally, the five reviews of N_SEEN fit
# instances are divided: two reviews stay in the training set as the (smaller) labelled instance of
# the product, the other three become a held-out "seen product" query.
N_SEEN = 2000
ALL5 = (0, 1, 2, 3, 4)


def seen_split(fit, n_seen=N_SEEN, seed=44):
    """(rows, store_keep [n, 2], query_keep [n, 3]): review positions of the store part and of the held-out query."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(np.asarray(fit), n_seen, replace=False))
    perm = np.stack([rng.permutation(5) for _ in rows])
    return rows, np.sort(perm[:, :2], axis=1), np.sort(perm[:, 2:], axis=1)


def three_of_five(rows, seed=45):
    """A fixed random 3-review subset per instance (queries of the same size as the seen-product queries)."""
    rng = np.random.default_rng(seed)
    return np.stack([np.sort(rng.permutation(5)[:3]) for _ in rows])


class Protocol:
    """Which reviews of which training instances may be used as labelled data.

    dev: fit instances are labelled; the N_SEEN divided instances keep only their two store reviews;
         dev / validation instances are unlabelled (treated exactly like test queries).
    all: every training instance is labelled with its five reviews (final models; nothing is held out).
    """

    def __init__(self, n_train, mode='dev'):
        assert mode in ('dev', 'all')
        self.mode, self.n_train = mode, n_train
        self.fit, self.dev, self.val = splits(n_train)
        self.seen_rows, self.seen_store, self.seen_query = seen_split(self.fit)
        # positions inside seen_rows: weights are tuned on one half and confirmed on the other
        self.seen_tune, self.seen_conf = np.arange(0, len(self.seen_rows), 2), np.arange(1, len(self.seen_rows), 2)
        self.dev3, self.val3 = three_of_five(self.dev, 45), three_of_five(self.val, 46)
        allowed = {}
        if mode == 'dev':
            for i in self.fit:
                allowed[int(i)] = ALL5
            for i, keep in zip(self.seen_rows, self.seen_store):
                allowed[int(i)] = tuple(int(k) for k in keep)
        else:
            for i in range(n_train):
                allowed[i] = ALL5
        self.allowed = allowed                                  # labelled instance -> usable review positions
        self.labelled = np.asarray(sorted(allowed), dtype=np.int64)

    def store_keep(self, i):
        return self.allowed[int(i)]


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
    tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')    # per process: two jobs may build the same cache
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


def specials(tok):
    """(bos ids, separator id, eos ids, pad id) for BERT-, RoBERTa- and T5-style tokenizers."""
    bos = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    eos = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    assert eos is not None, 'tokenizer has neither a separator nor an end-of-sequence token'
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    return ([bos] if bos is not None else []), eos, [eos], pad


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


def column_logp(items, scores, valid, temperature):
    """log of the softmax over QUERIES of scores / temperature, per product ("column" of the score matrix).

    items / scores / valid are [queries, candidates] arrays; only valid entries take part. For the query
    with the largest score of a product the value is close to 0; for the others it is about
    -(gap to that score) / temperature. Used for the one-to-one constraint of the test set: every product
    is the answer of at most one test query, so a product that another query claims more strongly is
    less likely to be the answer of this query.
    """
    rows_i, cols_i = np.nonzero(valid)
    prod = items[rows_i, cols_i]
    val = (scores[rows_i, cols_i] / temperature).astype(np.float64)
    order = np.argsort(prod, kind='stable')
    ps, vs = prod[order], val[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(ps)]))
    top = np.maximum.reduceat(vs, starts)
    lse = top + np.log(np.add.reduceat(np.exp(vs - top[group]), starts))
    out = np.zeros(scores.shape, dtype=np.float32)
    out[rows_i[order], cols_i[order]] = (vs - lse[group]).astype(np.float32)
    return out


def test_mix_weights(train, temper=1.0):
    """Importance weight of every labelled instance (mean 1) for the category mix of the test set.

    The labelled set has 350 leaf categories with 20 instances, 100 with 35 and 50 with 190 (35 / 17.5 /
    47.5 % of the instances), while the test queries are spread evenly over the leaves (label-free
    estimates: about 70 / 20 / 10 %). Reweighting (Lecture 8, domain shift): w = p_test / p_train per size
    group = 2.0 / 1.14 / 0.21; `temper` < 1 flattens the weights (w ** temper) to keep the effective
    sample size.
    """
    from collections import Counter
    counts = Counter(q['category_path'] for q in train)
    size = np.asarray([counts[q['category_path']] for q in train])
    w = np.where(size <= 20, 2.0, np.where(size <= 40, 1.14, 0.21)) ** temper
    return w / w.mean()


def leaf_bins(train):
    """Size group of the leaf category of every labelled instance: 0 = 20 instances, 1 = 35, 2 = 190."""
    from collections import Counter
    counts = Counter(q['category_path'] for q in train)
    size = np.asarray([counts[q['category_path']] for q in train])
    return np.where(size <= 20, 0, np.where(size <= 40, 1, 2))


def leaf_prior(train, gold, n_items, offsets):
    """Score offset of every product for the test set: offsets = (small, medium, large) for labelled products
    by the size group of their leaf category, 0 for products without a labelled instance.

    A labelled product of a small leaf is a test answer almost always (about 96 %, label-free estimate from
    confident test-to-train review matches), one of a large leaf rarely (about 7 %): prior shift between the
    labelled set and the test set (Lecture 8), corrected by a term added to the score.
    """
    out = np.zeros(n_items, dtype=np.float32)
    out[gold] = np.asarray(offsets, dtype=np.float32)[leaf_bins(train)]
    return out

