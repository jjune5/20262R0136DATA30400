"""Sparse (BM25-family) retriever: five reviews of an unknown product -> the 50,000-product catalog.

Design (same idea as bm25_baseline.py, but configurable):
  * every product is one document made of four fields (title, store, features, description);
  * every query is the bag of words of the five reviews of one instance;
  * score(q, d) = sum_t qw(t, q) * dw(t, d): dw is a precomputed terms x products BM25 weight matrix and
    qw a queries x terms weight matrix, so a batch of queries is scored by one sparse matrix product.

Usage
    python sparse_retrieval.py          # build the chosen index, evaluate it, write outputs/exp/bm25/*
    python sparse_retrieval.py --tune   # repeat the coordinate-wise search on the dev split
    from sparse_retrieval import load_index, score_candidates

Everything is deterministic (no random numbers; ties are broken by the smaller product row).
Privacy rule of the course: review text is processed only on this machine.  Nothing in this module prints
or logs review text or vocabulary entries - only ids, counts, shapes and metrics.
"""
import argparse
import json
import re
import time
from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from matchlib import EXP, PRODUCT_FIELDS, ROOT, fmt, gold_rows, load_data, recall_table, splits

OUT = EXP / 'bm25'
TOKEN = re.compile(r'[^\W_]+')  # runs of letters / digits, exactly the tokens of the baseline
THREADS = 4                     # CPU budget of this stage (the GPU job needs the other cores)
BATCH = 128                     # queries scored per sparse product
TOP_K = 200

# Configuration equivalent to bm25_baseline.py; every other configuration overrides some of these keys.
BASELINE = {
    'k1': 1.5, 'b': 0.75,              # term-frequency saturation and length normalisation
    'w_title': 1.0, 'w_store': 1.0, 'w_features': 1.0, 'w_description': 1.0,  # field boosts (token repeats)
    'field_norm': 'doc',               # doc: one length per product | field: BM25F | sum: BM25 per field
    'variant': 'okapi', 'delta': 0.0,  # okapi | plus (BM25+) | l (BM25L)
    'idf': 'robertson',                # robertson (negative values -> 0.25 * mean, as rank_bm25) | lucene
    'idf_pow': 1.0,                    # exponent of the catalog-side idf (0 = ignore catalog rarity)
    'qtf': 'raw', 'k3': 0.0,           # query term frequency f: raw | binary | log | sat = (k3+1)*f/(k3+f)
    'q_unit': 'token',                 # f counts token occurrences | the reviews (1..5) that contain the term
    'qidf': 0.0,                       # exponent of the review-side idf factor (0 = off)
    'ngram': 1, 'bi_min_df': 2, 'bi_weight': 1.0,  # ngram 2 adds word bigrams seen in >= bi_min_df products
    'stop': 'sklearn',                 # sklearn | small | none
    'norm': 'none',                    # none | s (plural stripping) | step1 (Porter step 1) | porter
    'min_df': 1, 'max_df': 1.0,        # document-frequency limits (count, fraction of the catalog)
}

# Result of tune(): three coordinate-wise passes over SEARCH on the 1,000 dev queries (244 configurations).
CHOSEN = dict(BASELINE, k1=5.0, b=1.0, w_title=6.0, w_store=2.0, w_features=0.75, w_description=0.75,
              idf='lucene', qtf='sat', k3=2.0, qidf=1.0, ngram=2, bi_min_df=1, bi_weight=0.25,
              norm='step1', max_df=0.5)

# ---------------------------------------------------------------------------
# Normalisation: stop lists and stemmers (applied once per vocabulary entry)
# ---------------------------------------------------------------------------
SMALL_STOP = frozenset("""a about above after again against all am an and any are aren as at be because been
before being below between both but by can cannot could couldn d did didn do does doesn doing don down during
each few for from further had hadn has hasn have haven having he her here hers herself him himself his how i if
in into is isn it its itself just ll m me more most my myself no nor not now o of off on once only or other our
ours ourselves out over own re s same she should shouldn so some such t than that the their theirs them
themselves then there these they this those through to too under until up ve very was wasn we were weren what
when where which while who whom why will with won would wouldn y you your yours yourself yourselves""".split())
STOP_LISTS = {'sklearn': ENGLISH_STOP_WORDS, 'small': SMALL_STOP, 'none': frozenset()}


def _cons(w, i):
    """True when w[i] is a consonant in Porter's sense ('y' after a consonant acts as a vowel)."""
    if w[i] in 'aeiou':
        return False
    return w[i] != 'y' or i == 0 or not _cons(w, i - 1)


def _measure(stem):
    """Porter's m: the number of vowel -> consonant transitions."""
    count, after_vowel = 0, False
    for i in range(len(stem)):
        cons = _cons(stem, i)
        count += cons and after_vowel
        after_vowel = not cons
    return count


def _has_vowel(stem):
    return any(not _cons(stem, i) for i in range(len(stem)))


def _cvc(w):
    n = len(w)
    return n >= 3 and _cons(w, n - 3) and not _cons(w, n - 2) and _cons(w, n - 1) and w[-1] not in 'wxy'


def _replace(w, rules, min_measure):
    """Apply the longest matching (suffix, replacement) rule if the remaining stem is long enough
    (Porter's extra condition for -ion: the stem must end in s or t)."""
    for suffix, new in rules:
        if w.endswith(suffix):
            stem = w[:len(w) - len(suffix)]
            if _measure(stem) > min_measure and (suffix != 'ion' or stem.endswith(('s', 't'))):
                return stem + new
            return w
    return w


def _longest_first(rules):
    return tuple(sorted(rules, key=lambda rule: -len(rule[0])))


_STEP2 = _longest_first([
    ('ational', 'ate'), ('tional', 'tion'), ('enci', 'ence'), ('anci', 'ance'), ('izer', 'ize'), ('bli', 'ble'),
    ('alli', 'al'), ('entli', 'ent'), ('eli', 'e'), ('ousli', 'ous'), ('ization', 'ize'), ('ation', 'ate'),
    ('ator', 'ate'), ('alism', 'al'), ('iveness', 'ive'), ('fulness', 'ful'), ('ousness', 'ous'), ('aliti', 'al'),
    ('iviti', 'ive'), ('biliti', 'ble'), ('logi', 'log')])
_STEP3 = _longest_first([('icate', 'ic'), ('ative', ''), ('alize', 'al'), ('iciti', 'ic'), ('ical', 'ic'),
                         ('ful', ''), ('ness', '')])
_STEP4 = _longest_first([(s, '') for s in (
    'al', 'ance', 'ence', 'er', 'ic', 'able', 'ible', 'ant', 'ement', 'ment', 'ent', 'ion', 'ou', 'ism', 'ate',
    'iti', 'ous', 'ive', 'ize')])


def _plain_word(w):
    return len(w) > 2 and w.isascii() and w.isalpha()


def stem_none(w):
    return w


def stem_s(w):
    """Harman's S-stemmer: only removes plural endings."""
    if len(w) <= 3 or not _plain_word(w) or not w.endswith('s'):
        return w
    if w.endswith('ies'):
        return w if w.endswith(('eies', 'aies')) else w[:-3] + 'y'
    if w.endswith('es'):
        return w if w.endswith(('aes', 'ees', 'oes')) else w[:-1]
    return w if w.endswith(('us', 'ss')) else w[:-1]


def stem_step1(w, full=False):
    """Porter step 1 (plurals, -ed, -ing, final y); with full=True the complete Porter (1980) stemmer."""
    if not _plain_word(w):
        return w
    if w.endswith(('sses', 'ies')):                                   # step 1a
        w = w[:-2]
    elif w.endswith('s') and not w.endswith('ss'):
        w = w[:-1]
    stripped = None                                                   # step 1b
    if w.endswith('eed'):
        if _measure(w[:-3]) > 0:
            w = w[:-1]
    elif w.endswith('ed') and _has_vowel(w[:-2]):
        stripped = w[:-2]
    elif w.endswith('ing') and _has_vowel(w[:-3]):
        stripped = w[:-3]
    if stripped is not None:
        w = stripped
        if w.endswith(('at', 'bl', 'iz')):
            w += 'e'
        elif len(w) >= 2 and w[-1] == w[-2] and _cons(w, len(w) - 1) and w[-1] not in 'lsz':
            w = w[:-1]
        elif _measure(w) == 1 and _cvc(w):
            w += 'e'
    if w.endswith('y') and _has_vowel(w[:-1]):                        # step 1c
        w = w[:-1] + 'i'
    if not full:
        return w
    w = _replace(_replace(_replace(w, _STEP2, 0), _STEP3, 0), _STEP4, 1)
    if w.endswith('e'):                                               # step 5
        m = _measure(w[:-1])
        if m > 1 or (m == 1 and not _cvc(w[:-1])):
            w = w[:-1]
    if w.endswith('ll') and _measure(w) > 1:
        w = w[:-1]
    return w


def stem_porter(w):
    return stem_step1(w, full=True)


STEMMERS = {'none': stem_none, 's': stem_s, 'step1': stem_step1, 'porter': stem_porter}


# ---------------------------------------------------------------------------
# Corpus: token ids of every product field and every review (built once, cached on disk)
# ---------------------------------------------------------------------------
def _encode(texts, vocab):
    """Lower-case + tokenise; returns (flat token ids, offsets) and adds unseen tokens to vocab."""
    flat, offsets = array('i'), [0]
    for text in texts:
        flat.extend([vocab.setdefault(token, len(vocab)) for token in TOKEN.findall(text.lower())])
        offsets.append(len(flat))
    return np.frombuffer(flat, dtype=np.int32).copy(), np.asarray(offsets, dtype=np.int64)


def _take(flat, offsets, idx):
    """Concatenated tokens of the ragged rows idx, plus the position in idx every token came from."""
    starts, lengths = offsets[idx], offsets[idx + 1] - offsets[idx]
    shift = starts - np.concatenate(([0], np.cumsum(lengths)[:-1]))
    return flat[np.arange(lengths.sum()) + np.repeat(shift, lengths)], np.repeat(np.arange(len(idx)), lengths)


class Corpus:
    """Raw vocabulary + ragged token-id arrays; reviews are stored five per query, train queries first."""

    def __init__(self, cache=OUT / 'tokens.npz'):
        data = ROOT / 'data'
        stamp = np.asarray([(data / name).stat().st_size for name in
                            ('catalog.json', 'train_gold.json', 'test_queries.json')])
        if cache.exists():
            with np.load(cache) as z:
                if np.array_equal(z['stamp'], stamp):
                    self._set({key: z[key] for key in z.files})
                    return
        catalog, train, test = load_data()
        vocab, arrays = {}, {'stamp': stamp, 'sizes': np.asarray([len(catalog), len(train), len(test)])}
        for field in PRODUCT_FIELDS:
            arrays[f'{field}_flat'], arrays[f'{field}_off'] = _encode((p[field] for p in catalog), vocab)
        arrays['review_flat'], arrays['review_off'] = _encode(
            (r['text'] for q in train + test for r in q['reviews']), vocab)
        arrays['vocab'] = np.frombuffer('\n'.join(vocab).encode('utf-8'), dtype=np.uint8)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + '.tmp.npz')
        np.savez(tmp, **arrays)
        tmp.replace(cache)
        self._set(arrays)

    def _set(self, arrays):
        self.n_products, self.n_train, self.n_test = (int(x) for x in arrays['sizes'])
        self.n_queries = self.n_train + self.n_test
        self.vocab = arrays['vocab'].tobytes().decode('utf-8').split('\n')
        self.fields = {f: (arrays[f'{f}_flat'], arrays[f'{f}_off']) for f in PRODUCT_FIELDS}
        self.reviews = (arrays['review_flat'], arrays['review_off'])
        assert len(self.reviews[1]) - 1 == 5 * self.n_queries, 'token cache does not match the data'
        self.maps, self.spaces = {}, OrderedDict()  # in-memory results shared by configurations

    def term_map(self, norm, stop):
        """Raw token id -> term id after stemming (-1 for stop words); cached per (norm, stop)."""
        if (norm, stop) not in self.maps:
            stem, stops, terms = STEMMERS[norm], STOP_LISTS[stop], {}
            ids = np.fromiter((-1 if token in stops else terms.setdefault(stem(token), len(terms))
                               for token in self.vocab), dtype=np.int32, count=len(self.vocab))
            self.maps[norm, stop] = (ids, len(terms))
        return self.maps[norm, stop]


# ---------------------------------------------------------------------------
# Term space: unigram (+ bigram) ids and count matrices shared by many configurations
# ---------------------------------------------------------------------------
def _count_matrix(rows, cols, shape):
    """CSR matrix of pair counts with sorted column indices."""
    matrix = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)
    matrix.sum_duplicates()
    return matrix


def _bigrams(owner, terms, n_unigrams):
    """Adjacent term pairs inside one text, encoded as a single int64 key."""
    same = owner[1:] == owner[:-1]
    return owner[:-1][same], terms[:-1][same].astype(np.int64) * n_unigrams + terms[1:][same]


def _lookup(table, keys):
    """Positions of keys in the sorted table and the mask of the keys that are present."""
    if not len(table):
        return np.zeros(len(keys), np.int64), np.zeros(len(keys), bool)
    pos = np.minimum(np.searchsorted(table, keys), len(table) - 1)
    return pos, table[pos] == keys


class TermSpace:
    """Product-side counts per field for one (norm, stop, ngram, bi_min_df) choice."""

    def __init__(self, corpus, norm, stop, ngram, bi_min_df):
        self.corpus, self.ngram = corpus, ngram
        self.ids, self.n_unigrams = corpus.term_map(norm, stop)
        n_products = corpus.n_products
        unigrams, bigrams = {}, {}
        for field, (flat, offsets) in corpus.fields.items():
            terms, owner = self.ids[flat], np.repeat(np.arange(n_products), np.diff(offsets))
            keep = terms >= 0
            unigrams[field] = owner[keep], terms[keep]
            if ngram == 2:
                bigrams[field] = _bigrams(*unigrams[field], self.n_unigrams)
        self.bigram_keys = np.zeros(0, np.int64)
        if ngram == 2:  # keep the bigrams that occur in at least bi_min_df products
            keys, inverse = np.unique(np.concatenate([b[1] for b in bigrams.values()]), return_inverse=True)
            owner = np.concatenate([b[0] for b in bigrams.values()])
            pairs = np.unique(inverse.astype(np.int64) * n_products + owner)
            self.bigram_keys = keys[np.bincount(pairs // n_products, minlength=len(keys)) >= bi_min_df]
        self.n_terms = self.n_unigrams + len(self.bigram_keys)
        self.counts, self.lengths = {}, {}
        for field, (owner, terms) in unigrams.items():
            self.lengths[field] = np.bincount(owner, minlength=n_products).astype(np.float64)
            if ngram == 2:
                pos, found = _lookup(self.bigram_keys, bigrams[field][1])
                owner = np.concatenate([owner, bigrams[field][0][found]])
                terms = np.concatenate([terms, self.n_unigrams + pos[found]])
            self.counts[field] = _count_matrix(owner, terms, (n_products, self.n_terms))
        self._review_df = None

    def review_counts(self, review_idx):
        """Reviews x terms count matrix of the given reviews."""
        tokens, owner = _take(*self.corpus.reviews, review_idx)
        terms = self.ids[tokens]
        keep = terms >= 0
        owner, terms = owner[keep], terms[keep]
        if self.ngram == 2:
            bigram_owner, keys = _bigrams(owner, terms, self.n_unigrams)
            pos, found = _lookup(self.bigram_keys, keys)
            owner = np.concatenate([owner, bigram_owner[found]])
            terms = np.concatenate([terms, self.n_unigrams + pos[found]])
        return _count_matrix(owner, terms, (len(review_idx), self.n_terms))

    @property
    def review_df(self):
        """Number of training reviews that contain each term (label-free statistic of the review language)."""
        if self._review_df is None:
            counts = self.review_counts(np.arange(5 * self.corpus.n_train))
            self._review_df = np.bincount(counts.indices, minlength=self.n_terms).astype(np.float64)
        return self._review_df


def term_space(corpus, cfg, keep=4):
    """TermSpace of a configuration; the last few are kept in memory because tuning reuses them."""
    key = (cfg['norm'], cfg['stop'], cfg['ngram'], cfg['bi_min_df'] if cfg['ngram'] == 2 else 0)
    if key not in corpus.spaces:
        corpus.spaces[key] = TermSpace(corpus, *key)
        while len(corpus.spaces) > keep:
            corpus.spaces.popitem(last=False)
    corpus.spaces.move_to_end(key)
    return corpus.spaces[key]


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------
def top_k(scores, k):
    """Per query: the k best product rows by decreasing score, ties broken by the smaller product row."""
    n, n_products = scores.shape
    kth = np.partition(scores, n_products - k, axis=1)[:, n_products - k]  # k-th largest score per query
    ranks, values = np.empty((n, k), np.int32), np.empty((n, k), np.float32)
    for i in range(n):
        candidates = np.flatnonzero(scores[i] >= kth[i])                   # ascending rows, boundary ties included
        order = candidates[np.argsort(-scores[i, candidates], kind='stable')[:k]]
        ranks[i], values[i] = order, scores[i, order]
    return ranks, values


class SparseIndex:
    """BM25 weights of one configuration: products once (self.weights), queries on demand."""

    def __init__(self, corpus, cfg):
        self.corpus, self.cfg = corpus, dict(BASELINE, **cfg)
        self.space = term_space(corpus, self.cfg)
        self.weights = self._product_weights()  # CSR, terms x products

    def _product_weights(self):
        cfg, space, n_products = self.cfg, self.space, self.corpus.n_products
        boosts = {f: cfg[f'w_{f}'] for f in PRODUCT_FIELDS if cfg[f'w_{f}'] > 0}
        k1, delta = cfg['k1'], cfg['delta']

        def scaled(matrix, length, b):
            """Divide every row by its length normalisation 1 - b + b * len / avg_len."""
            norm = 1 - b + b * length / length.mean()
            out = matrix.copy()
            out.data /= np.repeat(norm, np.diff(out.indptr))
            return out

        def saturate(matrix):
            x = matrix.data
            if cfg['variant'] == 'okapi':
                matrix.data = (k1 + 1) * x / (x + k1)
            elif cfg['variant'] == 'plus':   # BM25+: lower bound delta for every matching term
                matrix.data = (k1 + 1) * x / (x + k1) + delta
            else:                            # BM25L: shifted normalised tf
                matrix.data = (k1 + 1) * (x + delta) / (x + delta + k1)
            return matrix

        if cfg['field_norm'] == 'doc':    # fields concatenated (boost = token repeats), one length per product
            tf = sum(w * space.counts[f] for f, w in boosts.items()).tocsr()
            tf = saturate(scaled(tf, sum(w * space.lengths[f] for f, w in boosts.items()), cfg['b']))
        elif cfg['field_norm'] == 'field':  # BM25F: per-field length normalisation, one saturation
            tf = saturate(sum(w * scaled(space.counts[f], space.lengths[f], cfg.get(f'b_{f}', cfg['b']))
                              for f, w in boosts.items()).tocsr())
        else:                             # sum: every field is saturated on its own, then the fields are added
            tf = sum(w * saturate(scaled(space.counts[f], space.lengths[f], cfg.get(f'b_{f}', cfg['b'])))
                     for f, w in boosts.items()).tocsr()
        tf.sum_duplicates()

        df = np.bincount(tf.indices, minlength=space.n_terms)
        valid = (df >= max(1, cfg['min_df'])) & (df <= cfg['max_df'] * n_products)
        ratio = (n_products - df + 0.5) / (df + 0.5)
        if cfg['idf'] == 'robertson':
            idf = np.log(ratio)
            idf[idf < 0] = 0.25 * idf[valid].mean()  # very frequent terms: small positive weight (rank_bm25 rule)
        else:
            idf = np.log1p(ratio)
        idf = np.where(valid, np.maximum(idf, 0.0) ** cfg['idf_pow'], 0.0)
        tf.data *= idf[tf.indices]
        tf.eliminate_zeros()
        return tf.T.tocsr()

    def query_weights(self, rows):
        """Queries x terms weight matrix (CSR) for global query rows (train queries first, then test)."""
        rows = np.asarray(rows)
        return self.view_weights(rows, np.tile(np.arange(5), (len(rows), 1)))

    def view_weights(self, rows, keep):
        """Like query_weights, but query i only uses the reviews keep[i] (positions 0..4) of instance rows[i].

        keep is an int array [n, m]; m = 5 with keep = 0..4 reproduces query_weights exactly."""
        cfg, space, rows, keep = self.cfg, self.space, np.asarray(rows), np.asarray(keep)
        m = keep.shape[1]
        counts = space.review_counts((rows[:, None] * 5 + keep).ravel())
        owner = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr)) // m
        shape = (len(rows), space.n_terms)
        tf = _count_matrix(owner, counts.indices, shape)                        # reviews containing the term
        rf = tf.data.copy()
        tf = sp.csr_matrix((counts.data, (owner, counts.indices)), shape=shape)  # token occurrences
        tf.sum_duplicates()
        f = rf if cfg['q_unit'] == 'review' else tf.data
        if cfg['qtf'] == 'raw':
            weight = f.copy()
        elif cfg['qtf'] == 'binary':
            weight = np.ones_like(f)
        elif cfg['qtf'] == 'log':
            weight = 1 + np.log(f)
        else:
            weight = (cfg['k3'] + 1) * f / (cfg['k3'] + f)
        if cfg['ngram'] == 2:
            weight[tf.indices >= space.n_unigrams] *= cfg['bi_weight']
        if cfg['qidf']:
            # Review-side idf from the training reviews; a training query's own five reviews are left out so
            # that training and test queries are weighted in exactly the same way.
            own = np.repeat(rows < self.corpus.n_train, np.diff(tf.indptr))
            n = 5 * self.corpus.n_train - m * own
            df = space.review_df[tf.indices] - own * rf
            weight *= (np.log1p((n - df + 0.5) / (df + 0.5)) / np.log(10 * self.corpus.n_train + 2)) ** cfg['qidf']
        weight[np.diff(self.weights.indptr)[tf.indices] == 0] = 0.0  # terms without any product
        tf.data = weight
        tf.eliminate_zeros()
        return tf

    def scorer(self, rows):
        return Scorer(self.weights, self.query_weights(rows), self.cfg)


class Scorer:
    """Frozen retriever: product weights (terms x products) and the weights of a fixed list of queries."""

    def __init__(self, weights, queries, cfg):
        self.weights, self.queries, self.cfg = weights, queries, cfg
        self.n_queries, self.n_products = queries.shape[0], weights.shape[1]

    def dense(self, start):
        """float32 scores [<= BATCH, n_products] of the queries start .. start + BATCH - 1."""
        return (self.queries[start:start + BATCH] @ self.weights).toarray().astype(np.float32)

    def _batches(self, work):
        with ThreadPoolExecutor(THREADS) as pool:
            return list(pool.map(work, range(0, self.n_queries, BATCH)))

    def search(self, k=TOP_K, exclude=None):
        """(ranks int32 [n, k], scores float32 [n, k]); exclude = product rows removed from the pool."""
        def work(start):
            scores = self.dense(start)
            if exclude is not None:
                scores[:, exclude] = -np.inf
            return top_k(scores, k)
        parts = self._batches(work)
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def score(self, cands):
        """float32 [n, C]: score of candidate product row cands[i, j] for query i."""
        cands = np.asarray(cands, dtype=np.int64)
        assert cands.ndim == 2 and len(cands) == self.n_queries, 'one row of candidates per query'
        assert cands.min() >= 0 and cands.max() < self.n_products, 'candidates must be product rows'
        parts = self._batches(lambda s: np.take_along_axis(self.dense(s), cands[s:s + BATCH], axis=1))
        return np.concatenate(parts)


# ---------------------------------------------------------------------------
# Dev-split tuning (coordinate-wise) - never touches the validation split
# ---------------------------------------------------------------------------
SEARCH = (  # (keys, candidate values), visited in this order; every list contains the baseline value
    ('qidf', (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)),
    ('idf_pow', (0.0, 0.5, 1.0, 1.5)),
    ('qtf,k3', (('raw', 0.0), ('binary', 0.0), ('log', 0.0), ('sat', 1.0), ('sat', 2.0), ('sat', 5.0),
                ('sat', 10.0), ('sat', 20.0))),
    ('q_unit', ('token', 'review')),
    ('norm', ('none', 's', 'step1', 'porter')),
    ('stop', ('sklearn', 'small', 'none')),
    ('ngram,bi_weight', ((1, 1.0), (2, 0.15), (2, 0.25), (2, 0.35), (2, 0.5), (2, 0.75), (2, 1.0))),
    ('bi_min_df', (1, 2, 3, 5)),
    ('k1', (0.9, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)),
    ('b', (0.5, 0.6, 0.75, 0.85, 0.9, 0.95, 1.0)),
    ('w_title', (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)),
    ('w_store', (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)),
    ('w_features', (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)),
    ('w_description', (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)),
    ('field_norm', ('doc', 'field', 'sum')),
    ('variant,delta', (('okapi', 0.0), ('plus', 0.25), ('plus', 0.5), ('plus', 1.0), ('l', 0.25), ('l', 0.5),
                       ('l', 1.0))),
    ('idf', ('robertson', 'lucene')),
    ('min_df', (1, 2, 3)),
    ('max_df', (1.0, 0.5, 0.2, 0.1, 0.05)),
)
NEAR_TIE = 0.005  # Recall@10 differences up to 5 dev queries are decided by Recall@100 + Recall@200


def evaluate(corpus, cfg, rows, gold, exclude=None):
    """Recall@k of one configuration on the training instances rows (gold = product row per instance)."""
    ranks, _ = SparseIndex(corpus, cfg).scorer(rows).search(exclude=exclude)
    return recall_table(ranks, gold[rows])


def tune(passes=3):
    """Coordinate-wise search on the 1,000 dev queries, starting from the baseline configuration.

    Selection per coordinate: best dev Recall@10; values within NEAR_TIE of it are ranked by
    Recall@100 + Recall@200.  Every trial is logged to outputs/exp/bm25/tuning.jsonl; the result of the
    last pass is the CHOSEN configuration above (later moves stay within the noise of 1,000 queries).
    """
    corpus = Corpus()
    catalog, train, _ = load_data()
    dev, gold = splits(len(train))[1], gold_rows(catalog, train)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, seen = dict(BASELINE), {}
    with open(OUT / 'tuning.jsonl', 'w') as log:
        def run(trial, label):
            key = json.dumps(trial, sort_keys=True)
            if key not in seen:
                seen[key] = evaluate(corpus, trial, dev, gold)
                record = {'trial': len(seen), 'change': label, 'config': trial, 'dev': seen[key]}
                log.write(json.dumps(record) + '\n')
                log.flush()
                shown = {k: seen[key][k] for k in ('R@1', 'R@10', 'R@100', 'R@200')}
                print(f'{len(seen):4d} {label:<34} {fmt(shown)}', flush=True)
            return seen[key]

        run(cfg, 'baseline')
        for sweep in range(passes):
            before = dict(cfg)
            for keys, values in SEARCH:
                keys = keys.split(',')
                if keys == ['bi_min_df'] and cfg['ngram'] == 1:
                    continue
                trials = [dict(zip(keys, value if len(keys) > 1 else (value,))) for value in values]
                metrics = [run(dict(cfg, **t), f'pass {sweep + 1}: {json.dumps(t)}') for t in trials]
                best = max(m['R@10'] for m in metrics)
                near = [i for i, m in enumerate(metrics) if m['R@10'] >= best - NEAR_TIE]
                pick = max(near, key=lambda i: (metrics[i]['R@100'] + metrics[i]['R@200'], metrics[i]['R@10'], -i))
                cfg.update(trials[pick])
            print(f'pass {sweep + 1} done: {json.dumps(cfg)}', flush=True)
            if cfg == before:
                break
    final = run(cfg, 'chosen')
    with open(OUT / 'tuned_config.json', 'w') as file:
        json.dump({'config': cfg, 'dev': final, 'trials': len(seen)}, file, indent=2)
    print('chosen', json.dumps(cfg), '\ndev', fmt(final))
    return cfg


# ---------------------------------------------------------------------------
# Artifacts of the chosen configuration and the public API
# ---------------------------------------------------------------------------
_INDEX = None  # Scorer of the chosen configuration, loaded once per process


def _save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _pack(name, matrix):
    return {f'{name}_data': matrix.data, f'{name}_indices': matrix.indices, f'{name}_indptr': matrix.indptr,
            f'{name}_shape': np.asarray(matrix.shape)}


def _unpack(z, name):
    parts = (z[f'{name}_data'], z[f'{name}_indices'], z[f'{name}_indptr'])
    return sp.csr_matrix(parts, shape=tuple(z[f'{name}_shape']))


def build_index(corpus=None):
    """Build the chosen index for all queries (train rows first, then test rows) and cache it on disk."""
    global _INDEX
    corpus = corpus or Corpus()
    _INDEX = SparseIndex(corpus, CHOSEN).scorer(np.arange(corpus.n_queries))
    _save_npz(OUT / 'index.npz', config=np.asarray(json.dumps(CHOSEN, sort_keys=True)),
              **_pack('weights', _INDEX.weights), **_pack('queries', _INDEX.queries))
    return _INDEX


def load_index():
    """Scorer of the chosen configuration for all queries in global-row order; built on first use."""
    global _INDEX
    if _INDEX is None and (OUT / 'index.npz').exists():
        with np.load(OUT / 'index.npz') as z:
            if json.loads(str(z['config'])) == CHOSEN:
                _INDEX = Scorer(_unpack(z, 'weights'), _unpack(z, 'queries'), dict(CHOSEN))
    return _INDEX if _INDEX is not None else build_index()


def score_candidates(cands, rows=None):
    """BM25 scores (float32 [n, C]) of arbitrary candidate product rows.

    cands: int array [n, C]; cands[i] are the candidates of global query row rows[i].  Without rows, cands
    must cover all queries in global-row order (train rows 0..19999, then the test rows).
    """
    index = load_index()
    if rows is not None:
        index = Scorer(index.weights, index.queries[np.asarray(rows)], index.cfg)
    return index.score(cands)


_SPARSE = None  # SparseIndex of the chosen configuration (review-subset queries need the term space)


def view_scorer(rows, keep):
    """Scorer for queries made of a subset of the reviews: query i = reviews keep[i] of instance rows[i]."""
    global _SPARSE
    if _SPARSE is None:
        _SPARSE = SparseIndex(Corpus(), CHOSEN)
    return Scorer(_SPARSE.weights, _SPARSE.view_weights(rows, keep), _SPARSE.cfg)


def main():
    start = time.time()
    corpus = Corpus()
    catalog, train, _ = load_data()
    fit, dev, val = splits(len(train))
    gold = gold_rows(catalog, train)
    index = build_index(corpus)
    print(f'index: {index.weights.shape[0]:,} terms, {index.weights.nnz:,} postings, '
          f'{index.n_queries:,} queries, {index.queries.nnz / index.n_queries:.0f} terms per query', flush=True)

    ranks, scores = index.search()
    _save_npz(OUT / 'top200.npz', ranks=ranks, scores=scores)
    report = {'config': CHOSEN, 'terms': int(index.weights.shape[0]), 'postings': int(index.weights.nnz),
              'dev': recall_table(ranks[dev], gold[dev]), 'val': recall_table(ranks[val], gold[val]),
              'fit': recall_table(ranks[fit], gold[fit]), 'excluding_other_gold': {}, 'baseline': {}}
    # Diagnostic: remove the products that are gold for the other labelled instances from the pool.
    for name, rows, others in (('dev', dev, np.concatenate([fit, val])), ('val', val, np.concatenate([fit, dev]))):
        subset = Scorer(index.weights, index.queries[rows], index.cfg)
        report['excluding_other_gold'][name] = recall_table(subset.search(exclude=gold[others])[0], gold[rows])
        report['baseline'][name] = evaluate(corpus, BASELINE, rows, gold)  # bm25_baseline.py, re-implemented
    report['seconds'] = round(time.time() - start, 1)
    with open(OUT / 'config.json', 'w') as file:
        json.dump(report, file, indent=2)
    for name in ('dev', 'val'):
        print(f'{name} chosen         ' + fmt(report[name]))
        print(f'{name} other gold out ' + fmt(report['excluding_other_gold'][name]))
        print(f'{name} baseline       ' + fmt(report['baseline'][name]))
    print(f'wrote {OUT / "top200.npz"} {ranks.shape} and {OUT / "config.json"} in {report["seconds"]:.0f}s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--tune', action='store_true', help='coordinate-wise search on the dev split')
    if parser.parse_args().tune:
        tune()
    else:
        main()
