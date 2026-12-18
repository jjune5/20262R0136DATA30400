"""Label-free facts about the released data. Prints counts and ratios only (never review text).

Checks that drive the design of the pipeline:
  * field coverage of the catalog,
  * length of reviews / review sets,
  * exact duplicate reviews inside and across the training and test files,
  * how review timestamps of one instance are spread (a product has a life span).
"""
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np

import matchlib as M


def digest(text):
    return hashlib.blake2b(' '.join(text.lower().split()).encode('utf-8'), digest_size=8).digest()


def main():
    catalog, train, test = M.load_data()
    report = {}

    # ----- catalog
    empty = {f: sum(1 for p in catalog if not str(p[f]).strip()) for f in M.PRODUCT_FIELDS}
    chars = {f: float(np.mean([len(str(p[f])) for p in catalog])) for f in M.PRODUCT_FIELDS}
    report['catalog'] = {'products': len(catalog), 'empty_fields': empty, 'mean_chars': chars,
                         'only_title': sum(1 for p in catalog if not (str(p['features']).strip() or str(p['description']).strip()))}

    # ----- reviews
    for name, data in (('train', train), ('test', test)):
        n_rev = Counter(len(q['reviews']) for q in data)
        words = np.asarray([len(r['text'].split()) for q in data for r in q['reviews']])
        set_words = words.reshape(len(data), -1).sum(1) if len(n_rev) == 1 else None
        ratings = Counter(r['rating'] for q in data for r in q['reviews'])
        ts = np.asarray([[r['timestamp'] for r in q['reviews']] for q in data], dtype=np.float64) / 1000 / 86400 / 365.25 + 1970
        report[name] = {
            'instances': len(data), 'reviews_per_instance': dict(n_rev),
            'review_words': {'mean': float(words.mean()), 'median': float(np.median(words)),
                             'p90': float(np.percentile(words, 90)), 'p99': float(np.percentile(words, 99)),
                             'le_5_words': float((words <= 5).mean())},
            'set_words': None if set_words is None else {'mean': float(set_words.mean()), 'median': float(np.median(set_words)),
                                                         'p90': float(np.percentile(set_words, 90))},
            'rating_share': {str(k): round(v / words.size, 4) for k, v in sorted(ratings.items())},
            'verified_share': float(np.mean([r['verified_purchase'] for q in data for r in q['reviews']])),
            'year': {'min': float(ts.min()), 'median': float(np.median(ts)), 'max': float(ts.max())},
            'span_years_within_instance': {'median': float(np.median(ts.max(1) - ts.min(1))),
                                           'p90': float(np.percentile(ts.max(1) - ts.min(1), 90))},
        }

    # ----- exact duplicates (normalised text hash); "long" = at least 15 words
    owners = defaultdict(set)   # hash -> {(split, instance)}
    long_hash = set()
    for split, data in (('train', train), ('test', test)):
        for i, q in enumerate(data):
            for r in q['reviews']:
                h = digest(r['text'])
                owners[h].add((split, i))
                if len(r['text'].split()) >= 15:
                    long_hash.add(h)
    shared = {h: o for h, o in owners.items() if len(o) > 1}
    cross = {h: o for h, o in shared.items() if {s for s, _ in o} == {'train', 'test'}}
    cross_long = {h: o for h, o in cross.items() if h in long_hash}
    test_linked = {i for o in cross_long.values() for s, i in o if s == 'test'}
    within_train_long = sum(1 for h, o in shared.items() if h in long_hash and sum(1 for s, _ in o if s == 'train') > 1)
    within_test_long = sum(1 for h, o in shared.items() if h in long_hash and sum(1 for s, _ in o if s == 'test') > 1)
    report['duplicates'] = {
        'distinct_review_hashes': len(owners), 'total_reviews': 5 * (len(train) + len(test)),
        'hashes_in_more_than_one_instance': len(shared),
        'hashes_shared_train_and_test': len(cross),
        'long_hashes_shared_train_and_test': len(cross_long),
        'test_instances_sharing_a_long_review_with_train': len(test_linked),
        'long_hashes_in_two_train_instances': within_train_long,
        'long_hashes_in_two_test_instances': within_test_long,
    }
    # ----- distinct products
    report['train_distinct_products'] = len({q['item_id'] for q in train})
    report['categories'] = {'distinct_paths_in_train': len({q['category_path'] for q in train}),
                            'top_level': len({q['category_path'].split(' > ')[0] for q in train}),
                            'median_instances_per_leaf': float(np.median(list(Counter(q['category_path'] for q in train).values())))}
    print(json.dumps(report, indent=1))
    out = M.EXP / 'diagnostics'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'data_facts.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
