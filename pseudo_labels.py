"""Self-training step: turn confident test predictions into extra training pairs (pseudo-labels).

Input is the output of `fuse.py` run under the selection protocol, where dev and validation queries
went through exactly the same procedure as the test queries. Their labels give an honest estimate of
the precision of the pseudo-labels at each confidence threshold.
"""
import argparse
import json

import numpy as np

import matchlib as M


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--fuse', help='fuse.py run with final.npz (dev, val and test rows)')
    src.add_argument('--cands', help='build_candidates.py run (cands.npz): confidence = fused score margin top1 - top2; '
                                     'precision is estimated on dev + val only (the teacher was trained on fit)')
    p.add_argument('--name', required=True)
    p.add_argument('--precision', type=float, default=0.95, help='target precision estimated on dev+val')
    p.add_argument('--threshold', type=float, default=None, help='fixed confidence threshold instead of --precision')
    args = p.parse_args()

    catalog, train, test = M.load_data()
    n_train = len(train)
    gold = M.gold_rows(catalog, train)
    if args.fuse:
        with np.load(M.EXP / args.fuse / 'final.npz') as z:
            rows, top1, conf = z['rows'], z['ranks'][:, 0].astype(np.int64), z['prob'][:, 0]
        grid = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)
    else:
        _, dev, val = M.splits(n_train)
        rows = np.concatenate([dev, val, np.arange(n_train, n_train + len(test))])
        with np.load(M.EXP / args.cands / 'cands.npz') as z:
            ranks, fused = z['ranks'][rows], z['fused'][rows].astype(np.float64)
        order = np.argsort(-fused, axis=1, kind='stable')[:, :2]
        top2 = np.take_along_axis(fused, order, 1)
        top1, conf = np.take_along_axis(ranks, order[:, :1], 1)[:, 0].astype(np.int64), top2[:, 0] - top2[:, 1]
        held = conf[:len(dev) + len(val)]
        grid = tuple(float(np.round(np.quantile(held, 1 - c), 3)) for c in (0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05))
    labelled = rows < n_train
    correct = top1[labelled] == gold[rows[labelled]]
    report = {'source': args.fuse or args.cands, 'grid': []}
    chosen = args.threshold
    for theta in grid:
        keep = conf[labelled] >= theta
        precision = float(correct[keep].mean()) if keep.any() else 1.0
        entry = {'threshold': theta, 'held_out_coverage': float(keep.mean()), 'held_out_precision': precision,
                 'test_coverage': float((conf[~labelled] >= theta).mean())}
        report['grid'].append(entry)
        print(json.dumps(entry), flush=True)
        if chosen is None and precision >= args.precision:
            chosen = theta
    assert chosen is not None, 'no threshold reaches the requested precision'
    is_test = ~labelled
    keep = is_test & (conf >= chosen)
    # Training products are NOT excluded: about half of the test queries target a training product.
    # one product per query: if two test queries claim the same product keep the more confident one
    order = np.argsort(-conf[keep], kind='stable')
    q, d = rows[keep][order], top1[keep][order]
    _, first = np.unique(d, return_index=True)
    first.sort()
    report['dropped_duplicate_products'] = int(len(q) - len(first))
    q, d = q[first], d[first]
    out = M.EXP / args.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'pseudo.npz', query=q, item=d)
    report.update(threshold=chosen, pairs=int(len(q)), test_queries=int(is_test.sum()))
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(f'threshold {chosen}: {len(q)} pseudo-labelled test queries of {int(is_test.sum())} -> {out / "pseudo.npz"}')


if __name__ == '__main__':
    main()
