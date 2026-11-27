"""Stage 3: combine reranker and first-stage scores, apply the link-consistency rules, write predictions.

final score = cross-encoder logit + beta * z_dense + gamma * z_bm25      (weights chosen on dev)

Two rules follow from the fact that every review group belongs to a distinct product:
1. a product already linked to a labelled instance is not a candidate for other queries (done when the
   candidates are built, and again here with `--final` so that all 20,000 training products are used);
2. two unlabelled queries cannot share a product. `--assign` turns each query's scores into a
   distribution over its candidates and repeatedly scales down products that are claimed by more than
   one query in total (a capacity-constrained Sinkhorn normalisation over all unlabelled queries).

Selection protocol: dev and validation queries are processed together with the test queries as if all
of them were unlabelled; their labels are only used to compute the metrics.

WARNING (checked 2026-11-26): the premise that test products are disjoint from training products is FALSE.
Among confident test predictions about half are training products, so removing training products
would delete the correct answer for roughly half of the test queries. Diagnostic use only.
Do not use `--final` or `--assign` for a submission.
"""
import argparse
import json

import numpy as np

import matchlib as M


def softmax_rows(scores, tau):
    x = scores / tau
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def assign(scores, cands, n_items, tau, lam, iters):
    """Row-stochastic claim matrix after capping the total claim on each product at one query."""
    p = softmax_rows(scores, tau)
    for _ in range(iters):
        load = np.bincount(cands.ravel(), weights=p.ravel(), minlength=n_items)
        p = p / np.maximum(1.0, load[cands]) ** lam
        p = p / p.sum(1, keepdims=True)
    return p


def rank_by(values, cands, k=None):
    order = np.argsort(-values, axis=1, kind='stable')
    ranked = np.take_along_axis(cands, order, axis=1)
    return ranked if k is None else ranked[:, :k]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cands', required=True, help='candidate run (build_candidates.py)')
    p.add_argument('--ce', required=True, help='comma list of reranker runs scored on those candidates')
    p.add_argument('--name', required=True)
    p.add_argument('--sets', default='dev,val,test')
    p.add_argument('--depth', type=int, default=None, help='use only the first N candidates')
    p.add_argument('--beta', type=float, default=None)
    p.add_argument('--gamma', type=float, default=None)
    p.add_argument('--assign', action='store_true')
    p.add_argument('--tau', type=float, default=None)
    p.add_argument('--lam', type=float, default=None)
    p.add_argument('--iters', type=int, default=None)
    p.add_argument('--final', action='store_true',
                   help='test queries only, every training product is known; reuse weights from --weights')
    p.add_argument('--weights', default=None, help='fuse run whose tuned weights are reused (required with --final)')
    p.add_argument('--csv', default=None, help='where to write the Kaggle file')
    args = p.parse_args()

    catalog, train, test = M.load_data()
    item_ids = [c['item_id'] for c in catalog]
    n_train, n_queries, n_items = len(train), len(train) + len(test), len(catalog)
    gold_all = np.concatenate([M.gold_rows(catalog, train), np.full(len(test), -1)])
    fit, dev, val = M.splits(n_train)
    sets = {'fit': fit, 'dev': dev, 'val': val, 'test': np.arange(n_train, n_queries)}
    out = M.EXP / args.name
    out.mkdir(parents=True, exist_ok=True)

    with np.load(M.EXP / args.cands / 'cands.npz') as z:
        first = {k: z[k] for k in ('ranks', 'zdense', 'zbm25')}
    names = ['test'] if args.final else [s for s in args.sets.split(',') if s]
    rows = np.concatenate([sets[s] for s in names])
    where = {s: np.arange(len(rows))[np.isin(rows, sets[s])] for s in names}
    runs = args.ce.split(',')
    ce, depth = 0.0, args.depth
    for run in runs:
        parts = [np.load(M.EXP / run / f'scores_{s}.npz') for s in names]
        assert all((part['rows'] == sets[s]).all() for part, s in zip(parts, names))
        scores = np.concatenate([part['scores'] for part in parts])
        scored = np.concatenate([part['cands'] for part in parts])
        depth = min(depth or scores.shape[1], scores.shape[1])
        assert (scored[:, :depth] == first['ranks'][rows, :depth]).all(), f'{run} was scored on other candidates'
        ce = ce + scores[:, :depth] / len(runs)
    cands = first['ranks'][rows, :depth].astype(np.int64)
    zd, zb = first['zdense'][rows, :depth], first['zbm25'][rows, :depth]
    gold = gold_all[rows]

    valid = np.ones(cands.shape, dtype=bool)
    if args.final:  # every training product is linked to a training instance, never to a test query
        linked = np.zeros(n_items, dtype=bool)
        linked[gold_all[:n_train]] = True
        valid = ~linked[cands]
        print('final mode: removed', int((~valid).sum()), 'candidates that are training products;',
              'min candidates left', int(valid.sum(1).min()), flush=True)

    def fused(beta, gamma):
        return np.where(valid, ce + beta * zd + gamma * zb, -np.inf)

    def metrics(values, name):
        idx = where[name]
        return M.recall_table(rank_by(values[idx], cands[idx]), gold[idx], ks=(1, 5, 10, 20, 50))

    report = {'args': vars(args), 'depth': depth}
    if args.final or args.weights:
        # reuse weights tuned on dev in an earlier run (needed when dev/val were training data for this first stage)
        assert args.weights, '--final needs --weights'
        prior = json.loads((M.EXP / args.weights / 'report.json').read_text())
        beta, gamma = prior['beta'], prior['gamma']
        tau, lam, iters = prior.get('tau'), prior.get('lam'), prior.get('iters')
    else:
        beta, gamma = args.beta, args.gamma
        if beta is None or gamma is None:
            grid = {}
            for b in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                for g in (0.0, 0.25, 0.5, 1.0):
                    grid[(b, g)] = metrics(fused(b, g), 'dev')
            score = lambda m: (m['R@10'], m['R@5'] + m['R@20'])
            beta, gamma = max(grid, key=lambda k: score(grid[k]))
            report['weight_grid'] = {f'{b},{g}': m for (b, g), m in grid.items()}
        tau, lam, iters = args.tau, args.lam, args.iters
    S = fused(beta, gamma)
    report.update(beta=beta, gamma=gamma)
    for name in names:
        if name != 'test':
            report[name] = {'first_stage': M.recall_table(cands[where[name]], gold[where[name]], ks=(1, 5, 10, 20, 50)),
                            'ce_only': metrics(np.where(valid, ce, -np.inf), name), 'fused': metrics(S, name)}
            for kind, m in report[name].items():
                print(f'{name:4s} {kind:11s}', M.fmt(m), flush=True)
    print('weights beta', beta, 'gamma', gamma, flush=True)

    final = S
    if args.assign:
        if not args.final and (tau is None or lam is None or iters is None):
            grid = {}
            for t in (0.5, 1.0, 2.0):
                for l in (0.5, 1.0):
                    for it in (1, 3, 10):
                        grid[(t, l, it)] = metrics(assign(S, cands, n_items, t, l, it), 'dev')
            score = lambda m: (m['R@10'], m['R@5'] + m['R@20'])
            tau, lam, iters = max(grid, key=lambda k: score(grid[k]))
            report['assign_grid'] = {f'{t},{l},{it}': m for (t, l, it), m in grid.items()}
        final = assign(S, cands, n_items, tau, lam, iters)
        report.update(tau=tau, lam=lam, iters=iters)
        print('assignment tau', tau, 'lam', lam, 'iters', iters, flush=True)
        for name in names:
            if name != 'test':
                report[name]['assigned'] = metrics(final, name)
                print(f'{name:4s} assigned   ', M.fmt(report[name]['assigned']), flush=True)

    order = np.argsort(-final, axis=1, kind='stable')
    ranked = np.take_along_axis(cands, order, axis=1)
    prob = np.take_along_axis(final if args.assign else softmax_rows(S, 1.0), order, axis=1)
    np.savez(out / 'final.npz', rows=rows, ranks=ranked[:, :50].astype(np.int32), prob=prob[:, :50].astype(np.float32))
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    if 'test' in names and args.csv:
        idx = where['test']
        path = M.write_submission(args.csv, test, ranked[idx, :10], item_ids)
        print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
