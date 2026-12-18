"""Stage 3: combine the reranker with the first-stage scores, write the Kaggle file and pseudo-labels.

final = mean cross-encoder logit + beta * z_dense + gamma * z_bm25 + delta * twin bonus     (top-K candidates;
the twin bonus is the date-adjusted one computed by first_stage.py)
Candidates below the reranked depth keep their first-stage order behind the reranked ones.

Protocol `dev`: (beta, gamma, delta) are tuned on the simulated mixture
    prior * Recall@10(seen3) + (1 - prior) * Recall@10(dev3)
and confirmed on dev5 / val5 (5-review queries of unseen products).
Protocol `all` (final models trained on every label): the weights are reused from a dev run (--weights).

--pseudo P writes pseudo-labels for self-training: unlabelled queries (test, and dev / val in the dev
protocol, which are processed exactly like test queries) whose top-1 probability is at least the
threshold that reaches precision P on the held-out queries.

Prints ids, counts and scores only.
"""
import argparse
import json

import numpy as np

import matchlib as M


def softmax(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cands', required=True, help='first_stage.py run')
    p.add_argument('--ce', required=True, help='comma list of crossenc.py runs scored on those candidates')
    p.add_argument('--name', required=True)
    p.add_argument('--protocol', default='dev', choices=['dev', 'all'])
    p.add_argument('--prior', type=float, default=0.45)
    p.add_argument('--weights', default=None, help='final_fuse run whose weights are reused')
    p.add_argument('--pseudo', type=float, default=0.0, help='target precision of the pseudo-labels (0 = none)')
    p.add_argument('--pseudo-min', type=float, default=None, help='fixed probability threshold instead')
    args = p.parse_args()

    catalog, train, test = M.load_data()
    item_ids = [c['item_id'] for c in catalog]
    n_train = len(train)
    gold = M.gold_rows(catalog, train)
    out = M.EXP / args.name
    out.mkdir(parents=True, exist_ok=True)
    runs = args.ce.split(',')
    names = ['dev5', 'val5', 'seen3', 'dev3', 'test'] if args.protocol == 'dev' else ['test']

    def load_scores(run, name):
        """Scores of one set, merged over shards and aligned with the query order of the candidate file."""
        files = sorted((M.EXP / run).glob(f'scores_{name}*.npz'))
        assert files, f'{run} has no scores for {name}'
        picks, cands, scores = [], [], []
        for file in files:
            with np.load(file) as z:
                picks.append(z['picks'])
                cands.append(z['cands'])
                scores.append(z['scores'])
        picks = np.concatenate(picks)
        order = np.argsort(picks, kind='stable')
        return picks[order], np.concatenate(cands)[order], np.concatenate(scores)[order]

    data = {}
    for name in names:
        with np.load(M.EXP / args.cands / f'cands_{name}.npz') as z:
            f = {key: z[key] for key in z.files}
        ce, depth = 0.0, None
        try:
            for run in runs:
                picks, cands, scores = load_scores(run, name)
                assert len(picks) == len(f['rows']) and (picks == np.arange(len(picks))).all(), f'{run}/{name}: incomplete scores'
                depth = scores.shape[1] if depth is None else min(depth, scores.shape[1])
                assert (cands[:, :depth] == f['ranks'][:, :depth]).all(), f'{run}/{name} was scored on other candidates'
                ce = ce + scores / len(runs)
        except AssertionError as error:
            if name == 'test':
                raise
            print('skipping', name, '-', error, flush=True)
            continue
        data[name] = {'rows': f['rows'], 'ranks': f['ranks'].astype(np.int64), 'ce': ce[:, :depth], 'depth': depth,
                      'zd': f['zd'][:, :depth], 'zb': f['zb'][:, :depth], 'bonus': f['bonus'][:, :depth]}

    def final_score(d, beta, gamma, delta):
        return d['ce'] + beta * d['zd'] + gamma * d['zb'] + delta * d['bonus']

    def rank(d, score):
        order = np.argsort(-score, axis=1, kind='stable')
        head = np.take_along_axis(d['ranks'][:, :d['depth']], order, axis=1)
        return np.concatenate([head, d['ranks'][:, d['depth']:]], axis=1), order

    def recall(name, score, ks=(1, 5, 10, 20)):
        d = data[name]
        return M.recall_table(rank(d, score)[0], gold[d['rows']], ks=ks)

    report = {'args': vars(args)}
    if args.weights:
        prior = json.loads((M.EXP / args.weights / 'report.json').read_text())
        beta, gamma, delta = prior['beta'], prior['gamma'], prior['delta']
    else:
        assert args.protocol == 'dev', '--protocol all needs --weights'
        grid = {}
        for b in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            for g in (0.0, 0.25, 0.5, 1.0):
                for dl in (0.0, 1.0, 2.0, 4.0, 8.0):
                    seen = recall('seen3', final_score(data['seen3'], b, g, dl))['R@10']
                    unseen = recall('dev3', final_score(data['dev3'], b, g, dl))['R@10']
                    grid[(b, g, dl)] = {'seen3': seen, 'dev3': unseen, 'mix': args.prior * seen + (1 - args.prior) * unseen}
        beta, gamma, delta = max(grid, key=lambda key: grid[key]['mix'])
        report['grid_top'] = [{'beta': b, 'gamma': g, 'delta': dl, **m}
                              for (b, g, dl), m in sorted(grid.items(), key=lambda item: -item[1]['mix'])[:10]]
        for row in report['grid_top'][:5]:
            print(row, flush=True)
        print('ce only:', grid[(0.0, 0.0, 0.0)], flush=True)
    report.update(beta=beta, gamma=gamma, delta=delta)
    print('weights: beta', beta, 'gamma', gamma, 'delta', delta, flush=True)

    held_conf, held_ok = [], []
    for name, d in data.items():
        score = final_score(d, beta, gamma, delta)
        ranked, order = rank(d, score)
        prob = np.take_along_axis(softmax(score), order, axis=1)
        np.savez(out / f'final_{name}.npz', rows=d['rows'], ranks=ranked.astype(np.int32), prob=prob.astype(np.float32))
        if name == 'test':
            path = M.write_submission(out / f'{M.STUDENT_ID}_final.csv', test, ranked[:, :10], item_ids)
            print('wrote', path, flush=True)
            continue
        ks = (1, 5, 10, 20)
        report[name] = {'first_stage': M.recall_table(d['ranks'], gold[d['rows']], ks=ks),
                        'ce_only': recall(name, d['ce']), 'final': M.recall_table(ranked, gold[d['rows']], ks=ks)}
        for kind, m in report[name].items():
            print(f'{name:6s} {kind:11s}', M.fmt(m), flush=True)
        if name in ('dev5', 'val5'):   # processed exactly like test queries: honest precision of the pseudo-labels
            held_conf.append(prob[:, 0])
            held_ok.append(ranked[:, 0] == gold[d['rows']])
    if 'seen3' in report and 'dev3' in report:
        report['mix3'] = args.prior * report['seen3']['final']['R@10'] + (1 - args.prior) * report['dev3']['final']['R@10']
        print('mix3', round(report['mix3'], 4), flush=True)

    if args.pseudo or args.pseudo_min is not None:
        threshold = args.pseudo_min
        if held_conf:
            conf, ok = np.concatenate(held_conf), np.concatenate(held_ok)
            table = []
            for theta in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99):
                keep = conf >= theta
                table.append({'threshold': theta, 'coverage': float(keep.mean()),
                              'precision': float(ok[keep].mean()) if keep.any() else 1.0})
                print(table[-1], flush=True)
                if threshold is None and table[-1]['precision'] >= args.pseudo:
                    threshold = theta
            report['pseudo_table'] = table
        assert threshold is not None, 'no threshold reaches the requested precision; use --pseudo-min'
        q, item, cands = [], [], []
        for name in ('test', 'dev5', 'val5'):
            if name not in data:
                continue
            with np.load(out / f'final_{name}.npz') as z:
                keep = z['prob'][:, 0] >= threshold
                q.append(z['rows'][keep])
                item.append(z['ranks'][keep, 0])
                cands.append(z['ranks'][keep])
        q, item, cands = np.concatenate(q), np.concatenate(item).astype(np.int64), np.concatenate(cands)
        seen_product = np.zeros(len(catalog), dtype=bool)
        seen_product[gold] = True
        np.savez(out / 'pseudo.npz', query=q, item=item, cands=cands)
        report['pseudo'] = {'threshold': threshold, 'pairs': int(len(q)), 'test_pairs': int((q >= n_train).sum()),
                            'share_training_products': float(seen_product[item].mean()),
                            'distinct_items': int(len(np.unique(item)))}
        print('pseudo-labels:', report['pseudo'], flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
