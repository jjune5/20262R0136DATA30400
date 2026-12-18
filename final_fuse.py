"""Final ranking: reranker scores combined with the first-stage features of the top-K candidates.

final = mean cross-encoder logit of the --ce runs + beta * z_dense + gamma * z_bm25 + delta * twin bonus
        + category prior                                                  (first K candidates of first_stage.py;
the twin bonus and the prior are the ones of first_stage.py in first-stage score units)
Test set only (--excl T,lambda): final += lambda * log-softmax over the test queries of the final score of a
product. Every product is the answer of at most one test query, so a candidate that another test query
claims more strongly is moved down (transductive, as in first_stage.py).
Candidates below the reranked depth keep their first-stage order behind the reranked ones.

Protocol `dev`: (beta, gamma, delta) are tuned on the simulated mixture
    prior * Recall@10(tune half of seen3) + (1 - prior) * Recall@10(dev3)
and confirmed on sets no selection has seen: the other half of seen3, val3, and dev5 / val5. Held-out queries
are weighted so that their category mix is the one of the test set (matchlib.test_mix_weights).
Protocol `all` (final models trained on every label): the weights come from a dev run (--weights) and the
Kaggle file is written.

Prints ids, counts and scores only.
"""
import argparse
import json

import numpy as np

import matchlib as M


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cands', required=True, help='first_stage.py run')
    p.add_argument('--ce', required=True, help='comma list of crossenc.py score runs on those candidates (averaged)')
    p.add_argument('--name', required=True)
    p.add_argument('--protocol', default='dev', choices=['dev', 'all'])
    p.add_argument('--prior', type=float, default=0.45, help='assumed share of seen-product queries in the test set')
    p.add_argument('--weights', default=None, help='final_fuse run whose beta / gamma / delta are reused')
    p.add_argument('--excl', default=None, help='T,lambda of the one-to-one term over the test queries')
    p.add_argument('--depth', type=int, default=0, help='rerank only the first N candidates (0 = every scored one)')
    args = p.parse_args()
    assert args.protocol == 'dev' or args.weights, '--protocol all needs --weights'

    catalog, train, test = M.load_data()
    item_ids = [c['item_id'] for c in catalog]
    n_train = len(train)
    gold = M.gold_rows(catalog, train)
    out = M.EXP / args.name
    out.mkdir(parents=True, exist_ok=True)
    runs = args.ce.split(',')
    P = M.Protocol(n_train, args.protocol)
    names = ['dev5', 'val5', 'seen3', 'dev3', 'val3'] if args.protocol == 'dev' else ['test']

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
            f = {key: z[key] for key in ('rows', 'ranks', 'zd', 'zb', 'bonus', 'prior')}
        per_run, depth = [], None
        for run in runs:
            picks, cands, scores = load_scores(run, name)
            assert len(picks) == len(f['rows']) and (picks == np.arange(len(picks))).all(), f'{run}/{name}: incomplete scores'
            width = min(scores.shape[1], args.depth) if args.depth else scores.shape[1]
            depth = width if depth is None else min(depth, width)
            assert (cands[:, :depth] == f['ranks'][:, :depth]).all(), f'{run}/{name} was scored on other candidates'
            per_run.append(scores)
        ce = sum(scores[:, :depth] * (1.0 / len(runs)) for scores in per_run)
        data[name] = {'rows': f['rows'], 'ranks': f['ranks'].astype(np.int64), 'ce': ce, 'depth': depth,
                      'zd': f['zd'][:, :depth], 'zb': f['zb'][:, :depth], 'bonus': f['bonus'][:, :depth],
                      'prior': f['prior'][:, :depth]}

    def final_score(d, beta, gamma, delta):
        # the category prior is zero on the held-out sets
        return d['ce'] + beta * d['zd'] + gamma * d['zb'] + delta * d['bonus'] + d['prior']

    def rank(d, score):
        """Candidates in the order of `score` (reranked head) followed by the rest in first-stage order."""
        order = np.argsort(-score, axis=1, kind='stable')
        head = np.take_along_axis(d['ranks'][:, :d['depth']], order, axis=1)
        return np.concatenate([head, d['ranks'][:, d['depth']:]], axis=1)

    # held-out queries are weighted so that their category mix is the one of the test set (reweighting)
    mixw = M.test_mix_weights(train)

    def wr10(name, ranks, part=None):
        """Recall@10 of a set with the test category mix; `part` = positions of the queries to count."""
        part = slice(None) if part is None else part
        rows = data[name]['rows'][part]
        hit = (ranks[part][:, :10] == gold[rows][:, None]).any(1)
        return float((hit * mixw[rows]).sum() / mixw[rows].sum())

    report = {'args': vars(args)}
    if args.weights:
        earlier = json.loads((M.EXP / args.weights / 'report.json').read_text())
        beta, gamma, delta = earlier['beta'], earlier['gamma'], earlier['delta']
    else:
        grid = {}
        for b in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            for g in (0.0, 0.25, 0.5, 1.0):
                for dl in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                    seen = wr10('seen3', rank(data['seen3'], final_score(data['seen3'], b, g, dl)), part=P.seen_tune)
                    unseen = wr10('dev3', rank(data['dev3'], final_score(data['dev3'], b, g, dl)))
                    grid[(b, g, dl)] = {'seen3': seen, 'dev3': unseen, 'mix': args.prior * seen + (1 - args.prior) * unseen}
        beta, gamma, delta = max(grid, key=lambda key: grid[key]['mix'])
        report['grid_top'] = [{'beta': b, 'gamma': g, 'delta': dl, **m}
                              for (b, g, dl), m in sorted(grid.items(), key=lambda item: -item[1]['mix'])[:10]]
        for row in report['grid_top'][:5]:
            print(row, flush=True)
        print('ce only:', grid[(0.0, 0.0, 0.0)], flush=True)
    report.update(beta=beta, gamma=gamma, delta=delta, depth={name: int(d['depth']) for name, d in data.items()})
    print('weights: beta', beta, 'gamma', gamma, 'delta', delta, flush=True)

    final = {}
    for name, d in data.items():
        score = final_score(d, beta, gamma, delta)
        if args.excl and name == 'test':
            temp, lam = (float(x) for x in args.excl.split(','))
            head = d['ranks'][:, :d['depth']]
            score = score + lam * M.column_logp(head, score, np.ones(head.shape, dtype=bool), temp)
        final[name] = rank(d, score)
        np.savez(out / f'final_{name}.npz', rows=d['rows'], ranks=final[name].astype(np.int32),
                 score=-np.sort(-score, axis=1).astype(np.float32))
        if name == 'test':
            path = M.write_submission(out / f'{M.STUDENT_ID}_final.csv', test, final[name][:, :10], item_ids)
            print('wrote', path, flush=True)
            continue
        ks = (1, 5, 10, 20)
        report[name] = {'first_stage': M.recall_table(d['ranks'], gold[d['rows']], ks=ks),
                        'ce_only': M.recall_table(rank(d, d['ce']), gold[d['rows']], ks=ks),
                        'final': M.recall_table(final[name], gold[d['rows']], ks=ks)}
        for kind, m in report[name].items():
            print(f'{name:6s} {kind:11s}', M.fmt(m), flush=True)
    if args.protocol == 'dev':      # numbers no selection has seen: confirm half of seen3 and val3
        seen, unseen = data['seen3'], data['val3']
        kinds = {'first_stage': (seen['ranks'], unseen['ranks']),
                 'ce_only': (rank(seen, seen['ce']), rank(unseen, unseen['ce'])),
                 'final': (final['seen3'], final['val3'])}
        confirm = {}
        for kind, (ranks_s, ranks_u) in kinds.items():
            r_s = M.recall_table(ranks_s[P.seen_conf], gold[seen['rows']][P.seen_conf], ks=(10,))['R@10']
            r_u = report['val3'][kind]['R@10']
            confirm[kind] = {'seen3_confirm': r_s, 'val3': r_u, 'mix': args.prior * r_s + (1 - args.prior) * r_u,
                             'mix_weighted': args.prior * wr10('seen3', ranks_s, part=P.seen_conf)
                             + (1 - args.prior) * wr10('val3', ranks_u)}       # the same two sets with the test category mix
            print(f'CONFIRM {kind:11s}', ' '.join(f'{key} {value:.4f}' for key, value in confirm[kind].items()), flush=True)
        report['confirm'] = confirm
    (out / 'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
