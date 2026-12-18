"""Stage 3: combine the reranker with the first-stage scores, write the Kaggle file and pseudo-labels.

final = mean cross-encoder logit + beta * z_dense + gamma * z_bm25 + delta * twin bonus     (top-K candidates;
the twin bonus is the one of first_stage.py in first-stage score units, so delta = 1 keeps its weight)
Test set only (--excl T,lambda): final += lambda * log column-softmax of the final score over the test queries.
Every product is the answer of at most one test query, so a candidate that another test query claims
more strongly is moved down (transductive; not a lecture technique).
Candidates below the reranked depth keep their first-stage order behind the reranked ones.

Protocol `dev`: (beta, gamma, delta) are tuned on the simulated mixture
    prior * Recall@10(tune half of seen3) + (1 - prior) * Recall@10(dev3)
and confirmed on sets no selection has seen: the other half of seen3, val3, and dev5 / val5.
Protocol `all` (final models trained on every label): weights and thresholds come from a dev run (--weights).

--pseudo P writes pseudo-labels for self-training (Lecture 6): unlabelled queries (test, and dev / val in
the dev protocol, which are processed exactly like test queries) whose top-1 probability reaches a
threshold. Class-aware thresholding (Tutorial 2): one threshold for predictions that point to a product
with a labelled instance and one for the other products, each the smallest value that reaches precision
P on the held-out mixture (confirm half of seen3 and val3, weighted by the prior).
Under protocol dev, pseudo.npz leaves out test pairs whose product belongs to a dev / val / divided instance,
because the test pass saw those instances' labels in its store.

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
    p.add_argument('--no-mix', action='store_true', help='tune on plain averages instead of the test category mix')
    p.add_argument('--beta', type=float, default=None, help='fixed weights instead of the tuned / reused ones')
    p.add_argument('--gamma', type=float, default=None)
    p.add_argument('--delta', type=float, default=None)
    p.add_argument('--excl', default=None, help='T,lambda of the one-to-one term over the test queries')
    p.add_argument('--prior-weight', type=float, default=1.0, help='weight of the category prior stored with the test\n'
                   'candidates (first_stage.py --leaf-prior)')
    p.add_argument('--depth', type=int, default=0, help='rerank only the first N candidates (0 = every scored one)')
    p.add_argument('--ce-weights', default=None, help='comma list of weights for the --ce runs (default: equal)')
    args = p.parse_args()

    catalog, train, test = M.load_data()
    item_ids = [c['item_id'] for c in catalog]
    n_train = len(train)
    gold = M.gold_rows(catalog, train)
    out = M.EXP / args.name
    out.mkdir(parents=True, exist_ok=True)
    runs = args.ce.split(',')
    ce_w = [float(x) for x in args.ce_weights.split(',')] if args.ce_weights else [1.0] * len(runs)
    assert len(ce_w) == len(runs)
    ce_w = [w / sum(ce_w) for w in ce_w]
    P = M.Protocol(n_train, args.protocol)
    names = ['dev5', 'val5', 'seen3', 'dev3', 'val3', 'test'] if args.protocol == 'dev' else ['test']
    has_store = np.zeros(len(catalog), dtype=bool)      # products with a labelled instance in this protocol
    has_store[gold[P.labelled]] = True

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
        per_run, depth = [], None
        try:
            for run in runs:
                picks, cands, scores = load_scores(run, name)
                assert len(picks) == len(f['rows']) and (picks == np.arange(len(picks))).all(), f'{run}/{name}: incomplete scores'
                width = min(scores.shape[1], args.depth) if args.depth else scores.shape[1]
                depth = width if depth is None else min(depth, width)
                assert (cands[:, :depth] == f['ranks'][:, :depth]).all(), f'{run}/{name} was scored on other candidates'
                per_run.append(scores)
        except AssertionError as error:
            if name == 'test' and args.protocol == 'all':
                raise
            print('skipping', name, '-', error, flush=True)
            continue
        ce = sum(weight * scores[:, :depth] for weight, scores in zip(ce_w, per_run))
        data[name] = {'rows': f['rows'], 'ranks': f['ranks'].astype(np.int64), 'ce': ce, 'depth': depth,
                      'zd': f['zd'][:, :depth], 'zb': f['zb'][:, :depth], 'bonus': f['bonus'][:, :depth],
                      'prior': f['prior'][:, :depth] if 'prior' in f else 0.0}

    def final_score(d, beta, gamma, delta):
        # the category prior of the test set (first_stage.py --leaf-prior) is zero on the held-out sets
        return d['ce'] + beta * d['zd'] + gamma * d['zb'] + delta * d['bonus'] + args.prior_weight * d['prior']

    def rank(d, score):
        order = np.argsort(-score, axis=1, kind='stable')
        head = np.take_along_axis(d['ranks'][:, :d['depth']], order, axis=1)
        return np.concatenate([head, d['ranks'][:, d['depth']:]], axis=1), order

    def recall(name, score, ks=(1, 5, 10, 20), part=None):
        d = data[name]
        part = slice(None) if part is None else part
        return M.recall_table(rank(d, score)[0][part], gold[d['rows']][part], ks=ks)

    # held-out queries are weighted so that their category mix is the one of the test set (Lecture 8, reweighting)
    mixw = np.ones(n_train) if args.no_mix else M.test_mix_weights(train)

    def wr10(name, score, part=None):
        d = data[name]
        part = slice(None) if part is None else part
        rows = d['rows'][part]
        hit = (rank(d, score)[0][part][:, :10] == gold[rows][:, None]).any(1)
        return float((hit * mixw[rows]).sum() / mixw[rows].sum())

    report = {'args': vars(args)}
    earlier = json.loads((M.EXP / args.weights / 'report.json').read_text()) if args.weights else None
    if earlier:
        beta, gamma, delta = earlier['beta'], earlier['gamma'], earlier['delta']
    else:
        assert args.protocol == 'dev', '--protocol all needs --weights'
        grid = {}
        for b in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            for g in (0.0, 0.25, 0.5, 1.0):
                for dl in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                    seen = wr10('seen3', final_score(data['seen3'], b, g, dl), part=P.seen_tune)
                    unseen = wr10('dev3', final_score(data['dev3'], b, g, dl))
                    grid[(b, g, dl)] = {'seen3': seen, 'dev3': unseen, 'mix': args.prior * seen + (1 - args.prior) * unseen}
        beta, gamma, delta = max(grid, key=lambda key: grid[key]['mix'])
        report['grid_top'] = [{'beta': b, 'gamma': g, 'delta': dl, **m}
                              for (b, g, dl), m in sorted(grid.items(), key=lambda item: -item[1]['mix'])[:10]]
        for row in report['grid_top'][:5]:
            print(row, flush=True)
        print('ce only:', grid[(0.0, 0.0, 0.0)], flush=True)
    beta = beta if args.beta is None else args.beta
    gamma = gamma if args.gamma is None else args.gamma
    delta = delta if args.delta is None else args.delta
    report.update(beta=beta, gamma=gamma, delta=delta)
    print('weights: beta', beta, 'gamma', gamma, 'delta', delta, flush=True)

    final = {}
    for name, d in data.items():
        score = final_score(d, beta, gamma, delta)
        if args.excl and name == 'test':
            temp, lam = (float(x) for x in args.excl.split(','))
            head = d['ranks'][:, :d['depth']]
            score = score + lam * M.column_logp(head, score, np.ones(head.shape, dtype=bool), temp)
        ranked, order = rank(d, score)
        prob = np.take_along_axis(softmax(score), order, axis=1)
        final[name] = {'rows': d['rows'], 'ranks': ranked, 'prob': prob[:, 0]}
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
    if 'seen3' in data and 'dev3' in data:
        d = data['seen3']
        parts = {'first_stage': d['ranks'], 'ce_only': rank(d, d['ce'])[0], 'final': final['seen3']['ranks']}
        confirm = {}
        for kind, ranks in parts.items():
            seen = M.recall_table(ranks[P.seen_conf], gold[d['rows']][P.seen_conf], ks=(10,))['R@10']
            line = {'seen3_confirm': seen}
            if 'val3' in report:
                line['val3'] = report['val3'][kind]['R@10']
                line['mix'] = args.prior * seen + (1 - args.prior) * line['val3']
            if 'val3' in report:        # the same two sets with the test category mix
                rows_s, rows_v = d['rows'][P.seen_conf], data['val3']['rows']
                hit_s = (ranks[P.seen_conf][:, :10] == gold[rows_s][:, None]).any(1)
                kinds_v = {'first_stage': data['val3']['ranks'], 'ce_only': rank(data['val3'], data['val3']['ce'])[0],
                           'final': final['val3']['ranks']}
                hit_v = (kinds_v[kind][:, :10] == gold[rows_v][:, None]).any(1)
                ws, wv = mixw[rows_s], mixw[rows_v]
                line['mix_weighted'] = args.prior * float((hit_s * ws).sum() / ws.sum()) + \
                    (1 - args.prior) * float((hit_v * wv).sum() / wv.sum())
            confirm[kind] = line
            print(f'CONFIRM {kind:11s}', ' '.join(f'{key} {value:.4f}' for key, value in line.items()), flush=True)
        report['confirm'] = confirm

    if args.pseudo or args.pseudo_min is not None:
        grid = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99)
        thresholds = {'store': args.pseudo_min, 'new': args.pseudo_min}
        if args.pseudo_min is None and earlier and 'pseudo' in earlier:
            thresholds = dict(earlier['pseudo']['thresholds'])
        elif args.pseudo_min is None:
            assert 'seen3' in final and 'val3' in final, 'thresholds need the held-out sets or --weights / --pseudo-min'
            seen = {key: value[P.seen_conf] for key, value in final['seen3'].items()}
            unseen = final['val3']
            table = []
            for kind in ('store', 'new'):
                def rates(part):
                    top1 = part['ranks'][:, 0]
                    mine = has_store[top1] if kind == 'store' else ~has_store[top1]
                    return mine, top1 == gold[part['rows']]
                (mine_s, ok_s), (mine_u, ok_u) = rates(seen), rates(unseen)
                w_s, w_u = args.prior, 1 - args.prior
                m_s, m_u = mixw[seen['rows']] / mixw[seen['rows']].sum(), mixw[unseen['rows']] / mixw[unseen['rows']].sum()
                for theta in grid:
                    hit_s, hit_u = mine_s & (seen['prob'] >= theta), mine_u & (unseen['prob'] >= theta)
                    volume = w_s * (hit_s * m_s).sum() + w_u * (hit_u * m_u).sum()
                    right = w_s * ((hit_s & ok_s) * m_s).sum() + w_u * ((hit_u & ok_u) * m_u).sum()
                    row = {'class': kind, 'threshold': theta, 'coverage': float(volume),
                           'precision': float(right / volume) if volume > 0 else 1.0}
                    table.append(row)
                    print(row, flush=True)
                    if thresholds[kind] is None and row['precision'] >= args.pseudo:
                        thresholds[kind] = theta
                if thresholds[kind] is None:
                    thresholds[kind] = grid[-1]
            report['pseudo_table'] = table
        q, item, cands, conf = [], [], [], []
        for name in ('test', 'dev5', 'val5'):
            if name not in final:
                continue
            f = final[name]
            top1 = f['ranks'][:, 0]
            keep = f['prob'] >= np.where(has_store[top1], thresholds['store'], thresholds['new'])
            q.append(f['rows'][keep])
            item.append(top1[keep])
            cands.append(f['ranks'][keep])
            conf.append(f['prob'][keep])
        q, item, cands, conf = np.concatenate(q), np.concatenate(item).astype(np.int64), np.concatenate(cands), np.concatenate(conf)
        report['pseudo'] = {'thresholds': thresholds, 'pairs': int(len(q)), 'test_pairs': int((q >= n_train).sum()),
                            'share_training_products': float(has_store[item].mean()) if len(q) else 0.0,
                            'distinct_items': int(len(np.unique(item)))}
        if args.protocol == 'dev':
            touched = np.zeros(len(catalog), dtype=bool)   # products whose labels / held-out reviews the test store saw
            touched[gold[np.concatenate([P.dev, P.val, P.seen_rows])]] = True
            clean = ~((q >= n_train) & touched[item])
            q, item, cands, conf = q[clean], item[clean], cands[clean], conf[clean]
            report['pseudo']['pairs_dev_student'] = int(clean.sum())
        np.savez(out / 'pseudo.npz', query=q, item=item, cands=cands.astype(np.int32), prob=conf.astype(np.float32))
        print('pseudo-labels:', report['pseudo'], flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
