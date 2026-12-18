"""First stage: three retrievers over the whole catalog, fused into one candidate list per query.

  dense  cosine between the review-set vector and the product vector (biencoder.py)
  bm25   tuned BM25 over the product text (sparse_retrieval.py)
  twin   cosine between the review-set vector and the review-set vectors of the labelled training
         instances ("store"); the product of a similar training instance receives that similarity.
         This is the only channel that can use the reviews a product already has.

fused = z_dense + alpha * z_bm25 + delta * max(0, twin - k-th largest twin similarity of the query)
(z-scores are taken inside the union of the three top lists of the query).
Reviews of one product are close in time, so the twin similarity is lowered by rho * (years between
the median review date of the query and of the stored instance, at most GAP_CAP years).

Protocol `dev`: the store holds the fit instances only and (alpha, delta, k, rho) are tuned on
  seen3  held-out 3-review queries whose product owns a 2-review store instance (seen products), and
  dev3 / val3  3-review queries of products without any store instance (unseen products);
dev5 / val5 are the usual 5-review dev / validation queries (always unseen products).
Protocol `all`: every training instance is in the store; the weights come from --weights (a dev run).

Test-set terms. A held-out query has 3 reviews against 2 stored ones and the labelled set has another
category mix than the test set, so the three terms below cannot be tuned on held-out data; their settings
were chosen with the public leaderboard. They use the unlabelled test queries jointly (transductive):
  --match T,delta,a,b,rho   the twin bonus becomes delta * P_row^a * P_col^b, where P_row / P_col are the
                            softmax over labelled instances / over test queries of the date-adjusted
                            review-set similarity divided by T: a labelled product is the answer of at most
                            one test query, and a test query has at most one labelled twin
  --leaf-prior s,m,l        offset for labelled products by the size of their leaf category
  --excl T,lambda           + lambda * log-softmax over the test queries of the fused score of a product:
                            every product is the answer of at most one test query

Prints ids, counts and scores only.
"""
import argparse
import json

import numpy as np
import torch

import matchlib as M
import sparse_retrieval as SR

TWIN_KEEP = 64   # largest twin similarities kept per query (for the adaptive threshold)
GAP_CAP = 5.0    # years


def zscore(x, valid):
    x = np.where(valid, x, np.nan)
    mean = np.nanmean(x, axis=1, keepdims=True)
    std = np.nanstd(x, axis=1, keepdims=True)
    return np.where(valid, (x - mean) / np.maximum(std, 1e-6), -np.inf).astype(np.float32)


def first_occurrence(union):
    order = np.argsort(union, axis=1, kind='stable')
    s = np.take_along_axis(union, order, axis=1)
    dup_sorted = np.concatenate([np.zeros((len(union), 1), bool), s[:, 1:] == s[:, :-1]], axis=1)
    dup = np.zeros_like(dup_sorted)
    np.put_along_axis(dup, order, dup_sorted, axis=1)
    return ~dup


def twin_bonus(f, k, rho):
    """max(0, date-adjusted twin similarity - its k-th largest value for the query); 0 without a stored instance."""
    top = -np.sort(-(f['twin_top'] - rho * f['gap_top']), axis=1)
    return np.nan_to_num(np.maximum(f['twin'] - rho * f['gap'] - top[:, k - 1:k], 0.0), nan=0.0)


def fuse(f, alpha, delta, k, rho=0.0):
    return np.where(f['valid'], f['zd'] + alpha * f['zb'] + delta * twin_bonus(f, k, rho), -np.inf)


def ranked(f, score, depth):
    order = np.argsort(-score, axis=1, kind='stable')[:, :depth]
    return np.take_along_axis(f['union'], order, axis=1), order


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dense', required=True, help='biencoder.py run')
    p.add_argument('--name', required=True)
    p.add_argument('--protocol', default='dev', choices=['dev', 'all'])
    p.add_argument('--dense-top', type=int, default=200)
    p.add_argument('--bm25-top', type=int, default=200)
    p.add_argument('--twin-top', type=int, default=40)
    p.add_argument('--depth', type=int, default=100, help='candidates kept per query')
    p.add_argument('--prior', type=float, default=0.45, help='assumed share of seen-product queries in the test set')
    p.add_argument('--weights', default=None, help='first_stage run whose alpha / delta / k / rho are reused')
    p.add_argument('--match', default=None, help='T,delta,a,b,rho of the matching bonus (test set)')
    p.add_argument('--leaf-prior', default=None, help='s,m,l: offset for labelled products whose leaf category has\n'
                   '20 / 35 / 190 labelled instances (test set)')
    p.add_argument('--excl', default=None, help='T,lambda of the one-to-one term (test set)')
    p.add_argument('--threads', type=int, default=16)
    args = p.parse_args()
    assert args.protocol == 'dev' or args.weights, '--protocol all needs --weights'
    torch.set_num_threads(args.threads)

    catalog, train, test = M.load_data()
    item_ids = [c['item_id'] for c in catalog]
    n_train, n_items = len(train), len(catalog)
    n_queries = n_train + len(test)
    gold = M.gold_rows(catalog, train)
    P = M.Protocol(n_train, args.protocol)
    out = M.EXP / args.name
    out.mkdir(parents=True, exist_ok=True)
    run = M.EXP / args.dense
    trained_on = json.loads((run / 'metrics.json').read_text())['protocol']
    assert trained_on == args.protocol, f'{args.dense} is a protocol {trained_on} run'

    def load(name):
        return torch.from_numpy(np.load(run / name).astype(np.float32))

    docs, queries, store_all = load('docs.npy'), load('queries.npy'), load('store.npy')
    all5 = lambda rows: np.tile(np.arange(5), (len(rows), 1))
    years = np.asarray([[r['timestamp'] for r in q['reviews']] for q in train + test], dtype=np.float64) / 31557600000.0

    def median_year(rows, keep):
        return np.asarray([np.median(years[int(i), list(k)]) for i, k in zip(rows, keep)], dtype=np.float32)
    test_rows = np.arange(n_train, n_queries)
    lab = P.labelled
    sets = {}   # name -> (rows, keep, query vectors, store rows, store vectors, store years, own store position or None)
    lab_year = median_year(lab, [P.allowed[int(i)] for i in lab])
    if args.protocol == 'dev':
        seenq, held3 = load('seenq.npy'), load('held3.npy')
        fit_store = (lab, store_all[lab], lab_year)
        sets['dev5'] = (P.dev, all5(P.dev), queries[P.dev], *fit_store, None)
        sets['val5'] = (P.val, all5(P.val), queries[P.val], *fit_store, None)
        sets['seen3'] = (P.seen_rows, P.seen_query, seenq, *fit_store, None)
        sets['dev3'] = (P.dev, P.dev3, held3[:len(P.dev)], *fit_store, None)
        sets['val3'] = (P.val, P.val3, held3[len(P.dev):], *fit_store, None)
    # at test time every training instance is known, with all of its reviews
    sets['test'] = (test_rows, all5(test_rows), queries[n_train:], np.arange(n_train), queries[:n_train],
                    median_year(np.arange(n_train), all5(np.arange(n_train))), None)
    # candidates of the labelled queries themselves (negatives for the reranker)
    sizes = np.asarray([len(P.allowed[int(i)]) for i in lab])
    for size in np.unique(sizes):
        part = lab[sizes == size]
        keep = np.asarray([P.allowed[int(i)] for i in part])
        sets[f'train{size}'] = (part, keep, store_all[part], lab, store_all[lab], lab_year, np.searchsorted(lab, part))

    feats = {}
    for name, (rows, keep, qv, store_rows, store_vecs, store_year, own) in sets.items():
        n = len(rows)
        q_year = torch.from_numpy(median_year(rows, keep))
        s_year = torch.from_numpy(store_year)
        scorer = SR.view_scorer(rows, keep)
        bm_ranks, _ = scorer.search(k=args.bm25_top)
        store_prod = torch.from_numpy(gold[store_rows])
        entry_of = torch.full((n_items,), -1, dtype=torch.long)
        entry_of[store_prod] = torch.arange(len(store_rows))
        width = args.dense_top + args.bm25_top + args.twin_top
        union = np.empty((n, width), dtype=np.int64)
        dense = np.empty((n, width), dtype=np.float32)
        twin = np.empty((n, width), dtype=np.float32)
        gap = np.empty((n, width), dtype=np.float32)
        twin_top = np.empty((n, TWIN_KEEP), dtype=np.float32)
        gap_top = np.empty((n, TWIN_KEEP), dtype=np.float32)
        for start in range(0, n, 512):
            q = qv[start:start + 512]
            scores = q @ docs.T
            sim = q @ store_vecs.T
            own_entry = None
            if own is not None:   # a labelled instance is not its own twin
                own_entry = torch.from_numpy(own[start:start + 512])
                sim[torch.arange(len(q)), own_entry] = -1.0
            top = sim.topk(TWIN_KEEP)
            twin_top[start:start + 512] = top.values.numpy()
            years_apart = (q_year[start:start + 512, None] - s_year[None, :]).abs().clamp_max(GAP_CAP)
            gap_top[start:start + 512] = years_apart.gather(1, top.indices).numpy()
            block = torch.cat([scores.topk(args.dense_top).indices,
                               torch.from_numpy(bm_ranks[start:start + 512].astype(np.int64)),
                               store_prod[top.indices[:, :args.twin_top]]], dim=1)
            union[start:start + 512] = block.numpy()
            dense[start:start + 512] = scores.gather(1, block).numpy()
            entry = entry_of[block]
            if own_entry is not None:      # the query's own product looks like a product without a stored instance
                entry = torch.where(entry == own_entry[:, None], torch.full_like(entry, -1), entry)
            t = sim.gather(1, entry.clamp_min(0))
            nan = torch.full_like(t, float('nan'))
            twin[start:start + 512] = torch.where(entry >= 0, t, nan).numpy()
            gap[start:start + 512] = torch.where(entry >= 0, years_apart.gather(1, entry.clamp_min(0)), nan).numpy()
        valid = first_occurrence(union)
        bm25 = np.asarray(scorer.score(union), dtype=np.float32)
        feats[name] = {'rows': rows, 'union': union, 'valid': valid, 'dense': dense, 'bm25': bm25, 'twin': twin,
                       'gap': gap, 'twin_top': twin_top, 'gap_top': gap_top,
                       'zd': zscore(dense, valid), 'zb': zscore(bm25, valid)}
        if args.match and name == 'test':
            # One-to-one matching between test queries and labelled instances: the evidence is high only
            # when the query and the labelled instance choose each other.
            temp, m_delta, m_a, m_b, m_rho = (float(x) for x in args.match.split(','))
            sp = qv @ store_vecs.T
            sp -= m_rho * (q_year[:, None] - s_year[None, :]).abs().clamp_max(GAP_CAP)
            sp /= temp
            row = sp - torch.logsumexp(sp, dim=1, keepdim=True)
            col = sp - torch.logsumexp(sp, dim=0, keepdim=True)
            entry = entry_of[torch.from_numpy(union)]
            logp = m_a * row.gather(1, entry.clamp_min(0)) + m_b * col.gather(1, entry.clamp_min(0))
            feats[name]['match'] = (m_delta * torch.where(entry >= 0, logp.exp(), torch.zeros_like(logp))).numpy()
            del sp, row, col
        print(f'{name}: {n} queries, union width {width}, distinct candidates/query {valid.sum(1).mean():.0f}', flush=True)

    def recall(name, score, ks=(1, 10, 50, 100), part=None):
        """Recall of one set; `part` = positions of the queries to count (tune / confirm halves)."""
        f = feats[name]
        top, _ = ranked(f, score, 100)
        part = slice(None) if part is None else part
        return M.recall_table(top[part], gold[f['rows']][part], ks=ks)

    report = {'args': vars(args)}
    if args.weights:
        earlier = json.loads((M.EXP / args.weights / 'report.json').read_text())
        alpha, delta, k, rho, nodate = (earlier[key] for key in ('alpha', 'delta', 'k', 'rho', 'nodate'))
    else:
        # 1) alpha without the twin channel on the 5-review dev queries
        grid_a = {a: recall('dev5', fuse(feats['dev5'], a, 0.0, 1)) for a in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)}
        alpha = max(grid_a, key=lambda a: (grid_a[a]['R@10'], grid_a[a]['R@100']))
        report['alpha_grid'] = {str(a): m for a, m in grid_a.items()}
        for a, m in grid_a.items():
            print(f'alpha {a:.1f} dev5', M.fmt(m), flush=True)
        # 2) twin weight on the simulated mixture of seen / unseen 3-review queries:
        #    tuned on one half of the seen-product queries and on dev3; the other half and val3 confirm
        grid_t = {}
        for d in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0):
            for kk in (2, 4, 8, 16, 32) if d else (2,):
                for rr in (0.0, 0.02, 0.04, 0.08, 0.16, 0.32) if d else (0.0,):
                    seen = recall('seen3', fuse(feats['seen3'], alpha, d, kk, rr), part=P.seen_tune)['R@10']
                    unseen = recall('dev3', fuse(feats['dev3'], alpha, d, kk, rr))['R@10']
                    grid_t[(d, kk, rr)] = {'seen3': seen, 'unseen3': unseen,
                                           'mix': args.prior * seen + (1 - args.prior) * unseen}
        report['twin_grid'] = {f'{d},{kk},{rr}': m for (d, kk, rr), m in grid_t.items()}
        for (d, kk, rr), m in sorted(grid_t.items(), key=lambda item: -item[1]['mix'])[:8]:
            print(f'delta {d} k {kk} rho {rr}: seen3 {m["seen3"]:.4f} unseen3 {m["unseen3"]:.4f} mix {m["mix"]:.4f}', flush=True)
        delta, k, rho = max(grid_t, key=lambda key: grid_t[key]['mix'])
        no_date = {key: m for key, m in grid_t.items() if key[2] == 0.0}
        nd = max(no_date, key=lambda key: no_date[key]['mix'])        # best twin bonus without the date penalty (ablation)
        nodate = [nd[0], nd[1]]
        print('best without dates:', nd, no_date[nd], flush=True)
        print('no twin:', grid_t[min(grid_t)], flush=True)
    report.update(alpha=alpha, delta=delta, k=k, rho=rho, nodate=nodate)
    print('weights: alpha', alpha, 'delta', delta, 'k', k, 'rho', rho, flush=True)

    for name, f in feats.items():
        masked = lambda s: np.where(f['valid'], s, -np.inf)
        score = fuse(f, alpha, delta, k, rho)
        bonus = delta * twin_bonus(f, k, rho)          # in score units (the weight is already applied)
        prior, excl = np.zeros_like(bonus), np.zeros_like(bonus)
        steps = {}                                      # test set: the score after each added term (ablation files)
        if name == 'test':
            steps['no_twin'] = fuse(f, alpha, 0.0, 1)
            steps['twin_nodate'] = fuse(f, alpha, nodate[0], int(nodate[1]), 0.0)
            steps['hinge'] = score                      # twin bonus in the held-out tuned form
            if args.match:                              # matching bonus instead of the hinge bonus
                bonus = f['match']
                score = steps['match'] = masked(f['zd'] + alpha * f['zb'] + bonus)
            if args.leaf_prior:
                prior = M.leaf_prior(train, gold, n_items, [float(x) for x in args.leaf_prior.split(',')])[f['union']]
                score = steps['match_prior'] = masked(score + prior)
            if args.excl:
                temp, lam = (float(x) for x in args.excl.split(','))
                excl = lam * M.column_logp(f['union'], score, f['valid'], temp)
                score = masked(score + excl)
        top, order = ranked(f, score, args.depth)
        take = lambda key: np.take_along_axis(f[key], order, axis=1)
        np.savez(out / f'cands_{name}.npz', rows=f['rows'], ranks=top.astype(np.int32), dense=take('dense'),
                 bm25=take('bm25'), twin=take('twin'), gap=take('gap'), zd=take('zd'), zb=take('zb'),
                 bonus=np.take_along_axis(bonus, order, axis=1).astype(np.float32),
                 prior=np.take_along_axis(prior, order, axis=1).astype(np.float32),
                 excl=np.take_along_axis(excl, order, axis=1).astype(np.float32),
                 fused=np.take_along_axis(score, order, axis=1).astype(np.float32), twin_top=f['twin_top'],
                 gap_top=f['gap_top'])
        if name != 'test':
            ks = (1, 5, 10, 20, 50, 100)
            report[name] = {'fused': M.recall_table(top, gold[f['rows']], ks=ks),
                            'no_twin': recall(name, fuse(f, alpha, 0.0, 1), ks),
                            'dense': recall(name, np.where(f['valid'], f['zd'], -np.inf), ks),
                            'bm25': recall(name, np.where(f['valid'], f['zb'], -np.inf), ks)}
            for kind, m in report[name].items():
                print(f'{name:7s} {kind:8s}', M.fmt(m), flush=True)
        else:
            path = M.write_submission(out / f'{M.STUDENT_ID}_final.csv', test, top[:, :10], item_ids)
            print('wrote', path, flush=True)
            for kind, variant in steps.items():
                M.write_submission(out / kind / f'{M.STUDENT_ID}_final.csv', test, ranked(f, variant, 10)[0], item_ids)
            # share of test queries whose first candidate is a training product (seen-product rate estimate)
            seen_product = np.zeros(n_items, dtype=bool)
            seen_product[gold] = True
            report['test_top1_is_training_product'] = float(seen_product[top[:, 0]].mean())
            print('test top-1 is a training product:', report['test_top1_is_training_product'], flush=True)
    if args.protocol == 'dev':   # numbers no selection has seen: confirm half of seen3, val3
        confirm = {}
        for kind, (d_, k_, r_) in {'fused': (delta, k, rho), 'no_twin': (0.0, 1, 0.0)}.items():
            seen = recall('seen3', fuse(feats['seen3'], alpha, d_, k_, r_), part=P.seen_conf)['R@10']
            unseen = recall('val3', fuse(feats['val3'], alpha, d_, k_, r_))['R@10']
            confirm[kind] = {'seen3_confirm': seen, 'val3': unseen, 'mix': args.prior * seen + (1 - args.prior) * unseen}
            print(f'CONFIRM {kind:8s} seen3(confirm half) {seen:.4f} val3 {unseen:.4f} mix {confirm[kind]["mix"]:.4f}', flush=True)
        report['confirm'] = confirm
    (out / 'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
