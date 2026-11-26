"""First-stage hybrid candidates: fuse the fine-tuned dense retriever with BM25 and keep the top-C products.

For every query the union of the dense top-A and the BM25 top-B products is scored by both retrievers,
both scores are standardised inside the union (z-score per query) and combined as
`z_dense + alpha * z_bm25`. `alpha` is chosen on the dev split.

`--known` uses the fact that every review group belongs to a distinct product:
1. link-consistency filter - a product that is already linked to a labelled training instance cannot be
   the product of another instance, so it is removed from the pool of the *other* queries;
2. competition between unlabelled queries - the dense score of an unlabelled query for product j is
   lowered by the (log) total demand of all unlabelled queries for j ("dual softmax"), so a product
   that many queries want is ranked high only for the queries that want it most.
During model selection only the fit split counts as "known" (dev and validation queries are processed
exactly like test queries); `--known all` treats all 20,000 training products as known.

WARNING (checked 2026-11-26): the premise that test products are disjoint from training products is FALSE.
Among confident test predictions about half are training products, so removing training products
would delete the correct answer for roughly half of the test queries. Diagnostic use only.
"""
import argparse
import json

import numpy as np
import torch

import matchlib as M


def zscore(x, valid):
    x = np.where(valid, x, np.nan)
    mean = np.nanmean(x, axis=1, keepdims=True)
    std = np.nanstd(x, axis=1, keepdims=True)
    return np.where(valid, (x - mean) / np.maximum(std, 1e-6), -np.inf)


def protocol(mode, fit, dev, val, n_train, n_queries):
    """(labelled rows whose products are known, unlabelled rows that compete with each other)."""
    test = np.arange(n_train, n_queries)
    if mode == 'fit':
        return fit, np.concatenate([dev, val, test])
    if mode == 'all':
        return np.arange(n_train), test
    return np.zeros(0, np.int64), np.zeros(0, np.int64)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dense', required=True, help='run name of dense_finetune.py (uses docs.npy and queries.npy)')
    p.add_argument('--name', required=True)
    p.add_argument('--dense-top', type=int, default=200)
    p.add_argument('--bm25-top', type=int, default=200)
    p.add_argument('--depth', type=int, default=100)
    p.add_argument('--alpha', type=float, default=None, help='BM25 weight; tuned on dev when omitted')
    p.add_argument('--known', default='none', choices=['none', 'fit', 'all'])
    p.add_argument('--dual-lam', type=float, default=1.0, help='strength of the competition term (0 disables it)')
    p.add_argument('--dual-temp', type=float, default=0.05)
    p.add_argument('--twin', type=float, default=0.0,
                   help='weight of the twin signal: similarity between the query and the review sets of labelled '
                        'training instances raises the score of the products of the nearest ones')
    p.add_argument('--twin-k', type=int, default=11, help='only the k-1 nearest training review sets count')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    from sparse_retrieval import score_candidates  # tuned BM25 (CPU)
    dev_ = args.device
    catalog, train, test = M.load_data()
    n_train, n_queries, n_items = len(train), len(train) + len(test), len(catalog)
    gold = M.gold_rows(catalog, train)
    fit, dev, val = M.splits(n_train)
    out = M.EXP / args.name
    out.mkdir(parents=True, exist_ok=True)

    known, unlabelled = protocol(args.known, fit, dev, val, n_train, n_queries)
    owner = np.full(n_items, -1, dtype=np.int64)   # owner[p] = labelled instance that product p is linked to
    owner[gold[known]] = known

    docs = torch.from_numpy(np.load(M.EXP / args.dense / 'docs.npy').astype(np.float32)).to(dev_)
    queries = torch.from_numpy(np.load(M.EXP / args.dense / 'queries.npy').astype(np.float32)).to(dev_)
    assert queries.shape[0] == n_queries and docs.shape[0] == n_items
    linked = torch.from_numpy(owner >= 0).to(dev_)
    own = torch.from_numpy(np.concatenate([gold, np.full(len(test), -1)])).to(dev_)
    is_known = torch.zeros(n_queries, dtype=torch.bool, device=dev_)
    is_known[torch.from_numpy(known).to(dev_)] = True
    is_unl = torch.zeros(n_queries, dtype=torch.bool, device=dev_)
    is_unl[torch.from_numpy(unlabelled).to(dev_)] = True

    # ----- demand of the unlabelled queries for each product: log sum_i exp(s_ij / temp)
    kappa = args.dual_lam * args.dual_temp / (1.0 + args.dual_lam)
    demand = torch.zeros(n_items, device=dev_)
    if len(unlabelled) and args.dual_lam > 0:
        demand = torch.full((n_items,), -float('inf'), device=dev_)
        for chunk in torch.from_numpy(unlabelled).to(dev_).split(1024):
            demand = torch.logaddexp(demand, torch.logsumexp(queries[chunk] @ docs.T / args.dual_temp, dim=0))

    gold_t = torch.from_numpy(gold).to(dev_)

    def twin_bonus(rows):
        """[len(rows), n_items]: bonus for the products of the training instances whose reviews resemble the query."""
        sim = queries[rows] @ queries[:n_train].T
        labelled = rows < n_train
        sim[labelled.nonzero().squeeze(1), rows[labelled]] = -1.0   # an instance is not its own twin
        threshold = sim.topk(args.twin_k).values[:, -1:]
        bonus = torch.zeros(len(rows), n_items, device=dev_)
        bonus.index_add_(1, gold_t, args.twin * (sim - threshold).clamp_min(0))
        return bonus

    # ----- dense top-A over the pool that is valid for each query
    dense_ranks = np.empty((n_queries, args.dense_top), dtype=np.int64)
    for start in range(0, n_queries, 1024):
        rows = torch.arange(start, min(start + 1024, n_queries), device=dev_)
        scores = queries[rows] @ docs.T
        if args.twin:
            scores += twin_bonus(rows)
        scores[is_unl[rows]] -= kappa * demand[None, :]
        if len(known):
            keep = scores[rows - start, own[rows].clamp_min(0)].clone()
            scores[:, linked] = -9.0
            mine = is_known[rows]
            scores[(rows - start)[mine], own[rows][mine]] = keep[mine]  # a known query keeps its own product
        dense_ranks[start:start + 1024] = scores.topk(args.dense_top).indices.cpu().numpy()

    with np.load(M.EXP / 'bm25' / 'top200.npz') as z:
        bm25_ranks = z['ranks'][:, :args.bm25_top].astype(np.int64)
    assert bm25_ranks.shape[0] == n_queries
    union = np.concatenate([dense_ranks, bm25_ranks], axis=1)
    row_id = np.arange(n_queries)[:, None]
    link = owner[union]
    allowed = (link < 0) | (link == row_id)
    # keep the first occurrence of each product in a row
    order = np.argsort(union, axis=1, kind='stable')
    sorted_union = np.take_along_axis(union, order, axis=1)
    dup_sorted = np.concatenate([np.zeros((n_queries, 1), bool), sorted_union[:, 1:] == sorted_union[:, :-1]], axis=1)
    duplicate = np.zeros_like(dup_sorted)
    np.put_along_axis(duplicate, order, dup_sorted, axis=1)
    valid = allowed & ~duplicate
    assert valid.sum(1).min() >= args.depth, 'not enough valid candidates for some query'

    union_t = torch.from_numpy(union).to(dev_)
    dense = torch.empty(union.shape, dtype=torch.float32, device=dev_)
    for start in range(0, n_queries, 512):
        block = slice(start, start + 512)
        dense[block] = torch.einsum('qd,qcd->qc', queries[block], docs[union_t[block]])
        if args.twin:
            rows = torch.arange(start, min(start + 512, n_queries), device=dev_)
            dense[block] += twin_bonus(rows).gather(1, union_t[block])
    dense[is_unl] -= kappa * demand[union_t[is_unl]]
    dense = dense.cpu().numpy()
    bm25 = np.asarray(score_candidates(union), dtype=np.float32)
    zd, zb = zscore(dense, valid), zscore(bm25, valid)

    def ranked(alpha, rows=slice(None)):
        fused = np.where(valid[rows], zd[rows] + alpha * zb[rows], -np.inf)
        return np.argsort(-fused, axis=1, kind='stable')[:, :args.depth], fused

    report = {'args': vars(args), 'alpha_grid': {}}
    alpha = args.alpha
    if alpha is None:
        best = (-1.0, -1.0)
        for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
            top, _ = ranked(a, dev)
            m = M.recall_table(np.take_along_axis(union[dev], top, axis=1), gold[dev], ks=(1, 10, 50, 100))
            report['alpha_grid'][a] = m
            print(f'alpha {a:.1f} dev', M.fmt(m), flush=True)
            if (m['R@10'], m['R@100']) > best:
                best, alpha = (m['R@10'], m['R@100']), a
    top, fused = ranked(alpha)
    ranks = np.take_along_axis(union, top, axis=1)
    ks = (1, 5, 10, 20, 50, 100)
    bm25_ok = (owner[bm25_ranks] < 0) | (owner[bm25_ranks] == row_id)
    bm25_order = np.argsort(~bm25_ok, axis=1, kind='stable')   # allowed products first, BM25 order kept
    bm25_only = np.where(np.take_along_axis(bm25_ok, bm25_order, axis=1),
                         np.take_along_axis(bm25_ranks, bm25_order, axis=1), -1)
    for name, rows in (('dev', dev), ('val', val), ('fit', fit)):
        report[name] = {'hybrid': M.recall_table(ranks[rows], gold[rows], ks=ks),
                        'dense_only': M.recall_table(dense_ranks[rows], gold[rows], ks=ks),
                        'bm25_only': M.recall_table(bm25_only[rows], gold[rows], ks=ks)}
        for kind in ('hybrid', 'dense_only', 'bm25_only'):
            print(f'{name:3s} {kind:10s}', M.fmt(report[name][kind]), flush=True)
    report['alpha'] = alpha
    np.savez(out / 'cands.npz', ranks=ranks.astype(np.int32),
             dense=np.take_along_axis(dense, top, axis=1), bm25=np.take_along_axis(bm25, top, axis=1),
             zdense=np.take_along_axis(zd, top, axis=1).astype(np.float32),
             zbm25=np.take_along_axis(zb, top, axis=1).astype(np.float32),
             fused=np.take_along_axis(fused, top, axis=1).astype(np.float32))
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print('saved', out / 'cands.npz', 'alpha', alpha, 'known', args.known, flush=True)


if __name__ == '__main__':
    main()
