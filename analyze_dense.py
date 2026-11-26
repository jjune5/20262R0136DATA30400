"""Diagnostics for a dense run: effect of the link-consistency rules on first-stage recall.

Protocol (same as model selection): products linked to the fit split are known; dev, validation and
test queries are all treated as unlabelled and compete for the remaining products.
"""
import argparse
import json

import numpy as np
import torch

import matchlib as M


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dense', required=True)
    p.add_argument('--temp', type=float, default=0.05)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    catalog, train, test = M.load_data()
    n_train, n_queries, n_items = len(train), len(train) + len(test), len(catalog)
    gold = M.gold_rows(catalog, train)
    fit, dev, val = M.splits(n_train)
    dev_t = torch.as_tensor(dev)
    docs = torch.from_numpy(np.load(M.EXP / args.dense / 'docs.npy').astype(np.float32)).to(args.device)
    queries = torch.from_numpy(np.load(M.EXP / args.dense / 'queries.npy').astype(np.float32)).to(args.device)
    ks = (1, 5, 10, 20, 50, 100, 200)
    report = {}

    def recall(scores, rows_in_scores, cols, gold_rows):
        top = scores[rows_in_scores].topk(200).indices.cpu().numpy()
        return M.recall_table(cols[top], gold_rows, ks=ks)

    all_cols = np.arange(n_items)
    for name, rows in (('dev', dev), ('val', val)):
        s = queries[torch.as_tensor(rows, device=args.device)] @ docs.T
        report[f'{name}_full_catalog'] = recall(s, slice(None), all_cols, gold[rows])
        print(f'{name} full catalog      ', M.fmt(report[f'{name}_full_catalog']), flush=True)

    pool = np.setdiff1d(all_cols, gold[fit])                       # products not linked to the fit split
    unl = np.concatenate([dev, val, np.arange(n_train, n_queries)])  # unlabelled queries under the protocol
    S = queries[torch.as_tensor(unl, device=args.device)] @ docs[torch.as_tensor(pool, device=args.device)].T
    idx = {'dev': slice(0, len(dev)), 'val': slice(len(dev), len(dev) + len(val))}
    for name, rows in (('dev', dev), ('val', val)):
        report[f'{name}_known_fit'] = recall(S, idx[name], pool, gold[rows])
        print(f'{name} known=fit filter  ', M.fmt(report[f'{name}_known_fit']), flush=True)

    for temp in (args.temp, args.temp / 2, args.temp * 2):
        for lam in (0.5, 1.0):
            for iters in (1, 3, 10):
                P = torch.softmax(S / temp, dim=1)
                for _ in range(iters):
                    load = P.sum(0, keepdim=True)
                    P = P / load.clamp_min(1.0) ** lam
                    P = P / P.sum(1, keepdim=True)
                key = f'assign_t{temp}_l{lam}_i{iters}'
                report[key] = {name: recall(P, idx[name], pool, gold[rows]) for name, rows in (('dev', dev), ('val', val))}
                print(f'{key:28s} dev', M.fmt(report[key]['dev']), '| val R@10', f"{report[key]['val']['R@10']:.4f}",
                      'R@100', f"{report[key]['val']['R@100']:.4f}", flush=True)
                del P
    # dual-softmax style: add the log of the column-wise softmax
    for temp in (args.temp, args.temp * 2):
        for lam in (0.25, 0.5, 1.0):
            adj = S / temp + lam * torch.log_softmax(S / temp, dim=0)
            key = f'dual_t{temp}_l{lam}'
            report[key] = {name: recall(adj, idx[name], pool, gold[rows]) for name, rows in (('dev', dev), ('val', val))}
            print(f'{key:28s} dev', M.fmt(report[key]['dev']), '| val R@10', f"{report[key]['val']['R@10']:.4f}",
                  'R@100', f"{report[key]['val']['R@100']:.4f}", flush=True)
            del adj
    (M.EXP / args.dense / 'analysis.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
