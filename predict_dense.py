"""Write a Kaggle file from the first-stage dense retriever alone (exact search over the catalog).

`--known all` removes the 20,000 products that are already linked to training instances.

WARNING (checked 2026-11-26): the premise that test products are disjoint from training products is FALSE.
Among confident test predictions about half are training products, so removing training products
would delete the correct answer for roughly half of the test queries. Diagnostic use only.
"""
import argparse

import numpy as np
import torch

import matchlib as M


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dense', required=True)
    p.add_argument('--known', default='none', choices=['none', 'all'])
    p.add_argument('--csv', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    catalog, train, test = M.load_data()
    gold = M.gold_rows(catalog, train)
    docs = torch.from_numpy(np.load(M.EXP / args.dense / 'docs.npy').astype(np.float32)).to(args.device)
    queries = torch.from_numpy(np.load(M.EXP / args.dense / 'queries.npy')[len(train):].astype(np.float32)).to(args.device)
    assert len(queries) == len(test)
    ranks = []
    for chunk in queries.split(1024):
        scores = chunk @ docs.T
        if args.known == 'all':
            scores[:, torch.as_tensor(gold, device=args.device)] = -4.0
        ranks.append(scores.topk(10).indices.cpu().numpy())
    path = M.write_submission(args.csv, test, np.concatenate(ranks), [c['item_id'] for c in catalog])
    print('wrote', path, 'known', args.known)


if __name__ == '__main__':
    main()
