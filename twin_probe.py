"""Split-review probe for the "twin" signal: similarity between a query and the review sets of labelled instances.

About half of the test queries ask for a product that also has a labelled training instance (another set of
five reviews). dev/val contain no such query, so this probe creates them: reviews 4-5 of each dev/val instance
form the query and reviews 1-3 of every training instance form the memory of that instance's product.
  seen   : the query's own product has a memory entry (its reviews 1-3)
  unseen : the query's own memory entry is removed (as for a product without a labelled instance)
score(q, p) = cos(q, product p) + delta * gate(cos(q, memory of p)), gate keeps the k-1 nearest memories.
"""
import matchlib as M  # first: sets HF_HOME before transformers is imported

import argparse
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from dense_finetune import encode


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dense', required=True)
    p.add_argument('--qlen', type=int, default=512)
    args = p.parse_args()
    M.seed_all()
    catalog, train, test = M.load_data()
    n_train = len(train)
    gold = M.gold_rows(catalog, train)
    fit, dev, val = M.splits(n_train)
    held = np.concatenate([dev, val])
    tok = AutoTokenizer.from_pretrained(M.CONTRIEVER, revision=M.CONTRIEVER_REVISION)
    reviews = M.review_tokens(tok, M.tok_tag(M.CONTRIEVER), train, test)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    enc = AutoModel.from_pretrained(M.CONTRIEVER, revision=M.CONTRIEVER_REVISION).cuda()
    enc.load_state_dict(torch.load(M.EXP / args.dense / 'best.pt', map_location='cuda', weights_only=True)['q'])

    def pack(rows, keep):
        return [[cls_id] + M.pack_query(reviews, int(i), args.qlen - 2, sep_id, keep=keep) + [sep_id] for i in rows]

    memory = encode(enc, pack(range(n_train), (0, 1, 2)), pad_id, batch=128)          # [20000, d]
    queries = encode(enc, pack(held, (3, 4)), pad_id, batch=128)                       # [3000, d]
    docs = torch.from_numpy(np.load(M.EXP / args.dense / 'docs.npy').astype(np.float32)).cuda()
    base = queries @ docs.T                                                            # [3000, 50000]
    twin = queries @ memory.T                                                          # [3000, 20000]
    gold_t = torch.as_tensor(gold, device='cuda')
    own = torch.as_tensor(held, device='cuda')
    target = gold[held]
    rows = torch.arange(len(held), device='cuda')
    report = {}

    def recall(scores):
        top = scores.topk(100).indices.cpu().numpy()
        return M.recall_table(top, target, ks=(1, 10, 100))

    twin_unseen = twin.clone()
    twin_unseen[rows, own] = -1.0                      # the query's own product has no memory
    top1_is_own = (twin.argmax(1) == own).float().mean().item()
    print(f'nearest memory is the own instance: {top1_is_own:.3f} of probe queries', flush=True)
    report['nearest_memory_is_own'] = top1_is_own
    print('base (2-review query, no twin)      ', M.fmt(recall(base)), flush=True)
    report['base'] = recall(base)
    for k in (2, 4, 11):
        for delta in (0.25, 0.5, 1.0, 2.0, 4.0):
            out = {}
            for name, t in (('seen', twin), ('unseen', twin_unseen)):
                thr = t.topk(k).values[:, -1:]
                gate = (t - thr).clamp_min(0)
                scores = base.clone()
                scores.index_add_(1, gold_t, delta * gate)   # every training product receives its memory's gate
                out[name] = recall(scores)
            mix = 0.45 * out['seen']['R@10'] + 0.55 * out['unseen']['R@10']
            report[f'k{k}_d{delta}'] = {**out, 'mix': mix}
            print(f'k={k:2d} delta={delta:4.2f} | seen', M.fmt(out['seen']), '| unseen', M.fmt(out['unseen']), f'| mix R@10 {mix:.4f}', flush=True)
    (M.EXP / args.dense / 'twin_probe.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
