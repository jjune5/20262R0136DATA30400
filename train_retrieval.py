"""동일한 후보와 초기값으로 세 가지 학습 손실을 비교하는 단일 밀집 검색기."""
import copy
import json
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bm25_baseline import SEED, write_csv
from prepare_retrieval import OUT, data, splits, stamp


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision('high')


class Adapter(nn.Module):
    """질의와 상품의 표현을 각각 보정한다. 초기 점수는 원래 코사인 유사도와 같다."""
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.doc = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.query.weight)
        nn.init.eye_(self.doc.weight)
        self.bias = nn.Parameter(torch.tensor(-6.0))


def rank_loss(scores, kind, bias):
    # 0열은 정답, 나머지 열은 같은 질의에 대한 오답이다.
    positive, negatives = scores[:, 0], scores[:, 1:]
    if kind == 'pointwise':
        return (F.softplus(-positive - bias).mean() + F.softplus(negatives + bias).mean()) / 2
    if kind == 'pairwise':
        return F.softplus(negatives - positive[:, None]).mean()
    if kind == 'listwise':
        return F.cross_entropy(scores, torch.zeros_like(positive, dtype=torch.long))
    raise ValueError(kind)


def recall(ranks, gold):
    match = ranks == gold[:, None]
    return {f'R@{k}': float(match[:, :k].any(1).mean()) for k in (10, 100)}


@torch.no_grad()
def top_products(queries, docs, model=None):
    # 전체 5만 개 상품에서 정확 검색한다. BM25 후보로 검색 범위를 제한하지 않는다.
    d = F.normalize(docs if model is None else model.doc(docs))
    batches = []
    for q in queries.split(128):
        q = F.normalize(q if model is None else model.query(q))
        batches.append((q @ d.T).topk(100).indices.cpu().numpy().astype(np.int32))
    return np.concatenate(batches)


def draw_candidates(ids, gold, bm25):
    pos = gold[ids]
    # 찾기 어려운 오답 8개와 배치 내 다른 상품 8개를 뽑아 세 손실에 동일하게 제공한다.
    pool = bm25[ids, :32]
    keys = torch.rand(pool.shape, device=ids.device).masked_fill(pool == pos[:, None], -1)
    hard = pool.gather(1, keys.topk(8).indices)
    keys = torch.rand(len(ids), len(ids), device=ids.device)
    valid = (pos[:, None] != pos[None, :]) & ~(pos[None, :, None] == hard[:, None, :]).any(2)
    easy = pos[keys.masked_fill(~valid, -1).topk(8).indices]
    return torch.cat([pos[:, None], hard, easy], dim=1)


def train_one(kind, queries, docs, labels, lexical, fit, dev):
    seed_all()
    model = Adapter(docs.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00025, weight_decay=0.01)
    fit_ids = torch.as_tensor(fit, device='cuda')
    best, best_state, history = -1, None, []
    for epoch in range(1, 9):
        order = fit_ids[torch.randperm(len(fit_ids), device='cuda')]
        for ids in order.split(128):
            candidates = draw_candidates(ids, labels, lexical)
            q = F.normalize(model.query(queries[ids]))
            d = F.normalize(model.doc(docs[candidates]), dim=-1)
            logits = (d * q[:, None]).sum(-1) * 20
            loss = rank_loss(logits, kind, model.bias)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scores = recall(top_products(queries[dev], docs, model), labels[dev].cpu().numpy())
        history.append({'epoch': epoch, **scores})
        print(kind, epoch, 'dev', scores, flush=True)
        if scores['R@10'] > best:
            best = scores['R@10']
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
    model.load_state_dict(best_state)
    torch.save(model.cpu().state_dict(), OUT / (kind + '.pt'))
    return model.cuda(), history, best_epoch


def save_predictions(folder, query_rows, ranks, item_ids):
    header = ['query_id'] + [f'item_id_{i}' for i in range(1, 11)]
    rows = ([q['query_id'], *[item_ids[i] for i in rank[:10]]] for q, rank in zip(query_rows, ranks))
    write_csv(OUT / folder / '2023250160_final.csv', header, rows)


def prediction_folder(method):
    if method in ('pointwise', 'pairwise', 'listwise'):
        return 'dense_trained'
    return 'dense_frozen' if method == 'frozen' else method


def publish_selection(report):
    methods = report['methods']
    best = max(methods, key=lambda m: methods[m]['dev']['R@10'])
    report['final_method'] = best
    selected = OUT / 'selected'
    selected.mkdir(exist_ok=True)
    filename = '2023250160_final.csv'
    with TemporaryDirectory(dir=OUT) as tmp_name:
        tmp = Path(tmp_name)
        shutil.copyfile(OUT / prediction_folder(best) / filename, tmp / filename)
        (tmp / 'results.json').write_text(json.dumps(report, indent=2))
        (tmp / filename).replace(selected / filename)
        (tmp / 'results.json').replace(OUT / 'results.json')
    return best


def run():
    seed_all()
    catalog, train, test = data()
    item_ids = [p['item_id'] for p in catalog]
    item_index = {item: i for i, item in enumerate(item_ids)}
    gold = np.array([item_index[q['item_id']] for q in train])
    fit, dev, val = splits(len(train))
    expected = stamp(catalog, train + test)
    with np.load(OUT / 'dense.npz') as f:
        assert str(f['stamp']) == expected
        docs = torch.as_tensor(f['docs'], device='cuda', dtype=torch.float32)
        queries = torch.as_tensor(f['queries'], device='cuda', dtype=torch.float32)
        revision = str(f['revision'])
    with np.load(OUT / 'bm25.npz') as f:
        assert str(f['stamp']) == expected
        lex = f['ranks']
    labels = torch.as_tensor(gold, device='cuda')
    lexical = torch.as_tensor(lex[:len(train)], device='cuda', dtype=torch.long)
    base = top_products(queries[val], docs)
    report = {'revision': revision, 'fit': len(fit), 'dev': len(dev), 'validation': len(val),
              'device': torch.cuda.get_device_name(), 'methods': {}}
    methods = report['methods']
    methods['bm25'] = {'dev': recall(lex[dev], gold[dev]), 'val': recall(lex[val], gold[val])}
    methods['frozen'] = {'dev': recall(top_products(queries[dev], docs), gold[dev]),
                         'val': recall(base, gold[val])}
    save_predictions('bm25', test, lex[len(train):], item_ids)
    save_predictions('dense_frozen', test, top_products(queries[len(train):], docs), item_ids)
    print('BEFORE TRAINING', methods, flush=True)
    for kind in ('pointwise', 'pairwise', 'listwise'):
        model, history, epoch = train_one(kind, queries, docs, labels, lexical, fit, dev)
        ranks = top_products(queries[val], docs, model)
        methods[kind] = {'epoch': epoch, 'history': history, 'dev': history[epoch - 1],
                         'val': recall(ranks, gold[val])}
        print('VALIDATION', kind, methods[kind]['val'], flush=True)
    # 학습 방식과 체크포인트는 별도의 개발셋 Recall@10으로 선택한다.
    best = max(('pointwise', 'pairwise', 'listwise'), key=lambda k: methods[k]['dev']['R@10'])
    model.load_state_dict(torch.load(OUT / (best + '.pt'), map_location='cuda', weights_only=True))
    all_ranks = top_products(queries, docs, model)
    save_predictions('dense_trained', test, all_ranks[len(train):], item_ids)
    np.save(OUT / 'trained_top100.npy', all_ranks)
    write_csv(OUT / 'validation_ranks.csv', ['query_id','bm25_hit10','frozen_hit10','trained_hit10'],
              ((train[i]['query_id'], int(gold[i] in lex[i,:10]), int(gold[i] in base[j,:10]),
                int(gold[i] in all_ranks[i,:10])) for j,i in enumerate(val)))
    report['selected'] = best
    (OUT / 'dense_results.json').write_text(json.dumps(report, indent=2))
    print('SELECTED ON DEV', best, methods[best]['val'], flush=True)


if __name__ == '__main__':
    run()
