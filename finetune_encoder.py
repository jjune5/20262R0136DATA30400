"""최선의 단독 밀집 검색기에서 리뷰 인코더 상위 4개 층을 추가로 학습한다."""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from prepare_retrieval import MODEL, OUT, data, splits, stamp, tokenize_reviews
from train_retrieval import (Adapter, draw_candidates, rank_loss, recall, save_predictions,
                             publish_selection, seed_all, top_products)


def pack_reviews(tokenizer, rows, limit):
    # 길이를 늘려도 앞쪽 리뷰만 더 길어지지 않도록 매번 다섯 리뷰에 예산을 재배분한다.
    packed = np.full((len(rows), limit), tokenizer.pad_token_id, dtype=np.int32)
    for first in range(0, len(rows), 256):
        pieces = tokenize_reviews(tokenizer, rows[first:first + 256], limit - 2)
        for j, seq in enumerate(pieces):
            ids = tokenizer.build_inputs_with_special_tokens(seq)
            packed[first + j, :len(ids)] = ids
    return torch.as_tensor(packed, device='cuda')


def embed(tokens, encoder, head, pad):
    mask = tokens != pad
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        hidden = encoder(input_ids=tokens, attention_mask=mask).last_hidden_state
    pooled = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return F.normalize(head.query(F.normalize(pooled)))


@torch.no_grad()
def query_vectors(tokens, encoder, head, pad):
    encoder.eval()
    return torch.cat([embed(chunk, encoder, head, pad) for chunk in tokens.split(128)])


@torch.no_grad()
def retrieve(tokens, encoder, head, docs, pad):
    return top_products(query_vectors(tokens, encoder, head, pad), docs)


def main(use_category=False, mine_dense=False):
    seed_all()
    catalog, train, test = data()
    item_ids = [p['item_id'] for p in catalog]
    lookup = {pid: i for i, pid in enumerate(item_ids)}
    gold = np.array([lookup[q['item_id']] for q in train])
    labels = torch.as_tensor(gold, device='cuda')
    fit, dev, val = splits(len(train))
    fit_ids = torch.as_tensor(fit, device='cuda')
    report = json.loads((OUT / 'dense_results.json').read_text())
    if use_category or mine_dense:
        prior = json.loads((OUT / 'results.json').read_text())
        assert prior['revision'] == report['revision'] and prior['selected'] == report['selected']
        required = ('query_finetuned', 'query_category') if mine_dense else ('query_finetuned',)
        for name in required:
            report['methods'][name] = prior['methods'][name]
    if mine_dense:
        methods = report['methods']
        use_category = methods['query_category']['dev']['R@10'] > methods['query_finetuned']['dev']['R@10']
    method = 'query_category' if use_category else 'query_finetuned'
    if mine_dense:
        method = 'query_mined'
    checkpoint = OUT / ('query_encoder.pt' if method == 'query_finetuned' else method + '.pt')
    kind = report['selected']
    revision = report['revision']
    expected = stamp(catalog, train + test)
    with np.load(OUT / 'bm25.npz') as f:
        assert str(f['stamp']) == expected
        pool = f['ranks'][:len(train)]
    if mine_dense:
        # 앞 단계의 단독 검색기가 높은 점수를 준 상품을 새 오답 풀로 쓴다.
        pool = np.load(OUT / 'trained_top100.npy', mmap_mode='r')[:len(train)].copy()
    negative_pool = torch.as_tensor(pool, device='cuda', dtype=torch.long)
    with np.load(OUT / 'dense.npz') as f:
        assert str(f['stamp']) == expected and str(f['revision']) == revision
        original_docs = torch.as_tensor(f['docs'], device='cuda', dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    encoder = AutoModel.from_pretrained(MODEL, revision=revision).cuda()
    encoder.requires_grad_(False)
    layers = encoder.encoder.layer[-4:]
    layers.requires_grad_(True)
    head = Adapter(original_docs.shape[1]).cuda()
    head.load_state_dict(torch.load(OUT / (kind + '.pt'), weights_only=True, map_location='cuda'))
    head.doc.requires_grad_(False)
    # 상품 측은 고정한다. 학습 때도 추론 때도 최종 점수는 코사인 유사도 하나다.
    with torch.no_grad():
        docs = F.normalize(head.doc(original_docs))
    del original_docs
    groups = [{'params': list(layers.parameters()), 'lr': 1e-5},
              {'params': list(head.query.parameters()) + [head.bias], 'lr': 5e-5}]
    # 11강의 aspect classification. 카테고리는 학습에만 쓰고 검색 점수에는 더하지 않는다.
    if use_category:
        keys = [json.dumps(q['category_path'], ensure_ascii=False) for q in train]
        classes = {name: i for i, name in enumerate(sorted({keys[i] for i in fit}))}
        categories = torch.as_tensor([classes.get(k, -100) for k in keys], device='cuda')
        # 보조 헤드 초기화가 셔플, 오답 추출, dropout 시드를 바꾸지 않게 한다.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            category_head = torch.nn.Linear(docs.shape[1], len(classes)).cuda()
        groups.append({'params': list(category_head.parameters()), 'lr': 0.0005})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    epochs = 3
    total_steps = epochs * ((len(fit) + 127) // 128)
    warm = max(1, total_steps // 15)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm,
        max(0.0, (total_steps - s) / (total_steps - warm))))
    pad = tokenizer.pad_token_id
    tokens = pack_reviews(tokenizer, train, 160)
    print('Training query encoder:', kind, 'GPU', torch.cuda.get_device_name(), flush=True)
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        encoder.eval()
        layers.train()
        order = fit_ids[torch.randperm(len(fit_ids), device='cuda')]
        total_loss = 0.0
        for step, ids in enumerate(order.split(128), 1):
            candidates = draw_candidates(ids, labels, negative_pool)
            q = embed(tokens[ids], encoder, head, pad)
            scores = (docs[candidates] * q[:, None]).sum(-1) * 20
            loss = rank_loss(scores, kind, head.bias)
            if use_category:
                class_scores = category_head(q * docs.shape[1] ** 0.5)
                loss = loss + 0.1 * F.cross_entropy(class_scores, categories[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(layers.parameters()) + list(head.query.parameters()), 1.0)
            opt.step()
            sched.step()
            total_loss += loss.detach().item() * len(ids)
            if step % 40 == 0:
                print('epoch', epoch, 'step', step, flush=True)
        metric = recall(retrieve(tokens[dev], encoder, head, docs, pad), gold[dev])
        history.append({'epoch': epoch, 'loss': total_loss / len(fit), **metric})
        print('QUERY FT dev', history[-1], flush=True)
        if metric['R@10'] > best:
            best = metric['R@10']
            best_epoch = epoch
            torch.save({'layers': layers.state_dict(), 'head': head.state_dict(), 'loss': kind,
                        'revision': revision, 'epoch': epoch,
                        'category_head': category_head.state_dict() if use_category else None},
                       checkpoint.with_suffix('.tmp.pt'))
            checkpoint.with_suffix('.tmp.pt').replace(checkpoint)

    ckpt = torch.load(checkpoint, weights_only=True, map_location='cuda')
    layers.load_state_dict(ckpt['layers'])
    head.load_state_dict(ckpt['head'])
    dev256 = pack_reviews(tokenizer, [train[i] for i in dev], 256)
    longer = recall(retrieve(dev256, encoder, head, docs, pad), gold[dev])
    dev160 = history[best_epoch - 1]
    limit = 256 if longer['R@10'] > dev160['R@10'] else 160
    val_tokens = tokens[val] if limit == 160 else pack_reviews(tokenizer, [train[i] for i in val], limit)
    val_ranks = retrieve(val_tokens, encoder, head, docs, pad)
    metric = recall(val_ranks, gold[val])
    print('QUERY FT validation', metric, 'tokens', limit, flush=True)
    test_ranks = retrieve(pack_reviews(tokenizer, test, limit), encoder, head, docs, pad)
    save_predictions(method, test, test_ranks, item_ids)
    np.save(OUT / (method + '_val.npy'), val_ranks)
    methods = report['methods']
    methods[method] = {'negative_source': 'dense' if mine_dense else 'bm25',
                       'category_weight': 0.1 if use_category else 0.0, 'history': history, 'epoch': best_epoch, 'tokens': limit,
                                  'dev_160': dev160, 'dev_256': longer, 'val': metric,
                                  'dev': longer if limit == 256 else dev160}
    winner = publish_selection(report)
    print('FINAL on dev:', winner, 'held-out validation:', methods[winner]['val'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--category', action='store_true', help='학습 중에만 카테고리 분류를 추가한다')
    parser.add_argument('--mine-dense', action='store_true', help='이전 단독 모델의 검색 오답으로 비교한다')
    args = parser.parse_args()
    main(args.category, args.mine_dense)
