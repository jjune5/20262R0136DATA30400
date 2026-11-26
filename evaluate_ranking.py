"""선택된 모델의 제출 형식과 BM25 대비 질의별 득실을 확인한다."""
import csv
import hashlib
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import write_csv
from finetune_encoder import pack_reviews, retrieve
from prepare_retrieval import MODEL, OUT, data, splits
from train_retrieval import Adapter, prediction_folder, recall, seed_all, top_products


def validation_candidates(method, report, val, train, lexical):
    if method == 'bm25':
        return lexical
    if method == report['selected']:
        return np.load(OUT / 'trained_top100.npy', mmap_mode='r')[val]
    cached = OUT / (method + '_val.npy')
    if cached.exists():
        return np.load(cached)
    with np.load(OUT / 'dense.npz') as arrays:
        docs = torch.as_tensor(arrays['docs'], dtype=torch.float32, device='cuda')
        if method == 'frozen':
            q = torch.as_tensor(arrays['queries'][val], dtype=torch.float32, device='cuda')
            return top_products(q, docs)
    # 이미 학습한 체크포인트에서 검증 순위를 다시 만들 수 있다.
    ckpt_name = 'query_encoder.pt' if method == 'query_finetuned' else method + '.pt'
    ckpt = torch.load(OUT / ckpt_name, map_location='cuda', weights_only=True)
    encoder = AutoModel.from_pretrained(MODEL, revision=report['revision']).cuda()
    encoder.encoder.layer[-4:].load_state_dict(ckpt['layers'])
    head = Adapter(docs.shape[1]).cuda()
    head.load_state_dict(ckpt['head'])
    tok = AutoTokenizer.from_pretrained(MODEL, revision=report['revision'])
    tokens = pack_reviews(tok, [train[i] for i in val], report['methods'][method]['tokens'])
    with torch.no_grad():
        docs = torch.nn.functional.normalize(head.doc(docs))
    ranks = retrieve(tokens, encoder, head, docs, tok.pad_token_id)
    np.save(cached, ranks)
    return ranks


def main():
    seed_all()
    report = json.loads((OUT / 'results.json').read_text())
    method = report['final_method']
    catalog, train, test = data()
    items = {row['item_id']: i for i, row in enumerate(catalog)}
    expected = [q['query_id'] for q in test]
    digests = {}
    for variant in ('dense_frozen','dense_trained','query_finetuned','query_category','query_mined','query_context','selected'):
        path = OUT / variant / '2023250160_final.csv'
        with path.open(newline='') as file:
            reader = csv.reader(file)
            assert next(reader) == ['query_id'] + [f'item_id_{i}' for i in range(1, 11)]
            seen = []
            for qid, *pred in reader:
                assert len(pred) == len(set(pred)) == 10 and all(p in items for p in pred)
                seen.append(qid)
            assert seen == expected
        digests[variant] = hashlib.sha256(path.read_bytes()).hexdigest()
    source = OUT / prediction_folder(method) / '2023250160_final.csv'
    assert digests['selected'] == hashlib.sha256(source.read_bytes()).hexdigest()
    _, _, val = splits(len(train))
    gold = np.array([items[train[i]['item_id']] for i in val])
    with np.load(OUT / 'bm25.npz') as lex:
        baseline = lex['ranks'][val]
    ranks = validation_candidates(method, report, val, train, baseline)
    assert recall(ranks, gold) == report['methods'][method]['val']
    def gold_ranks(matrix):
        match = matrix == gold[:, None]
        return np.where(match.any(1), match.argmax(1) + 1, 101)
    before = gold_ranks(baseline)
    after = gold_ranks(ranks)
    gained = int(((before > 10) & (after <= 10)).sum())
    lost = int(((before <= 10) & (after > 10)).sum())
    analysis = {'method': method, 'gained': gained, 'lost': lost,
                'gained_from_11_to_100': int(((before > 10) & (before <= 100) & (after <= 10)).sum()),
                'gained_from_outside_100': int(((before > 100) & (after <= 10)).sum()),
                'val_hits10': int((after <= 10).sum()), 'val_hits100': int((after <= 100).sum()),
                'test_rows': len(test), 'sha256': digests}
    write_csv(OUT / 'paired_validation.csv', ['query_id','gold_item_id','bm25_rank_top100', 'selected_rank_top100'],
              ((train[i]['query_id'], train[i]['item_id'], a if a <= 100 else None,
                b if b <= 100 else None) for i,a,b in zip(val, before, after)))
    (OUT / 'comparison.json').write_text(json.dumps(analysis, indent=2))
    print('AUDIT', method, 'gained', gained, 'lost', lost, 'verified test rows', len(test))


if __name__ == '__main__':
    main()
