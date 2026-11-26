"""같은 체크포인트에서 읽는 텍스트의 길이만 바꾸고 개발셋으로 선택한다."""
import json

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from finetune_encoder import pack_reviews, query_vectors
from prepare_retrieval import MODEL, OUT, data, frozen_vectors, splits
from train_retrieval import Adapter, publish_selection, recall, save_predictions, seed_all, top_products


@torch.inference_mode()
def main():
    seed_all()
    catalog, train, test = data()
    item_ids = [p['item_id'] for p in catalog]
    item_index = {pid: i for i, pid in enumerate(item_ids)}
    gold = np.array([item_index[q['item_id']] for q in train])
    _, dev, val = splits(len(train))
    report = json.loads((OUT / 'results.json').read_text())
    methods = report['methods']
    base = max(('query_finetuned','query_category','query_mined'), key=lambda key: methods[key]['dev']['R@10'])
    filename = 'query_encoder.pt' if base == 'query_finetuned' else base + '.pt'
    ckpt = torch.load(OUT / filename, map_location='cuda', weights_only=True)
    rev = report['revision']
    tok = AutoTokenizer.from_pretrained(MODEL, revision=rev)
    encoder = AutoModel.from_pretrained(MODEL, revision=rev).cuda().eval()
    head = Adapter(encoder.config.hidden_size).cuda()
    head.load_state_dict(ckpt['head'])
    with np.load(OUT / 'dense.npz') as f:
        assert str(f['revision']) == rev
        old_docs = torch.as_tensor(f['docs'], device='cuda', dtype=torch.float32)
    docs = {160: F.normalize(head.doc(old_docs))}
    del old_docs
    # 상품 인코더는 처음부터 고정돼 있다. 추가된 토큰을 같은 상품 인코더로 벡터화한다.
    encoder.half()
    longer_docs = frozen_vectors(tok, encoder, catalog, False, 256)
    docs[256] = F.normalize(head.doc(torch.as_tensor(longer_docs, dtype=torch.float32, device='cuda')))
    del longer_docs, encoder
    encoder = AutoModel.from_pretrained(MODEL, revision=rev).cuda().eval()
    encoder.encoder.layer[-4:].load_state_dict(ckpt['layers'])

    def vectorize(rows, limit):
        return query_vectors(pack_reviews(tok, rows, limit), encoder, head, tok.pad_token_id)

    dev_rows = [train[i] for i in dev]
    grid = []
    for qlen in (160, 256, 384, 512):
        q = vectorize(dev_rows, qlen)
        for dlen, indexed in docs.items():
            metric = recall(top_products(q, indexed), gold[dev])
            grid.append({'query_tokens': qlen, 'product_tokens': dlen, **metric})
            print('CONTEXT dev', base, qlen, dlen, metric, flush=True)
    best = max(grid, key=lambda row: row['R@10'])
    qlen, dlen = best['query_tokens'], best['product_tokens']
    val_vectors = vectorize([train[i] for i in val], qlen)
    ranks = top_products(val_vectors, docs[dlen])
    np.save(OUT / 'query_context_val.npy', ranks)
    result = recall(ranks, gold[val])
    print('CONTEXT validation', qlen, dlen, result, flush=True)
    predictions = top_products(vectorize(test, qlen), docs[dlen])
    save_predictions('query_context', test, predictions, item_ids)
    methods['query_context'] = {'base': base, 'query_tokens': qlen, 'product_tokens': dlen,
                                'dev': best, 'grid': grid, 'val': result}
    publish_selection(report)
    print('FINAL MODEL', report['final_method'], flush=True)


if __name__ == '__main__':
    main()
