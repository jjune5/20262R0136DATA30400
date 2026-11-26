"""Stage 1: fine-tune the whole bi-encoder (review tower and product tower) with a listwise contrastive loss.

Each step scores a batch of review sets against their gold products, the gold products of the other
queries in the batch (in-batch negatives) and sampled hard negatives from a first-stage candidate list.
The loss is the listwise softmax cross-entropy from Lecture 10 over that candidate list.
"""
import argparse
import json
import time

import matchlib as M  # first: sets HF_HOME before transformers is imported

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--model', default=M.CONTRIEVER)
    p.add_argument('--revision', default=None)
    p.add_argument('--init', default=None, help='checkpoint (.pt) to continue from')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch', type=int, default=48)
    p.add_argument('--hard', type=int, default=3, help='hard negatives per query')
    p.add_argument('--qlen', type=int, default=512)
    p.add_argument('--dlen', type=int, default=192)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--temp', type=float, default=0.05)
    p.add_argument('--warmup', type=float, default=0.1)
    p.add_argument('--sym', type=float, default=0.0, help='weight of the product-to-review direction')
    p.add_argument('--separate', action='store_true', help='separate review / product encoders')
    p.add_argument('--grad-ckpt', action='store_true', help='gradient checkpointing (larger batches in 24GB)')
    p.add_argument('--neg-pool', default='bm25', help="'bm25' or an .npy file [n_queries, K] of product rows")
    p.add_argument('--neg-skip', type=int, default=0)
    p.add_argument('--neg-depth', type=int, default=50)
    p.add_argument('--train-on', default='fit', choices=['fit', 'fit+val', 'all'])
    p.add_argument('--pseudo', default=None, help='.npz with query (global row) and item (product row) pseudo-labels')
    p.add_argument('--bench', type=int, default=0, help='run N steps, report speed and memory, exit')
    p.add_argument('--no-export', action='store_true')
    p.add_argument('--export-last', action='store_true',
                   help='export the last epoch instead of the best dev epoch (needed with --train-on all, '
                        'where dev is part of the training data and cannot select a checkpoint)')
    p.add_argument('--overwrite', action='store_true', help='allow reusing a --name that already has checkpoints')
    p.add_argument('--select', default='dev', choices=['dev', 'dev_excl'],
                   help='checkpoint selection: dev Recall@10 over the full catalog (default). dev_excl removes training '
                        'products from the pool; it is a diagnostic only, because about half of the test queries were '
                        'found to target a training product')
    p.add_argument('--seed', type=int, default=M.SEED)
    return p.parse_args()


def pooled(encoder, ids, mask):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        hidden = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    mask = mask.unsqueeze(-1)
    return F.normalize((hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1))


@torch.no_grad()
def encode(encoder, seqs, pad_id, batch=256):
    """Unit-norm vectors for a list of token sequences (sorted by length internally)."""
    encoder.eval()
    order = np.argsort([-len(s) for s in seqs], kind='stable')
    out = torch.empty(len(seqs), encoder.config.hidden_size, device='cuda')
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        ids, mask = M.pad_batch([seqs[i] for i in rows], pad_id, 'cuda')
        out[torch.as_tensor(rows, device='cuda')] = pooled(encoder, ids, mask)
    return out


@torch.no_grad()
def search(q, d, k=200, exclude=None, own=None):
    """Exact top-k over the whole catalog.

    `exclude` is a bool mask of product rows removed from the pool (products linked to labelled
    instances); `own` gives, per query, the product row that stays in its pool even when masked.
    """
    ranks, scores = [], []
    for start in range(0, len(q), 1024):
        chunk = q[start:start + 1024]
        s = chunk @ d.T
        if exclude is not None:
            mine = own[start:start + 1024, None]
            keep = s.gather(1, mine)
            s = s.masked_fill(exclude[None, :], -2.0).scatter(1, mine, keep)
        top = s.topk(k)
        ranks.append(top.indices.cpu().numpy().astype(np.int32))
        scores.append(top.values.cpu().numpy().astype(np.float32))
    return np.concatenate(ranks), np.concatenate(scores)


def main():
    args = parse()
    M.seed_all(args.seed)
    out = M.EXP / args.name
    if (out / 'best.pt').exists() and not (args.overwrite or args.bench):
        raise SystemExit(f'{out}/best.pt exists: use a new --name or --overwrite')
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / 'train.log', 'a')

    def say(*parts):
        line = ' '.join(str(p) for p in parts)
        print(line, flush=True)
        log_file.write(line + '\n')
        log_file.flush()

    say('ARGS', json.dumps(vars(args)))
    catalog, train, test = M.load_data()
    n_train, n_items = len(train), len(catalog)
    gold = M.gold_rows(catalog, train)
    fit, dev, val = M.splits(n_train)

    revision = args.revision or (M.CONTRIEVER_REVISION if args.model == M.CONTRIEVER else None)
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    tag = M.tok_tag(args.model)
    reviews = M.review_tokens(tok, tag, train, test)
    fields = M.product_tokens(tok, tag, catalog)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    n_queries = n_train + len(test)
    Q = [[cls_id] + M.pack_query(reviews, i, args.qlen - 2, sep_id) + [sep_id] for i in range(n_queries)]
    D = [[cls_id] + M.pack_product(fields, i, args.dlen - 2, sep_id) + [sep_id] for i in range(n_items)]
    qlens = np.asarray([len(s) for s in Q])
    say(f'query tokens mean={qlens.mean():.1f} median={np.median(qlens):.0f} at_limit={(qlens >= args.qlen).mean():.3f}',
        f'| product tokens mean={np.mean([len(s) for s in D]):.1f}')

    # ----- training pairs: (global query row, gold product row)
    labelled = {'fit': fit, 'fit+val': np.concatenate([fit, val]), 'all': np.arange(n_train)}[args.train_on]
    pair_q, pair_d = labelled.astype(np.int64), gold[labelled]
    if args.pseudo:
        with np.load(args.pseudo) as z:
            pq, pd_ = z['query'].astype(np.int64), z['item'].astype(np.int64)
        assert pq.min() >= n_train, 'pseudo-labels must refer to test queries (global rows)'
        pair_q, pair_d = np.concatenate([pair_q, pq]), np.concatenate([pair_d, pd_])
        say('pseudo-labelled pairs', len(pq))
    say('training pairs', len(pair_q))

    # ----- hard-negative pool
    if args.neg_pool == 'bm25':
        with np.load(M.ROOT / 'outputs' / 'ranking' / 'bm25.npz') as z:
            pool = z['ranks']
    elif args.neg_pool.endswith('.npz'):
        with np.load(args.neg_pool) as z:
            pool = z['ranks']
    else:
        pool = np.load(args.neg_pool)
    assert pool.shape[0] == n_queries, pool.shape
    pool = pool[:, args.neg_skip:args.neg_depth].astype(np.int64)

    enc_q = AutoModel.from_pretrained(args.model, revision=revision).cuda()
    enc_d = AutoModel.from_pretrained(args.model, revision=revision).cuda() if args.separate else enc_q
    if args.grad_ckpt:
        enc_q.gradient_checkpointing_enable()
        enc_d.gradient_checkpointing_enable()
    if args.init:
        state = torch.load(args.init, map_location='cuda', weights_only=True)
        enc_q.load_state_dict(state['q'])
        if args.separate:
            enc_d.load_state_dict(state['d'])
        say('initialised from', args.init)
    params = list(enc_q.parameters()) + (list(enc_d.parameters()) if args.separate else [])
    decay = [p for n, p in enc_q.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in enc_q.named_parameters() if p.ndim <= 1]
    if args.separate:
        decay += [p for n, p in enc_d.named_parameters() if p.ndim > 1]
        no_decay += [p for n, p in enc_d.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.01},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr)
    steps_per_epoch = len(pair_q) // args.batch
    total = steps_per_epoch * args.epochs
    warm = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    rng = np.random.default_rng(args.seed)

    # Link-consistency filter used at inference: products linked to the labelled training instances
    # are not candidates for other queries (dev / validation queries are treated like test queries).
    linked = torch.zeros(n_items, dtype=torch.bool, device='cuda')
    linked[torch.as_tensor(gold[labelled], device='cuda')] = True

    def evaluate(tag_):
        d = encode(enc_d, D, pad_id)
        report = {}
        for name, rows in (('dev', dev), ('val', val)):
            q = encode(enc_q, [Q[i] for i in rows], pad_id, batch=128)
            ranks, _ = search(q, d)
            report[name] = M.recall_table(ranks, gold[rows])
            ranks, _ = search(q, d, exclude=linked, own=torch.as_tensor(gold[rows], device='cuda'))
            report[name + '_excl'] = M.recall_table(ranks, gold[rows], ks=(10, 100))
        say(tag_, '| dev', M.fmt(report['dev']), '| dev_excl', M.fmt(report['dev_excl']))
        say(tag_, '| val', M.fmt(report['val']), '| val_excl', M.fmt(report['val_excl']))
        return report

    def batches():
        # Shuffle, then sort by length inside large chunks so that padding is small but batches stay random.
        order = rng.permutation(len(pair_q))
        chunk = args.batch * 50
        groups = []
        for start in range(0, len(order), chunk):
            part = order[start:start + chunk]
            part = part[np.argsort(qlens[pair_q[part]], kind='stable')]
            groups += [part[i:i + args.batch] for i in range(0, len(part) - args.batch + 1, args.batch)]
        return [groups[i] for i in rng.permutation(len(groups))]

    def step(rows):
        qi, pos = pair_q[rows], pair_d[rows]
        docs = [pos]
        if args.hard:
            neg = np.empty((len(rows), args.hard), dtype=np.int64)
            for r, (q_, g_) in enumerate(zip(qi, pos)):
                cand = pool[q_]
                cand = cand[cand != g_]
                neg[r] = cand[rng.choice(len(cand), args.hard, replace=False)]
            docs.append(neg.reshape(-1))
        docs = np.concatenate(docs)
        q_ids, q_mask = M.pad_batch([Q[i] for i in qi], pad_id, 'cuda')
        d_ids, d_mask = M.pad_batch([D[i] for i in docs], pad_id, 'cuda')
        qv, dv = pooled(enc_q, q_ids, q_mask), pooled(enc_d, d_ids, d_mask)
        logits = qv @ dv.T / args.temp
        pos_t, docs_t = torch.as_tensor(pos, device='cuda'), torch.as_tensor(docs, device='cuda')
        target = torch.arange(len(rows), device='cuda')
        # A product that equals another query's gold product must not act as that query's negative.
        same = docs_t[None, :] == pos_t[:, None]
        same[target, target] = False
        loss = F.cross_entropy(logits.masked_fill(same, -1e4), target)
        if args.sym:
            back = (dv[:len(rows)] @ qv.T / args.temp).masked_fill(same[:, :len(rows)].T, -1e4)
            loss = loss + args.sym * F.cross_entropy(back, target)
        return loss

    say(f'steps/epoch {steps_per_epoch} total {total} | GPU {torch.cuda.get_device_name()}')
    if not args.bench and not args.init:
        evaluate('epoch 0')
    best, history, done = -1.0, [], 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        enc_q.train()
        enc_d.train()
        running = 0.0
        for i, rows in enumerate(batches(), 1):
            loss = step(rows)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            done += 1
            if i % 50 == 0:
                say(f'epoch {epoch} step {i}/{steps_per_epoch} loss {running / i:.4f} '
                    f'{(time.time() - started) / done:.2f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB')
            if args.bench and done >= args.bench:
                say(f'BENCH {(time.time() - started) / done:.3f}s/step '
                    f'peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB')
                return
        report = evaluate(f'epoch {epoch} loss {running / max(1, i):.4f}')
        history.append({'epoch': epoch, 'loss': running / max(1, i), **report})
        state = {'q': enc_q.state_dict(), 'd': enc_d.state_dict() if args.separate else None,
                 'epoch': epoch, 'args': vars(args)}
        torch.save(state, out / 'last.pt')
        if epoch == 1:  # early checkpoint: its candidates are used to train the reranker (see run_pipeline.sh)
            torch.save(state, out / 'epoch1.pt')
        if report[args.select]['R@10'] > best:
            best, best_epoch = report[args.select]['R@10'], epoch
            torch.save(state, out / 'best.pt')
        (out / 'history.json').write_text(json.dumps(history, indent=1))
    if args.epochs == 0:  # export the vectors of an existing checkpoint (--init) without training
        best_epoch = 0
        torch.save({'q': enc_q.state_dict(), 'd': enc_d.state_dict() if args.separate else None,
                    'epoch': 0, 'args': vars(args)}, out / 'best.pt')
    else:
        say(f'best {args.select} R@10 {best:.4f} at epoch {best_epoch}; training time {(time.time() - started) / 60:.1f} min')
    if args.no_export:
        return

    # ----- export vectors and candidates of the selected checkpoint for every query
    state = torch.load(out / ('last.pt' if args.export_last and args.epochs else 'best.pt'), map_location='cuda', weights_only=True)
    enc_q.load_state_dict(state['q'])
    if args.separate:
        enc_d.load_state_dict(state['d'])
    d = encode(enc_d, D, pad_id)
    q = encode(enc_q, Q, pad_id, batch=128)
    ranks, scores = search(q, d)
    np.save(out / 'docs.npy', d.half().cpu().numpy())
    np.save(out / 'queries.npy', q.half().cpu().numpy())
    np.savez(out / 'top200.npz', ranks=ranks, scores=scores.astype(np.float16))
    final = {'best_epoch': best_epoch, 'dev': M.recall_table(ranks[dev], gold[dev]),
             'val': M.recall_table(ranks[val], gold[val]), 'fit': M.recall_table(ranks[fit], gold[fit])}
    (out / 'metrics.json').write_text(json.dumps(final, indent=1))
    say('EXPORTED', json.dumps(final))


if __name__ == '__main__':
    main()
