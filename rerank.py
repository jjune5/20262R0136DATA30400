"""Stage 2: cross-encoder reranker over first-stage candidates (Lecture 11, lab P4b multi-stage ranking).

The review set and one candidate product are read together as `[CLS] reviews [SEP] product [SEP]` and the
model outputs one relevance score. Training uses the listwise softmax loss of Lecture 10 over the gold
product and hard negatives sampled from the first-stage candidate list of the same query.
"""
import argparse
import json
import time

import matchlib as M  # first: sets HF_HOME before transformers is imported

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--model', default='cross-encoder/ms-marco-MiniLM-L12-v2')
    p.add_argument('--cands', required=True, help='.npz with ranks [n_queries, C]: first-stage candidates (product rows)')
    p.add_argument('--init', default=None)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch', type=int, default=8, help='queries per step')
    p.add_argument('--group', type=int, default=8, help='candidates per query: 1 gold + (group-1) negatives')
    p.add_argument('--train-depth', type=int, default=50, help='negatives are sampled from the top-N candidates')
    p.add_argument('--qlen', type=int, default=320)
    p.add_argument('--dlen', type=int, default=188)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--warmup', type=float, default=0.1)
    p.add_argument('--eval-depth', type=int, default=50)
    p.add_argument('--score-depth', type=int, default=100)
    p.add_argument('--score-sets', default='dev,val', help='comma list of dev,val,test,fit scored after training')
    p.add_argument('--score-only', action='store_true')
    p.add_argument('--load', default=None, help='with --score-only: run whose best.pt is used (default: --name)')
    p.add_argument('--score-batch', type=int, default=256)
    p.add_argument('--train-on', default='fit', choices=['fit', 'fit+val', 'all'])
    p.add_argument('--pseudo', default=None)
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--bench', type=int, default=0)
    p.add_argument('--limit', type=int, default=0, help='pilot runs: train on a random subset of N queries')
    p.add_argument('--seed', type=int, default=M.SEED)
    return p.parse_args()


def main():
    args = parse()
    M.seed_all(args.seed)
    out = M.EXP / args.name
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / 'train.log', 'a')

    def say(*parts):
        line = ' '.join(str(p) for p in parts)
        print(line, flush=True)
        log_file.write(line + '\n')
        log_file.flush()

    say('ARGS', json.dumps(vars(args)))
    catalog, train, test = M.load_data()
    n_train, n_queries = len(train), len(train) + len(test)
    gold = M.gold_rows(catalog, train)
    fit, dev, val = M.splits(n_train)
    sets = {'fit': fit, 'dev': dev, 'val': val, 'test': np.arange(n_train, n_queries)}

    tok = AutoTokenizer.from_pretrained(args.model)
    tag = M.tok_tag(args.model)
    reviews = M.review_tokens(tok, tag, train, test)
    fields = M.product_tokens(tok, tag, catalog)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    assert args.qlen + args.dlen + 3 <= 512
    Q = [M.pack_query(reviews, i, args.qlen, sep_id) for i in range(n_queries)]
    D = [M.pack_product(fields, i, args.dlen, sep_id) for i in range(len(catalog))]
    with np.load(args.cands) as z:
        cands = z['ranks'].astype(np.int64)
    assert cands.shape[0] == n_queries, cands.shape
    width = cands.shape[1]
    names = [s for s in args.score_sets.split(',') if s]
    assert not set(names) - set(sets), f'unknown --score-sets {set(names) - set(sets)}'
    assert args.score_depth <= width, f'--score-depth {args.score_depth} > candidate width {width}'
    assert args.score_only or (args.eval_depth <= width and args.train_depth <= width and args.group <= args.train_depth)

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).cuda()
    use_types = getattr(model.config, 'type_vocab_size', 0) >= 2
    # BERT-style classifiers (pooler -> dropout -> linear): run only the encoder in mixed precision
    split_head = all(hasattr(model, a) for a in ('classifier', 'dropout')) and getattr(model.base_model, 'pooler', None) is not None
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location='cuda', weights_only=True)['model'])
        say('initialised from', args.init)

    def build(qi, pi):
        q, d = Q[qi], D[pi]
        return [cls_id] + q + [sep_id] + d + [sep_id], [0] * (len(q) + 2) + [1] * (len(d) + 1)

    def forward(seqs, types):
        ids, mask, tt = M.pad_batch(seqs, pad_id, 'cuda', type_ids=types)
        kwargs = {'token_type_ids': tt} if use_types else {}
        if split_head:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pooled = model.base_model(input_ids=ids, attention_mask=mask, **kwargs).pooler_output
            return model.classifier(model.dropout(pooled.float())).view(-1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return model(input_ids=ids, attention_mask=mask, **kwargs).logits.float().view(-1)

    @torch.no_grad()
    def score(rows, depth):
        """Scores [len(rows), depth] for the first `depth` candidates of the given global query rows."""
        model.eval()
        pairs = [(int(q), int(p)) for q in rows for p in cands[q, :depth]]
        lengths = np.asarray([len(Q[q]) + len(D[p]) for q, p in pairs])
        order = np.argsort(-lengths, kind='stable')
        flat = np.empty(len(pairs), dtype=np.float32)
        for start in range(0, len(order), args.score_batch):
            idx = order[start:start + args.score_batch]
            built = [build(*pairs[i]) for i in idx]
            flat[idx] = forward([b[0] for b in built], [b[1] for b in built]).cpu().numpy()
        return flat.reshape(len(rows), depth)

    def rerank_metrics(rows, scores, depth):
        order = np.argsort(-scores, axis=1, kind='stable')
        ranked = np.take_along_axis(cands[rows, :depth], order, axis=1)
        return M.recall_table(ranked, gold[rows], ks=(1, 5, 10, 20, 50))

    if not args.score_only:
        labelled = {'fit': fit, 'fit+val': np.concatenate([fit, val]), 'all': np.arange(n_train)}[args.train_on]
        pair_q, pair_d = labelled.astype(np.int64), gold[labelled]
        if args.pseudo:
            with np.load(args.pseudo) as z:
                pq, pd_ = z['query'].astype(np.int64), z['item'].astype(np.int64)
            assert pq.min() >= n_train
            pair_q, pair_d = np.concatenate([pair_q, pq]), np.concatenate([pair_d, pd_])
            say('pseudo-labelled pairs', len(pq))
        if args.limit:
            keep = np.random.default_rng(args.seed).permutation(len(pair_q))[:args.limit]
            pair_q, pair_d = pair_q[keep], pair_d[keep]
        decay = [p for n, p in model.named_parameters() if p.ndim > 1]
        no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
        opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.01},
                                 {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr)
        steps_per_epoch = len(pair_q) // args.batch
        total = steps_per_epoch * args.epochs
        warm = max(1, int(total * args.warmup))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
        rng = np.random.default_rng(args.seed)
        target = torch.zeros(args.batch, dtype=torch.long, device='cuda')
        say(f'training pairs {len(pair_q)} steps/epoch {steps_per_epoch} total {total} | GPU {torch.cuda.get_device_name()}')
        first = M.recall_table(cands[dev, :args.eval_depth], gold[dev], ks=(1, 5, 10, 20, 50))
        say('first-stage order on dev candidates:', M.fmt(first))
        if not args.bench and not args.init:
            say('epoch 0 | dev rerank', M.fmt(rerank_metrics(dev, score(dev, args.eval_depth), args.eval_depth)))
        best, history, done, started = -1.0, [], 0, time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(len(pair_q))
            running = 0.0
            for i in range(steps_per_epoch):
                rows = order[i * args.batch:(i + 1) * args.batch]
                seqs, types = [], []
                for q_, g_ in zip(pair_q[rows], pair_d[rows]):
                    pool = cands[q_, :args.train_depth]
                    pool = pool[pool != g_]
                    negatives = pool[rng.choice(len(pool), args.group - 1, replace=False)]
                    for p_ in (g_, *negatives):
                        s, t = build(int(q_), int(p_))
                        seqs.append(s)
                        types.append(t)
                logits = forward(seqs, types).view(len(rows), args.group)
                loss = F.cross_entropy(logits, target[:len(rows)])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                running += loss.item()
                done += 1
                if (i + 1) % 100 == 0:
                    say(f'epoch {epoch} step {i + 1}/{steps_per_epoch} loss {running / (i + 1):.4f} '
                        f'{(time.time() - started) / done:.3f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB')
                if args.bench and done >= args.bench:
                    say(f'BENCH {(time.time() - started) / done:.3f}s/step peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB')
                    return
            metrics = rerank_metrics(dev, score(dev, args.eval_depth), args.eval_depth)
            say(f'epoch {epoch} loss {running / steps_per_epoch:.4f} | dev rerank@{args.eval_depth}', M.fmt(metrics))
            history.append({'epoch': epoch, 'loss': running / steps_per_epoch, **metrics})
            state = {'model': model.state_dict(), 'epoch': epoch, 'args': vars(args)}
            torch.save(state, out / 'last.pt')
            if metrics['R@10'] > best:
                best, best_epoch = metrics['R@10'], epoch
                torch.save(state, out / 'best.pt')
            (out / 'history.json').write_text(json.dumps(history, indent=1))
        say(f'best dev R@10 {best:.4f} at epoch {best_epoch}; training time {(time.time() - started) / 60:.1f} min')

    source = M.EXP / args.load if (args.score_only and args.load) else out
    model.load_state_dict(torch.load(source / 'best.pt', map_location='cuda', weights_only=True)['model'])
    summary = {}
    for name in [s for s in args.score_sets.split(',') if s]:
        rows = sets[name]
        started = time.time()
        scores = score(rows, args.score_depth)
        np.savez(out / f'scores_{name}.npz', rows=rows, cands=cands[rows, :args.score_depth].astype(np.int32),
                 scores=scores.astype(np.float32))
        line = f'scored {name}: {scores.shape} in {(time.time() - started) / 60:.1f} min'
        if name != 'test':
            summary[name] = {'first_stage': M.recall_table(cands[rows, :args.score_depth], gold[rows], ks=(1, 5, 10, 20, 50, 100)),
                             'rerank': rerank_metrics(rows, scores, args.score_depth)}
            line += ' | first-stage ' + M.fmt(summary[name]['first_stage']) + ' | rerank ' + M.fmt(summary[name]['rerank'])
        say(line)
    (out / 'metrics.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
