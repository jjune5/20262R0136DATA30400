"""Stage 1 (large models): bi-encoder for "review set -> product" and "review set -> review set".

Losses
  L_sup   listwise softmax cross-entropy (Lecture 10) over the gold product, the gold products of the
          other queries in the batch and hard negatives mined with the current model (refreshed every epoch).
  L_view  self-supervised consistency between two disjoint review subsets ("views") of the SAME instance.
          It needs no label, so the reviews of the test queries are used as well. It makes two review
          sets of one product close to each other, which is what the seen-product ("twin") channel needs.
  pseudo  confident pseudo-labelled test queries are added to L_sup (self-training); their query is a
          random review subset (strong perturbation) while the pseudo-label came from all five reviews.

Protocols (matchlib.Protocol): `dev` holds out dev / validation and the divided seen-product queries;
`all` trains on every labelled instance (final model).

Nothing here prints or logs review text; only ids, counts and scores.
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
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--model', default='intfloat/e5-large-v2')
    p.add_argument('--pool', default='mean', choices=['mean', 'cls'])
    p.add_argument('--qprefix', default='query: ')
    p.add_argument('--dprefix', default='passage: ')
    p.add_argument('--protocol', default='dev', choices=['dev', 'all'])
    p.add_argument('--init', default=None, help='checkpoint (.pt) to continue from')
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--batch', type=int, default=48)
    p.add_argument('--hard', type=int, default=7, help='hard negatives per query')
    p.add_argument('--qlen', type=int, default=512)
    p.add_argument('--dlen', type=int, default=192)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--temp', type=float, default=0.02)
    p.add_argument('--warmup', type=float, default=0.1)
    p.add_argument('--neg-depth', type=int, default=50, help='hard negatives are sampled from the top-N of the pool')
    p.add_argument('--no-refresh', action='store_true', help='keep the BM25 pool instead of re-mining every epoch')
    p.add_argument('--rev-drop', type=float, default=0.3,
                   help='probability that a labelled query is replaced by a random subset of its reviews')
    p.add_argument('--view-weight', type=float, default=0.0, help='weight of L_view (0 disables it)')
    p.add_argument('--view-batch', type=int, default=48)
    p.add_argument('--view-temp', type=float, default=0.02)
    p.add_argument('--view-len', type=int, default=320, help='token budget of one view')
    p.add_argument('--pseudo', default=None, help='.npz with query (global rows) and item (product rows)')
    p.add_argument('--pseudo-drop', type=float, default=1.0, help='review-subset probability for pseudo-labelled queries')
    p.add_argument('--mix-temper', type=float, default=0.0, help='> 0: labelled queries are drawn with the importance\n'
                   'weights of the test category mix, raised to this power (matchlib.test_mix_weights)')
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--bench', type=int, default=0, help='run N steps, report speed and memory, exit')
    p.add_argument('--select', default='dev', choices=['dev', 'last'])
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--seed', type=int, default=M.SEED)
    args = p.parse_args()
    if args.protocol == 'all':   # dev / val are training data: nothing to select on
        args.select = 'last'
    return args


class Encoder(torch.nn.Module):
    def __init__(self, name, pool):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name, dtype=torch.float32)   # never the stored float16
        if hasattr(self.backbone, 'encoder') and hasattr(self.backbone, 'decoder'):  # T5-style: encoder only
            self.backbone = self.backbone.encoder
        self.pool = pool
        self.dim = self.backbone.config.hidden_size

    def forward(self, ids, mask):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        if self.pool == 'cls':
            return F.normalize(hidden[:, 0].float())
        m = mask.unsqueeze(-1)
        return F.normalize((hidden.float() * m).sum(1) / m.sum(1).clamp_min(1))


@torch.no_grad()
def encode(model, seqs, pad_id, batch=256):
    """Unit-norm vectors for a list of token sequences (sorted by length internally)."""
    model.eval()
    order = np.argsort([-len(s) for s in seqs], kind='stable')
    out = torch.empty(len(seqs), model.dim, device='cuda')
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        ids, mask = M.pad_batch([seqs[i] for i in rows], pad_id, 'cuda')
        out[torch.as_tensor(rows, device='cuda')] = model(ids, mask)
    return out


@torch.no_grad()
def search(q, d, k=200):
    ranks, scores = [], []
    for start in range(0, len(q), 1024):
        top = (q[start:start + 1024] @ d.T).topk(k)
        ranks.append(top.indices.cpu().numpy().astype(np.int32))
        scores.append(top.values.cpu().numpy().astype(np.float32))
    return np.concatenate(ranks), np.concatenate(scores)


def main():
    args = parse()
    M.seed_all(args.seed)
    out = M.EXP / args.name
    if (out / 'last.pt').exists() and not (args.overwrite or args.bench):
        raise SystemExit(f'{out}/last.pt exists: use a new --name or --overwrite')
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
    n_queries = n_train + len(test)
    gold = M.gold_rows(catalog, train)
    P = M.Protocol(n_train, args.protocol)
    dev, val = P.dev, P.val

    tok = AutoTokenizer.from_pretrained(args.model)
    tag = M.tok_tag(args.model)
    reviews = M.review_tokens(tok, tag, train, test)
    fields = M.product_tokens(tok, tag, catalog)
    bos, sep_id, eos, pad_id = M.specials(tok)
    qp = tok(args.qprefix, add_special_tokens=False)['input_ids'] if args.qprefix else []
    dp = tok(args.dprefix, add_special_tokens=False)['input_ids'] if args.dprefix else []
    q_budget = args.qlen - len(bos) - len(qp) - len(eos)
    d_budget = args.dlen - len(bos) - len(dp) - len(eos)
    v_budget = min(args.view_len, args.qlen) - len(bos) - len(qp) - len(eos)

    def qseq(i, keep=M.ALL5, budget=q_budget):
        return bos + qp + M.pack_query(reviews, int(i), budget, sep_id, keep) + eos

    D = [bos + dp + M.pack_product(fields, i, d_budget, sep_id) + eos for i in range(n_items)]
    Qfull = [qseq(i) for i in range(n_queries)]
    qlens = np.asarray([len(s) for s in Qfull])
    say(f'query tokens mean={qlens.mean():.1f} at_limit={(qlens >= args.qlen).mean():.3f}',
        f'| product tokens mean={np.mean([len(s) for s in D]):.1f} at_limit={np.mean([len(s) >= args.dlen for s in D]):.3f}')

    # ----- labelled pairs: (instance row, usable review positions, gold product row)
    pair_q = P.labelled.copy()
    pair_d = gold[pair_q]
    keep_of = dict(P.allowed)
    is_pseudo = np.zeros(len(pair_q), dtype=bool)
    if args.pseudo:
        with np.load(args.pseudo) as z:
            pq, pd_ = z['query'].astype(np.int64), z['item'].astype(np.int64)
        assert not set(pq.tolist()) & set(keep_of), 'pseudo-labels must not refer to labelled instances'
        for i in pq:
            keep_of[int(i)] = M.ALL5
        pair_q, pair_d = np.concatenate([pair_q, pq]), np.concatenate([pair_d, pd_])
        is_pseudo = np.concatenate([is_pseudo, np.ones(len(pq), dtype=bool)])
        say('pseudo-labelled pairs', len(pq))
    say('training pairs', len(pair_q), '| protocol', args.protocol)
    train_len = np.asarray([len(qseq(i, keep_of[int(i)])) for i in pair_q])

    # ----- unlabelled instances for the view loss: every review set that may be read without a label
    view_pool = [(int(i), k) for i, k in P.allowed.items() if len(k) >= 4]
    if args.protocol == 'dev':
        view_pool += [(int(i), M.ALL5) for i in np.concatenate([dev, val])]
        view_pool += [(int(i), tuple(int(x) for x in k)) for i, k in zip(P.seen_rows, P.seen_query)]
    view_pool += [(i, M.ALL5) for i in range(n_train, n_queries)]
    say('instances available to the view loss', len(view_pool))

    # ----- hard-negative pool: BM25 first, the model's own top list after every epoch
    with np.load(M.EXP / 'bm25' / 'top200.npz') as z:
        bm25_pool = z['ranks'][:, :args.neg_depth].astype(np.int64)
    rng = np.random.default_rng(args.seed)
    pool = {int(i): bm25_pool[int(i)] for i in pair_q}
    if args.protocol == 'dev':  # the BM25 list of a divided instance was built from all five reviews: not used
        for i in P.seen_rows:
            pool[int(i)] = rng.choice(n_items, args.neg_depth, replace=False)

    model = Encoder(args.model, args.pool).cuda()
    if args.grad_ckpt:
        model.backbone.gradient_checkpointing_enable()
    if args.init:
        state = torch.load(args.init, map_location='cuda', weights_only=True)
        trained_on = state.get('args', {}).get('protocol', 'dev')
        assert args.protocol == 'all' or trained_on == 'dev', f'{args.init} was trained on every label (protocol all)'
        model.load_state_dict(state['model'])
        say('initialised from', args.init)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.01},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr)
    steps_per_epoch = len(pair_q) // args.batch
    total = max(1, steps_per_epoch * args.epochs)
    warm = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))

    def store_seqs():
        """Review set of every training instance as it may be stored on the product side."""
        return [qseq(i, keep_of.get(i, M.ALL5)) for i in range(n_train)]

    def evaluate(label):
        d = encode(model, D, pad_id)
        report = {}
        for name, rows in (('dev', dev), ('val', val)):
            ranks, _ = search(encode(model, [Qfull[i] for i in rows], pad_id, batch=128), d)
            report[name] = M.recall_table(ranks, gold[rows])
        if args.protocol == 'dev':
            sq = encode(model, [qseq(i, k) for i, k in zip(P.seen_rows, P.seen_query)], pad_id, batch=128)
            report['seen'] = M.recall_table(search(sq, d)[0], gold[P.seen_rows], ks=(1, 10, 100))
            # twin probe: does the held-out 3-review query find the 2-review store part of its own product?
            st = encode(model, [qseq(i, keep_of[int(i)]) for i in P.labelled], pad_id, batch=128)
            own = np.searchsorted(P.labelled, P.seen_rows)
            report['twin'] = M.recall_table(search(sq, st, k=100)[0], own, ks=(1, 10, 100))
            d3 = encode(model, [qseq(i, k) for i, k in zip(dev, P.dev3)], pad_id, batch=128)
            report['dev3'] = M.recall_table(search(d3, d)[0], gold[dev], ks=(1, 10, 100))
        say(label, '|', ' | '.join(f'{k} {M.fmt(v)}' for k, v in report.items()))
        return report

    def refresh_pool():
        d = encode(model, D, pad_id)
        q = encode(model, [qseq(i, keep_of[int(i)]) for i in pair_q], pad_id, batch=128)
        ranks, _ = search(q, d, k=args.neg_depth + 1)
        for i, r in zip(pair_q, ranks):
            pool[int(i)] = r.astype(np.int64)

    draw = None
    if args.mix_temper > 0:
        mix = M.test_mix_weights(train, args.mix_temper)
        w = np.where(pair_q < n_train, mix[np.minimum(pair_q, n_train - 1)], 1.0)       # pseudo-labelled test queries: 1
        draw = w / w.sum()
        say(f'category-mix sampling: effective sample size {1.0 / (draw ** 2).sum():.0f} of {len(pair_q)}')

    def batches():
        order = rng.permutation(len(pair_q)) if draw is None else rng.choice(len(pair_q), len(pair_q), p=draw)
        chunk = args.batch * 50
        groups = []
        for start in range(0, len(order), chunk):
            part = order[start:start + chunk]
            part = part[np.argsort(train_len[part], kind='stable')]
            groups += [part[i:i + args.batch] for i in range(0, len(part) - args.batch + 1, args.batch)]
        return [groups[i] for i in rng.permutation(len(groups))]

    def subset(keep, low=2):
        size = int(rng.integers(low, len(keep)))  # low .. len-1 reviews
        return tuple(sorted(int(x) for x in rng.choice(keep, size, replace=False)))

    def sup_loss(rows):
        qi, pos = pair_q[rows], pair_d[rows]
        seqs = []
        for r, i in zip(rows, qi):
            keep = keep_of[int(i)]
            if len(keep) > 2 and rng.random() < (args.pseudo_drop if is_pseudo[r] else args.rev_drop):
                keep = subset(keep)
            seqs.append(qseq(i, keep))
        docs = [pos]
        if args.hard:
            neg = np.empty((len(rows), args.hard), dtype=np.int64)
            for r, (q_, g_) in enumerate(zip(qi, pos)):
                cand = pool[int(q_)]
                cand = cand[cand != g_]
                neg[r] = cand[rng.choice(len(cand), args.hard, replace=False)]
            docs.append(neg.reshape(-1))
        docs = np.concatenate(docs)
        q_ids, q_mask = M.pad_batch(seqs, pad_id, 'cuda')
        d_ids, d_mask = M.pad_batch([D[i] for i in docs], pad_id, 'cuda')
        qv, dv = model(q_ids, q_mask), model(d_ids, d_mask)
        logits = qv @ dv.T / args.temp
        pos_t, docs_t = torch.as_tensor(pos, device='cuda'), torch.as_tensor(docs, device='cuda')
        target = torch.arange(len(rows), device='cuda')
        same = docs_t[None, :] == pos_t[:, None]   # another query's gold that equals this query's gold
        same[target, target] = False
        return F.cross_entropy(logits.masked_fill(same, -1e4), target)

    def view_loss():
        picks = rng.choice(len(view_pool), args.view_batch, replace=False)
        a_seqs, b_seqs = [], []
        for j in picks:
            row, keep = view_pool[j]
            perm = rng.permutation(keep)
            cut = (len(keep) + int(rng.integers(0, 2))) // 2        # 5 reviews -> 2|3 or 3|2
            a_seqs.append(qseq(row, tuple(sorted(int(x) for x in perm[:cut])), v_budget))
            b_seqs.append(qseq(row, tuple(sorted(int(x) for x in perm[cut:])), v_budget))
        a_ids, a_mask = M.pad_batch(a_seqs, pad_id, 'cuda')
        b_ids, b_mask = M.pad_batch(b_seqs, pad_id, 'cuda')
        logits = model(a_ids, a_mask) @ model(b_ids, b_mask).T / args.view_temp
        target = torch.arange(len(picks), device='cuda')
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))

    say(f'steps/epoch {steps_per_epoch} total {total} | GPU {torch.cuda.get_device_name()}')
    history, best, best_epoch, done = [], -1.0, 0, 0
    if not args.bench and not args.init:
        history.append({'epoch': 0, **evaluate('epoch 0')})
    started = time.time()
    params = list(model.parameters())
    for epoch in range(1, args.epochs + 1):
        model.train()
        run_sup = run_view = 0.0
        for i, rows in enumerate(batches(), 1):
            loss = sup_loss(rows)
            run_sup += loss.item()
            if args.view_weight:
                lv = view_loss()
                run_view += lv.item()
                loss = loss + args.view_weight * lv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            done += 1
            if i % 50 == 0:
                say(f'epoch {epoch} step {i}/{steps_per_epoch} sup {run_sup / i:.4f} view {run_view / i:.4f} '
                    f'{(time.time() - started) / done:.2f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB')
            if args.bench and done >= args.bench:
                say(f'BENCH {(time.time() - started) / done:.3f}s/step peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB')
                return
        report = evaluate(f'epoch {epoch} sup {run_sup / max(1, i):.4f} view {run_view / max(1, i):.4f}')
        history.append({'epoch': epoch, 'sup': run_sup / max(1, i), 'view': run_view / max(1, i), **report})
        state = {'model': model.state_dict(), 'epoch': epoch, 'args': vars(args)}
        torch.save(state, out / 'last.pt')
        if args.protocol == 'all':     # no held-out data to select on: keep every epoch, choose with the dev-protocol run
            torch.save(state, out / f'epoch{epoch}.pt')
        if report['dev']['R@10'] > best:
            best, best_epoch = report['dev']['R@10'], epoch
            if args.select == 'dev':
                torch.save(state, out / 'best.pt')
        (out / 'history.json').write_text(json.dumps(history, indent=1))
        if epoch < args.epochs and not args.no_refresh:
            refresh_pool()
    if args.epochs:
        say(f'best dev R@10 {best:.4f} at epoch {best_epoch}; training time {(time.time() - started) / 60:.1f} min')
        chosen = out / ('best.pt' if args.select == 'dev' else 'last.pt')
        model.load_state_dict(torch.load(chosen, map_location='cuda', weights_only=True)['model'])
    else:
        torch.save({'model': model.state_dict(), 'epoch': 0, 'args': vars(args)}, out / 'last.pt')

    # ----- export unit vectors (float16) of the selected checkpoint
    d = encode(model, D, pad_id)
    q = encode(model, Qfull, pad_id, batch=128)
    np.save(out / 'docs.npy', d.half().cpu().numpy())
    np.save(out / 'queries.npy', q.half().cpu().numpy())
    np.save(out / 'store.npy', encode(model, store_seqs(), pad_id, batch=128).half().cpu().numpy())
    if args.protocol == 'dev':
        np.save(out / 'seenq.npy', encode(model, [qseq(i, k) for i, k in zip(P.seen_rows, P.seen_query)], pad_id,
                                          batch=128).half().cpu().numpy())
        held = np.concatenate([dev, val])
        keep3 = np.concatenate([P.dev3, P.val3])
        np.save(out / 'held3.npy', encode(model, [qseq(i, k) for i, k in zip(held, keep3)], pad_id,
                                          batch=128).half().cpu().numpy())
    ranks, _ = search(q, d)
    final = {'best_epoch': best_epoch, 'select': args.select,
             'dev': M.recall_table(ranks[dev], gold[dev]), 'val': M.recall_table(ranks[val], gold[val])}
    (out / 'metrics.json').write_text(json.dumps(final, indent=1))
    say('EXPORTED', json.dumps(final))


if __name__ == '__main__':
    main()
