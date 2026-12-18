"""Reranker: a cross-encoder that also reads the reviews a candidate product already has.

Input of one (query, product) pair:
    [CLS] query reviews [SEP] product text [SEP] "other reviews of this product:" known reviews [SEP]
The last segment holds reviews of the labelled training instance of that product ("store"); products
without a labelled instance get the marker "no other reviews" instead. Every review is preceded by its
month ("Mar 2021:"), because reviews of one product are close in time. The model can therefore learn
  * the product text matches the query reviews, and
  * the known reviews of the product do / do not talk about the same product as the query reviews,
which is the evidence needed for test queries whose product also appears in the training set.

Training: list-wise softmax cross-entropy over 1 gold product + (group - 1) negatives sampled from the
first-stage candidates of the query.
Seen-product simulation: the five reviews of a labelled instance are split at random into a query part
(2-4 reviews) and, with probability --p-seen, a known-reviews part attached to the gold product; otherwise
the gold product is shown without reviews (as an unseen product). Negatives always carry reviews of their
own labelled instance when they have one. Query size and the number of known reviews are sampled
independently of the label, so they cannot leak it.

    python crossenc.py --name RUN --cands FIRST_STAGE_RUN [--protocol all]          # train
    python crossenc.py --name OUT --load RUN --cands FIRST_STAGE_RUN --score SETS   # score candidate lists

Prints ids, counts and scores only.
"""
import argparse
import json
import os
import time

import matchlib as M  # first: sets HF_HOME before transformers is imported

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--model', default='tomaarsen/reranker-ModernBERT-large-gooaq-bce')
    p.add_argument('--tokenizer', default='answerdotai/ModernBERT-large', help='tokenizer of the backbone')
    p.add_argument('--cands', required=True, help='first_stage.py run (cands_<set>.npz)')
    p.add_argument('--protocol', default='dev', choices=['dev', 'all'])
    p.add_argument('--p-seen', type=float, default=0.5)
    p.add_argument('--mrev', type=int, default=3, help='known reviews shown per product when scoring the test queries')
    p.add_argument('--mrev-held', type=int, default=2, help='the same for held-out sets (a divided instance has two)')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch', type=int, default=4, help='queries per step')
    p.add_argument('--group', type=int, default=12, help='candidates per query: 1 gold + (group-1) negatives')
    p.add_argument('--train-depth', type=int, default=40, help='negatives are sampled from the first N candidates')
    p.add_argument('--qlen', type=int, default=352, help='token budget of the query reviews')
    p.add_argument('--dlen', type=int, default=176, help='token budget of the product text')
    p.add_argument('--rlen', type=int, default=224, help='token budget of the known reviews')
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--warmup', type=float, default=0.1)
    p.add_argument('--chunk', type=int, default=24, help='a training step is forwarded in length-sorted chunks of this\n'
                   'many sequences (less padding)')
    p.add_argument('--eval-depth', type=int, default=20, help='candidates reranked in the per-epoch check')
    p.add_argument('--eval-n', type=int, default=1000, help='queries per set in the per-epoch check')
    p.add_argument('--save-every', type=int, default=500, help='steps between resumable checkpoints (ckpt.pt)')
    p.add_argument('--resume', action='store_true', help='continue from ckpt.pt of this run if it exists')
    p.add_argument('--score', default=None, help='comma list of sets (seen3,dev3,val3,dev5,val5 or test): no training,\n'
                   'score their candidates with the checkpoint of --load')
    p.add_argument('--load', default=None, help='with --score: training run whose checkpoint is used')
    p.add_argument('--score-depth', type=int, default=50, help='candidates scored per query')
    p.add_argument('--score-batch', type=int, default=128)
    p.add_argument('--shard', default=None, help='i/n: score only every n-th query starting at i (parallel scoring)')
    p.add_argument('--seed', type=int, default=M.SEED)
    return p.parse_args()


def main():
    args = parse()
    assert args.eval_depth >= 10, '--eval-depth must be at least 10 (the per-epoch check reads Recall@10)'
    assert args.score is None or args.load, '--score needs --load'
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
    n_train, n_items = len(train), len(catalog)
    n_queries = n_train + len(test)
    gold = M.gold_rows(catalog, train)
    P = M.Protocol(n_train, args.protocol)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    tag = M.tok_tag(args.tokenizer)
    reviews = M.review_tokens(tok, tag, train, test)
    fields = M.product_tokens(tok, tag, catalog)
    bos, sep_id, eos, pad_id = M.specials(tok)
    mark_rev = tok('other reviews of this product:', add_special_tokens=False)['input_ids']
    mark_none = tok('no other reviews', add_special_tokens=False)['input_ids']
    D = [M.pack_product(fields, i, args.dlen, sep_id) for i in range(n_items)]

    # Month of every review ("Mar 2021:"), written in front of the review text.
    stamps = np.asarray([[r['timestamp'] for r in q['reviews']] for q in train + test], dtype='int64')
    review_month = stamps.astype('datetime64[ms]').astype('datetime64[M]').astype(np.int64)  # months since 1970-01
    names = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
    month_ids = {int(month): tok(f'{names[int(month) % 12]} {1970 + int(month) // 12}:', add_special_tokens=False)['input_ids']
                 for month in np.unique(review_month)}

    def pack_reviews(row, keep, budget):
        """Reviews `keep` of instance `row`, each with its month in front: at most `budget` tokens."""
        parts = [reviews[5 * row + j] for j in keep]
        dates = [month_ids[int(review_month[row, j])] for j in keep]
        caps = M.spread_caps([len(part) for part in parts], budget - (len(parts) - 1) - sum(len(d) for d in dates))
        out = []
        for j, (part, cap, date) in enumerate(zip(parts, caps, dates)):
            if j:
                out.append(sep_id)
            out.extend(date)
            out.extend(part[:cap].tolist())
        return out

    # ----- stores: product row -> labelled instance whose reviews may be shown next to the product
    keep_of = dict(P.allowed)                           # labelled instance -> usable review positions
    store_fit = np.full(n_items, -1, dtype=np.int64)    # store used for training and held-out sets
    store_fit[gold[P.labelled]] = P.labelled
    store_all = np.full(n_items, -1, dtype=np.int64)    # store used for the test queries: every training instance
    store_all[gold] = np.arange(n_train)

    def build(q_row, q_keep, prod, d_row=-1, d_keep=()):
        """Token ids of one (query, product) pair; d_row / d_keep = the known reviews shown with the product."""
        seq = bos + pack_reviews(int(q_row), q_keep, args.qlen) + [sep_id] + D[int(prod)] + [sep_id]
        if d_row >= 0 and len(d_keep):
            seq = seq + mark_rev + pack_reviews(int(d_row), d_keep, args.rlen - len(mark_rev))
        else:
            seq = seq + mark_none
        return seq + eos

    # dtype is explicit: transformers loads a checkpoint in its stored precision by default
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1, dtype=torch.float32).cuda()

    def load_weights(path):
        state = torch.load(path, map_location='cuda', weights_only=True)
        trained = state['args']
        assert args.protocol == 'all' or trained['protocol'] == 'dev', f'{path} was trained on every label (protocol all)'
        for key in ('model', 'tokenizer', 'qlen', 'dlen', 'rlen'):
            assert trained[key] == getattr(args, key), f'{path} was trained with --{key} {trained[key]}'
        model.load_state_dict(state['model'])

    def forward_chunk(seqs):
        ids, mask = M.pad_batch(seqs, pad_id, 'cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return model(input_ids=ids, attention_mask=mask).logits.float().view(-1)

    def forward(seqs):
        """Scores in the order of `seqs`; the step is run in length-sorted chunks (less padding)."""
        if not args.chunk or len(seqs) <= args.chunk:
            return forward_chunk(seqs)
        order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
        parts = [forward_chunk([seqs[i] for i in order[a:a + args.chunk]]) for a in range(0, len(order), args.chunk)]
        back = torch.empty(len(order), dtype=torch.long, device='cuda')
        back[torch.tensor(order, device='cuda')] = torch.arange(len(order), device='cuda')
        return torch.cat(parts)[back]

    # ----- candidate lists
    def load_cands(name):
        with np.load(M.EXP / args.cands / f'cands_{name}.npz') as z:
            return z['rows'].astype(np.int64), z['ranks'].astype(np.int64)

    def set_views(name):
        """(rows, review positions per query, store) of a scoring set."""
        if name == 'test':
            rows = np.arange(n_train, n_queries)
            return rows, [M.ALL5] * len(rows), store_all
        assert args.protocol == 'dev', f'{name} is a held-out set: under protocol all its labels are training data'
        rows, keep = {'dev5': (P.dev, None), 'val5': (P.val, None), 'seen3': (P.seen_rows, P.seen_query),
                      'dev3': (P.dev, P.dev3), 'val3': (P.val, P.val3)}[name]
        keep = [M.ALL5] * len(rows) if keep is None else [tuple(int(x) for x in k) for k in keep]
        return rows, keep, store_fit

    def shown(d_row, store, n_query):
        """Known reviews shown at scoring time: the first --mrev usable reviews of the stored instance
        (test queries: every review of every training instance is usable). Held-out sets with 3-review
        queries show at most --mrev-held, so that a divided instance (two store reviews) looks like every
        other candidate. Held-out sets with 5-review queries (dev5 / val5; no divided product is the gold
        there) show --mrev, the number the test set uses, so that they measure the test configuration."""
        if store is store_all:
            return M.ALL5[:args.mrev]
        return keep_of[int(d_row)][:args.mrev if n_query == 5 else args.mrev_held]

    @torch.no_grad()
    def score(name, depth, limit=0):
        model.eval()
        rows, keeps, store = set_views(name)
        c_rows, cands = load_cands(name)
        assert (c_rows == rows).all(), f'candidate rows of {name} do not match the protocol'
        picks = np.arange(len(rows))
        if limit:      # per-epoch check: the tune half of the seen-product queries, never the confirm half
            picks = (P.seen_tune if name == 'seen3' else picks)[:limit]
        if args.shard and not limit:
            i, n = (int(x) for x in args.shard.split('/'))
            picks = picks[i::n]
        built = []
        for q in picks:
            for p in cands[q, :depth]:
                d_row = int(store[p])
                built.append(build(rows[q], keeps[q], int(p), d_row,
                                   shown(d_row, store, len(keeps[q])) if d_row >= 0 else ()))
        order = np.argsort([-len(b) for b in built], kind='stable')
        flat = np.empty(len(built), dtype=np.float32)
        for start in range(0, len(order), args.score_batch):
            idx = order[start:start + args.score_batch]
            flat[idx] = forward_chunk([built[i] for i in idx]).cpu().numpy()
        return picks, cands[picks, :depth], flat.reshape(len(picks), depth)

    def rerank_metrics(name, picks, cands, scores):
        rows = set_views(name)[0][picks]
        order = np.argsort(-scores, axis=1, kind='stable')
        ks = tuple(k for k in (1, 5, 10, 20) if k <= cands.shape[1])
        return {'first': M.recall_table(cands, gold[rows], ks=ks),
                'rerank': M.recall_table(np.take_along_axis(cands, order, axis=1), gold[rows], ks=ks)}

    if args.score is not None:
        load_weights(M.EXP / args.load / 'last.pt')
        summary = {}
        suffix = '' if not args.shard else '_' + args.shard.replace('/', 'of')
        for name in args.score.split(','):
            started = time.time()
            picks, cands, scores = score(name, args.score_depth)
            np.savez(out / f'scores_{name}{suffix}.npz', picks=picks, rows=set_views(name)[0][picks],
                     cands=cands.astype(np.int32), scores=scores)
            line = f'scored {name}: {scores.shape} in {(time.time() - started) / 60:.1f} min'
            if name != 'test':
                summary[name] = rerank_metrics(name, picks, cands, scores)
                line += ' | first ' + M.fmt(summary[name]['first']) + ' | rerank ' + M.fmt(summary[name]['rerank'])
            say(line)
        if summary:
            (out / f'metrics{suffix}.json').write_text(json.dumps(summary, indent=1))
        return

    def quick_eval(label):
        """Per-epoch check on held-out data (protocol dev): reranker score alone on the first --eval-depth candidates."""
        report = {}
        for name in ('dev5', 'seen3', 'dev3'):
            m = rerank_metrics(name, *score(name, args.eval_depth, limit=args.eval_n))
            report[name] = m['rerank']
            report[name + '_first'] = m['first']
        mix = 0.45 * report['seen3']['R@10'] + 0.55 * report['dev3']['R@10']
        say(label, '|', ' | '.join(f'{k} R@1={v["R@1"]:.4f} R@10={v["R@10"]:.4f}' for k, v in report.items()),
            f'| mix3 {mix:.4f}')
        report['mix3'] = mix
        return report

    # ----- training queries: the labelled instances with their first-stage candidates
    tr_rows, tr_cands = [], {}
    for size in (5, 2):          # full instances / divided instances (protocol dev: two labelled reviews)
        try:
            rows, ranks = load_cands(f'train{size}')
        except FileNotFoundError:
            continue
        for r, c in zip(rows, ranks):
            tr_cands[int(r)] = c[:args.train_depth]
        tr_rows.append(rows)
    pair_q = np.concatenate(tr_rows)
    assert set(pair_q.tolist()) == set(P.labelled.tolist()), 'training candidates do not match the protocol'
    pair_d = gold[pair_q]
    rng = np.random.default_rng(args.seed)

    def pick(keep, size):
        return tuple(sorted(int(x) for x in rng.choice(keep, size, replace=False)))

    def sample(t):
        """One training group: the gold product followed by group-1 negatives."""
        qi, g = int(pair_q[t]), int(pair_d[t])
        keep = keep_of[qi]
        if len(keep) >= 4:
            perm = [int(x) for x in rng.permutation(keep)]
            k = int(rng.integers(2, len(keep)))            # 2..4 reviews on the query side
            q_keep, rest = tuple(sorted(perm[:k])), perm[k:]
            m = int(rng.integers(1, len(rest) + 1))
            pos = (qi, tuple(sorted(rest[:m]))) if rng.random() < args.p_seen else (-1, ())
        else:                                              # divided instance: two labelled reviews
            q_keep, m, pos = keep, int(rng.integers(1, 4)), (-1, ())
        pool = tr_cands[qi]
        pool = pool[pool != g]
        negatives = pool[rng.choice(len(pool), args.group - 1, replace=False)]
        seqs = []
        for prod, shown_reviews in [(g, pos)] + [(int(p_), None) for p_ in negatives]:
            if shown_reviews is None:   # negative: reviews of its own labelled instance, if it has one
                j = int(store_fit[prod])
                shown_reviews = (j, pick(keep_of[j], min(m, len(keep_of[j])))) if j >= 0 else (-1, ())
            seqs.append(build(qi, q_keep, prod, *shown_reviews))
        return seqs

    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.01},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr)
    steps_per_epoch = len(pair_q) // args.batch
    total = steps_per_epoch * args.epochs
    warm = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    target = torch.zeros(args.batch, dtype=torch.long, device='cuda')     # the gold product is the first of a group
    say(f'training queries {len(pair_q)} steps/epoch {steps_per_epoch} total {total} | GPU {torch.cuda.get_device_name()}')
    history, done, started = [], 0, time.time()
    params = list(model.parameters())
    first_epoch, first_step, resumed = 1, 0, None
    if args.resume and (out / 'ckpt.pt').exists():
        resumed = torch.load(out / 'ckpt.pt', map_location='cuda', weights_only=False)
        model.load_state_dict(resumed['model'])
        opt.load_state_dict(resumed['opt'])
        sched.load_state_dict(resumed['sched'])
        rng.bit_generator.state = resumed['rng']
        first_epoch, first_step, history = resumed['epoch'], resumed['step'], resumed['history']
        say(f'resumed at epoch {first_epoch} step {first_step}')
    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        if resumed is not None and resumed['order'] is not None:      # stopped inside this epoch
            order, running, start = resumed['order'], resumed['running'], first_step
        else:
            order, running, start = rng.permutation(len(pair_q)), 0.0, 0
        resumed = None
        for i in range(start, steps_per_epoch):
            seqs = []
            for t in order[i * args.batch:(i + 1) * args.batch]:
                seqs += sample(t)
            loss = F.cross_entropy(forward(seqs).view(args.batch, args.group), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            done += 1
            if (i + 1) % 100 == 0:
                say(f'epoch {epoch} step {i + 1}/{steps_per_epoch} loss {running / (i + 1):.4f} '
                    f'{(time.time() - started) / done:.3f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB')
            if args.save_every and (i + 1) % args.save_every == 0 and i + 1 < steps_per_epoch:
                torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                            'rng': rng.bit_generator.state, 'epoch': epoch, 'step': i + 1, 'order': order,
                            'running': running, 'history': history}, out / 'ckpt.tmp')
                os.replace(out / 'ckpt.tmp', out / 'ckpt.pt')
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'args': vars(args)}, out / 'last.pt')
        entry = {'epoch': epoch, 'loss': running / steps_per_epoch}
        if args.save_every and epoch < args.epochs:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'rng': rng.bit_generator.state, 'epoch': epoch + 1, 'step': 0, 'order': None,
                        'running': 0.0, 'history': history + [entry]}, out / 'ckpt.tmp')
            os.replace(out / 'ckpt.tmp', out / 'ckpt.pt')
        if args.protocol == 'dev':
            entry.update(quick_eval(f'epoch {epoch} loss {entry["loss"]:.4f}'))
        else:
            say(f'epoch {epoch} loss {entry["loss"]:.4f}')
        history.append(entry)
        (out / 'history.json').write_text(json.dumps(history, indent=1))
    say(f'training time {(time.time() - started) / 60:.1f} min')


if __name__ == '__main__':
    main()
