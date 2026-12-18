"""Stage 2: cross-encoder reranker that also reads the reviews a candidate product already has.

Input of one (query, product) pair:
    [CLS] query reviews [SEP] product text [SEP] "other reviews of this product:" known reviews [SEP]
The last segment holds reviews of the labelled training instance of that product ("store"); products
without a labelled instance get the marker "no other reviews" instead. The model can therefore learn
  * the product text matches the query reviews, and
  * the known reviews of the product do / do not talk about the same product as the query reviews,
which is the evidence needed for queries whose product also appears in the training set.

Training (listwise softmax cross-entropy over 1 gold + G-1 first-stage negatives, Lecture 10/11).
Seen-product simulation: the five reviews of a labelled instance are split at random into a query
part (2-4 reviews) and, with probability --p-seen, a known-reviews part attached to the gold product;
otherwise the gold product is shown without reviews (as an unseen product). Negatives always carry
reviews of their own labelled instance when they have one. Query size and the number of known
reviews are sampled independently of the label, so they cannot leak it.

Self-training: --pseudo adds confident pseudo-labelled unlabelled queries; the student sees a random
review subset of the query (strong perturbation) half of the time.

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
    p.add_argument('--model', default='microsoft/deberta-v3-large')
    p.add_argument('--tokenizer', default=None, help='tokenizer (and token cache) to use when --model is a fine-tuned\n'
                   'checkpoint of another model, e.g. answerdotai/ModernBERT-large')
    p.add_argument('--cands', required=True, help='first_stage.py run (cands_<set>.npz)')
    p.add_argument('--protocol', default='dev', choices=['dev', 'all'])
    p.add_argument('--no-doc-reviews', action='store_true', help='plain reranker: product text only')
    p.add_argument('--p-seen', type=float, default=0.5)
    p.add_argument('--no-dates', action='store_true', help='do not write the month of a review in front of it')
    p.add_argument('--mrev', type=int, default=3, help='known reviews shown per product when scoring the test queries')
    p.add_argument('--mrev-held', type=int, default=2, help='the same for held-out sets (a divided instance has two)')
    p.add_argument('--init', default=None)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch', type=int, default=4, help='queries per step')
    p.add_argument('--group', type=int, default=12, help='candidates per query: 1 gold + (group-1) negatives')
    p.add_argument('--train-depth', type=int, default=40)
    p.add_argument('--qlen', type=int, default=352)
    p.add_argument('--dlen', type=int, default=176)
    p.add_argument('--rlen', type=int, default=224)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--warmup', type=float, default=0.1)
    p.add_argument('--eval-depth', type=int, default=20)
    p.add_argument('--eval-n', type=int, default=500, help='queries per set in the per-epoch check')
    p.add_argument('--score-depth', type=int, default=30)
    p.add_argument('--score-sets', default=None, help="default: dev5,seen3,dev3,val5,val3 (protocol dev) or test (all)")
    p.add_argument('--score-only', action='store_true')
    p.add_argument('--load', default=None, help='with --score-only: run whose checkpoint is used (default: --name)')
    p.add_argument('--shard', default=None, help='i/n: score only every n-th query starting at i (parallel scoring)')
    p.add_argument('--score-batch', type=int, default=128)
    p.add_argument('--pseudo', default=None, help='.npz with query (global rows) and item (product rows)')
    p.add_argument('--mix-temper', type=float, default=0.0, help='> 0: labelled queries are drawn with the importance\n'
                   'weights of the test category mix, raised to this power (matchlib.test_mix_weights)')
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--bench', type=int, default=0)
    p.add_argument('--limit', type=int, default=0, help='pilot runs: train on a random subset of N queries')
    p.add_argument('--easy-steps', type=int, default=0, help='curriculum for a backbone without reranking training: during\n'
                   'the first N steps part of the negatives are random products (share 0.75 -> 0)')
    p.add_argument('--save-every', type=int, default=500, help='steps between resumable checkpoints (ckpt.pt)')
    p.add_argument('--resume', action='store_true', help='continue from ckpt.pt of this run')
    p.add_argument('--chunk', type=int, default=0, help='forward a step in length-sorted chunks of this many sequences')
    p.add_argument('--dry', action='store_true', help='CPU check of the input construction (no model, random scores)')
    p.add_argument('--seed', type=int, default=M.SEED)
    return p.parse_args()


def main():
    args = parse()
    if args.score_sets is None:
        args.score_sets = 'dev5,seen3,dev3,val5,val3' if args.protocol == 'dev' else 'test'
    assert args.eval_depth >= 10, '--eval-depth must be at least 10 (the per-epoch check reads Recall@10)'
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
    use_rev = not args.no_doc_reviews
    catalog, train, test = M.load_data()
    n_train, n_items = len(train), len(catalog)
    n_queries = n_train + len(test)
    gold = M.gold_rows(catalog, train)
    P = M.Protocol(n_train, args.protocol)

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    tag = M.tok_tag(args.tokenizer or args.model)
    reviews = M.review_tokens(tok, tag, train, test)
    fields = M.product_tokens(tok, tag, catalog)
    bos, sep_id, eos, pad_id = M.specials(tok)
    mark_rev = tok('other reviews of this product:', add_special_tokens=False)['input_ids']
    mark_none = tok('no other reviews', add_special_tokens=False)['input_ids']
    D = [M.pack_product(fields, i, args.dlen, sep_id) for i in range(n_items)]

    # Month of every review ("Mar 2021:"), written in front of the review text. Reviews of one product are
    # close in time, so the dates of the query reviews and of the known reviews are evidence as well.
    use_dates = not args.no_dates
    month_ids, review_month = {}, None
    if use_dates:
        stamps = np.asarray([[r['timestamp'] for r in q['reviews']] for q in train + test], dtype='int64')
        review_month = stamps.astype('datetime64[ms]').astype('datetime64[M]').astype(np.int64)  # months since 1970-01
        names = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
        for month in np.unique(review_month):
            text = f'{names[int(month) % 12]} {1970 + int(month) // 12}:'
            month_ids[int(month)] = tok(text, add_special_tokens=False)['input_ids']

    def pack_reviews(row, keep, budget):
        """Like matchlib.pack_query, with the month of each review in front of it."""
        if not use_dates:
            return M.pack_query(reviews, row, budget, sep_id, keep)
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
        q = pack_reviews(int(q_row), q_keep, args.qlen)
        seq = bos + q + [sep_id] + D[int(prod)]
        n_query = len(bos) + len(q) + 1
        if use_rev:
            if d_row >= 0 and len(d_keep):
                seq = seq + [sep_id] + mark_rev + pack_reviews(int(d_row), d_keep, args.rlen - len(mark_rev))
            else:
                seq = seq + [sep_id] + mark_none
        seq = seq + eos
        return seq, [0] * n_query + [1] * (len(seq) - n_query)

    # dtype is explicit: some checkpoints (microsoft/deberta-v3-large) are stored in float16, and float16
    # parameters do not move under AdamW at lr 1e-5.
    seen_lengths = []
    if args.dry:
        model, use_types = None, True

        def forward(seqs, types):
            ids, mask, tt = M.pad_batch(seqs, pad_id, 'cpu', type_ids=types)
            assert ids.shape == mask.shape == tt.shape and int(mask.sum()) == sum(len(x) for x in seqs)
            seen_lengths.extend(len(x) for x in seqs)
            return torch.randn(len(seqs))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1, dtype=torch.float32,
                                                                   ignore_mismatched_sizes=True).cuda()
        assert all(w.dtype == torch.float32 for w in model.parameters())
        use_types = getattr(model.config, 'type_vocab_size', 0) >= 2
        longest = len(bos) + args.qlen + 1 + args.dlen + (1 + args.rlen if use_rev else 0) + len(eos)
        positions = getattr(model.config, 'max_position_embeddings', 0)
        if getattr(model.config, 'position_biased_input', True) and 0 < positions < 2048:   # absolute positions
            margin = 2 if 'roberta' in model.config.model_type else 0      # RoBERTa-style position ids start at 2
            assert longest <= positions - margin, f'inputs reach {longest} tokens, the model has {positions} positions: ' \
                                                  f'lower --qlen / --dlen / --rlen'
        if args.grad_ckpt:
            model.gradient_checkpointing_enable()
        def load_weights(path):
            state = torch.load(path, map_location='cuda', weights_only=True)
            trained_on = state.get('args', {}).get('protocol', 'dev')
            assert args.protocol == 'all' or trained_on == 'dev', f'{path} was trained on every label (protocol all)'
            model.load_state_dict(state['model'])

        if args.init:
            load_weights(args.init)
            say('initialised from', args.init)

        def forward_chunk(seqs, types):
            ids, mask, tt = M.pad_batch(seqs, pad_id, 'cuda', type_ids=types)
            kwargs = {'token_type_ids': tt} if use_types else {}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return model(input_ids=ids, attention_mask=mask, **kwargs).logits.float().view(-1)

        def forward(seqs, types):
            """Scores in the order of `seqs`; with --chunk the step is run in length-sorted pieces (less padding)."""
            if not args.chunk or len(seqs) <= args.chunk:
                return forward_chunk(seqs, types)
            order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
            parts = [forward_chunk([seqs[i] for i in order[a:a + args.chunk]], [types[i] for i in order[a:a + args.chunk]])
                     for a in range(0, len(order), args.chunk)]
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

    def shown(d_row, store, n_query=0):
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
        if model is not None:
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
        pairs = [(q, int(p)) for q in picks for p in cands[q, :depth]]
        built = []
        for q, p in pairs:
            d_row = int(store[p])
            built.append(build(rows[q], keeps[q], p, d_row, shown(d_row, store, len(keeps[q])) if d_row >= 0 else ()))
        order = np.argsort([-len(b[0]) for b in built], kind='stable')
        flat = np.empty(len(pairs), dtype=np.float32)
        for start in range(0, len(order), args.score_batch):
            idx = order[start:start + args.score_batch]
            flat[idx] = forward_chunk([built[i][0] for i in idx], [built[i][1] for i in idx]).cpu().numpy() \
                if model is not None else forward([built[i][0] for i in idx], [built[i][1] for i in idx]).numpy()
        return picks, cands[picks, :depth], flat.reshape(len(picks), depth)

    def rerank_metrics(name, picks, cands, scores):
        rows = set_views(name)[0][picks]
        order = np.argsort(-scores, axis=1, kind='stable')
        ks = tuple(k for k in (1, 5, 10, 20) if k <= cands.shape[1])
        return {'first': M.recall_table(cands, gold[rows], ks=ks),
                'rerank': M.recall_table(np.take_along_axis(cands, order, axis=1), gold[rows], ks=ks)}

    def quick_eval(label):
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

    if not args.score_only:
        # ----- training queries: labelled instances (+ pseudo-labelled unlabelled queries)
        tr_rows, tr_cands = [], {}
        for size in (5, 2):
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
        is_pseudo = np.zeros(len(pair_q), dtype=bool)
        p_show = 1.0
        if args.pseudo:
            with np.load(args.pseudo) as z:
                pq, pd_, pc = z['query'].astype(np.int64), z['item'].astype(np.int64), z['cands'].astype(np.int64)
            assert not set(pq.tolist()) & set(keep_of), 'pseudo-labels must not refer to labelled instances'
            for r, c in zip(pq, pc):
                tr_cands[int(r)] = c[:args.train_depth]
            pair_q, pair_d = np.concatenate([pair_q, pq]), np.concatenate([pair_d, pd_])
            is_pseudo = np.concatenate([is_pseudo, np.ones(len(pq), dtype=bool)])
            # A pseudo-labelled gold with a labelled instance would always show its reviews. Its share among the
            # pseudo-labels is not the share of seen products among the test queries (confident predictions point
            # at labelled products more often), so the reviews are shown with a probability that brings
            # P(gold shows reviews) back to --p-seen, the value used for the labelled queries.
            share = float((store_fit[pd_] >= 0).mean()) if len(pd_) else 0.0
            p_show = min(1.0, args.p_seen / max(share, 1e-6))
            say(f'pseudo-labelled queries {len(pq)} | pointing at a labelled product {share:.3f} | '
                f'their reviews are shown with probability {p_show:.3f}')
        if args.limit:
            keep = np.random.default_rng(args.seed).permutation(len(pair_q))[:args.limit]
            pair_q, pair_d, is_pseudo = pair_q[keep], pair_d[keep], is_pseudo[keep]
        rng = np.random.default_rng(args.seed)
        draw = None       # sampling distribution over the training queries (None = every query once per epoch)
        if args.mix_temper > 0:
            mix = M.test_mix_weights(train, args.mix_temper)
            w = np.where(pair_q < n_train, mix[np.minimum(pair_q, n_train - 1)], 1.0)   # pseudo-labelled test queries: 1
            draw = w / w.sum()
            say(f'category-mix sampling: effective sample size {1.0 / (draw ** 2).sum():.0f} of {len(pair_q)}')

        def pick(keep, size):
            return tuple(sorted(int(x) for x in rng.choice(keep, size, replace=False)))

        def sample(t, debug=False, easy=0.0):
            """One training group: sequences of the gold product followed by group-1 negatives."""
            qi, g = int(pair_q[t]), int(pair_d[t])
            if is_pseudo[t]:      # unlabelled query: all five reviews; the gold store instance is another instance
                q_keep = M.ALL5 if rng.random() < 0.5 else pick(M.ALL5, int(rng.integers(2, 5)))
                m = int(rng.integers(1, args.mrev + 1))
                j = int(store_fit[g])
                pos = (j, pick(keep_of[j], min(m, len(keep_of[j])))) if j >= 0 and rng.random() < p_show else (-1, ())
            else:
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
            if easy > 0:       # curriculum: some negatives are random products (easy to tell apart)
                swap = rng.random(args.group - 1) < easy
                random_items = rng.integers(0, n_items, args.group - 1)
                negatives = np.where(swap & (random_items != g), random_items, negatives)
            seqs, types = [], []
            for prod, shown_reviews in [(g, pos)] + [(int(p_), None) for p_ in negatives]:
                if shown_reviews is None:   # negative: reviews of its own labelled instance, if it has one
                    j = int(store_fit[prod])
                    shown_reviews = (j, pick(keep_of[j], min(m, len(keep_of[j])))) if j >= 0 else (-1, ())
                d_row, d_keep = shown_reviews
                s, t_ = build(qi, q_keep, prod, d_row, d_keep)
                seqs.append(s)
                types.append(t_)
            return (seqs, types, (qi, q_keep, pos)) if debug else (seqs, types)

        if args.dry:
            limit_len = len(bos) + args.qlen + 1 + args.dlen + (1 + args.rlen if use_rev else 0) + len(eos)
            n_groups, with_rev, gold_rev, lens = 400, 0, 0, []
            for t in rng.permutation(len(pair_q))[:n_groups]:
                seqs, types, (qi, q_keep, pos) = sample(t, debug=True)
                assert set(q_keep) <= set(keep_of.get(qi, M.ALL5))
                if pos[0] == qi:   # known reviews of the gold product come from the same instance: never the query's
                    assert not set(q_keep) & set(pos[1]) and set(pos[1]) <= set(keep_of[qi])
                assert len(seqs) == args.group and all(len(a) == len(b) for a, b in zip(seqs, types))
                assert max(len(x) for x in seqs) <= limit_len, (max(len(x) for x in seqs), limit_len)
                assert all(set(tt) <= {0, 1} and tt[0] == 0 and tt[-1] == 1 for tt in types)
                rev = [any(x[i:i + len(mark_rev)] == mark_rev for i in range(len(x) - len(mark_rev))) for x in seqs]
                with_rev += sum(rev[1:])
                gold_rev += rev[0]
                lens += [len(x) for x in seqs]
                forward(seqs, types)
            lens = np.asarray(lens)
            say(f'DRY train groups {n_groups}: tokens mean {lens.mean():.1f} p50 {np.median(lens):.0f} p90 '
                f'{np.percentile(lens, 90):.0f} max {lens.max()} (limit {limit_len}) | gold with reviews '
                f'{gold_rev / n_groups:.3f} | negatives with reviews {with_rev / (n_groups * (args.group - 1)):.3f}')
            for name in ('dev5', 'seen3', 'dev3'):
                seen_lengths.clear()
                picks, cands, scores = score(name, args.eval_depth, limit=100)
                m = rerank_metrics(name, picks, cands, scores)
                arr = np.asarray(seen_lengths)
                say(f'DRY score {name}: {scores.shape} tokens mean {arr.mean():.1f} max {arr.max()} | first '
                    + M.fmt(m['first']) + ' | random order ' + M.fmt(m['rerank']))
            return
        decay = [p for n, p in model.named_parameters() if p.ndim > 1]
        no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
        opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.01},
                                 {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr)
        steps_per_epoch = len(pair_q) // args.batch
        total = steps_per_epoch * args.epochs
        warm = max(1, int(total * args.warmup))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
        target = torch.zeros(args.batch, dtype=torch.long, device='cuda')
        say(f'training queries {len(pair_q)} steps/epoch {steps_per_epoch} total {total} | doc reviews {use_rev} '
            f'| GPU {torch.cuda.get_device_name()}')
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
                order = rng.permutation(len(pair_q)) if draw is None else rng.choice(len(pair_q), len(pair_q), p=draw)
                running, start = 0.0, 0
            resumed = None
            for i in range(start, steps_per_epoch):
                seqs, types = [], []
                step = (epoch - 1) * steps_per_epoch + i
                easy = 0.75 * max(0.0, 1.0 - step / args.easy_steps) if args.easy_steps else 0.0
                for t in order[i * args.batch:(i + 1) * args.batch]:
                    s, t_ = sample(t, easy=easy)
                    seqs += s
                    types += t_
                logits = forward(seqs, types).view(args.batch, args.group)
                loss = F.cross_entropy(logits, target)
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
                if args.save_every and (i + 1) % args.save_every == 0 and i + 1 < steps_per_epoch and not args.bench:
                    torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                                'rng': rng.bit_generator.state, 'epoch': epoch, 'step': i + 1, 'order': order,
                                'running': running, 'history': history}, out / 'ckpt.tmp')
                    os.replace(out / 'ckpt.tmp', out / 'ckpt.pt')
                if args.bench and done >= args.bench:
                    say(f'BENCH {(time.time() - started) / done:.3f}s/step peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB')
                    return
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'args': vars(args)}, out / 'last.pt')
            entry = {'epoch': epoch, 'loss': running / steps_per_epoch}
            if args.save_every and epoch < args.epochs:
                torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                            'rng': rng.bit_generator.state, 'epoch': epoch + 1, 'step': 0, 'order': None,
                            'running': 0.0, 'history': history + [entry]}, out / 'ckpt.tmp')
                os.replace(out / 'ckpt.tmp', out / 'ckpt.pt')
            if args.protocol == 'dev':
                entry.update(quick_eval(f'epoch {epoch} loss {running / steps_per_epoch:.4f}'))
            else:
                say(f'epoch {epoch} loss {running / steps_per_epoch:.4f}')
            history.append(entry)
            (out / 'history.json').write_text(json.dumps(history, indent=1))
        say(f'training time {(time.time() - started) / 60:.1f} min')
    else:
        source = M.EXP / (args.load or args.name)
        load_weights(source / 'last.pt')

    summary = {}
    suffix = '' if not args.shard else '_' + args.shard.replace('/', 'of')
    for name in [s for s in args.score_sets.split(',') if s]:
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


if __name__ == '__main__':
    main()
