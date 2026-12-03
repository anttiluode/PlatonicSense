"""Stage 11 - two sounds in Qwen's head: order, sameness, and duration as slots. (GPU, ~20-30 min)

Every earlier stage averaged a whole clip into ONE vector and put it into ONE placeholder token. The
paper's strongest perception result is not a label: in Qwen3-VL a rotated "elephant" added to the
LEFT half of the patches makes the model see an elephant on the left only (92%), and video models
align on Something-Something v2, where frame ORDER defines the action. Sol, Neon and Astra all
pointed at the same next step on 3 December: keep the sounds' positions inside Qwen and let its own
attention bind them. Three tests, all through bridges fitted on sound NAMES only (never on order,
sameness or duration), all patched at Qwen L8 from AST L12:

  1. ORDER  two fresh recordings, one of class A and one of B, each bridged into its own placeholder:
            "Sound: X then X\\nWhich came first, the A or the B? Answer: the"   (and "...came last...")
     Both slot orders (AB, BA), both name orders in the question. Per item:
            effect_q = margin(AB) - margin(BA),  margin = logit(A) - logit(B)
            READING  = (effect_first - effect_last) / 2   order understood: first and last flip sign
            SALIENCE = (effect_first + effect_last) / 2   one slot just counts more, whatever is asked
     The bridge is fitted without A and B. Ceilings: Qwen's own class-name activations patched into the
     slots (oracle), and the words themselves written in the prompt (text).

  2. SAME   two recordings of the same class vs one of A and one of B:
            "Were the two sounds made by the same kind of thing? Answer: yes/no", "...same or different?"
     AUC of the margin (same pairs vs different pairs). NOTE: a shuffled bridge is a linear map too, so
     it also keeps two cows closer to each other than a cow and an engine. If shuffled bridges do as well
     as the real one, Qwen is comparing the shape of what arrived, not its meaning. Both are informative.

  3. SLOTS  a truly shorter sound (Sol's hard cut, no fade): the clip from its onset, cut after k half-
     seconds (k = 1,2,3,4,6), then near-silence up to 3 s. The six 0.5 s slices of the AST's own time
     columns go into six placeholders ("Sound: X X X X X X") - against the old way, the whole clip
     averaged into one X. Asked "short or long?" and "quiet or loud?" (both orders). Effect = how fast
     the margin falls per second of sound. Neon's hypothesis: averaging mixes the sound with silence, so
     in the WHOLE form k moves "quiet" as much as "short"; in the SLOTS form, each sounding slot is as
     loud as before, so k should move "short" more than "quiet".

Every test runs at gain 1 (the bridge's output as fitted) and at an automatic gain that restores the
size ridge loses on held-out classes (leave-one-out ratio of true to predicted size, ~1/0.36 in the
audit). workspace.py found the weak size explains most of the ignition gap. p = share of shuffled-
bridge runs at least as large (bridges refitted on permuted class-name targets, same gain).

    python sequence.py                    (results/sequence.json)
    python sequence.py --perms 100        (tighter p-values, ~5x longer)
"""

import argparse
import json
import time

import numpy as np
import torch

from audit import TEMPLATES, ridge_fit
from common import DEFAULT_PROJECTOR, add_projector_to_path, save_json
from layers import auc
from listen import ESC_WORDS, stems
from quietshort import QUESTIONS as DUR_Q
from workspace import get_esc_split

SR = 16000
SLICE = 0.5              # seconds per slot
N_SLOTS = 6              # the slot window, 3 s
KS = (1, 2, 3, 4, 6)     # sounding slots in the hard-cut versions
SOUNDING = 0.2           # a slice "sounds" if its RMS is at least this share of the clip's loudest slice

ORDER_PAIRS = [("cow", "engine"), ("dog", "rain"), ("rooster", "helicopter"), ("cat", "train"),
               ("church_bells", "sea_waves"), ("crying_baby", "chainsaw"), ("sheep", "airplane"),
               ("cow", "sheep"), ("dog", "cat"), ("engine", "vacuum_cleaner"), ("rain", "sea_waves")]
WITHIN_KIND = {("cow", "sheep"), ("dog", "cat"), ("engine", "vacuum_cleaner"), ("rain", "sea_waves")}
ORDER_Q = {"first": ["\nWhich came first, the {a} or the {b}? Answer: the",
                     "\nWhich came first, the {b} or the {a}? Answer: the"],
           "last": ["\nWhich came last, the {a} or the {b}? Answer: the",
                    "\nWhich came last, the {b} or the {a}? Answer: the"]}
SAME_Q = [("\nWere the two sounds made by the same kind of thing? Answer:", " yes", " no"),
          ("\nWere the two sounds the same or different? Answer:", " same", " different")]


# ------------------------------------------------------------------ pure parts (tests/test_sequence.py)

def column_states(h, f_dim, t_dim):
    """AST patch states [B, F*T, d] (frequency-major, as ASTPatchEmbeddings flattens them) -> [B, T, d]."""
    B, n, d = h.shape
    assert n == f_dim * t_dim, f"{n} patches, expected {f_dim} x {t_dim}"
    return h.reshape(B, f_dim, t_dim, d).mean(1)


def slice_states(cols, n_slices, per):
    """[B, T, d] time columns -> [B, n_slices, d], each the mean of `per` consecutive columns."""
    return torch.stack([cols[:, j * per:(j + 1) * per].mean(1) for j in range(n_slices)], 1)


def slice_rms(x, n, sr=SR):
    w = int(SLICE * sr)
    return np.array([np.sqrt(np.mean(x[j * w:(j + 1) * w].astype(np.float64) ** 2) + 1e-12)
                     if len(x[j * w:(j + 1) * w]) else 0.0 for j in range(n)])


def sounding(x, n, sr=SR):
    r = slice_rms(x, n, sr)
    return r >= SOUNDING * r.max()


def onset_ok(x, need=N_SLOTS, sr=SR):
    """(first sounding slice, whether `need` slices from it all sound) - clips that can be cut k = 1..need."""
    n = len(x) // int(SLICE * sr)
    if n < need:
        return 0, False
    s = sounding(x, n, sr)
    on = int(np.argmax(s))
    return on, bool(on + need <= n and s[on:on + need].all())


def hard_cut(x, on, k, rng, total=N_SLOTS, sr=SR, floor=1e-4):
    """The clip from slice `on`, cut after k slices, then near-silence (not digital zeros) up to `total`."""
    w = int(SLICE * sr)
    out = (floor * rng.standard_normal(total * w)).astype(np.float32)
    out[:k * w] = x[on * w:(on + k) * w]
    return out


def order_parts(e_first, e_last):
    """effect = margin(AB) - margin(BA), margin = logit(A) - logit(B). First wants +, last wants -."""
    return (e_first - e_last) / 2, (e_first + e_last) / 2         # reading, salience


def slopes(xs, M):
    """Least-squares slope of each row of M [n, len(xs)] on xs."""
    xs = np.asarray(xs, dtype=float)
    xc = xs - xs.mean()
    return (M - M.mean(1, keepdims=True)) @ xc / (xc @ xc)


class Bridge:
    """Ridge from hearing-state class centroids to Qwen's class-name activations, optionally on shuffled targets."""

    def __init__(self, X, Y, rng=None):
        if rng is not None:
            Y = Y[rng.permutation(len(Y))]
        self.X, self.Y = X, Y
        self.mx, self.my, self.W = ridge_fit(X, Y)

    def __call__(self, H, gain=1.0):
        return self.my + gain * ((H - self.mx) @ self.W.T)

    def loo_gain(self):
        """Median over fitting classes of |true - mean| / |predicted - mean| with that class left out."""
        r = []
        for i in range(len(self.X)):
            k = np.arange(len(self.X)) != i
            mx, my, W = ridge_fit(self.X[k], self.Y[k])
            p = (self.X[i] - mx) @ W.T
            r.append(np.linalg.norm(self.Y[i] - my) / (np.linalg.norm(p) + 1e-12))
        return float(np.median(r))


class SlotPatcher:
    """At layer li, replace the states at positions `pos` with T [batch, len(pos), d]."""

    def __init__(self, model, li):
        self.T, self.pos = None, None
        model.model.layers[li].register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        if self.T is None:
            return out
        is_tuple = isinstance(out, tuple)
        h = (out[0] if is_tuple else out).clone()
        h[:, self.pos] = self.T.to(h.dtype)
        return (h,) + tuple(out[1:]) if is_tuple else h


def pvalue(real, null):
    null = np.asarray(null, dtype=float)
    return float((np.sum(null >= real) + 1) / (len(null) + 1))


# ------------------------------------------------------------------ the run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--fit-per-class", type=int, default=10)
    ap.add_argument("--test-per-class", type=int, default=10)
    ap.add_argument("--ast-layer", type=int, default=12)
    ap.add_argument("--qwen-layer", type=int, default=8)
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--max-dur", type=int, default=200, help="most clips used in the slots test")
    ap.add_argument("--skip", default="", help="comma list of parts to skip: order,same,slots")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/sequence.json")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.split(",")))
    add_projector_to_path(a.projector)
    from jlens import load_lm
    from receivers import audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(a.meta, encoding="utf-8"))
    t0 = time.time()

    # ---- hearing: whole-clip states (as in every earlier stage) and 0.5 s slice states
    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])
    cfg = ast.model.config
    f_dim = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
    t_dim = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
    per = max(1, int(round(SLICE / (cfg.time_stride * 0.01))))          # time columns per slot (10 ms frames)
    n_sl = min(10, t_dim // per)

    def hear(wavs):
        whole, sl = [], []
        with torch.no_grad():
            for b in audio_batches(proc, wavs):
                hs = ast.model(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states
                h = hs[a.ast_layer][:, ast.n_prefix:].float()
                whole.append(h.mean(1).cpu().numpy())
                sl.append(slice_states(column_states(h, f_dim, t_dim), n_sl, per).cpu().numpy())
        return np.concatenate(whole).astype(np.float64), np.concatenate(sl).astype(np.float64)

    clips = get_esc_split(a.fit_per_class + a.test_per_class, seed=7)       # the split of stages 9 and 10
    seen, split = {}, []
    for c, _ in clips:
        seen[c] = seen.get(c, 0) + 1
        split.append("fit" if seen[c] <= a.fit_per_class else "test")
    cls = [c for c, _ in clips]
    fit_i = [i for i, s in enumerate(split) if s == "fit"]
    test_i = [i for i, s in enumerate(split) if s == "test"]
    W_fit, S_fit = hear([clips[i][1] for i in fit_i])
    W_test, _ = hear([clips[i][1] for i in test_i])
    snd_fit = [sounding(clips[i][1], n_sl) for i in fit_i]
    rng = np.random.default_rng(3)
    dur = []
    for r, i in enumerate(test_i):
        on, ok = onset_ok(clips[i][1])
        if ok:
            dur.append((r, on))
    dur = dur[:a.max_dur]
    if "slots" not in skip and dur:
        Wc, Sc = hear([hard_cut(clips[test_i[r]][1], on, k, rng) for r, on in dur for k in KS])
        Wc = Wc.reshape(len(dur), len(KS), -1)
        Sc = Sc[:, :N_SLOTS].reshape(len(dur), len(KS), N_SLOTS, -1)
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"[hearing] AST L{a.ast_layer}: {f_dim} x {t_dim} patches, {per} time columns per {SLICE} s slot; "
          f"{len(fit_i)} fit + {len(test_i)} fresh clips; {len(dur)} clips sound for {N_SLOTS * SLICE:.0f} s from "
          f"onset (slots test)  ({time.time() - t0:.0f}s)")

    # ---- Qwen: class names, their activations at the patch layer
    tok, lm = load_lm(meta["language"]["model"], dev)
    li = a.qwen_layer

    def one_token(w):
        t = tok.encode(w if w.startswith(" ") else " " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(w) for w in ESC_WORDS[c])]
    name = {c: next(w for w in ESC_WORDS[c] if one_token(w)) for c in classes}
    acts = {}
    with torch.no_grad():
        for c in classes:
            per_t = []
            for tpl in TEMPLATES:
                ids = tok(tpl.format(w=name[c]), return_tensors="pt").input_ids
                pos = [k for k, t in enumerate(ids[0].tolist()) if t == one_token(name[c])]
                if pos:
                    hs = lm(input_ids=ids.to(dev), output_hidden_states=True).hidden_states
                    per_t.append(hs[li + 1][0, pos[0]].float().cpu().numpy())
            acts[c] = np.mean(per_t, 0).astype(np.float64)
    rows = {c: [k for k, i in enumerate(fit_i) if cls[i] == c] for c in classes}
    cent_w = {c: W_fit[rows[c]].mean(0) for c in classes}
    cent_s = {}
    for c in classes:
        sl = [S_fit[k][snd_fit[k]] for k in rows[c]]
        cent_s[c] = np.concatenate(sl).mean(0)
    test_rows = {c: [r for r, i in enumerate(test_i) if cls[i] == c] for c in classes}

    pre = tok.encode("Sound:", add_special_tokens=False)
    X_ID = tok.encode(" X", add_special_tokens=False)[0]
    P = SlotPatcher(lm, li)

    def build(n, sep, post, fill=None):
        ids, pos = list(pre), []
        for j in range(n):
            if j and sep:
                ids += tok.encode(sep, add_special_tokens=False)
            pos.append(len(ids))
            ids += [X_ID] if fill is None else fill[j]
        return ids + tok.encode(post, add_special_tokens=False), pos

    @torch.no_grad()
    def margins(slot_vecs, ids, pos, cols):
        """slot_vecs [N, n_slots, d] patched at `pos` (None: no patch, one row) -> logit(cols[0]) - logit(cols[1])."""
        idt = torch.tensor([ids], device=dev)
        if slot_vecs is None:
            lg = lm(input_ids=idt).logits[0, -1, cols].float().cpu().numpy()
            return np.array([lg[0] - lg[1]])
        out = []
        for s in range(0, len(slot_vecs), a.batch):
            V = torch.as_tensor(np.asarray(slot_vecs[s:s + a.batch]), dtype=torch.float32, device=dev)
            P.T, P.pos = V, pos
            lg = lm(input_ids=idt.repeat(len(V), 1)).logits[:, -1, cols].float().cpu().numpy()
            out.append(lg[:, 0] - lg[:, 1])
        P.T = None
        return np.concatenate(out)

    for _, y, n in SAME_Q + [f for fs in DUR_Q.values() for f in fs]:
        if one_token(y) is None or one_token(n) is None:
            raise SystemExit(f"'{y}' / '{n}' are not single tokens for this tokenizer")
    rep = dict(ast_layer=a.ast_layer, qwen_layer=li, perms=a.perms, slot_seconds=SLICE, order={}, same={}, slots={})
    GAINS = ("1", "auto")

    def held_bridges(held, cent):
        hold = set().union(*[stems(name[c]) for c in held])
        tr = [k for k in classes if k not in held and name[k] not in hold]
        X = np.array([cent[k] for k in tr])
        Y = np.array([acts[k] for k in tr])
        real = Bridge(X, Y)
        return real, [Bridge(X, Y, np.random.default_rng(500 + p)) for p in range(a.perms)], real.loo_gain()

    # ---- 1 and 2: two recordings, one bridge without both classes
    pairs = [(A, B) for A, B in ORDER_PAIRS if A in classes and B in classes and name[A] != name[B]
             and len(test_rows[A]) >= 2 and len(test_rows[B]) >= 2]
    if pairs and not {"order", "same"} <= skip:
        print(f"\n== 1-2. two recordings in two slots (AST{a.ast_layer} -> Qwen L{li}); bridge fitted without both "
              f"classes; {a.perms} shuffled bridges")
    agg = {g: dict(read=[], pair_read=[], sal=[], null_read=np.zeros(a.perms), same_m=[], diff_m=[], null_auc=[],
                   within=[], cross=[]) for g in GAINS}
    for A, B in pairs:
        real, nulls, g_auto = held_bridges([A, B], cent_w)
        gains = {"1": 1.0, "auto": g_auto}
        ra, rb = test_rows[A], test_rows[B]
        n = min(len(ra), len(rb))
        cols = [one_token(name[A]), one_token(name[B])]
        prompts = {q: [build(2, " then", f.format(a=name[A], b=name[B])) for f in forms] for q, forms in ORDER_Q.items()}

        def order(sA, sB):
            E = {}
            for q, pr in prompts.items():
                E[q] = np.mean([margins(np.stack([sA, sB], 1), ids, pos, cols)
                                - margins(np.stack([sB, sA], 1), ids, pos, cols) for ids, pos in pr], 0)
            return order_parts(E["first"], E["last"])

        same_items = [(ra[k], ra[(k + 1) % len(ra)], "A") for k in range(len(ra))] + \
                     [(rb[k], rb[(k + 1) % len(rb)], "B") for k in range(len(rb))]
        diff_items = [(ra[k], rb[k]) for k in range(n)]
        same_prompts = [(build(2, " and", post), [one_token(y), one_token(no)]) for post, y, no in SAME_Q]

        def sameness(f, g):
            def m(items):
                V = np.stack([np.stack([f(W_test[x], g), f(W_test[y], g)]) for x, y in items])
                return np.mean([margins(V, ids, pos, c) for (ids, pos), c in same_prompts], 0)
            ms = m([(x, y) for x, y, _ in same_items])
            md = (m(diff_items) + m([(y, x) for x, y in diff_items])) / 2
            return ms, md

        res = {}
        for gname, g in gains.items():
            if "order" not in skip:
                read, sal = order(real(W_test[ra[:n]], g), real(W_test[rb[:n]], g))
                nr = np.array([order(f(W_test[ra[:n]], g), f(W_test[rb[:n]], g))[0].mean() for f in nulls])
                res[f"order gain {gname}"] = dict(reading=float(read.mean()), frac_right=float((read > 0).mean()),
                                                  salience=float(sal.mean()), null_mean=float(nr.mean()),
                                                  null_max=float(nr.max()), p=pvalue(read.mean(), nr), n=int(n))
                agg[gname]["read"] += list(read)
                agg[gname]["pair_read"].append(read.mean())
                agg[gname]["sal"] += list(sal)
                agg[gname]["null_read"] += nr
            if "same" not in skip:
                ms, md = sameness(real, g)
                au = auc(ms, md)
                na = [auc(*sameness(f, g)) for f in nulls]
                res[f"same gain {gname}"] = dict(auc=au, null_mean=float(np.mean(na)), p=pvalue(au, na),
                                                 n_same=len(ms), n_diff=len(md))
                agg[gname]["same_m"] += list(ms)
                agg[gname]["diff_m"] += list(md)
                agg[gname]["null_auc"].append(na)
                agg[gname]["within" if (A, B) in WITHIN_KIND else "cross"].append(au)
        res["gain_auto"] = g_auto
        if "order" not in skip:                                   # ceilings: Qwen's own activations, the words
            o_read, o_sal = order(np.array([acts[A]]), np.array([acts[B]]))
            tA = tok.encode(" " + name[A], add_special_tokens=False)
            tB = tok.encode(" " + name[B], add_special_tokens=False)
            E = {}
            for q, forms in ORDER_Q.items():
                E[q] = np.mean([margins(None, *build(2, " then", f.format(a=name[A], b=name[B]), [tA, tB]), cols)
                                - margins(None, *build(2, " then", f.format(a=name[A], b=name[B]), [tB, tA]), cols)
                                for f in forms], 0)
            t_read, t_sal = order_parts(E["first"], E["last"])
            res["order oracle"] = dict(reading=float(o_read[0]), salience=float(o_sal[0]))
            res["order text"] = dict(reading=float(t_read[0]), salience=float(t_sal[0]))
        rep["order" if "order" not in skip else "same"][f"{A}/{B}"] = res
        line = f"   {A + ' / ' + B:28s}"
        if "order" not in skip:
            r1, r2 = res["order gain 1"], res["order gain auto"]
            line += (f" order reading {r1['reading']:+.2f} ({100 * r1['frac_right']:.0f}%, p {r1['p']:.2f}) | auto "
                     f"x{g_auto:.1f} {r2['reading']:+.2f} (p {r2['p']:.2f}) | oracle {res['order oracle']['reading']:+.2f}"
                     f" text {res['order text']['reading']:+.2f}")
        if "same" not in skip:
            s1 = res["same gain 1"]
            line += f" | same AUC {s1['auc']:.2f} (shuffled {s1['null_mean']:.2f})"
        print(line)
    if pairs and "order" not in skip:
        print("   all pairs, order READING (first and last flip) and SALIENCE (one slot counts more), nats:")
        tot = {}
        for g in GAINS:
            r = np.array(agg[g]["read"])
            rm = float(np.mean(agg[g]["pair_read"]))               # mean of pair means, as the null is
            nr = agg[g]["null_read"] / len(pairs)
            tot[g] = dict(reading=rm, frac_right=float((r > 0).mean()),
                          salience=float(np.mean(agg[g]["sal"])), null_mean=float(nr.mean()),
                          null_max=float(nr.max()), p=pvalue(rm, nr))
            print(f"      gain {g:4s} reading {rm:+.3f} ({100 * (r > 0).mean():.0f}% of items right), salience "
                  f"{tot[g]['salience']:+.3f}; shuffled reading {nr.mean():+.3f} (max {nr.max():+.3f}), p = {tot[g]['p']:.3f}")
        rep["order_all"] = tot
    if pairs and "same" not in skip:
        tot = {}
        for g in GAINS:
            au = auc(agg[g]["same_m"], agg[g]["diff_m"])
            na = np.array(agg[g]["null_auc"])                    # [pairs, perms]
            tot[g] = dict(auc_pooled=au, auc_within_kind=float(np.mean(agg[g]["within"] or [np.nan])),
                          auc_cross_kind=float(np.mean(agg[g]["cross"] or [np.nan])),
                          mean_pair_auc=float(np.mean(agg[g]["within"] + agg[g]["cross"])),
                          null_mean_pair_auc=float(na.mean()),
                          p_mean_pair_auc=pvalue(np.mean(agg[g]["within"] + agg[g]["cross"]), na.mean(0)))
            print(f"   same/different, gain {g:4s}: pooled AUC {au:.2f}; mean per pair {tot[g]['mean_pair_auc']:.2f} "
                  f"(cross-kind {tot[g]['auc_cross_kind']:.2f}, within-kind {tot[g]['auc_within_kind']:.2f}); shuffled "
                  f"bridges {tot[g]['null_mean_pair_auc']:.2f}, p = {tot[g]['p_mean_pair_auc']:.3f}")
        rep["same_all"] = tot
        print(f"   ({time.time() - t0:.0f}s)")

    # ---- 3. duration as slots (a hard cut), against the whole-clip average
    if "slots" not in skip and dur:
        Xw = np.array([cent_w[c] for c in classes])
        Xs = np.array([cent_s[c] for c in classes])
        Y = np.array([acts[c] for c in classes])
        forms = {"whole": (Bridge(Xw, Y), [Bridge(Xw, Y, np.random.default_rng(900 + p)) for p in range(a.perms)],
                           Wc[:, :, None, :], 1),
                 "slots": (Bridge(Xs, Y), [Bridge(Xs, Y, np.random.default_rng(900 + p)) for p in range(a.perms)],
                           Sc, N_SLOTS)}
        secs = [SLICE * k for k in KS]
        print(f"\n== 3. duration as a hard cut, {len(dur)} fresh clips x k = {KS} sounding slots of {SLICE} s (rest: "
              f"near-silence to {N_SLOTS * SLICE:.0f} s); one bridge for every clip")
        print("   effect = how fast the margin toward 'short' / 'quiet' FALLS per second of sound (+ = less sound -> "
              "more 'short'/'quiet')")
        for fname, (real, nulls, H, ns) in forms.items():
            g_auto = real.loo_gain()
            for gname, g in (("1", 1.0), ("auto", g_auto)):
                for q, qforms in DUR_Q.items():
                    pr = [(build(ns, None, post), [one_token(y), one_token(no)]) for post, y, no in qforms]

                    def eff(f):
                        V = f(H.reshape(-1, H.shape[-1]), g).reshape(len(dur) * len(KS), ns, -1)
                        m = np.mean([margins(V, ids, pos, c) for (ids, pos), c in pr], 0).reshape(len(dur), len(KS))
                        return -slopes(secs, m), m
                    e, m = eff(real)
                    ne = np.array([eff(f)[0].mean() for f in nulls])
                    rep["slots"][f"{fname} gain {gname} {q}"] = dict(
                        effect=float(e.mean()), frac_positive=float((e > 0).mean()), null_mean=float(ne.mean()),
                        null_min=float(ne.min()), null_max=float(ne.max()), p=pvalue(e.mean(), ne),
                        mean_margin_by_k={str(k): float(m[:, j].mean()) for j, k in enumerate(KS)}, gain=g)
                    print(f"   {fname:5s} gain {gname:4s}" + (f" (x{g:.1f})" if gname == "auto" else "        ")
                          + f" {q:14s} {e.mean():+.3f} nats/s, {100 * (e > 0).mean():.0f}% of clips; shuffled "
                          f"{ne.mean():+.3f} ({ne.min():+.3f}..{ne.max():+.3f}), p = {pvalue(e.mean(), ne):.3f}")
        print(f"   ({time.time() - t0:.0f}s)")
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
