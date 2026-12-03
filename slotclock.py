"""Stage 12 - what did the slots carry: time, amount, or silence? (GPU, ~20-30 min)

Stage 11 found that six 0.5 s slots of a hard-cut sound move Qwen's "quiet or loud?" strongly (+0.85 nats/s) and
"short or long?" hardly, while ONE averaged token moves "short" and not "quiet". Four checks, one per question
raised on 3 December:

  A. SILENCE (Neon's trap)  k of 6 slots sound. The other 6-k slots are
        patched   the bridged AST state of near-silence (Stage 11 as it was)
        empty     left as the plain placeholder " X": nothing arrived
        dropped   not there at all: the prompt has only k placeholders
     If "loud" grows with k in all three, Qwen sums the sounding slots. If it vanishes when the silence vectors
     go, the silence vectors were pulling toward "quiet". Also printed: which class names the bridged silence
     lands nearest to.

  B. TIME vs DENSITY (Sol's 2 x 2, the WidePresent event-density test reborn)  the same clip cut at D = 0.8 s
     or 1.6 s (then near-silence), sent as N = 4 or 8 slots that split D evenly (slot windows 0.1-0.4 s of
     the AST's own time columns). The prompt always has 8 placeholders; the ones beyond N stay plain " X".
        duration effect = margin(0.8 s) - margin(1.6 s), averaged over N   (+ = shorter -> more short/quiet)
        density effect  = margin(N=4)  - margin(N=8),   averaged over D   (+ = fewer slots -> more short/quiet)
     Duration following D means Qwen reads physical time; following N means it reads how much evidence came.

  C. THE ENTRY LAYER (Neon)  Stage 11's order test at Qwen L4 as well as L8: sound (gain 1), the oracle
     (Qwen's own class-name activations in the slots) and the written words. Is the oracle's weak order reading
     (median 1.0 nats against 3.9 for words) a cost of entering at L8, after Qwen's early binding is done?

  D. THE GEOMETRY OF CHANGES (Sol)  does a change in a sound, carried by the bridge fitted on NAMES, point the
     same way as the change in words? For each clip: bridge(state(long cut) - state(short cut)) and
     bridge(state(original) - state(turned down x0.1)); against Qwen's own activation differences
     act("long") - act("short"), act("loud") - act("quiet"), and an unrelated pair act("happy") - act("sad").
     A 2 x 3 table of mean cosines, each against shuffled bridges. Diagonal = the change crossed as itself.

    python slotclock.py                 (results/slotclock.json)
    python slotclock.py --skip C        (parts to skip: A,B,C,D)
"""

import argparse
import json
import time

import numpy as np
import torch

from audit import TEMPLATES, ridge_fit
from common import DEFAULT_PROJECTOR, add_projector_to_path, save_json
from listen import ESC_WORDS, stems
from quietshort import QUESTIONS as DUR_Q
from sequence import (KS, N_SLOTS, ORDER_PAIRS, ORDER_Q, SLICE, SR, WITHIN_KIND, Bridge, SlotPatcher, column_states,
                      hard_cut, onset_ok, order_parts, pvalue, slopes, sounding)
from workspace import get_esc_split

B_DUR = (0.8, 1.6)          # seconds of sound in part B
B_N = (4, 8)                # slots that split it
B_TOTAL = 8                 # placeholders in every part-B prompt
ADJ_TEMPLATES = ["The sound was {w}.", "It was a {w} sound.", "I heard a {w} noise.", "That noise was very {w}.",
                 "A {w} sound came from the next room."]
CHANGES = {"duration": ("long", "short"), "loudness": ("loud", "quiet"), "unrelated": ("happy", "sad")}


# ------------------------------------------------------------------ pure parts (tests/test_slotclock.py)

def cut_at(x, on_sample, seconds, rng, total=3.0, sr=SR, floor=1e-4):
    """The clip from `on_sample` for `seconds`, then near-silence up to `total` seconds."""
    out = (floor * rng.standard_normal(int(total * sr))).astype(np.float32)
    n = int(seconds * sr)
    out[:n] = x[on_sample:on_sample + n]
    return out


def windows(cols, n, width):
    """[B, T, d] time columns -> [B, n, d]: n consecutive windows of `width` columns from the start."""
    return np.stack([cols[:, j * width:(j + 1) * width].mean(1) for j in range(n)], 1)


def main_effects(m):
    """m: {(D, N): [clips]} for D in B_DUR, N in B_N -> (duration effect, density effect, interaction) per clip."""
    (d0, d1), (n0, n1) = B_DUR, B_N
    dur = (m[(d0, n0)] + m[(d0, n1)] - m[(d1, n0)] - m[(d1, n1)]) / 2
    den = (m[(d0, n0)] + m[(d1, n0)] - m[(d0, n1)] - m[(d1, n1)]) / 2
    inter = (m[(d0, n0)] - m[(d0, n1)]) - (m[(d1, n0)] - m[(d1, n1)])
    return dur, den, inter


def mean_cos(A, b):
    """Mean cosine of the rows of A with vector b."""
    return float(np.mean((A @ b) / (np.linalg.norm(A, axis=1) * np.linalg.norm(b) + 1e-12)))


# ------------------------------------------------------------------ the run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--fit-per-class", type=int, default=10)
    ap.add_argument("--test-per-class", type=int, default=10)
    ap.add_argument("--ast-layer", type=int, default=12)
    ap.add_argument("--qwen-layer", type=int, default=8)
    ap.add_argument("--entry-layers", default="4,8", help="Qwen layers for part C")
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--max-dur", type=int, default=150, help="most clips in parts A, B and D")
    ap.add_argument("--skip", default="", help="comma list of parts to skip: A,B,C,D")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/slotclock.json")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.upper().split(",")))
    entry = [int(x) for x in a.entry_layers.split(",")]
    add_projector_to_path(a.projector)
    from jlens import load_lm
    from receivers import audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(a.meta, encoding="utf-8"))
    t0 = time.time()

    # ---- hearing
    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])
    cfg = ast.model.config
    f_dim = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
    t_dim = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
    col_dt = cfg.time_stride * 0.01                                  # seconds per time column (10 ms frames)
    per = max(1, int(round(SLICE / col_dt)))                         # columns per 0.5 s slot
    n_cols = min(t_dim, per * 10)
    n_sl = n_cols // per

    def hear(wavs):
        whole, cols = [], []
        with torch.no_grad():
            for b in audio_batches(proc, wavs):
                hs = ast.model(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states
                h = hs[a.ast_layer][:, ast.n_prefix:].float()
                whole.append(h.mean(1).cpu().numpy())
                cols.append(column_states(h, f_dim, t_dim)[:, :n_cols].cpu().numpy())
        return np.concatenate(whole).astype(np.float64), np.concatenate(cols).astype(np.float64)

    clips = get_esc_split(a.fit_per_class + a.test_per_class, seed=7)       # the split of stages 9-11
    seen, split = {}, []
    for c, _ in clips:
        seen[c] = seen.get(c, 0) + 1
        split.append("fit" if seen[c] <= a.fit_per_class else "test")
    cls = [c for c, _ in clips]
    fit_i = [i for i, s in enumerate(split) if s == "fit"]
    test_i = [i for i, s in enumerate(split) if s == "test"]
    W_fit, C_fit = hear([clips[i][1] for i in fit_i])
    S_fit = windows(C_fit, n_sl, per)
    snd_fit = [sounding(clips[i][1], n_sl) for i in fit_i]
    W_test, _ = hear([clips[i][1] for i in test_i])
    dur = [(r, on) for r, i in enumerate(test_i) for on, ok in [onset_ok(clips[i][1])] if ok][:a.max_dur]
    rng = np.random.default_rng(3)
    w = int(SLICE * SR)
    xs = [clips[test_i[r]][1] for r, _ in dur]
    ons = [on * w for _, on in dur]
    H = {}
    if dur and "A" not in skip:
        _, Ca = hear([hard_cut(x, on // w, k, rng) for x, on in zip(xs, ons) for k in KS])
        H["A"] = windows(Ca, N_SLOTS, per).reshape(len(dur), len(KS), N_SLOTS, -1)
    if dur and "B" not in skip:
        _, Cb = hear([cut_at(x, on, D, rng) for x, on in zip(xs, ons) for D in B_DUR])
        Cb = Cb.reshape(len(dur), len(B_DUR), n_cols, -1)
        H["B"] = {}
        for j, D in enumerate(B_DUR):
            for N in B_N:
                width = max(1, int(round(D / N / col_dt)))
                H["B"][(D, N)] = windows(Cb[:, j], N, width)
    if dur and "D" not in skip:
        Wd, _ = hear([cut_at(x, on, s, rng) for x, on in zip(xs, ons) for s in (0.5, 2.5)])
        Wd = Wd.reshape(len(dur), 2, -1)
        Wl, _ = hear([y for x, on in zip(xs, ons) for y in (x, (0.1 * x).astype(np.float32))])
        Wl = Wl.reshape(len(dur), 2, -1)
        H["D"] = {"duration": Wd[:, 1] - Wd[:, 0], "loudness": Wl[:, 0] - Wl[:, 1]}
    _, C_sil = hear([(1e-4 * np.random.default_rng(11).standard_normal(3 * SR)).astype(np.float32)])
    sil = windows(C_sil, N_SLOTS, per)[0].mean(0)
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"[hearing] AST L{a.ast_layer}: {f_dim} x {t_dim} patches, {col_dt:.2f} s per column; {len(fit_i)} fit + "
          f"{len(test_i)} fresh clips; {len(dur)} clips sound for {N_SLOTS * SLICE:.0f} s from onset ({time.time() - t0:.0f}s)")

    # ---- Qwen
    tok, lm = load_lm(meta["language"]["model"], dev)

    def one_token(wd):
        t = tok.encode(wd if wd.startswith(" ") else " " + wd, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(x) for x in ESC_WORDS[c])]
    name = {c: next(x for x in ESC_WORDS[c] if one_token(x)) for c in classes}
    layers = sorted(set(entry) | {a.qwen_layer})

    @torch.no_grad()
    def word_acts(word, templates):
        per_l = {li: [] for li in layers}
        for tpl in templates:
            ids = tok(tpl.format(w=word), return_tensors="pt").input_ids
            pos = [k for k, t in enumerate(ids[0].tolist()) if t == one_token(word)]
            if pos:
                hs = lm(input_ids=ids.to(dev), output_hidden_states=True).hidden_states
                for li in layers:
                    per_l[li].append(hs[li + 1][0, pos[0]].float().cpu().numpy())
        return {li: np.mean(v, 0).astype(np.float64) for li, v in per_l.items()}

    acts = {c: word_acts(name[c], TEMPLATES) for c in classes}
    li = a.qwen_layer
    rows = {c: [k for k, i in enumerate(fit_i) if cls[i] == c] for c in classes}
    cent_w = {c: W_fit[rows[c]].mean(0) for c in classes}
    cent_s = {c: np.concatenate([S_fit[k][snd_fit[k]] for k in rows[c]]).mean(0) for c in classes}
    test_rows = {c: [r for r, i in enumerate(test_i) if cls[i] == c] for c in classes}

    pre = tok.encode("Sound:", add_special_tokens=False)
    X_ID = tok.encode(" X", add_special_tokens=False)[0]
    patchers = {l: SlotPatcher(lm, l) for l in layers}

    def build(n, sep, post, fill=None):
        ids, pos = list(pre), []
        for j in range(n):
            if j and sep:
                ids += tok.encode(sep, add_special_tokens=False)
            pos.append(len(ids))
            ids += [X_ID] if fill is None else fill[j]
        return ids + tok.encode(post, add_special_tokens=False), pos

    @torch.no_grad()
    def margins(vecs, ids, pos, cols, layer=li):
        """vecs [N, len(pos), d] patched at `pos` in `layer` (None: one unpatched run) -> logit diff."""
        idt = torch.tensor([ids], device=dev)
        if vecs is None or len(pos) == 0:
            lg = lm(input_ids=idt).logits[0, -1, cols].float().cpu().numpy()
            return np.full(1 if vecs is None else len(vecs), lg[0] - lg[1])
        P, out = patchers[layer], []
        for s in range(0, len(vecs), a.batch):
            V = torch.as_tensor(np.asarray(vecs[s:s + a.batch]), dtype=torch.float32, device=dev)
            P.T, P.pos = V, pos
            lg = lm(input_ids=idt.repeat(len(V), 1)).logits[:, -1, cols].float().cpu().numpy()
            out.append(lg[:, 0] - lg[:, 1])
        P.T = None
        return np.concatenate(out)

    for _, y, n in [f for fs in DUR_Q.values() for f in fs]:
        if one_token(y) is None or one_token(n) is None:
            raise SystemExit(f"'{y}' / '{n}' are not single tokens for this tokenizer")
    Y = np.array([acts[c][li] for c in classes])
    slot_b = Bridge(np.array([cent_s[c] for c in classes]), Y)
    slot_nulls = [Bridge(slot_b.X, Y, np.random.default_rng(900 + p)) for p in range(a.perms)]
    rep = dict(ast_layer=a.ast_layer, qwen_layer=li, perms=a.perms, n_clips=len(dur), silence={}, A={}, B={}, C={}, D={})

    # where does silence land?
    s_q = slot_b(sil)
    cos = {c: float((s_q - slot_b.my) @ (acts[c][li] - slot_b.my) / (np.linalg.norm(s_q - slot_b.my)
                                                                     * np.linalg.norm(acts[c][li] - slot_b.my) + 1e-12))
           for c in classes}
    near = sorted(cos, key=cos.get, reverse=True)[:5]
    rep["silence"] = {c: cos[c] for c in near}
    print("[silence] the bridged near-silence lands nearest to: " + ", ".join(f"{c} {cos[c]:+.2f}" for c in near))

    # ---- A. silence slots: patched / empty / dropped
    if "A" in H:
        secs = [SLICE * k for k in KS]
        print(f"\n== A. k = {KS} of {N_SLOTS} slots sound ({len(dur)} clips). Effect = how fast the margin toward "
              "'short' / 'quiet' falls per second of sound; p against shuffled bridges")
        for mode in ("patched", "empty", "dropped"):
            for q, forms in DUR_Q.items():
                def eff(f):
                    m = np.zeros((len(dur), len(KS)))
                    for j, k in enumerate(KS):
                        V = f(H["A"][:, j].reshape(-1, H["A"].shape[-1])).reshape(len(dur), N_SLOTS, -1)
                        if mode == "dropped":
                            V, n_ph, pos_keep = V[:, :k], k, list(range(k))
                        elif mode == "empty":
                            V, n_ph, pos_keep = V[:, :k], N_SLOTS, list(range(k))
                        else:
                            n_ph, pos_keep = N_SLOTS, list(range(N_SLOTS))
                        acc = 0
                        for post, yv, nv in forms:
                            ids, pos = build(n_ph, None, post)
                            acc = acc + margins(V, ids, [pos[t] for t in pos_keep], [one_token(yv), one_token(nv)])
                        m[:, j] = acc / len(forms)
                    return -slopes(secs, m), m
                e, m = eff(slot_b)
                ne = np.array([eff(f)[0].mean() for f in slot_nulls])
                rep["A"][f"{mode} {q}"] = dict(effect=float(e.mean()), frac_positive=float((e > 0).mean()),
                                               null_mean=float(ne.mean()), null_min=float(ne.min()),
                                               null_max=float(ne.max()), p=pvalue(e.mean(), ne),
                                               mean_margin_by_k={str(k): float(m[:, j].mean()) for j, k in enumerate(KS)})
                print(f"   {mode:8s} {q:14s} {e.mean():+.3f} nats/s, {100 * (e > 0).mean():.0f}% of clips; shuffled "
                      f"{ne.mean():+.3f} ({ne.min():+.3f}..{ne.max():+.3f}), p = {pvalue(e.mean(), ne):.3f}; margin by k: "
                      + " ".join(f"{m[:, j].mean():+.2f}" for j in range(len(KS))))
        print(f"   ({time.time() - t0:.0f}s)")

    # ---- B. duration x density
    if "B" in H:
        print(f"\n== B. the same sound cut at {B_DUR} s, split into {B_N} slots ({B_TOTAL} placeholders always; the "
              "rest plain X). + = shorter / fewer -> more 'short' / 'quiet'")
        for q, forms in DUR_Q.items():
            def run(f):
                m = {}
                for key, Hk in H["B"].items():
                    N = key[1]
                    V = f(Hk.reshape(-1, Hk.shape[-1])).reshape(len(dur), N, -1)
                    acc = 0
                    for post, yv, nv in forms:
                        ids, pos = build(B_TOTAL, None, post)
                        acc = acc + margins(V, ids, pos[:N], [one_token(yv), one_token(nv)])
                    m[key] = acc / len(forms)
                return main_effects(m), m
            (dd, dn, di), m = run(slot_b)
            nulls = [run(f)[0] for f in slot_nulls]
            out = {}
            for nm, val, k in (("duration", dd, 0), ("density", dn, 1), ("interaction", di, 2)):
                nv = np.array([x[k].mean() for x in nulls])
                out[nm] = dict(effect=float(val.mean()), frac_positive=float((val > 0).mean()), null_mean=float(nv.mean()),
                               null_min=float(nv.min()), null_max=float(nv.max()), p=pvalue(val.mean(), nv))
            out["mean_margin"] = {f"{D}s/{N}": float(v.mean()) for (D, N), v in m.items()}
            rep["B"][q] = out
            print(f"   {q:14s} " + " | ".join(f"{nm} {out[nm]['effect']:+.3f} ({100 * out[nm]['frac_positive']:.0f}%, "
                                               f"p {out[nm]['p']:.3f})" for nm in ("duration", "density"))
                  + "   cells: " + ", ".join(f"{k} {v:+.2f}" for k, v in out["mean_margin"].items()))
        print(f"   ({time.time() - t0:.0f}s)")

    # ---- C. order at the entry layers
    if "C" not in skip:
        pairs = [(A, B) for A, B in ORDER_PAIRS if A in classes and B in classes and name[A] != name[B]
                 and len(test_rows[A]) >= 2 and len(test_rows[B]) >= 2]
        print(f"\n== C. order ('first' and 'last' must flip) entering Qwen at L{entry}; reading in nats")
        for layer in entry:
            res, agg, nagg = {}, [], np.zeros(a.perms)
            for A, B in pairs:
                hold = set().union(*[stems(name[c]) for c in (A, B)])
                tr = [k for k in classes if k not in (A, B) and name[k] not in hold]
                X = np.array([cent_w[k] for k in tr])
                Yl = np.array([acts[k][layer] for k in tr])
                real = Bridge(X, Yl)
                nulls = [Bridge(X, Yl, np.random.default_rng(500 + p)) for p in range(a.perms)]
                ra, rb = test_rows[A], test_rows[B]
                n = min(len(ra), len(rb))
                cols = [one_token(name[A]), one_token(name[B])]
                prompts = {q: [build(2, " then", f.format(a=name[A], b=name[B])) for f in fs] for q, fs in ORDER_Q.items()}

                def order(sA, sB):
                    E = {q: np.mean([margins(np.stack([sA, sB], 1), ids, pos, cols, layer)
                                     - margins(np.stack([sB, sA], 1), ids, pos, cols, layer) for ids, pos in pr], 0)
                         for q, pr in prompts.items()}
                    return order_parts(E["first"], E["last"])[0]
                rd = order(real(W_test[ra[:n]]), real(W_test[rb[:n]]))
                nr = np.array([order(f(W_test[ra[:n]]), f(W_test[rb[:n]])).mean() for f in nulls])
                orc = order(np.array([acts[A][layer]]), np.array([acts[B][layer]]))[0]
                res[f"{A}/{B}"] = dict(sound=float(rd.mean()), frac_right=float((rd > 0).mean()), oracle=float(orc),
                                       p=pvalue(rd.mean(), nr), within_kind=(A, B) in WITHIN_KIND)
                agg.append(rd.mean())
                nagg += nr
            nagg /= max(1, len(pairs))
            cross = [v for v in res.values() if not v["within_kind"]]
            tot = dict(sound=float(np.mean(agg)), p=pvalue(np.mean(agg), nagg),
                       sound_cross=float(np.mean([v["sound"] for v in cross])),
                       oracle_median=float(np.median([v["oracle"] for v in res.values()])),
                       oracle_min=float(min(v["oracle"] for v in res.values())))
            rep["C"][f"L{layer}"] = dict(pairs=res, all=tot)
            print(f"   Qwen L{layer:<2d} sound {tot['sound']:+.3f} (cross-kind {tot['sound_cross']:+.3f}), p {tot['p']:.3f}"
                  f" | oracle median {tot['oracle_median']:+.2f} (min {tot['oracle_min']:+.2f})")
        print(f"   ({time.time() - t0:.0f}s)")

    # ---- D. the geometry of changes
    if "D" in H:
        wb = Bridge(np.array([cent_w[c] for c in classes]), Y)
        wnull = [Bridge(wb.X, Y, np.random.default_rng(700 + p)) for p in range(a.perms)]
        dq = {k: (lambda A_, B_: A_[li] - B_[li])(word_acts(p, ADJ_TEMPLATES), word_acts(n, ADJ_TEMPLATES))
              for k, (p, n) in CHANGES.items() if one_token(p) and one_token(n)}
        print(f"\n== D. a change in the sound, through the bridge, against the same change in words (mean cosine over "
              f"{len(dur)} clips; p against shuffled bridges)")
        print(f"   {'sound change':14s}" + "".join(f"{'Qwen ' + k:>24s}" for k in dq))
        for sk, dA in H["D"].items():
            row = {}
            for qk, d in dq.items():
                r = mean_cos(dA @ wb.W.T, d)
                nv = np.array([mean_cos(dA @ f.W.T, d) for f in wnull])
                row[qk] = dict(cos=r, null_mean=float(nv.mean()), null_max=float(nv.max()), p=pvalue(r, nv))
            rep["D"][sk] = row
            print(f"   {sk:14s}" + "".join(f"{row[k]['cos']:+12.3f} (p {row[k]['p']:.2f})" for k in dq))
        rep["D"]["qwen_change_cosines"] = {f"{x}~{y}": mean_cos(dq[x][None], dq[y]) for x in dq for y in dq if x < y}
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
