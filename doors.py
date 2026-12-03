"""Stage 14 - two doors: where a sense enters, and whether it reaches the workspace (GPU, ~45-70 min)

Stage 13: the order reading peaks when the sound enters Qwen at L0 (after the first block) and falls through the
sensory band to almost nothing at L14, and Qwen's OWN class-name activations fall the same way (3.0 -> 0.22 nats).
That fits Gurnee et al.'s map of a language model: sensory layers (parsing, local binding), then the workspace,
then motor. But a falling oracle has two readings: binding happens early, OR deep activations carry their source
sentence and fit a new one badly. And a silence gap read as *closer*, because the bridge had no word for silence.

  A. LATE SWAP (separates the two readings)  "Sound: cow then engine / Which came first...", the words themselves.
     At layer l, the states at the two word positions are swapped (each takes the other's state from the same
     run) and Qwen runs on. swap index = order reading after the swap / before it:
        +1  the swap did nothing: order was already bound elsewhere, earlier
        -1  the answer flipped: identity is still read from these positions at layer l
     at l = 0, 2, 4, 8, 14, 20. Where it crosses zero is where "first this, then that" gets fixed.

  B. THE TRUE EMBEDDING  the order test with the sound entering at the input embedding (bridge target: the class
     name's own row of the embedding table - no calibration sentence at all), against L0 (after block 0). Sound,
     oracle, shuffled bridges. Is the sound becoming a pseudo-word?

  C. SILENCE GETS A NAME  the gap test at L0, with the bridge given one extra anchor: the AST state of near-silence
     -> Qwen's own "silence". Gap = anchored silence / unanchored silence (Stage 13) / empty, two questions:
        "Were the two sounds close together in time or far apart?"  (close / far)
        "Did a long time pass between the two sounds?"               (no / yes)
     each against the words written in (is the question readable at all?).

  D. DOES THE SOUND REACH THE WORKSPACE? (Neon, Sol)  "Sound: X / What made this sound?" - no candidate names in the
     prompt. The sound enters at the embedding or at L0 (bridge without the clip's own class); the J-lens reads the
     slot and the last position at L8, L14 and L18. Rank of the class's word among ~24k English words, against
     shuffled bridges, the unpatched placeholder, Qwen's own activation in the slot, and the word itself written in.
     If the right word rises in the middle layers' J-lens from a sound that entered at the bottom, the sound has
     entered the workspace the way a word does. (Detection is not mediation: ablation is the next step.)

    python doors.py                    (results/doors.json; J at L14 and L18 computed once and cached in runs/)
    python doors.py --skip D           (parts to skip: A,B,C,D)
"""

import argparse
import json
import os
import re
import time

import numpy as np
import torch

from audit import TEMPLATES
from common import DEFAULT_PROJECTOR, add_projector_to_path, save_json
from gaptime import GAP_Q, N_PLACE, SIL_TEMPLATES, gap_layout
from listen import ESC_WORDS, rank_best, stems, summarise
from sequence import ORDER_PAIRS, ORDER_Q, SR, WITHIN_KIND, Bridge, SlotPatcher, order_parts, pvalue, slopes
from workspace import get_esc_split

EMB = -1                                   # entry key for the input embedding
GAPS = (1, 3, 5)
GAP_QUESTIONS = {"close or far": GAP_Q,
                 "long time passed": [("\nDid a long time pass between the two sounds? Answer:", " no", " yes"),
                                      ("\nDid only a moment pass between the two sounds? Answer:", " yes", " no")]}
SWAP_LAYERS = (0, 2, 4, 8, 14, 20)
READ_LAYERS = (8, 14, 18)
NAME_PROMPT = "\nWhat made this sound?"


class PosPatcher(SlotPatcher):
    """SlotPatcher on any module (the embedding table here)."""

    def __init__(self, module):
        self.T, self.pos = None, None
        module.register_forward_hook(self.hook)


class Capture:
    """Stores each listed layer's output at chosen positions (after any patch hook registered earlier)."""

    def __init__(self, model, layers):
        self.on, self.pos, self.store = False, None, {}
        for l in layers:
            model.model.layers[l].register_forward_hook(self._make(l))

    def _make(self, l):
        def hook(mod, inp, out):
            if self.on:
                h = out[0] if isinstance(out, tuple) else out
                self.store[l] = h[:, self.pos].float().cpu().numpy()
        return hook


def swap_index(r_before, r_after):
    """Order reading after a swap divided by before it (+1 unchanged, -1 flipped)."""
    return float(r_after / r_before) if abs(r_before) > 1e-9 else float("nan")


def anchored(X, Y, x_extra, y_extra, rng=None):
    """A bridge fitted on the class rows plus one extra anchor pair (kept in place when the classes are shuffled)."""
    if rng is not None:
        Y = Y[rng.permutation(len(Y))]
    return Bridge(np.vstack([X, x_extra[None]]), np.vstack([Y, y_extra[None]]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--fit-per-class", type=int, default=10)
    ap.add_argument("--test-per-class", type=int, default=10)
    ap.add_argument("--ast-layer", type=int, default=12)
    ap.add_argument("--gap-entry", type=int, default=0)
    ap.add_argument("--read-layers", default=",".join(map(str, READ_LAYERS)))
    ap.add_argument("--j-contexts", type=int, default=8, help="contexts for a J not yet cached")
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--d-shuffles", type=int, default=3, help="shuffled-bridge sets in part D")
    ap.add_argument("--skip", default="")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/doors.json")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.upper().split(",")))
    read_layers = [int(x) for x in a.read_layers.split(",")]
    add_projector_to_path(a.projector)
    from jlens import Taps, compute_J, effective_readout, get_contexts, load_lm
    from receivers import audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(a.meta, encoding="utf-8"))
    t0 = time.time()

    # ---- hearing
    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])

    def hear(wavs):
        out = []
        with torch.no_grad():
            for b in audio_batches(proc, wavs):
                hs = ast.model(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states
                out.append(hs[a.ast_layer][:, ast.n_prefix:].float().mean(1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    clips = get_esc_split(a.fit_per_class + a.test_per_class, seed=7)
    seen, split = {}, []
    for c, _ in clips:
        seen[c] = seen.get(c, 0) + 1
        split.append("fit" if seen[c] <= a.fit_per_class else "test")
    cls = [c for c, _ in clips]
    fit_i = [i for i, s in enumerate(split) if s == "fit"]
    test_i = [i for i, s in enumerate(split) if s == "test"]
    W_fit = hear([clips[i][1] for i in fit_i])
    W_test = hear([clips[i][1] for i in test_i])
    sil = hear([(1e-4 * np.random.default_rng(11).standard_normal(5 * SR)).astype(np.float32)])[0]
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"[hearing] AST L{a.ast_layer}: {len(fit_i)} fit + {len(test_i)} fresh clips ({time.time() - t0:.0f}s)")

    # ---- Qwen
    tok, lm = load_lm(meta["language"]["model"], dev)
    n_layers = len(lm.model.layers)
    swap_layers = [l for l in SWAP_LAYERS if l < n_layers - 1]
    read_layers = [l for l in read_layers if l < n_layers - 1]
    layers = sorted(set(swap_layers) | {0, a.gap_entry} | set(read_layers))

    def one_token(w):
        t = tok.encode(w if w.startswith(" ") else " " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    E_table = lm.model.embed_tokens.weight.detach().float().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def word_acts(word, templates):
        per = {l: [] for l in layers}
        for tpl in templates:
            ids = tok(tpl.format(w=word), return_tensors="pt").input_ids
            pos = [k for k, t in enumerate(ids[0].tolist()) if t == one_token(word)]
            if pos:
                hs = lm(input_ids=ids.to(dev), output_hidden_states=True).hidden_states
                for l in layers:
                    per[l].append(hs[l + 1][0, pos[0]].float().cpu().numpy())
        out = {l: np.mean(v, 0).astype(np.float64) for l, v in per.items()}
        out[EMB] = E_table[one_token(word)]
        return out

    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(w) for w in ESC_WORDS[c])]
    name = {c: next(w for w in ESC_WORDS[c] if one_token(w)) for c in classes}
    targets = {c: [w for w in ESC_WORDS[c] if one_token(w)] for c in classes}
    acts = {c: word_acts(name[c], TEMPLATES) for c in classes}
    rows = {c: [k for k, i in enumerate(fit_i) if cls[i] == c] for c in classes}
    cent = {c: W_fit[rows[c]].mean(0) for c in classes}
    test_rows = {c: [r for r, i in enumerate(test_i) if cls[i] == c] for c in classes}

    pre = tok.encode("Sound:", add_special_tokens=False)
    X_ID = tok.encode(" X", add_special_tokens=False)[0]
    patchers = {l: SlotPatcher(lm, l) for l in layers}
    patchers[EMB] = PosPatcher(lm.model.embed_tokens)
    cap = Capture(lm, sorted(set(swap_layers) | set(read_layers)))

    def build(n, sep, post, fill=None):
        ids, pos = list(pre), []
        for j in range(n):
            if j and sep:
                ids += tok.encode(sep, add_special_tokens=False)
            pos.append(len(ids))
            ids += [X_ID] if fill is None or fill[j] is None else fill[j]
        return ids + tok.encode(post, add_special_tokens=False), pos

    @torch.no_grad()
    def margins(vecs, ids, pos, cols, layer):
        idt = torch.tensor([ids], device=dev)
        if vecs is None:
            lg = lm(input_ids=idt).logits[0, -1, cols].float().cpu().numpy()
            return np.array([lg[0] - lg[1]])
        P, out = patchers[layer], []
        for s in range(0, len(vecs), a.batch):
            V = torch.as_tensor(np.asarray(vecs[s:s + a.batch]), dtype=torch.float32, device=dev)
            P.T, P.pos = V, pos
            lg = lm(input_ids=idt.repeat(len(V), 1)).logits[:, -1, cols].float().cpu().numpy()
            out.append(lg[:, 0] - lg[:, 1])
        P.T = None
        return np.concatenate(out)

    for fs in GAP_QUESTIONS.values():
        for _, y, n in fs:
            if one_token(y) is None or one_token(n) is None:
                raise SystemExit(f"'{y}' / '{n}' are not single tokens for this tokenizer")
    pairs = [(A, B) for A, B in ORDER_PAIRS if A in classes and B in classes and name[A] != name[B]
             and len(test_rows[A]) >= 2 and len(test_rows[B]) >= 2]
    tw = {c: tok.encode(" " + name[c], add_special_tokens=False) for c in classes}
    rep = dict(ast_layer=a.ast_layer, perms=a.perms, A={}, B={}, C={}, D={})

    def pair_bridges(A, B, entry, extra=None):
        hold = set().union(*[stems(name[c]) for c in (A, B)])
        tr = [k for k in classes if k not in (A, B) and name[k] not in hold]
        X = np.array([cent[k] for k in tr])
        Y = np.array([acts[k][entry] for k in tr])
        if extra is not None:
            return anchored(X, Y, *extra), [anchored(X, Y, *extra, np.random.default_rng(500 + p)) for p in range(a.perms)]
        return Bridge(X, Y), [Bridge(X, Y, np.random.default_rng(500 + p)) for p in range(a.perms)]

    # ---- A. late swap on the written words
    if "A" not in skip:
        print(f"\n== A. late swap: the words written in; at layer l the two word positions swap states. swap index = "
              f"reading after / before (+1 order already bound elsewhere, -1 identity still read here)")

        @torch.no_grad()
        def text_margin(ids, pos, cols, swap_at=None):
            idt = torch.tensor([ids], device=dev)
            if swap_at is None:
                lg = lm(input_ids=idt).logits[0, -1, cols].float().cpu().numpy()
                return lg[0] - lg[1]
            cap.on, cap.pos, cap.store = True, pos, {}
            lm(input_ids=idt)
            cap.on = False
            h = cap.store[swap_at][0]                                  # [2, d]
            P = patchers[swap_at]
            P.T, P.pos = torch.as_tensor(h[::-1].copy()[None], device=dev), pos
            lg = lm(input_ids=idt).logits[0, -1, cols].float().cpu().numpy()
            P.T = None
            return lg[0] - lg[1]

        res = {}
        for A, B in pairs:
            cols = [one_token(name[A]), one_token(name[B])]
            out = {}
            for at in [None] + swap_layers:
                E = {}
                for q, fs in ORDER_Q.items():
                    vals = []
                    for f in fs:
                        post = f.format(a=name[A], b=name[B])
                        ab = build(2, " then", post, [tw[A], tw[B]])
                        ba = build(2, " then", post, [tw[B], tw[A]])
                        vals.append(text_margin(*ab, cols, at) - text_margin(*ba, cols, at))
                    E[q] = np.mean(vals)
                out["none" if at is None else f"L{at}"] = float(order_parts(E["first"], E["last"])[0])
            res[f"{A}/{B}"] = dict(reading=out, swap_index={k: swap_index(out["none"], v) for k, v in out.items() if k != "none"})
        med = {f"L{l}": float(np.nanmedian([r["swap_index"][f"L{l}"] for r in res.values()])) for l in swap_layers}
        rep["A"] = dict(pairs=res, median_swap_index=med,
                        median_reading_before=float(np.median([r["reading"]["none"] for r in res.values()])))
        print(f"   reading before any swap: median {rep['A']['median_reading_before']:+.2f} nats")
        print("   median swap index: " + ", ".join(f"{k} {v:+.2f}" for k, v in med.items()) + f"  ({time.time() - t0:.0f}s)")

    # ---- B. the true embedding against L0
    if "B" not in skip:
        print(f"\n== B. order entering at the input embedding vs L0; reading in nats, {a.perms} shuffled bridges")
        for entry in (EMB, 0):
            res, agg, nagg = {}, [], np.zeros(a.perms)
            for A, B in pairs:
                real, nulls = pair_bridges(A, B, entry)
                ra, rb = test_rows[A], test_rows[B]
                n = min(len(ra), len(rb))
                cols = [one_token(name[A]), one_token(name[B])]
                prompts = {q: [build(2, " then", f.format(a=name[A], b=name[B])) for f in fs] for q, fs in ORDER_Q.items()}

                def order(sA, sB):
                    E = {q: np.mean([margins(np.stack([sA, sB], 1), ids, pos, cols, entry)
                                     - margins(np.stack([sB, sA], 1), ids, pos, cols, entry) for ids, pos in pr], 0)
                         for q, pr in prompts.items()}
                    return order_parts(E["first"], E["last"])[0]
                rd = order(real(W_test[ra[:n]]), real(W_test[rb[:n]]))
                nr = np.array([order(f(W_test[ra[:n]]), f(W_test[rb[:n]])).mean() for f in nulls])
                res[f"{A}/{B}"] = dict(sound=float(rd.mean()), frac_right=float((rd > 0).mean()), p=pvalue(rd.mean(), nr),
                                       oracle=float(order(np.array([acts[A][entry]]), np.array([acts[B][entry]]))[0]),
                                       within_kind=(A, B) in WITHIN_KIND)
                agg.append(rd.mean())
                nagg += nr
            nagg /= max(1, len(pairs))
            key = "embedding" if entry == EMB else f"L{entry}"
            tot = dict(sound=float(np.mean(agg)), p=pvalue(np.mean(agg), nagg),
                       sound_cross=float(np.mean([v["sound"] for v in res.values() if not v["within_kind"]])),
                       sound_within=float(np.mean([v["sound"] for v in res.values() if v["within_kind"]] or [np.nan])),
                       oracle_median=float(np.median([v["oracle"] for v in res.values()])),
                       pairs_at_floor=int(sum(v["p"] <= 1 / (a.perms + 1) + 1e-9 for v in res.values())))
            rep["B"][key] = dict(pairs=res, all=tot)
            print(f"   {key:9s} sound {tot['sound']:+.3f} (cross {tot['sound_cross']:+.3f}, within {tot['sound_within']:+.3f}), "
                  f"p {tot['p']:.3f}, {tot['pairs_at_floor']} pairs at the floor | oracle median {tot['oracle_median']:+.2f}"
                  f"  ({time.time() - t0:.0f}s)")

    # ---- C. silence gets a name
    if "C" not in skip:
        if one_token("silence") is None:
            raise SystemExit("' silence' is not a single token for this tokenizer")
        L = a.gap_entry
        sil_w = word_acts("silence", SIL_TEMPLATES)
        cross_pairs = [p for p in pairs if p not in WITHIN_KIND]
        print(f"\n== C. two sounds, g = {GAPS} gap slots ({N_PLACE} placeholders), entering at L{L}; effect = how fast the "
              "margin toward 'close' / 'a moment' falls per gap slot (+ = a longer gap reads as more time)")

        def gap_effect(vA, vB, vS, mode, forms, text=None):
            M = []
            for g in GAPS:
                ia, ig, ib = gap_layout(g)
                acc, cnt = 0, 0
                for post, y, n in forms:
                    cols = [one_token(y), one_token(n)]
                    for first, second in (((vA, vB), (vB, vA)) if text is None else ((0, 1), (1, 0))):
                        if text is not None:
                            fill = [None] * N_PLACE
                            fill[ia], fill[ib] = text[first], text[second]
                            for j in ig:
                                fill[j] = text[2] if mode != "empty" else None
                            ids, _ = build(N_PLACE, None, post, fill)
                            acc = acc + margins(None, ids, [], cols, L)
                        else:
                            ids, pos = build(N_PLACE, None, post)
                            if mode == "empty":
                                V, P_ = np.stack([first, second], 1), [pos[ia], pos[ib]]
                            else:
                                V = np.concatenate([first[:, None], np.repeat(vS[None, None], len(first), 0).repeat(g, 1),
                                                    second[:, None]], 1)
                                P_ = [pos[ia]] + [pos[j] for j in ig] + [pos[ib]]
                            acc = acc + margins(V, ids, P_, cols, L)
                        cnt += 1
                M.append(acc / cnt)
            return -slopes(list(GAPS), np.stack(M, 1))

        for qname, forms in GAP_QUESTIONS.items():
            rep["C"][qname] = {}
            for mode in ("anchored silence", "unanchored silence", "empty"):
                agg, nagg, txt = [], np.zeros(a.perms), []
                for A, B in cross_pairs:
                    extra = (sil, sil_w[L]) if mode == "anchored silence" else None
                    real, nulls = pair_bridges(A, B, L, extra)
                    ra, rb = test_rows[A], test_rows[B]
                    n = min(len(ra), len(rb))
                    e = gap_effect(real(W_test[ra[:n]]), real(W_test[rb[:n]]), real(sil), mode, forms)
                    ne = np.array([gap_effect(f(W_test[ra[:n]]), f(W_test[rb[:n]]), f(sil), mode, forms).mean() for f in nulls])
                    agg.append(e.mean())
                    nagg += ne
                    txt.append(gap_effect(None, None, None, mode, forms,
                                          text=[tw[A], tw[B], tok.encode(" silence", add_special_tokens=False)])[0])
                nagg /= max(1, len(cross_pairs))
                tot = dict(effect=float(np.mean(agg)), p=pvalue(np.mean(agg), nagg), null_mean=float(nagg.mean()),
                           null_min=float(nagg.min()), null_max=float(nagg.max()), words=float(np.mean(txt)))
                rep["C"][qname][mode] = tot
                print(f"   {qname:17s} {mode:18s} sound {tot['effect']:+.3f}/slot (shuffled {tot['null_min']:+.3f}.."
                      f"{tot['null_max']:+.3f}), p {tot['p']:.3f} | words {tot['words']:+.3f}  ({time.time() - t0:.0f}s)")

    # ---- D. does the sound reach the workspace?
    if "D" not in skip:
        vocab = [t for t in range(len(tok)) if re.fullmatch(r" [a-z]{3,}", tok.decode([t]) or "")]
        vid = {tok.decode([t]).strip(): j for j, t in enumerate(vocab)}
        U = effective_readout(lm, vocab)
        VJ = {}
        for l in read_layers:
            jpath = f"runs/jspace_L{l}.npz"
            if os.path.exists(jpath):
                J = torch.as_tensor(np.load(jpath)["J"]).float()
            else:
                taps = Taps(lm, l)
                J = compute_J(lm, taps, get_contexts(tok, a.j_contexts, 128, seed=2), batch=2, chunk=16, device=dev)
                taps.remove()
                os.makedirs("runs", exist_ok=True)
                np.savez(jpath, J=J.numpy())
            VJ[l] = (U @ J).numpy()
            print(f"[J] layer {l} ready ({time.time() - t0:.0f}s)")
        ids, pos = build(1, None, NAME_PROMPT)
        P_read = [pos[0], len(ids) - 1]
        idt = torch.tensor([ids], device=dev)
        items = [(r, cls[test_i[r]]) for r in range(len(test_i)) if cls[test_i[r]] in classes]

        @torch.no_grad()
        def read(vecs, entry, fills=None):
            """States at READ_LAYERS x (slot, last) for each patch vector (or each filled-in word) -> {l: [N, 2, d]}."""
            out = {l: [] for l in read_layers}
            if fills is not None:
                for f in fills:
                    ii, _ = build(1, None, NAME_PROMPT, [f])
                    cap.on, cap.pos, cap.store = True, P_read, {}
                    lm(input_ids=torch.tensor([ii], device=dev))
                    for l in read_layers:
                        out[l].append(cap.store[l])
                cap.on = False
                return {l: np.concatenate(v) for l, v in out.items()}
            P = patchers[entry]
            for s in range(0, len(vecs), a.batch):
                V = torch.as_tensor(np.asarray(vecs[s:s + a.batch])[:, None], dtype=torch.float32, device=dev)
                P.T, P.pos = V, [pos[0]]
                cap.on, cap.pos, cap.store = True, P_read, {}
                lm(input_ids=idt.repeat(len(V), 1))
                for l in read_layers:
                    out[l].append(cap.store[l])
            P.T, cap.on = None, False
            return {l: np.concatenate(v) for l, v in out.items()}

        def score(states, labels):
            res = {}
            for l in read_layers:
                for j, where in enumerate(("slot", "last")):
                    S = states[l][:, j] @ VJ[l].T
                    cor = S - S.mean(0) if len(S) > 1 else S
                    res[f"L{l} {where}"] = dict(
                        corrected=summarise([rank_best(cor[k], vid, targets[c]) for k, c in enumerate(labels)]),
                        absolute=summarise([rank_best(S[k], vid, targets[c]) for k, c in enumerate(labels)]))
            return res

        none_states = read(None, None, fills=[[X_ID]])
        none_abs = {f"L{l} {w}": none_states[l][0, j] @ VJ[l].T for l in read_layers for j, w in enumerate(("slot", "last"))}
        print(f"\n== D. 'Sound: X / What made this sound?' - no names in the prompt. Median rank of the class's word among "
              f"{len(vocab)} words in the J-lens (corrected = against the condition's own mean); {len(items)} clips")
        for entry in (EMB, 0):
            key = "embedding" if entry == EMB else f"L{entry}"
            rep["D"][key] = {}
            per_class = {c: Bridge(np.array([cent[k] for k in classes if k != c and name[k] not in stems(name[c])]),
                                   np.array([acts[k][entry] for k in classes if k != c and name[k] not in stems(name[c])]))
                         for c in classes}
            conds = {"sound": (np.array([per_class[c](W_test[r]) for r, c in items]), [c for _, c in items])}
            for s in range(a.d_shuffles):
                shuf = {c: Bridge(b.X, b.Y, np.random.default_rng(800 + 31 * s + k)) for k, (c, b) in enumerate(per_class.items())}
                conds[f"shuffled {s}"] = (np.array([shuf[c](W_test[r]) for r, c in items]), [c for _, c in items])
            conds["oracle"] = (np.array([acts[c][entry] for c in classes]), classes)
            for cname, (vecs, labels) in conds.items():
                rep["D"][key][cname] = score(read(vecs, entry), labels)
            rep["D"][key]["unpatched (absolute)"] = {k: summarise([rank_best(v, vid, targets[c]) for c in classes])
                                                     for k, v in none_abs.items()}
        rep["D"]["words written in"] = score(read(None, None, fills=[tw[c] for c in classes]), classes)
        for key in ("embedding", "L0"):
            for cname in ("sound", "shuffled 0", "oracle"):
                r = rep["D"][key][cname]
                print(f"   {key:9s} {cname:10s} " + " | ".join(
                    f"{k} {v['corrected']['median_rank']:.0f}" for k, v in r.items()))
        print("   words     written in " + " | ".join(f"{k} {v['corrected']['median_rank']:.0f}"
                                                     for k, v in rep["D"]["words written in"].items()))
        print(f"   ({time.time() - t0:.0f}s)")
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
