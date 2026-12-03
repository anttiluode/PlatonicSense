"""Stage 13 - entering early, and time between events (GPU, ~30-40 min)

Stage 12 left three things: entering Qwen at L4 instead of L8 tripled the order reading; bridged silence crossed
as a *quiet* signal, not as an absence; and a duration change did not point along Qwen's own long-short direction,
although a shorter sound does move Qwen's "short or long?" answer. Neon and Sol each proposed the next run; this
is both, in four parts.

  A. ENTRY SWEEP  Stage 11's order test (first and last must flip) entering at Qwen L0, L2, L4, L6, L8, L14: sound
     through a bridge fitted without the pair, Qwen's own class-name activations (oracle), shuffled bridges.
     Where is the sweet spot?

  B. TIME BETWEEN EVENTS (Neon)  two different sounds with g = 1, 3 or 5 slots between them, nine placeholders
     always (the rest plain " X"), entering at the best layer of Stage 12 (L4):
        "Sound: X X [A] [gap x g] [B] X X / Were the two sounds close together in time or far apart?"
     The gap is either bridged near-SILENCE (now known to cross as a signal) or EMPTY placeholders (only the token
     distance can tell). Effect = how fast the margin toward "close" falls per gap slot. Ceilings: Qwen's own
     activations for A, "silence" and B; and the words written in the slots.

  C. DURATION ENTERING EARLY  Stage 10's four versions (original / quiet / faded / boosted) plus a HARD CUT (the
     sound stops 1 s after its onset, near-silence after), one averaged token, one bridge for every clip, entering
     at L4 and L8. Asked "short or long?" and "quiet or loud?". Does early entry sharpen physical duration too?

  D. WHICH "DURATION" DOES QWEN HAVE? (Neon and Sol)  Qwen's own directions at L4 and L8:
        long - short (the words), lasted (whole sentences: "The sound lasted for a long time." against "The sound
        was over in a moment.", last token), loud - quiet, burst - steady (mean class-name activation of impulsive
        ESC classes minus sustained ones: Neon's texture proxy), happy - sad (unrelated).
     For each: how much of it lies inside the span the bridge can even reach (the 45-d span of the class names),
     its cosine with the others, and the mean cosine of a bridged sound change with it (original - hard cut;
     original - quiet), against shuffled bridges. If the duration change points along burst - steady and not along
     long - short, duration reaches the answer through the kind of sound (a knock is short, rain is long).

    python gaptime.py                  (results/gaptime.json)
    python gaptime.py --skip A         (parts to skip: A,B,C,D)
"""

import argparse
import json
import time

import numpy as np
import torch

from audit import TEMPLATES
from common import DEFAULT_PROJECTOR, add_projector_to_path, save_json
from listen import ESC_WORDS, stems
from quietshort import QUESTIONS as DUR_Q
from quietshort import versions as qs_versions
from sequence import ORDER_PAIRS, ORDER_Q, SR, WITHIN_KIND, Bridge, SlotPatcher, order_parts, pvalue, slopes
from slotclock import ADJ_TEMPLATES, mean_cos
from workspace import BURSTS, STEADY, get_esc_split

GAPS = (1, 3, 5)
N_PLACE = 9
GAP_Q = [("\nWere the two sounds close together in time or far apart? Answer:", " close", " far"),
         ("\nWere the two sounds far apart in time or close together? Answer:", " close", " far")]
SIL_TEMPLATES = ["After that there was {w}.", "Then came {w}.", "The room fell into {w}.", "There was only {w}.",
                 "A moment of {w} followed."]
LASTED = [("The sound lasted for a long time.", "The sound was over in a moment."),
          ("It kept going for many seconds.", "It stopped almost at once."),
          ("The noise went on and on.", "The noise was very brief.")]
VERSIONS = ("original", "quiet", "faded", "boosted", "cut")


# ------------------------------------------------------------------ pure parts (tests/test_gaptime.py)

def gap_layout(g, total=N_PLACE):
    """Placeholder indices of A, the g gap slots and B, centred in `total` placeholders."""
    before = (total - g - 2) // 2
    return before, list(range(before + 1, before + 1 + g)), before + 1 + g


def cut_after_onset(x, seconds, rng, sr=SR, floor=1e-4):
    """Same length as x; the sound stops `seconds` after its onset, near-silence after."""
    k = int(np.argmax(np.abs(x) > 0.1 * np.abs(x).max()))
    out = (floor * rng.standard_normal(len(x))).astype(np.float32)
    n = min(len(x), k + int(seconds * sr))
    out[:n] = x[:n]
    return out


def span_share(v, Y):
    """Share of |v|^2 inside the span of the centred rows of Y (what a ridge bridge fitted on Y can reach)."""
    Yc = Y - Y.mean(0)
    U, s, _ = np.linalg.svd(Yc.T, full_matrices=False)
    U = U[:, s > s[0] * 1e-8]
    p = U.T @ v
    return float(p @ p / (v @ v + 1e-12))


# ------------------------------------------------------------------ the run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--fit-per-class", type=int, default=10)
    ap.add_argument("--test-per-class", type=int, default=10)
    ap.add_argument("--ast-layer", type=int, default=12)
    ap.add_argument("--sweep", default="0,2,4,6,8,14", help="Qwen entry layers for part A")
    ap.add_argument("--gap-layer", type=int, default=4)
    ap.add_argument("--dur-layers", default="4,8", help="entry layers for parts C and D")
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--skip", default="")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/gaptime.json")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.upper().split(",")))
    sweep = [int(x) for x in a.sweep.split(",")]
    dur_layers = [int(x) for x in a.dur_layers.split(",")]
    add_projector_to_path(a.projector)
    from jlens import load_lm
    from receivers import audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(a.meta, encoding="utf-8"))
    t0 = time.time()

    # ---- hearing: whole-clip states, as in every stage before the slots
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
    Wv = None
    if not {"C", "D"} <= skip:
        rng = np.random.default_rng(5)
        wavs = []
        for i in test_i:
            v = qs_versions(clips[i][1])
            v["cut"] = cut_after_onset(clips[i][1], 1.0, rng)
            wavs += [v[k] for k in VERSIONS]
        Wv = hear(wavs).reshape(len(test_i), len(VERSIONS), -1)
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"[hearing] AST L{a.ast_layer}: {len(fit_i)} fit + {len(test_i)} fresh clips"
          + (f" x {len(VERSIONS)} versions" if Wv is not None else "") + f"  ({time.time() - t0:.0f}s)")

    # ---- Qwen
    tok, lm = load_lm(meta["language"]["model"], dev)
    layers = sorted(set(sweep) | {a.gap_layer} | set(dur_layers))

    def one_token(w):
        t = tok.encode(w if w.startswith(" ") else " " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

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
        return {l: np.mean(v, 0).astype(np.float64) for l, v in per.items()}

    @torch.no_grad()
    def last_acts(sentence):
        ids = tok(sentence, return_tensors="pt").input_ids
        hs = lm(input_ids=ids.to(dev), output_hidden_states=True).hidden_states
        return {l: hs[l + 1][0, -1].float().cpu().numpy().astype(np.float64) for l in layers}

    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(w) for w in ESC_WORDS[c])]
    name = {c: next(w for w in ESC_WORDS[c] if one_token(w)) for c in classes}
    acts = {c: word_acts(name[c], TEMPLATES) for c in classes}
    rows = {c: [k for k, i in enumerate(fit_i) if cls[i] == c] for c in classes}
    cent = {c: W_fit[rows[c]].mean(0) for c in classes}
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

    for _, y, n in GAP_Q + [f for fs in DUR_Q.values() for f in fs]:
        if one_token(y) is None or one_token(n) is None:
            raise SystemExit(f"'{y}' / '{n}' are not single tokens for this tokenizer")
    pairs = [(A, B) for A, B in ORDER_PAIRS if A in classes and B in classes and name[A] != name[B]
             and len(test_rows[A]) >= 2 and len(test_rows[B]) >= 2]
    rep = dict(ast_layer=a.ast_layer, perms=a.perms, A={}, B={}, C={}, D={})

    def pair_bridges(A, B, layer):
        hold = set().union(*[stems(name[c]) for c in (A, B)])
        tr = [k for k in classes if k not in (A, B) and name[k] not in hold]
        X = np.array([cent[k] for k in tr])
        Y = np.array([acts[k][layer] for k in tr])
        return Bridge(X, Y), [Bridge(X, Y, np.random.default_rng(500 + p)) for p in range(a.perms)]

    # ---- A. entry sweep
    if "A" not in skip:
        print(f"\n== A. order ('first' and 'last' must flip), entering Qwen at L{sweep}; reading in nats, "
              f"{a.perms} shuffled bridges")
        for layer in sweep:
            res, agg, nagg = {}, [], np.zeros(a.perms)
            for A, B in pairs:
                real, nulls = pair_bridges(A, B, layer)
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
                res[f"{A}/{B}"] = dict(sound=float(rd.mean()), frac_right=float((rd > 0).mean()), p=pvalue(rd.mean(), nr),
                                       oracle=float(order(np.array([acts[A][layer]]), np.array([acts[B][layer]]))[0]),
                                       within_kind=(A, B) in WITHIN_KIND)
                agg.append(rd.mean())
                nagg += nr
            nagg /= max(1, len(pairs))
            cross = [v["sound"] for v in res.values() if not v["within_kind"]]
            tot = dict(sound=float(np.mean(agg)), p=pvalue(np.mean(agg), nagg), sound_cross=float(np.mean(cross)),
                       oracle_median=float(np.median([v["oracle"] for v in res.values()])),
                       pairs_at_floor=int(sum(v["p"] <= 1 / (a.perms + 1) + 1e-9 for v in res.values())))
            rep["A"][f"L{layer}"] = dict(pairs=res, all=tot)
            print(f"   Qwen L{layer:<2d} sound {tot['sound']:+.3f} (cross-kind {tot['sound_cross']:+.3f}), p {tot['p']:.3f}, "
                  f"{tot['pairs_at_floor']} pairs at the floor | oracle median {tot['oracle_median']:+.2f}  ({time.time() - t0:.0f}s)")

    # ---- B. time between events
    if "B" not in skip:
        L = a.gap_layer
        sil_acts = word_acts("silence", SIL_TEMPLATES) if one_token("silence") else None
        cross_pairs = [p for p in pairs if p not in WITHIN_KIND]
        cols = [one_token(GAP_Q[0][1]), one_token(GAP_Q[0][2])]
        print(f"\n== B. two sounds with g = {GAPS} slots between them ({N_PLACE} placeholders), entering Qwen L{L}; effect = "
              "how fast the margin toward 'close' falls per gap slot (+ = a longer gap reads as farther apart)")

        def gap_effect(vA, vB, vS, mode, text=None):
            """vA, vB [n, d] (or None with text); vS [d] gap vector; returns per-item effect."""
            M = []
            for g in GAPS:
                ia, ig, ib = gap_layout(g)
                acc = 0
                for post, _, _ in GAP_Q:
                    for first, second in (((vA, vB), (vB, vA)) if text is None else ((0, 1), (1, 0))):
                        if text is not None:
                            fill = [None] * N_PLACE
                            fill[ia], fill[ib] = text[first], text[second]
                            for j in ig:
                                fill[j] = text[2] if mode == "silence" else None
                            ids, _ = build(N_PLACE, None, post, fill)
                            acc = acc + margins(None, ids, [], cols, L)
                            continue
                        ids, pos = build(N_PLACE, None, post)
                        if mode == "silence":
                            V = np.concatenate([first[:, None], np.repeat(vS[None, None], len(first), 0).repeat(g, 1),
                                                second[:, None]], 1)
                            P_ = [pos[ia]] + [pos[j] for j in ig] + [pos[ib]]
                        else:
                            V, P_ = np.stack([first, second], 1), [pos[ia], pos[ib]]
                        acc = acc + margins(V, ids, P_, cols, L)
                M.append(acc / (2 * len(GAP_Q)))
            return -slopes(list(GAPS), np.stack(M, 1))

        for mode in ("silence", "empty"):
            res, agg, nagg, orc, txt = {}, [], np.zeros(a.perms), [], []
            for A, B in cross_pairs:
                real, nulls = pair_bridges(A, B, L)
                ra, rb = test_rows[A], test_rows[B]
                n = min(len(ra), len(rb))
                e = gap_effect(real(W_test[ra[:n]]), real(W_test[rb[:n]]), real(sil), mode)
                ne = np.array([gap_effect(f(W_test[ra[:n]]), f(W_test[rb[:n]]), f(sil), mode).mean() for f in nulls])
                o = gap_effect(np.array([acts[A][L]]), np.array([acts[B][L]]),
                               sil_acts[L] if sil_acts else real(sil), mode)[0]
                t = gap_effect(None, None, None, mode, text=[tok.encode(" " + name[A], add_special_tokens=False),
                                                              tok.encode(" " + name[B], add_special_tokens=False),
                                                              tok.encode(" silence", add_special_tokens=False)])[0]
                res[f"{A}/{B}"] = dict(effect=float(e.mean()), frac_positive=float((e > 0).mean()), p=pvalue(e.mean(), ne),
                                       oracle=float(o), text=float(t))
                agg.append(e.mean())
                nagg += ne
                orc.append(o)
                txt.append(t)
            nagg /= max(1, len(cross_pairs))
            tot = dict(effect=float(np.mean(agg)), p=pvalue(np.mean(agg), nagg), null_mean=float(nagg.mean()),
                       null_max=float(nagg.max()), oracle=float(np.mean(orc)), text=float(np.mean(txt)))
            rep["B"][mode] = dict(pairs=res, all=tot)
            print(f"   gap = {mode:7s} sound {tot['effect']:+.3f} nats/slot (shuffled {tot['null_mean']:+.3f}, max "
                  f"{tot['null_max']:+.3f}), p {tot['p']:.3f} | oracle {tot['oracle']:+.3f} | words {tot['text']:+.3f}  "
                  f"({time.time() - t0:.0f}s)")

    # ---- C. duration entering early
    if "C" not in skip:
        print(f"\n== C. one averaged token, one bridge for every clip, {len(test_i)} clips; shift from the original toward "
              "'short' / 'quiet' (share of clips), and the 2 x 2 main effects, against shuffled bridges")
        for L in dur_layers:
            X = np.array([cent[c] for c in classes])
            Y = np.array([acts[c][L] for c in classes])
            real = Bridge(X, Y)
            nulls = [Bridge(X, Y, np.random.default_rng(900 + p)) for p in range(a.perms)]
            out = {}
            for q, forms in DUR_Q.items():
                def run(f):
                    m = {}
                    for j, v in enumerate(VERSIONS):
                        V = f(Wv[:, j])[:, None]
                        m[v] = np.mean([margins(V, *build(1, None, post), [one_token(y), one_token(n)], L)
                                        for post, y, n in forms], 0)
                    return dict(duration=((m["faded"] + m["boosted"]) - (m["original"] + m["quiet"])) / 2,
                                energy=((m["quiet"] + m["faded"]) - (m["original"] + m["boosted"])) / 2,
                                cut=m["cut"] - m["original"])
                r = run(real)
                nr = [run(f) for f in nulls]
                out[q] = {k: dict(mean=float(r[k].mean()), frac_positive=float((r[k] > 0).mean()),
                                  null_min=float(min(x[k].mean() for x in nr)), null_max=float(max(x[k].mean() for x in nr)),
                                  p=pvalue(r[k].mean(), [x[k].mean() for x in nr])) for k in r}
                print(f"   L{L:<2d} {q:14s} " + " | ".join(
                    f"{k} {v['mean']:+.3f} ({100 * v['frac_positive']:.0f}%, p {v['p']:.3f})" for k, v in out[q].items()))
            rep["C"][f"L{L}"] = out
        print(f"   ({time.time() - t0:.0f}s)")

    # ---- D. which "duration" does Qwen have?
    if "D" not in skip:
        print("\n== D. Qwen's own directions: share inside the bridge's reach (span of the class names), cosines, and the"
              " bridged sound changes along them")
        for L in dur_layers:
            Y = np.array([acts[c][L] for c in classes])
            wa = {w: word_acts(w, ADJ_TEMPLATES) for w in ("long", "short", "loud", "quiet", "happy", "sad") if one_token(w)}
            lasted = np.mean([last_acts(lg)[L] - last_acts(sh)[L] for lg, sh in LASTED], 0)
            bu = [c for c in classes if c in BURSTS]
            st = [c for c in classes if c in STEADY]
            dirs = {"long-short": wa["long"][L] - wa["short"][L], "lasted": lasted,
                    "loud-quiet": wa["loud"][L] - wa["quiet"][L],
                    "burst-steady": np.mean([acts[c][L] for c in bu], 0) - np.mean([acts[c][L] for c in st], 0),
                    "happy-sad": wa["happy"][L] - wa["sad"][L]}
            X = np.array([cent[c] for c in classes])
            real = Bridge(X, Y)
            nulls = [Bridge(X, Y, np.random.default_rng(700 + p)) for p in range(a.perms)]
            iv = {v: j for j, v in enumerate(VERSIONS)}
            changes = {"duration (original - cut)": Wv[:, iv["original"]] - Wv[:, iv["cut"]],
                       "loudness (original - quiet)": Wv[:, iv["original"]] - Wv[:, iv["quiet"]]}
            out = dict(span_share={k: span_share(d, Y) for k, d in dirs.items()},
                       cosines={f"{x}~{y}": mean_cos(dirs[x][None], dirs[y]) for x in dirs for y in dirs if x < y},
                       changes={})
            print(f"   L{L}: share inside the class-name span: " + ", ".join(f"{k} {v:.2f}" for k, v in out["span_share"].items()))
            print("        cos(long-short, lasted) {:+.2f}, cos(long-short, burst-steady) {:+.2f}, cos(lasted, burst-steady) "
                  "{:+.2f}, cos(long-short, loud-quiet) {:+.2f}".format(
                      mean_cos(dirs["long-short"][None], dirs["lasted"]), mean_cos(dirs["long-short"][None], dirs["burst-steady"]),
                      mean_cos(dirs["lasted"][None], dirs["burst-steady"]), mean_cos(dirs["long-short"][None], dirs["loud-quiet"])))
            for ck, dA in changes.items():
                row = {}
                for dk, d in dirs.items():
                    r = mean_cos(dA @ real.W.T, d)
                    nv = [mean_cos(dA @ f.W.T, d) for f in nulls]
                    row[dk] = dict(cos=r, p=pvalue(r, nv), null_max=float(max(nv)))
                out["changes"][ck] = row
                print(f"        {ck:28s} " + "  ".join(f"{dk} {v['cos']:+.3f} (p {v['p']:.2f})" for dk, v in row.items()))
            rep["D"][f"L{L}"] = out
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
