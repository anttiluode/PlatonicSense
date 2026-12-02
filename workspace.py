"""Stage 9 - into the workspace: robust pairs, matched-strength ignition, the J-space component, and
several questions to one sound. (GPU, ~15-25 min; J at the patch layer is computed once and cached)

After layers.py (AST L12 -> Qwen L8 best; cow/sheep AUC 0.76 with both held out of one bridge; sound
mixtures sharpen less than text mixtures), Sol and Astra asked for five things. All are here:

  1. pairs, done properly (Astra)  fresh recordings: bridge centroids from ESC-50 clips 0-9 of each
     class, pair clips from 10-19, never seen by the bridge; a null of --perms shuffled bridges
     (p-value), not one permutation; cells AST12xQ8, AST12xQ14, AST8xQ8 and AST2xQ8 (where
     cow/sheep came out reversed, 0.04); four more hard pairs
  2. ignition at matched strength (Astra)  the translated pair endpoints were ~0.36x as far apart as
     native text. So: native text mixed at Qwen L4 with its endpoints SHRUNK to the sound's distance
     (same midpoint), and sound with its endpoints STRETCHED to the text's distance. If weak text
     stops sharpening, strength explains the gap; if it still sharpens, the direction is the suspect
  3. the J-space component (Sol, from Gurnee et al. Fig. 8: a concept activation's J-space part is
     ~7% of its variance but carries most of what makes it verbalizable)  J is computed at the patch
     layer; Qwen's class-name activations are split into their component on the top-16 J-lens vectors
     (over ~24k English word tokens) and the rest. Routes, all at the same cell:
        act->act   (stage 8)  the predicted WHOLE activation replaces the placeholder
        act->Jcomp (new)      the predicted J-COMPONENT is added to the placeholder's own natural state
        oracle Jcomp          the true J-component of the class name, added the same way
     and survival: is the J-component more predictable from hearing than the whole activation?
  4. several questions to one sound (Sol, after the paper's flexible-generalisation test): the same
     patched clip, asked "What made this sound?", "animal or machine?", "continuous or repeated?" (each
     binary question in both answer orders); classes held out one at a time; AUC of the answer margin
     between the classes that truly are animals/machines, steady/bursty - properties never in the
     bridge's calibration (it only ever saw names)
  5. a property of THIS recording (Astra's bell): every clip and a damped copy of it (exponential
     fade after 0.25 s); "was the sound short or long?" (both orders); fraction of clips whose damped
     copy moves the answer toward "short" (50% = nothing crossed)

    python workspace.py                 (results/workspace.json)
"""

import argparse
import json
import os
import re
import time

import numpy as np
import torch

from audit import PROMPT_POST, PROMPT_PRE, TEMPLATES, Patcher, ridge_fit
from common import DEFAULT_PROJECTOR, add_projector_to_path, save_json
from layers import ALPHAS, Recorder, auc, share, width
from listen import ESC_WORDS, rank_best, stems, summarise

PAIRS = [("cow", "sheep"), ("engine", "vacuum_cleaner"), ("fireworks", "footsteps"), ("dog", "cat"),
         ("rain", "sea_waves"), ("helicopter", "airplane"), ("crying_baby", "laughing"),
         ("cow", "engine"), ("dog", "rain"), ("church_bells", "clock_alarm")]
ANIMAL = {"dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow", "crickets",
          "chirping_birds"}
MACHINE = {"engine", "vacuum_cleaner", "washing_machine", "airplane", "helicopter", "chainsaw", "train",
           "clock_alarm", "clock_tick", "car_horn", "siren", "keyboard_typing", "mouse_click", "hand_saw"}
STEADY = {"rain", "sea_waves", "wind", "engine", "vacuum_cleaner", "washing_machine", "airplane", "helicopter",
          "chainsaw", "insects", "crickets", "pouring_water", "train", "crackling_fire", "siren", "thunderstorm"}
BURSTS = {"dog", "door_wood_knock", "clock_tick", "footsteps", "keyboard_typing", "mouse_click", "clapping",
          "coughing", "sneezing", "fireworks", "glass_breaking", "can_opening", "hen", "rooster", "crow",
          "car_horn", "laughing"}
QUESTIONS = {   # (prompt after the placeholder, answer for group 1, answer for group 0); both orders
    "animal or machine": [("\nWas it made by an animal or by a machine? Answer:", " animal", " machine"),
                          ("\nWas it made by a machine or by an animal? Answer:", " animal", " machine")],
    "steady or bursts": [("\nWas the sound continuous or repeated? Answer:", " continuous", " repeated"),
                         ("\nWas the sound repeated or continuous? Answer:", " continuous", " repeated")],
    "quick or linger": [("\nWas the sound short or long? Answer:", " short", " long"),
                        ("\nWas the sound long or short? Answer:", " short", " long")],
}


def get_esc_split(per_class, seed=0, hf="ashraq/esc50"):
    from listen import get_esc
    return get_esc(per_class, seed=seed, hf=hf)


def damp(x, sr=16000, after=0.25, tau=0.05):
    """Keep the onset, then fade exponentially: the same strike, a short ring."""
    k = np.argmax(np.abs(x) > 0.1 * np.abs(x).max())
    t = np.arange(len(x)) / sr - (k / sr + after)
    return (x * np.where(t > 0, np.exp(-np.maximum(t, 0) / tau), 1.0)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--fit-per-class", type=int, default=10)
    ap.add_argument("--test-per-class", type=int, default=10)
    ap.add_argument("--perms", type=int, default=50)
    ap.add_argument("--qperms", type=int, default=20, help="shuffled-bridge sets for the questions")
    ap.add_argument("--cells", default="12x8,12x14,8x8,2x8", help="AST x Qwen layers; the first is the main cell")
    ap.add_argument("--j-layer", type=int, default=8)
    ap.add_argument("--j-contexts", type=int, default=16)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/workspace.json")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    from jlens import Taps, compute_J, effective_readout, get_contexts, load_lm
    from receivers import audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(a.meta, encoding="utf-8"))
    t0 = time.time()
    CELLS = [tuple(int(v) for v in c.split("x")) for c in a.cells.split(",")]
    A0, Q0 = CELLS[0]
    A_need = sorted({c[0] for c in CELLS})
    Q_need = sorted({c[1] for c in CELLS} | {4, a.j_layer})

    # ---- hearing: fit clips and fresh test clips (and damped copies of the test clips)
    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])
    clips = get_esc_split(a.fit_per_class + a.test_per_class, seed=7)
    seen = {}
    split = []
    for c, _ in clips:
        seen[c] = seen.get(c, 0) + 1
        split.append("fit" if seen[c] <= a.fit_per_class else "test")
    waves = [x for _, x in clips]
    test_idx = [i for i, s in enumerate(split) if s == "test"]
    waves_all = waves + [damp(waves[i]) for i in test_idx]

    def states(wavs):
        out = {l: [] for l in A_need}
        with torch.no_grad():
            for b in audio_batches(proc, wavs):
                hs = ast.model(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states
                for l in A_need:
                    out[l].append(hs[l][:, ast.n_prefix:].float().mean(1).cpu().numpy())
        return {l: np.concatenate(v).astype(np.float64) for l, v in out.items()}

    HS = states(waves_all)
    mu = {l: HS[l][:len(waves)].mean(0) for l in A_need}
    HS = {l: HS[l] - mu[l] for l in A_need}
    damped = {i: len(waves) + k for k, i in enumerate(test_idx)}     # test clip -> its damped copy's row
    cls = [c for c, _ in clips]
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"[hearing] {len(waves)} clips (+{len(test_idx)} damped), fit/test {a.fit_per_class}/{a.test_per_class} "
          f"per class ({time.time() - t0:.0f}s)")

    # ---- Qwen, J at the patch layer (cached)
    tok, lm = load_lm(meta["language"]["model"], dev)
    jpath = f"runs/jspace_L{a.j_layer}.npz"
    if os.path.exists(jpath):
        J = torch.as_tensor(np.load(jpath)["J"]).float()
    else:
        taps = Taps(lm, a.j_layer)
        J = compute_J(lm, taps, get_contexts(tok, a.j_contexts, 128, seed=2), batch=2, chunk=16, device=dev)
        taps.remove()
        os.makedirs("runs", exist_ok=True)
        np.savez(jpath, J=J.numpy())
    print(f"[J] layer {a.j_layer} ({time.time() - t0:.0f}s)")

    def one_token(w):
        t = tok.encode(w if w.startswith(" ") else " " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(w) for w in ESC_WORDS[c])]
    targets = {c: [w for w in ESC_WORDS[c] if one_token(w)] for c in classes}
    name = {c: targets[c][0] for c in classes}
    vocab = [t for t in range(len(tok)) if re.fullmatch(r" [a-z]{3,}", tok.decode([t]) or "")]
    vid = {tok.decode([t]).strip(): j for j, t in enumerate(vocab)}
    vocab_t = torch.tensor(vocab, device=dev)
    VJ = (effective_readout(lm, vocab) @ J).numpy().astype(np.float64)      # J-lens vectors, [V, d]

    def jcomp(x):
        """Projection of x onto the span of its top-k J-lens vectors (by readout v.x)."""
        top = np.argsort(-(VJ @ x))[:a.topk]
        B = VJ[top]
        coef = np.linalg.lstsq(B.T, x, rcond=None)[0]
        return B.T @ coef

    acts = {li: {} for li in Q_need}
    with torch.no_grad():
        for c in classes:
            per = {li: [] for li in Q_need}
            for tpl in TEMPLATES:
                ids = tok(tpl.format(w=name[c]), return_tensors="pt").input_ids
                pos = [k for k, t in enumerate(ids[0].tolist()) if t == one_token(name[c])]
                if pos:
                    hs = lm(input_ids=ids.to(dev), output_hidden_states=True).hidden_states
                    for li in Q_need:
                        per[li].append(hs[li + 1][0, pos[0]].float().cpu().numpy())
            for li in Q_need:
                acts[li][c] = np.mean(per[li], 0).astype(np.float64)
    comps = {c: jcomp(acts[a.j_layer][c]) for c in classes}
    var_share = float(np.mean([(comps[c] @ comps[c]) / (acts[a.j_layer][c] @ acts[a.j_layer][c]) for c in classes]))

    pre = tok.encode(PROMPT_PRE, add_special_tokens=False)
    X_ID = tok.encode(" X", add_special_tokens=False)[0]
    pos = len(pre)
    patchers = {li: Patcher(lm, li) for li in Q_need}
    rec = Recorder(lm, 4)
    rec.pos = pos

    def prompt_ids(post):
        return torch.tensor([pre + [X_ID] + tok.encode(post, add_special_tokens=False)], device=dev)

    ids_name = prompt_ids(PROMPT_POST)
    with torch.no_grad():                            # the placeholder's own natural state at the J layer
        rec.on, rec.store = True, {}
        lm(input_ids=ids_name)
        rec.on = False
        x_nat = rec.store[a.j_layer][0].astype(np.float64)

    @torch.no_grad()
    def run(li, vecs, ids, mode="set", hidden=False, cols=None):
        P = patchers[li]
        L, Hs = [], []
        for s in range(0, len(vecs), a.batch):
            V = torch.as_tensor(np.array(vecs[s:s + a.batch]), dtype=torch.float32, device=dev)
            P.T, P.pos, P.mode = V, pos, mode
            rec.on, rec.store = hidden, {}
            lg = lm(input_ids=ids.repeat(len(V), 1)).logits[:, -1].float()
            L.append((lg[:, vocab_t] if cols is None else lg[:, cols]).cpu().numpy())
            if hidden:
                Hs.append(rec.stacked()[:, li - 4:])
        P.T, rec.on = None, False
        return np.concatenate(L), (np.concatenate(Hs) if hidden else None)

    fit = [i for i in range(len(waves)) if split[i] == "fit" and cls[i] in classes]
    test = [i for i in test_idx if cls[i] in classes]
    cent = {al: {c: HS[al][[i for i in fit if cls[i] == c]].mean(0) for c in classes} for al in A_need}

    def bridge(al, held, target, shuffle=None):
        hold = set().union(*[stems(w) for c in held for w in targets[c]])
        tr = [k for k in classes if k not in held and name[k] not in hold]
        X = np.array([cent[al][k] for k in tr])
        Y = np.array([target[k] for k in tr])
        if shuffle is not None:
            Y = Y[shuffle.permutation(len(Y))]
        mx, my, W = ridge_fit(X, Y)
        return lambda h: my + (h - mx) @ W.T

    rep = dict(cells=[f"AST{al}-Q{li}" for al, li in CELLS], pairs={}, ignition={}, jspace={}, questions={},
               linger={}, j_variance_share=var_share)

    # ---- 1. pairs on fresh recordings, permutation null
    print(f"\n== 1. pairs: AUC of logit(A) - logit(B) on FRESH clips (not in the bridge), one bridge without both;"
          f" p = share of {a.perms} shuffled bridges at least as good")
    print(f"   {'pair':28s}" + "".join(f"{f'AST{al}-Q{li}':>18s}" for al, li in CELLS))
    for A_, B_ in PAIRS:
        if A_ not in classes or B_ not in classes:
            continue
        row, res = [], {}
        tA, tB = vid.get(name[A_]), vid.get(name[B_])
        idx = [i for i in test if cls[i] in (A_, B_)]
        for al, li in CELLS:
            def score(f):
                Lg, _ = run(li, [f(HS[al][i]) for i in idx], ids_name)
                m = Lg[:, tA] - Lg[:, tB]
                return auc([m[k] for k, i in enumerate(idx) if cls[i] == A_], [m[k] for k, i in enumerate(idx) if cls[i] == B_])
            real = score(bridge(al, [A_, B_], acts[li]))
            null = [score(bridge(al, [A_, B_], acts[li], np.random.default_rng(100 + p))) for p in range(a.perms)]
            pv = float((np.sum(np.array(null) >= real) + 1) / (len(null) + 1))
            res[f"AST{al}-Q{li}"] = dict(auc=real, p=pv, null_mean=float(np.mean(null)))
            row.append(f"{real:.2f} (p={pv:.2f})")
        rep["pairs"][f"{A_}/{B_}"] = res
        print(f"   {A_ + ' / ' + B_:28s}" + "".join(f"{r:>18s}" for r in row))
    print(f"   ({time.time() - t0:.0f}s)")

    # ---- 2. ignition at matched strength
    al = A0
    print(f"\n== 2. ignition at matched strength: AST L{al} -> Qwen L4, transition width per layer "
          "(0.80 = follows the mixture exactly, smaller = snaps)")
    W = {k: [] for k in ("sound", "sound stretched", "text", "text shrunk")}
    ratios = []
    for A_, B_ in PAIRS:
        if A_ not in classes or B_ not in classes:
            continue
        f = bridge(al, [A_, B_], acts[4])
        ia = [i for i in test if cls[i] == A_]
        ib = [i for i in test if cls[i] == B_]
        tA_, tB_ = acts[4][A_], acts[4][B_]
        for k in range(min(len(ia), len(ib), 4)):
            sA, sB = f(HS[al][ia[k]]), f(HS[al][ib[k]])
            r = np.linalg.norm(sA - sB) / np.linalg.norm(tA_ - tB_)
            ratios.append(r)
            ms, mt = (sA + sB) / 2, (tA_ + tB_) / 2
            ends = {"sound": (sA, sB), "sound stretched": (ms + (sA - ms) / r, ms + (sB - ms) / r),
                    "text": (tA_, tB_), "text shrunk": (mt + (tA_ - mt) * r, mt + (tB_ - mt) * r)}
            for key, (e0, e1) in ends.items():
                if key.startswith("text") and k > 0:
                    continue
                _, Hm = run(4, [(1 - x) * e0 + x * e1 for x in ALPHAS], ids_name, hidden=True)
                W[key].append([width(ALPHAS, share(Hm[:, j], Hm[0, j], Hm[-1, j])) for j in range(Hm.shape[1])])
    med = {k: np.nanmedian(np.array(v, dtype=float), 0) for k, v in W.items()}
    nl = len(med["sound"])
    print(f"   sound / text distance ratio: median {np.median(ratios):.2f}")
    print(f"   {'layer':>6s}" + "".join(f"{k:>17s}" for k in W))
    for j in range(nl):
        print(f"   {4 + j:6d}" + "".join(f"{med[k][j]:17.2f}" for k in W))
    rep["ignition"] = dict(ratio=float(np.median(ratios)), **{k: v.tolist() for k, v in med.items()})

    # ---- 3. the J-space component
    li = a.j_layer
    print(f"\n== 3. J-space component at Qwen L{li} (top-{a.topk} J-lens vectors): {100 * var_share:.1f}% of a class-name "
          "activation's squared norm (the paper: ~7%)")
    surv = {"whole activation": [], "J-component": []}
    vec = {"act->act (replace)": [], "act->Jcomp (add to natural X)": [], "oracle Jcomp (add)": [],
           "act->Jcomp shuffled": []}
    for c in classes:
        fa = bridge(A0, [c], acts[li])
        fj = bridge(A0, [c], comps)
        fjs = bridge(A0, [c], comps, np.random.default_rng(9))
        my_a = np.mean([acts[li][k] for k in classes if k != c], 0)
        my_j = np.mean([comps[k] for k in classes if k != c], 0)
        pa, pj = fa(cent[A0][c]) - my_a, fj(cent[A0][c]) - my_j
        ta, tj = acts[li][c] - my_a, comps[c] - my_j
        surv["whole activation"].append(pa @ ta / (np.linalg.norm(pa) * np.linalg.norm(ta) + 1e-12))
        surv["J-component"].append(pj @ tj / (np.linalg.norm(pj) * np.linalg.norm(tj) + 1e-12))
        for i in [i for i in test if cls[i] == c]:
            vec["act->act (replace)"].append((i, fa(HS[A0][i]), "set"))
            vec["act->Jcomp (add to natural X)"].append((i, fj(HS[A0][i]), "add"))
            vec["oracle Jcomp (add)"].append((i, comps[c], "add"))
            vec["act->Jcomp shuffled"].append((i, fjs(HS[A0][i]), "add"))
    rep["jspace"]["survival"] = {k: float(np.mean(v)) for k, v in surv.items()}
    print("   held-out class, cosine of the predicted with the true (mean-centred): "
          + ", ".join(f"{k} {v:+.2f}" for k, v in rep["jspace"]["survival"].items()))
    print(f"   {'route':32s} {'corrected':>10s} {'absolute':>9s} {'top-100':>8s}")
    for k, items in vec.items():
        idx = [i for i, _, _ in items]
        Lg, _ = run(li, [v for _, v, _ in items], ids_name, mode=items[0][2])
        spec = Lg - Lg.mean(0)
        cor = summarise([rank_best(spec[j], vid, targets[cls[i]]) for j, i in enumerate(idx)])
        ab = summarise([rank_best(Lg[j], vid, targets[cls[i]]) for j, i in enumerate(idx)])
        rep["jspace"][k] = dict(corrected=cor, absolute=ab)
        print(f"   {k:32s} {cor['median_rank']:10.0f} {ab['median_rank']:9.0f} {cor['top100']:8.2f}")

    # ---- 4. several questions to one sound, 5. the damped copy
    al, li = A0, Q0
    print(f"\n== 4. several questions to one patched clip (AST{al} -> Q{li}, each class held out of its own bridge);"
          f" p = share of {a.qperms} shuffled-bridge sets doing at least as well")
    fs = {c: bridge(al, [c], acts[li]) for c in classes}
    fs_null = [{c: bridge(al, [c], acts[li], np.random.default_rng(1000 * p + 7)) for c in classes}
               for p in range(a.qperms)]

    def margins(fmap, forms, rows):
        out = np.zeros(len(test))
        for post, yes, no in forms:
            ty, tn = one_token(yes), one_token(no)
            Lg, _ = run(li, [fmap[cls[i]](HS[al][r]) for i, r in zip(test, rows)], prompt_ids(post), cols=[ty, tn])
            out += (Lg[:, 0] - Lg[:, 1]) / len(forms)
        return out

    for qname, forms in QUESTIONS.items():
        if any(one_token(y) is None or one_token(n) is None for _, y, n in forms):
            print(f"   {qname}: answer words are not single tokens here, skipped")
            continue
        if qname == "quick or linger":
            orig, damp_rows = list(test), [damped[i] for i in test]

            def shift(fmap):
                return margins(fmap, forms, damp_rows) - margins(fmap, forms, orig)
            moved = shift(fs)
            null = [shift(f).mean() for f in fs_null]
            pv = float((np.sum(np.array(null) >= moved.mean()) + 1) / (len(null) + 1))
            rep["linger"] = dict(frac_toward_short=float((moved > 0).mean()), mean_shift=float(moved.mean()),
                                 null_mean_shifts=[float(x) for x in null], p=pv, n=int(len(moved)))
            print(f"   5. damped copy vs the same clip, 'short' - 'long': toward 'short' in {100 * (moved > 0).mean():.0f}% "
                  f"of {len(moved)} clips, mean shift {moved.mean():+.3f} nats; shuffled bridges "
                  f"{np.mean(null):+.3f} (range {min(null):+.3f}..{max(null):+.3f}), p = {pv:.2f}")
            print("      (damping moves every clip's state the same way, so a consistent shift alone means nothing:"
                  " only the comparison with shuffled bridges does)")
            continue
        g1, g0 = (ANIMAL, MACHINE) if qname == "animal or machine" else (STEADY, BURSTS)

        def score(fmap):
            m = margins(fmap, forms, list(test))
            return auc([m[k] for k, i in enumerate(test) if cls[i] in g1], [m[k] for k, i in enumerate(test) if cls[i] in g0])
        real = score(fs)
        null = [score(f) for f in fs_null]
        pv = float((np.sum(np.array(null) >= real) + 1) / (len(null) + 1))
        n1 = sum(cls[i] in g1 for i in test)
        n0 = sum(cls[i] in g0 for i in test)
        rep["questions"][qname] = dict(auc=real, p=pv, null_mean=float(np.mean(null)), n=(n1, n0))
        print(f"   {qname:18s} AUC {real:.2f}  (shuffled {np.mean(null):.2f}, p = {pv:.2f}; {n1} vs {n0} clips)")
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
