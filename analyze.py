"""Stage 2 - do language, sight and hearing share one geometry? (CPU, seconds)

Reads runs/senses.npz and, for each pair of senses (L-V, L-A, V-A) on the words both
of them have:

  1. map-free agreement : Gram correlation of the word-to-word cosine matrices (paper
                          Fig. S10), against a 99th-percentile label-shuffle null
  2. held-out maps      : Procrustes and ridge fitted on 5/6 of the shared words; on the
                          held-out sixth, cosine with the receiver's own vector and
                          retrieval of the right word among the held-out ones
  3. grain              : the same with each word split into its KIND (hand kinds:
                          animal, instrument, vehicle, nature, household, tool, human,
                          event) and its RESIDUE, against random groups of equal size

and then the TRIANGLE on the words all three senses have: each word is held out of
all three maps, sent language -> sight -> hearing -> language, and compared with
where it started. Does a bell come back as a bell, as an instrument, or as noise?

Every map fitted on F words acts on at most F-1 dimensions; the report prints F so
a weak result can be read against how little the map could carry.

    python analyze.py
"""

import argparse

import numpy as np

from common import cos, folds, gram_corr, kind_of, procrustes, ridge, save_json

SENSES = {"L": "language", "V": "vision", "A": "hearing"}


def load(path, exclude=True):
    from common import load_senses
    return load_senses(path, exclude)


def shared(S, a, b):
    ia = {w: i for i, w in enumerate(S[a]["words"])}
    ib = {w: i for i, w in enumerate(S[b]["words"])}
    ws = [w for w in S[a]["words"] if w in ib]
    return ws, S[a]["V"][[ia[w] for w in ws]], S[b]["V"][[ib[w] for w in ws]]


def gram_test(X, Y, rng, n_null=500):
    real = gram_corr(X, Y)
    null = [gram_corr(X, Y[rng.permutation(len(Y))]) for _ in range(n_null)]
    return dict(gram=real, null99=float(np.percentile(null, 99)))


def heldout_maps(X0, Y0, k=6, seed=0):
    out = {m: dict(cos=[], top1=[], top5=[], chance=[]) for m in ("procrustes", "ridge", "shuffled")}
    rng = np.random.default_rng(seed)
    for te in folds(len(X0), k, seed):
        tr = np.setdiff1d(np.arange(len(X0)), te)
        mx, my = X0[tr].mean(0), Y0[tr].mean(0)
        X, Y = X0 - mx, Y0 - my
        maps = dict(procrustes=procrustes(X[tr], Y[tr]), ridge=ridge(X[tr], Y[tr]),
                    shuffled=procrustes(X[tr], Y[tr][rng.permutation(len(tr))]))
        Yt = Y[te] / (np.linalg.norm(Y[te], axis=1, keepdims=True) + 1e-12)
        for m, R in maps.items():
            P = X[te] @ R.T
            P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
            S = P @ Yt.T
            for i in range(len(te)):
                out[m]["cos"].append(S[i, i])
                rank = int((S[i] > S[i, i]).sum())
                out[m]["top1"].append(rank == 0)
                out[m]["top5"].append(rank < 5)
                out[m]["chance"].append(1 / len(te))
    res = {m: {k2: float(np.mean(v)) for k2, v in d.items()} for m, d in out.items()}
    res["fit_words"] = int(len(X0) - len(X0) // k)
    return res


def grain(X0, Y0, labels, reps=20, seed=0):
    keep = np.array([l != "" for l in labels])
    X0, Y0, labels = X0[keep], Y0[keep], np.array(labels)[keep]
    if len(X0) < 12 or len(set(labels)) < 2:
        return None

    def run(lab, rng):
        kc, rc = [], []
        for _ in range(reps):
            perm = rng.permutation(len(X0))
            te, tr = perm[: max(2, len(X0) // 6)], perm[max(2, len(X0) // 6):]
            X, Y = X0 - X0[tr].mean(0), Y0 - Y0[tr].mean(0)
            R = procrustes(X[tr], Y[tr])
            cx = {k: X[tr][lab[tr] == k].mean(0) for k in set(lab[tr])}
            cy = {k: Y[tr][lab[tr] == k].mean(0) for k in set(lab[tr])}
            for i in te:
                k = lab[i]
                if k not in cx or (lab[tr] == k).sum() < 2:
                    continue
                kc.append(cos(cx[k] @ R.T, cy[k]))
                rx = (X[i] - cx[k]) @ R.T
                rc.append(cos(rx, Y[i] - cy[k]))
        return float(np.mean(kc)) if kc else None, float(np.mean(rc)) if rc else None

    real = run(labels, np.random.default_rng(seed))
    nulls = [run(np.random.default_rng(100 + s).permutation(labels), np.random.default_rng(seed + 1))
             for s in range(3)]
    null = tuple(float(np.mean([n[j] for n in nulls if n[j] is not None])) for j in range(2))
    share = lambda Z: kind_share(Z, labels)
    return dict(n=int(len(X0)), kinds=sorted(set(labels)), kind_cos=real[0], kind_cos_null=null[0],
                residue_cos=real[1], residue_cos_null=null[1],
                kind_energy_share=dict(src=share(X0), dst=share(Y0)))


def kind_share(Z, labels):
    Z = Z - Z.mean(0)
    C = np.array([Z[labels == l].mean(0) for l in labels])
    return float((C ** 2).sum() / ((Z ** 2).sum() + 1e-12))


class Hop:
    """A map fitted between two senses on their shared words minus a held-out set."""

    def __init__(self, S, a, b, hold, shuffle=None):
        ws, X, Y = shared(S, a, b)
        keep = np.array([w not in hold for w in ws])
        X, Y = X[keep], Y[keep]
        if shuffle is not None:
            Y = Y[shuffle.permutation(len(Y))]
        self.mx, self.my = X.mean(0), Y.mean(0)
        self.R = procrustes(X - self.mx, Y - self.my)
        self.n = int(keep.sum())

    def __call__(self, x):
        return (x - self.mx) @ self.R.T + self.my


def triangle(S, kinds, k=5, seed=0):
    tri = [w for w in S["L"]["words"] if w in set(S["V"]["words"]) and w in set(S["A"]["words"])]
    if len(tri) < 6:
        return dict(words=tri, note="fewer than 6 words in all three senses")
    iL = {w: i for i, w in enumerate(S["L"]["words"])}
    iA = {w: i for i, w in enumerate(S["A"]["words"])}
    iV = {w: i for i, w in enumerate(S["V"]["words"])}
    VL = S["L"]["V"]
    muL = VL.mean(0)
    Ln = (VL - muL) / (np.linalg.norm(VL - muL, axis=1, keepdims=True) + 1e-12)
    labelsL = np.array([kinds.get(w, "") for w in S["L"]["words"]])
    rows = {}
    for arm in ("cycle", "cycle_shuffled", "direct_A_to_L", "direct_V_to_L"):
        rows[arm] = dict(cos=[], rank=[], top1=[], top5=[], kind_ok=[])
    fits = []
    for fi, H in enumerate(folds(len(tri), k, seed)):
        hold = {tri[i] for i in H}
        LV, VA, AL = Hop(S, "L", "V", hold), Hop(S, "V", "A", hold), Hop(S, "A", "L", hold)
        VL_ = Hop(S, "V", "L", hold)
        rng = np.random.default_rng(seed + fi)
        sLV, sVA, sAL = (Hop(S, "L", "V", hold, rng), Hop(S, "V", "A", hold, rng), Hop(S, "A", "L", hold, rng))
        fits.append(dict(LV=LV.n, VA=VA.n, AL=AL.n))
        # kind centroids in language, from words not held out
        cents = {}
        for kk in set(labelsL) - {""}:
            r = [i for i, w in enumerate(S["L"]["words"]) if labelsL[i] == kk and w not in hold]
            if r:
                cents[kk] = (VL[r] - muL).mean(0)
        for i in H:
            w = tri[i]
            x = VL[iL[w]]
            outs = dict(cycle=AL(VA(LV(x))), cycle_shuffled=sAL(sVA(sLV(x))),
                        direct_A_to_L=AL(S["A"]["V"][iA[w]]), direct_V_to_L=VL_(S["V"]["V"][iV[w]]))
            for arm, y in outs.items():
                yc = y - muL
                s = Ln @ (yc / (np.linalg.norm(yc) + 1e-12))
                rank = int((s > s[iL[w]]).sum())
                rows[arm]["cos"].append(float(s[iL[w]]))
                rows[arm]["rank"].append(rank)
                rows[arm]["top1"].append(rank == 0)
                rows[arm]["top5"].append(rank < 5)
                kw = kinds.get(w)
                if kw and cents:
                    best = max(cents, key=lambda kk: cos(cents[kk], yc))
                    rows[arm]["kind_ok"].append(best == kw)
    rep = dict(words=tri, n_words_L=len(S["L"]["words"]), fit_sizes=fits,
               kind_chance=1 / max(1, len(set(labelsL) - {""})))
    for arm, d in rows.items():
        rep[arm] = dict(cos=float(np.mean(d["cos"])), median_rank=float(np.median(d["rank"])),
                        top1=float(np.mean(d["top1"])), top5=float(np.mean(d["top5"])),
                        kind_ok=float(np.mean(d["kind_ok"])) if d["kind_ok"] else None,
                        per_word={tri[i]: int(r) for i, r in zip([j for f in folds(len(tri), k, seed) for j in f], d["rank"])})
    return rep


HOMONYMS = {"kit", "hat", "unit", "signal", "microphone", "tick", "spray", "bowl", "cricket", "glass"}
# found in the first real run: the same string names different things in ImageNet, AudioSet
# and/or Qwen (tool kit / drum kit, cowboy hat / hi-hat, traffic signal / busy signal, ...)


def same_words(S, rng):
    """All three pairs on the SAME words (the triangle words), with and without homonyms:
    the per-pair numbers above use different word sets and are not comparable."""
    tri = [w for w in S["L"]["words"] if w in set(S["V"]["words"]) and w in set(S["A"]["words"])]
    out = {}
    for tag, ws in (("all", tri), ("no_homonyms", [w for w in tri if w not in HOMONYMS])):
        if len(ws) < 12:
            continue
        sub = lambda s: S[s]["V"][[S[s]["words"].index(w) for w in ws]]  # noqa: E731
        out[tag] = dict(n=len(ws), **{f"{SENSES[a]}-{SENSES[b]}": gram_test(sub(a), sub(b), rng)
                                      for a, b in (("L", "V"), ("L", "A"), ("V", "A"))})
    return out


def commutes(S, k=5, seed=0):
    """Does language -> vision -> hearing land where language -> hearing lands? (held out)"""
    tri = [w for w in S["L"]["words"] if w in set(S["V"]["words"]) and w in set(S["A"]["words"])]
    iL = {w: i for i, w in enumerate(S["L"]["words"])}
    real, null = [], []
    for fi, H in enumerate(folds(len(tri), k, seed)):
        hold = {tri[i] for i in H}
        LV, VA, LA = Hop(S, "L", "V", hold), Hop(S, "V", "A", hold), Hop(S, "L", "A", hold)
        sVA = Hop(S, "V", "A", hold, np.random.default_rng(seed + fi))
        for i in H:
            x = S["L"]["V"][iL[tri[i]]]
            b = LA(x) - LA.my
            real.append(cos(VA(LV(x)) - VA.my, b))
            null.append(cos(sVA(LV(x)) - sVA.my, b))
    return dict(cos=float(np.mean(real)), cos_shuffled_VA=float(np.mean(null)), n=len(tri))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--senses", default="runs/senses.npz")
    ap.add_argument("--out", default="results/analysis.json")
    ap.add_argument("--no-exclude", action="store_true", help="keep the homonyms / wrong head nouns (common.EXCLUDE)")
    a = ap.parse_args()
    S = load(a.senses, not a.no_exclude)
    kinds = kind_of()
    rng = np.random.default_rng(0)
    rep = dict(n_words={SENSES[s]: len(S[s]["words"]) for s in "LVA"}, pairs={})
    print("words per sense:", rep["n_words"])
    for a_, b_ in (("L", "V"), ("L", "A"), ("V", "A")):
        ws, X, Y = shared(S, a_, b_)
        name = f"{SENSES[a_]}-{SENSES[b_]}"
        r = dict(n_shared=len(ws))
        if len(ws) >= 12:
            r["map_free"] = gram_test(X, Y, rng)
            r["maps"] = heldout_maps(X, Y)
            r["grain"] = grain(X, Y, [kinds.get(w, "") for w in ws])
        rep["pairs"][name] = r
        print(f"\n== {name}: {len(ws)} shared words")
        if "map_free" in r:
            mf, m = r["map_free"], r["maps"]
            print(f"   map-free Gram correlation {mf['gram']:+.3f}  (shuffled 99th pct {mf['null99']:+.3f})")
            for k2 in ("procrustes", "ridge", "shuffled"):
                print(f"   {k2:10s} held-out cos {m[k2]['cos']:+.3f}  top-1 {m[k2]['top1']:.2f}  top-5 {m[k2]['top5']:.2f}"
                      f"  (chance top-1 {m[k2]['chance']:.2f}; map fitted on {m['fit_words']} words)")
            g = r["grain"]
            if g:
                print(f"   grain ({g['n']} words with a kind): kind {g['kind_cos']:.3f} (null {g['kind_cos_null']:.3f})"
                      f" | residue {g['residue_cos']:.3f} (null {g['residue_cos_null']:.3f})")
    sw = same_words(S, rng)
    rep["same_words"] = sw
    for tag, r in sw.items():
        print(f"\n== same {r['n']} words in every pair ({tag.replace('_', ' ')}): map-free Gram correlation")
        for k2, v in r.items():
            if k2 != "n":
                print(f"   {k2:16s} {v['gram']:+.3f}  (shuffled 99th pct {v['null99']:+.3f})")
    cm = commutes(S)
    rep["commutes"] = cm
    print(f"\n== does the triangle commute? cos(L->V->A, L->A) on held-out words {cm['cos']:+.3f}"
          f"  (with a shuffled V->A map {cm['cos_shuffled_VA']:+.3f})")
    tri = triangle(S, kinds)
    rep["triangle"] = tri
    print(f"\n== triangle language -> vision -> hearing -> language: {len(tri['words'])} words in all three")
    if "cycle" in tri:
        print(f"   ranked among {tri['n_words_L']} language words; kind chance {tri['kind_chance']:.2f}")
        for arm in ("cycle", "cycle_shuffled", "direct_A_to_L", "direct_V_to_L"):
            d = tri[arm]
            ko = f"{d['kind_ok']:.2f}" if d["kind_ok"] is not None else "-"
            print(f"   {arm:15s} cos {d['cos']:+.3f}  median rank {d['median_rank']:6.1f}  top-1 {d['top1']:.2f}"
                  f"  top-5 {d['top5']:.2f}  right kind {ko}")
        print("   words:", ", ".join(f"{w}({r})" for w, r in sorted(tri["cycle"]["per_word"].items(), key=lambda t: t[1])))
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}")


if __name__ == "__main__":
    main()
