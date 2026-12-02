"""Stage 10 - can Qwen tell a quiet long sound from a short one? (GPU, ~15 min)

workspace.py found that a damped copy of a recording (same onset, fast fade) moves Qwen's answer to
"was the sound short or long?" toward "short" in 431 of 460 clips, beyond every shuffled bridge.
But a damped copy is also quieter. Astra's design separates the two with four versions of every
fresh test clip, a 2 x 2 of duration x energy:

                   full length                      short (faded after the onset)
   loud            ORIGINAL                         BOOSTED: the faded copy scaled up to the
                                                    original's whole-clip RMS (clipped at +-1)
   quiet           QUIET: the original turned       FADED: the faded copy as is
                   down to the faded copy's RMS

Each version goes through the hearing model (AST L12), the same bridge into Qwen's L8 activations,
patched into the same placeholder. The SAME patched state is asked two questions, each in both
answer orders:  "was the sound short or long?"  and  "was the sound quiet or loud?"

For each question, the two main effects (mean over clips, in nats of the answer margin):
   duration effect = [ (faded + boosted) - (original + quiet) ] / 2      (+ = toward "short"/"quiet")
   energy effect   = [ (quiet + faded) - (original + boosted) ] / 2
against the same numbers through 20 shuffled bridges. The result that would mean Qwen reads two
properties of one recording according to the question: duration drives "short", energy drives
"quiet" (a double dissociation). If energy drives both, the bridge carries loudness, and that is
why the fade looked like duration.

This run uses ONE bridge for every clip (fitted on the fit clips of all classes; the test clips are
fresh recordings), as a live listener would - not a bridge chosen by the clip's class.

    python quietshort.py            (results/quietshort.json)
"""

import argparse
import json
import time

import numpy as np
import torch

from audit import PROMPT_PRE, TEMPLATES, Patcher, ridge_fit
from common import DEFAULT_PROJECTOR, add_projector_to_path, save_json
from listen import ESC_WORDS
from workspace import damp, get_esc_split

QUESTIONS = {
    "short or long": [("\nWas the sound short or long? Answer:", " short", " long"),
                      ("\nWas the sound long or short? Answer:", " short", " long")],
    "quiet or loud": [("\nWas the sound quiet or loud? Answer:", " quiet", " loud"),
                      ("\nWas the sound loud or quiet? Answer:", " quiet", " loud")],
}
VERSIONS = ("original", "quiet", "faded", "boosted")


def rms(x):
    return float(np.sqrt((x.astype(np.float64) ** 2).mean()) + 1e-12)


def versions(x):
    f = damp(x)
    q = (x * (rms(f) / rms(x))).astype(np.float32)
    b = np.clip(f * (rms(x) / rms(f)), -1, 1).astype(np.float32)
    return {"original": x, "quiet": q, "faded": f, "boosted": b}


def effects(m):
    """m: {version: [n] margins} -> duration and energy main effects per clip."""
    dur = ((m["faded"] + m["boosted"]) - (m["original"] + m["quiet"])) / 2
    eng = ((m["quiet"] + m["faded"]) - (m["original"] + m["boosted"])) / 2
    return dur, eng


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--fit-per-class", type=int, default=10)
    ap.add_argument("--test-per-class", type=int, default=10)
    ap.add_argument("--ast-layer", type=int, default=12)
    ap.add_argument("--qwen-layer", type=int, default=8)
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/quietshort.json")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    from jlens import load_lm
    from receivers import audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(a.meta, encoding="utf-8"))
    t0 = time.time()

    # ---- the four versions of each fresh test clip, through the hearing model
    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])
    clips = get_esc_split(a.fit_per_class + a.test_per_class, seed=7)       # the same split as workspace.py
    seen, split = {}, []
    for c, _ in clips:
        seen[c] = seen.get(c, 0) + 1
        split.append("fit" if seen[c] <= a.fit_per_class else "test")
    cls = [c for c, _ in clips]

    def states(wavs):
        out = []
        with torch.no_grad():
            for b in audio_batches(proc, wavs):
                hs = ast.model(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states
                out.append(hs[a.ast_layer][:, ast.n_prefix:].float().mean(1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    fit_i = [i for i, s in enumerate(split) if s == "fit"]
    test_i = [i for i, s in enumerate(split) if s == "test"]
    H_fit = states([clips[i][1] for i in fit_i])
    V = {v: [] for v in VERSIONS}
    levels = {v: [] for v in VERSIONS}
    for i in test_i:
        for v, w in versions(clips[i][1]).items():
            V[v].append(w)
            levels[v].append(rms(w))
    H_test = {v: states(V[v]) for v in VERSIONS}
    mu = H_fit.mean(0)
    H_fit -= mu
    H_test = {v: h - mu for v, h in H_test.items()}
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"[hearing] {len(fit_i)} fit clips, {len(test_i)} fresh test clips x 4 versions; median RMS "
          + ", ".join(f"{v} {np.median(levels[v]):.3f}" for v in VERSIONS) + f"  ({time.time() - t0:.0f}s)")

    # ---- one bridge into Qwen's activations of the class names
    tok, lm = load_lm(meta["language"]["model"], dev)

    def one_token(w):
        t = tok.encode(w if w.startswith(" ") else " " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(w) for w in ESC_WORDS[c])]
    name = {c: next(w for w in ESC_WORDS[c] if one_token(w)) for c in classes}
    li = a.qwen_layer
    acts = {}
    with torch.no_grad():
        for c in classes:
            per = []
            for tpl in TEMPLATES:
                ids = tok(tpl.format(w=name[c]), return_tensors="pt").input_ids
                pos = [k for k, t in enumerate(ids[0].tolist()) if t == one_token(name[c])]
                if pos:
                    hs = lm(input_ids=ids.to(dev), output_hidden_states=True).hidden_states
                    per.append(hs[li + 1][0, pos[0]].float().cpu().numpy())
            acts[c] = np.mean(per, 0).astype(np.float64)
    fit_rows = [k for k, i in enumerate(fit_i) if cls[i] in classes]
    X = np.array([H_fit[[k for k in fit_rows if cls[fit_i[k]] == c]].mean(0) for c in classes])
    Y = np.array([acts[c] for c in classes])

    def make_bridge(Yt):
        mx, my, W = ridge_fit(X, Yt)
        return lambda H: my + (H - mx) @ W.T

    bridges = [make_bridge(Y)] + [make_bridge(Y[np.random.default_rng(500 + p).permutation(len(Y))])
                                  for p in range(a.perms)]

    pre = tok.encode(PROMPT_PRE, add_special_tokens=False)
    X_ID = tok.encode(" X", add_special_tokens=False)[0]
    pos = len(pre)
    P = Patcher(lm, li)

    @torch.no_grad()
    def margin(vecs, post, yes, no):
        ids = torch.tensor([pre + [X_ID] + tok.encode(post, add_special_tokens=False)], device=dev)
        cols = [one_token(yes), one_token(no)]
        out = []
        for s in range(0, len(vecs), a.batch):
            Vt = torch.as_tensor(vecs[s:s + a.batch], dtype=torch.float32, device=dev)
            P.T, P.pos, P.mode = Vt, pos, "set"
            lg = lm(input_ids=ids.repeat(len(Vt), 1)).logits[:, -1, cols].float().cpu().numpy()
            out.append(lg[:, 0] - lg[:, 1])
        P.T = None
        return np.concatenate(out)

    for q, forms in QUESTIONS.items():
        for _, y, n in forms:
            if one_token(y) is None or one_token(n) is None:
                raise SystemExit(f"'{y}' / '{n}' are not single tokens for this tokenizer")
    keep = [k for k, i in enumerate(test_i) if cls[i] in classes]
    rep = dict(n_clips=len(keep), rms_median={v: float(np.median(levels[v])) for v in VERSIONS}, questions={})
    print(f"\n[questions] the same patched state (AST{a.ast_layer} -> Qwen L{li}, one bridge for every clip), "
          f"{len(keep)} fresh clips, both answer orders; {a.perms} shuffled bridges")
    for q, forms in QUESTIONS.items():
        res = []
        for bi, f in enumerate(bridges):
            m = {}
            for v in VERSIONS:
                vecs = f(H_test[v][keep])
                m[v] = np.mean([margin(vecs, post, y, n) for post, y, n in forms], 0)
            dur, eng = effects(m)
            res.append(dict(dur=dur, eng=eng, m=m))
        real, null = res[0], res[1:]
        out = {}
        for eff in ("dur", "eng"):
            r = float(real[eff].mean())
            nm = np.array([float(x[eff].mean()) for x in null])
            out[eff] = dict(mean=r, frac_positive=float((real[eff] > 0).mean()),
                            null_mean=float(nm.mean()), null_max=float(nm.max()), null_min=float(nm.min()),
                            p=float((np.sum(nm >= r) + 1) / (len(nm) + 1)))
        out["mean_margin"] = {v: float(real["m"][v].mean()) for v in VERSIONS}
        out["vs_original"] = {v: dict(mean=float((real["m"][v] - real["m"]["original"]).mean()),
                                      frac_positive=float(((real["m"][v] - real["m"]["original"]) > 0).mean()))
                              for v in VERSIONS if v != "original"}
        rep["questions"][q] = out
        yes = forms[0][1].strip()
        print(f"\n   \"{q}?\"  margin = logit({yes}) - logit({forms[0][2].strip()}); shift from the original "
              f"(share of clips moving toward '{yes}'):")
        for v in ("quiet", "faded", "boosted"):
            d = out["vs_original"][v]
            print(f"      {v:8s} {d['mean']:+.3f} nats  ({100 * d['frac_positive']:.0f}%)")
        for eff, label in (("dur", "duration effect (short - full)"), ("eng", "energy effect   (quiet - loud)")):
            e = out[eff]
            print(f"      {label}: {e['mean']:+.3f} nats, {100 * e['frac_positive']:.0f}% of clips; shuffled "
                  f"{e['null_mean']:+.3f} (range {e['null_min']:+.3f}..{e['null_max']:+.3f}), p = {e['p']:.3f}")
        print(f"      ({time.time() - t0:.0f}s)")
    d1, e1 = rep["questions"]["short or long"]["dur"], rep["questions"]["short or long"]["eng"]
    d2, e2 = rep["questions"]["quiet or loud"]["dur"], rep["questions"]["quiet or loud"]["eng"]
    print("\n[verdict]")
    print(f"   'short' moved by duration {d1['mean']:+.3f} (p {d1['p']:.3f}) and by energy {e1['mean']:+.3f} (p {e1['p']:.3f})")
    print(f"   'quiet' moved by duration {d2['mean']:+.3f} (p {d2['p']:.3f}) and by energy {e2['mean']:+.3f} (p {e2['p']:.3f})")
    print("   double dissociation = duration drives 'short' more than energy does, AND energy drives 'quiet' more "
          "than duration does")
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
