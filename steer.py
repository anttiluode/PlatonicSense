"""Stage 3 - make one sense perceive what another one thinks. (GPU, ~15 min)

For every direction between the three senses, a concept is HELD OUT of the map, its
J-lens vector in the source sense is rotated into the receiver, and the receiver is
steered with it:

  into hearing (AST)  : add r * d/|d| to every spectrogram patch at 73% depth, on real
                        clips (ESC-50) that are about something else
  into vision (ViT)   : the same on real photos (Imagenette)
  into language (Qwen): add r * d/|d| at layer 23, every position >= 16 of WikiText windows

Score (paper Eq. 11): Delta_rel(c) = Delta z_c - mean over the other candidate words
of Delta z, in nats, where a word's logit in a sense model is the mean of its matched
class logits. Also: how often c has the largest rise of all candidates (top-1).

Arms: rotation (Procrustes fitted without c), the receiver's OWN vector for c (centred
like the rotated one; the ceiling), a rotation fitted on shuffled pairs, and a random
direction. Same push size for all four.

    python steer.py                       (all six directions)
    python steer.py --dirs LA,AL          (just language <-> hearing)
"""

import argparse
import json
import time

import numpy as np
import torch

from common import DEFAULT_PROJECTOR, add_projector_to_path, folds, procrustes, save_json
from receivers import QwenReceiver, audio_batches, get_audio, get_images, image_batches, load_audio, load_vision

NAMES = {"L": "language", "V": "vision", "A": "hearing"}


def plan(S, src, dst, k, max_words, seed):
    """Held-out folds over the words both senses have; returns [(word, R, mx, my, R_shuf)]."""
    ia = {w: i for i, w in enumerate(S[src]["words"])}
    ib = {w: i for i, w in enumerate(S[dst]["words"])}
    ws = [w for w in S[src]["words"] if w in ib]
    X0 = S[src]["V"][[ia[w] for w in ws]]
    Y0 = S[dst]["V"][[ib[w] for w in ws]]
    rng = np.random.default_rng(seed)
    jobs = []
    for te in folds(len(ws), k, seed):
        tr = np.setdiff1d(np.arange(len(ws)), te)
        mx, my = X0[tr].mean(0), Y0[tr].mean(0)
        R = procrustes(X0[tr] - mx, Y0[tr] - my)
        Rs = procrustes(X0[tr] - mx, (Y0[tr] - my)[rng.permutation(len(tr))])
        for i in te:
            jobs.append(dict(word=ws[i], rot=(X0[i] - mx) @ R.T, shuf=(X0[i] - mx) @ Rs.T, own=Y0[i] - my))
    if max_words and len(jobs) > max_words:
        jobs = [jobs[i] for i in sorted(rng.choice(len(jobs), max_words, replace=False))]
    return ws, jobs


def score(dz, cand, w):
    j = cand.index(w)
    rel = dz[j] - np.delete(dz, j).mean()
    return float(rel), bool(np.argmax(dz) == j)


def run_direction(src, dst, S, receiver_fn, r, d_dim, k, max_words, seed):
    ws, jobs = plan(S, src, dst, k, max_words, seed)
    cand = ws
    base = receiver_fn(None, cand)
    rng = np.random.default_rng(seed + 7)
    res = {arm: dict(rel=[], top1=[]) for arm in ("rotation", "own", "shuffled", "random")}
    per = {}
    t0 = time.time()
    for n, j in enumerate(jobs):
        vecs = dict(rotation=j["rot"], own=j["own"], shuffled=j["shuf"], random=rng.normal(size=d_dim))
        for arm, v in vecs.items():
            d = r * v / (np.linalg.norm(v) + 1e-12)
            rel, top = score(receiver_fn(d, cand) - base, cand, j["word"])
            res[arm]["rel"].append(rel)
            res[arm]["top1"].append(top)
            if arm == "rotation":
                per[j["word"]] = rel
        if n % 10 == 0:
            print(f"   [{src}>{dst}] {n + 1}/{len(jobs)} {j['word']:12s} rot {res['rotation']['rel'][-1]:+.2f} "
                  f"own {res['own']['rel'][-1]:+.2f}  {(time.time() - t0) / (n + 1):.1f}s/word", flush=True)
    out = {arm: dict(rel=float(np.mean(v["rel"])), top1=float(np.mean(v["top1"]))) for arm, v in res.items()}
    out.update(n_candidates=len(cand), n_tested=len(jobs), fit_words=len(ws) - len(ws) // k,
               chance_top1=1 / len(cand), per_word=per)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--senses", default="runs/senses.npz")
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--concepts", default="runs/concepts.json")
    ap.add_argument("--dirs", default="L>A,V>A,L>V,A>V,A>L,V>L")
    ap.add_argument("--images", default=None)
    ap.add_argument("--audio", default=None)
    ap.add_argument("--n", type=int, default=16, help="receiver inputs per steering test")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-words", type=int, default=80)
    ap.add_argument("--out", default="results/steer.json")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(a.senses)
    S = {s: dict(words=[str(w) for w in d[f"words_{s}"]], V=d[f"V_{s}"]) for s in "LVA"}
    tokL = {w: int(t) for w, t in zip(S["L"]["words"], d["tok_L"])}
    meta = json.load(open(a.meta))
    con = json.load(open(a.concepts))
    dirs = [tuple(c for c in x.upper() if c in "LVA") for x in a.dirs.split(",")]   # "LA" or "L>A" (quote > in a shell)
    report = {}

    def sense_fn(sense, batches, ids_of):
        def f(add, cand):
            z = sense.logits(batches, add).mean(0)
            return np.array([z[ids_of[w]].mean() for w in cand])
        return f

    for dst in ("A", "V", "L"):
        todo = [(s, t) for s, t in dirs if t == dst]
        if not todo:
            continue
        if dst == "A":
            sense, proc = load_audio(meta["hearing"]["model"], device, meta["depth"])
            batches = audio_batches(proc, get_audio(a.n, a.audio, seed=1))
            r = sense.patch_norm(batches)
            fn = sense_fn(sense, batches, con["hearing_ids"])
        elif dst == "V":
            sense, proc = load_vision(meta["vision"]["model"], device, meta["depth"])
            batches = image_batches(proc, get_images(a.n, a.images, seed=1))
            r = sense.patch_norm(batches)
            fn = sense_fn(sense, batches, con["vision_ids"])
        else:
            from jlens import get_contexts, load_lm
            tok, lm = load_lm(meta["language"]["model"], device)
            q = QwenReceiver(lm, meta["language"]["layer"], device)
            ctx = get_contexts(tok, 8, 128, seed=1)
            r = q.state_norm(ctx)
            fn = lambda add, cand: q.word_logits(ctx, [tokL[w] for w in cand], add)  # noqa: E731
        print(f"[{NAMES[dst]}] receiver ready, push size r = {r:.2f}")
        for src, _ in todo:
            key = f"{NAMES[src]}->{NAMES[dst]}"
            print(f"== {key}")
            report[key] = run_direction(src, dst, S, fn, r, S[dst]["V"].shape[1], a.folds, a.max_words, 0)
            save_json(report, a.out)
        del fn
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\nDelta_rel of the held-out target (nats) and how often it rose most (top-1)")
    print(f"{'direction':22s} {'rotation':>14s} {'own vector':>14s} {'shuffled':>14s} {'random':>14s}  candidates")
    for key, r in report.items():
        cells = "".join(f"  {r[arm]['rel']:+6.2f} ({r[arm]['top1']:.2f})" for arm in ("rotation", "own", "shuffled", "random"))
        print(f"{key:22s}{cells}   {r['n_candidates']} (chance top-1 {r['chance_top1']:.3f}, map fitted on {r['fit_words']})")
    save_json(report, a.out)
    print(f"[saved] {a.out}")


if __name__ == "__main__":
    main()
