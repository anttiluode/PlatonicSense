"""PlatonicStream - a sound as a trajectory through Qwen's space, not one averaged vector. (GPU)

Sol, after the auditory-cortex paper (Norman-Haignere, Keshishian et al., Nat. Neurosci. 2025):
"The vector is a moment. The trajectory is the experience. The context is what holds it
together."  listen.py averaged a whole clip's patches into one vector; this walks along it.

  windows   every --hop seconds, the hearing model hears ONLY the last W seconds (the rest of its
            10.24 s input is silence, so its global attention cannot reach past the window), at
            three scales W = 0.3, 0.5, 1.0 s - the paper's 80 : 130 : 272 ms ladder (1 : 1.6 : 3.4)
            scaled up to the AST's 100 ms patch columns
  cross     each window's state (mean over its patches at the lens block) -> Qwen, by a map per
            scale z_tau(t) = R_tau h_tau(t), fitted on windows of the other ESC-50 classes
            (state-fit; --route state-J uses the J-space map instead)
  context   C(t) = lam C(t - hop) + (1 - lam) mean_tau z_tau(t): a slow workspace in Qwen's space
  readout   at every step: Qwen's nearest words for each scale and for C, beside what the AST's
            own classifier says about the same window
  speech    Qwen gets the trajectory as K placeholder tokens, one moment per token (added at the
            lens layer), then "The sound I just heard was". Plain pushed text came out nearly the
            same for every sound (what every push shares dominates), so speech is CONTRASTIVE:
            logits = l(nothing) + gamma (l(this sound) - l(the average ESC-50 sound)), several
            seeds. Arms: in order, shuffled order, the whole-clip mean at every placeholder.

    python stream.py --sound .\\whyworry.wav
    python stream.py --esc church_bells         (an ESC-50 clip; its class is left out of the maps)
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from common import DEFAULT_PROJECTOR, add_projector_to_path, load_senses, save_json
from listen import ESC_WORDS, Map, get_esc, stems

SR = 16000


def window_states(ast, proc, wins, W, batch=8):
    """States for audio windows, each alone at the start of a silent 10.24 s input."""
    from receivers import audio_batches
    T = int(10.24 * SR)
    padded = [np.concatenate([w, np.zeros(T - len(w), np.float32)]) for w in wins]
    cols = [max(1, int(np.ceil(len(w) / SR / 0.1))) for w in wins]       # patch columns the audio covers
    H, Z = [], []
    with torch.no_grad():
        for k, b in enumerate(audio_batches(proc, padded, batch=batch)):
            z = ast._forward(b)
            h = ast.h[:, ast.n_prefix:, :].float()
            h = h.reshape(h.shape[0], 12, -1, h.shape[-1]).mean(1)              # [B, cols, d]
            for j in range(h.shape[0]):
                H.append(h[j, :cols[k * batch + j]].mean(0).cpu().numpy()[None])
            Z.append(z.cpu().numpy())
    ast.h = None
    return np.concatenate(H).astype(np.float64), np.concatenate(Z)


def loud_window(x, W, rng):
    L = int(W * SR)
    if len(x) <= L:
        return np.concatenate([x, np.zeros(L - len(x), np.float32)])
    best, br = None, -1
    for _ in range(6):
        s = int(rng.integers(0, len(x) - L))
        r = float((x[s:s + L] ** 2).mean())
        if r > br:
            best, br = x[s:s + L], r
    return best


class PositionAdder:  # kept for tests; speech now uses receivers.PromptAdder
    """Adds A[t] at position t of the prompt (prefill only) at one Qwen layer."""

    def __init__(self, model, li):
        self.A = None
        model.model.layers[li].register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        if self.A is not None and h.shape[1] == self.A.shape[0]:
            h = h + self.A.to(h.dtype)[None]
        return (h,) + tuple(out[1:]) if is_tuple else h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sound")
    src.add_argument("--esc", help="an ESC-50 class name, e.g. church_bells, dog, rain")
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--run", default=None)
    ap.add_argument("--senses", default="runs/senses.npz")
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--scales", default="0.3,0.5,1.0")
    ap.add_argument("--hop", type=float, default=0.1)
    ap.add_argument("--route", default="state-fit", choices=["state-fit", "state-J"])
    ap.add_argument("--lam", type=float, default=0.8, help="context persistence per hop")
    ap.add_argument("--k", type=int, default=8, help="moments given to Qwen as placeholder tokens")
    ap.add_argument("--scale", type=float, default=1.0, help="push per placeholder, x Qwen's median norm")
    ap.add_argument("--per-class", type=int, default=4, help="ESC-50 clips per class for fitting the maps")
    ap.add_argument("--gamma", type=float, default=1.5, help="contrastive speech strength")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    from jlens import effective_readout, get_contexts, load_lm
    from receivers import load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = a.run or os.path.join(a.projector, "runs", "qwen17")
    meta = json.load(open(a.meta, encoding="utf-8"))
    S = load_senses(a.senses)
    scales = [float(s) for s in a.scales.split(",")]
    t0 = time.time()

    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])
    esc = get_esc(a.per_class)
    if a.esc:
        cand = [x for c, x in esc if c == a.esc]
        if not cand:
            raise SystemExit(f"no ESC-50 class '{a.esc}'; classes: {sorted(set(c for c, _ in esc))}")
        x, name, held = cand[0], a.esc, a.esc
        esc = [(c, w) for c, w in esc if not (c == a.esc and w is cand[0])]
    else:
        import soundfile as sf
        from scipy.signal import resample_poly
        x, sr = sf.read(a.sound, dtype="float32")
        x = x.mean(1) if x.ndim > 1 else x
        if sr != SR:
            g = np.gcd(int(sr), SR)
            x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
        name, held = os.path.splitext(os.path.basename(a.sound))[0], None
    print(f"[input] {name}: {len(x) / SR:.2f} s")

    # ---- Qwen side: words and their J-vectors
    tok, lm = load_lm(meta["language"]["model"], dev)
    J = torch.as_tensor(np.load(os.path.join(run, "jspace.npz"))["J"]).float()

    def one_token(w):
        t = tok.encode(" " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    names = {c: next((w for w in ESC_WORDS.get(c, []) if one_token(w)), None) for c in set(c for c, _ in esc)}
    hold = set().union(*[stems(w) for w in ESC_WORDS.get(held, [])]) if held else set()
    words = list(S["L"]["words"]) + sorted({w for ws in ESC_WORDS.values() for w in ws if one_token(w)}
                                           - set(S["L"]["words"]))
    VL = (effective_readout(lm, [one_token(w) for w in words]) @ J).numpy().astype(np.float64)
    iW = {w: i for i, w in enumerate(words)}
    VLc = VL - VL.mean(0)
    VLn = VLc / np.linalg.norm(VLc, axis=1, keepdims=True)

    def nearest(v, k=3):
        s = VLn @ (v / (np.linalg.norm(v) + 1e-12))
        return [words[i] for i in np.argsort(-s)[:k]]

    # ---- one map per scale
    rng = np.random.default_rng(0)
    maps, mus, ref = {}, {}, {}
    if a.route == "state-J":
        iA = {w: i for i, w in enumerate(S["A"]["words"])}
        ws = [w for w in S["A"]["words"] if w in iW and w not in hold]
        MJ = Map(S["A"]["V"][[iA[w] for w in ws]], VL[[iW[w] for w in ws]])
    for W in scales:
        Hs, _ = window_states(ast, proc, [loud_window(w, W, rng) for _, w in esc for _ in range(2)], W)
        cls = [c for c, _ in esc for _ in range(2)]
        mus[W], ref[W] = Hs.mean(0), Hs
        if a.route == "state-fit":
            tr = [c for c in sorted(set(cls)) if names.get(c) and c != held and names[c] not in hold]
            cents = np.array([Hs[[i for i, k in enumerate(cls) if k == c]].mean(0) for c in tr])
            maps[W] = Map(cents, VL[[iW[names[c]] for c in tr]])
        else:
            maps[W] = MJ
    print(f"[maps] {a.route}, scales {scales} ({time.time() - t0:.0f}s)")

    # ---- the stream
    # start once the shortest window is full; longer windows are shorter until there is enough sound
    times = np.arange(min(scales), len(x) / SR + 1e-9, a.hop)
    if len(times) == 0:
        times = np.array([len(x) / SR])
    Z = {}
    for W in scales:
        wins = [x[max(0, int((t - W) * SR)):int(t * SR)] for t in times]
        H, logits = window_states(ast, proc, wins, W)
        Z[W] = np.array([maps[W].point(h) if a.route == "state-fit" else maps[W].disp(h - mus[W]) for h in H])
        if W == scales[len(scales) // 2]:
            ast_top = [ast.labels[int(np.argmax(z))] for z in logits]
    U = np.mean([Z[W] / np.linalg.norm(Z[W], axis=1, keepdims=True) for W in scales], 0)
    C, ctx = np.zeros(U.shape[1]), []
    for u in U:
        C = a.lam * C + (1 - a.lam) * u
        ctx.append(C.copy())
    print(f"\n[stream] {len(times)} moments every {a.hop} s; NEAREST QWEN WORD-VECTORS (a numpy geometry check - "
          "Qwen is not run here) per scale and for the slow context (kept outside Qwen),"
          f" and the AST's own top label (window {scales[len(scales) // 2]} s)")
    head = "  t(s) " + "".join(f" | {f'{W} s':26s}" for W in scales) + f" | {'context':26s} | AST says"
    print(head)
    rows = []
    for j, t in enumerate(times):
        cells = [", ".join(nearest(Z[W][j])) for W in scales]
        cw = ", ".join(nearest(ctx[j]))
        rows.append(dict(t=float(t), scales={str(W): nearest(Z[W][j]) for W in scales}, context=nearest(ctx[j]),
                         ast=ast_top[j]))
        print(f"  {t:4.1f} " + "".join(f" | {c[:26]:26s}" for c in cells) + f" | {cw[:26]:26s} | {ast_top[j]}")
    if held:
        tg = [w for w in ESC_WORDS[held] if w in iW]
        rank = lambda v: min(int(((VLn @ (v / np.linalg.norm(v))) > (VLn[iW[w]] @ (v / np.linalg.norm(v)))).sum())  # noqa: E731
                             for w in tg)
        emerge = [rank(c) for c in ctx]
        print(f"\n   rank of '{held}' ({'/'.join(tg)}) in the context over time: " + " ".join(map(str, emerge)))
    else:
        emerge = None

    # ---- Qwen hears the trajectory as K moments
    from receivers import PromptAdder, QwenReceiver, contrastive_generate
    q = QwenReceiver(lm, meta["language"]["layer"], dev)
    rq = q.state_norm(get_contexts(tok, 2, 128, seed=1))
    adder = PromptAdder(lm, meta["language"]["layer"])
    ph = tok.encode(" .", add_special_tokens=False)[0]
    pre = tok.encode("Listen:", add_special_tokens=False)
    post = tok.encode("\nThe sound I just heard was", add_special_tokens=False)
    K = min(a.k, len(times))
    pick = np.linspace(0, len(times) - 1, K).round().astype(int)
    moments = U[pick]
    ids = torch.tensor([pre + [ph] * K + post], device=dev)
    # the average sound: ESC-50 windows through the same maps, unit vectors averaged over windows and scales
    hub = np.mean([(lambda Zt: (Zt / np.linalg.norm(Zt, axis=1, keepdims=True)).mean(0))(
        np.array([maps[W].point(h) if a.route == "state-fit" else maps[W].disp(h - mus[W]) for h in ref[W]]))
        for W in scales], 0)

    def place(M):
        if M is None:
            return None
        A = np.zeros((len(pre) + K, VL.shape[1]))
        A[len(pre):] = rq * a.scale * M / np.linalg.norm(M, axis=1, keepdims=True)
        return torch.as_tensor(A, dtype=torch.float32, device=dev)

    ref_A = place(np.repeat(hub[None], K, 0))
    cs = (moments / np.linalg.norm(moments, axis=1, keepdims=True)) @ (hub / np.linalg.norm(hub))
    print(f"\n[shared part] cosine of each moment with the average ESC-50 sound: {np.round(cs, 2).tolist()}")
    arms = {"in order": moments, "shuffled order": moments[np.random.default_rng(1).permutation(K)],
            "whole-clip mean": np.repeat(U.mean(0, keepdims=True), K, 0)}
    print(f"\n[speech] {K} moments as placeholder tokens, push {a.scale} x {rq:.0f}")
    print("   plain push, seed 0 (what every push shares dominates; this is the version that copied itself):")
    speech = {"nothing": contrastive_generate(lm, adder, tok, ids, None, None)}
    speech["plain, in order"] = contrastive_generate(lm, adder, tok, ids, place(moments), None, gamma=1.0)
    print(f"      nothing         : {speech['nothing']}")
    print(f"      plain, in order : {speech['plain, in order']}")
    print(f"   contrastive: l(nothing) + {a.gamma} * (l(this sound) - l(the average sound)), seeds 0-{a.seeds - 1}:")
    for k2, M in arms.items():
        speech[k2] = [contrastive_generate(lm, adder, tok, ids, place(M), ref_A, a.gamma, seed=sd)
                      for sd in range(a.seeds)]
        for sd, txt in enumerate(speech[k2]):
            print(f"      {k2 if sd == 0 else '':16s} [{sd}] {txt}")
    out = a.out or f"results/stream_{name}.json"
    save_json(dict(input=name, route=a.route, scales=scales, hop=a.hop, rows=rows, emergence=emerge,
                   speech=speech), out)
    print(f"\n[saved] {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
