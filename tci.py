"""Combo with Norman-Haignere, Keshishian et al., Nature Neuroscience 2025 ("Temporal integration in
human auditory cortex is predominantly yoked to absolute time"): their TCI paradigm, applied to
the hearing model and to what it sends into Qwen. (GPU, ~5 min)

The paper measures an integration window - the time within which sound can change a response -
by playing the same segments inside two different random contexts: a response that is the same
in both contexts at some lag has a window shorter than the segment. They found windows of
~80 ms (near primary cortex) to ~270 ms (non-primary), yoked to ABSOLUTE time: stretching or
compressing speech 3x (pitch kept) moved them by only ~5%. A speech-recognition network
(DeepSpeech2) instead moved from time-yoked to STRUCTURE-yoked windows with depth.

Here the same paradigm runs on the AudioSet AST, a transformer with GLOBAL attention (any
patch can see the whole 10 s), at every layer:

  material   loud excerpts of ESC-50 clips, segment durations 0.1-3.2 s on the AST's 100 ms
             patch-column grid; two random orders = two contexts
  response   each layer's patch states, averaged over frequency -> one 768-d vector per 100 ms
  window     smallest segment duration whose cross-context correlation (over segments, per unit,
             averaged over units) reaches 0.75 at some lag, interpolated in log duration
  yoking     the same on material time-stretched and time-compressed by sqrt(3) (pitch kept,
             phase vocoder): index = log(window_stretched / window_compressed) / log 3
             (0 = absolute time, 1 = sound structure)
  translated the lens block's states sent through the hearing -> language J-map and read as
             cosines with Qwen's concept words ("Qwen-word units"): does what crosses into
             language keep the hearing model's window?

    python tci.py                 (writes results/tci.json)
"""

import argparse
import json
import time

import numpy as np
import torch

from common import load_senses, procrustes, save_json

DURS = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
COL = 0.1                    # AST time stride: 10 frames of 10 ms
N_COLS = 101
SR = 16000


# ------------------------------------------------------------------ signal tools (CPU-tested)
def time_stretch(x, factor, n_fft=1024, hop=256):
    """Phase-vocoder time stretch keeping pitch. factor > 1 = longer (slower)."""
    if abs(factor - 1) < 1e-9:
        return x.astype(np.float32)
    xt = torch.as_tensor(x, dtype=torch.float32)
    win = torch.hann_window(n_fft)
    S = torch.stft(xt, n_fft, hop, window=win, return_complex=True)           # [F, T]
    steps = torch.arange(0, S.shape[1] - 1, 1 / factor)
    omega = 2 * np.pi * hop * torch.arange(S.shape[0]) / n_fft
    phase = torch.angle(S[:, 0])
    out = []
    for t in steps:
        i = int(t)
        a = float(t - i)
        mag = (1 - a) * S[:, i].abs() + a * S[:, i + 1].abs()
        out.append(torch.polar(mag, phase))
        d = torch.angle(S[:, i + 1]) - torch.angle(S[:, i]) - omega
        d = d - 2 * np.pi * torch.round(d / (2 * np.pi))
        phase = phase + omega + d
    y = torch.istft(torch.stack(out, 1), n_fft, hop, window=win)
    return y.numpy().astype(np.float32)


def loud_excerpts(clips, dur, n, rng, min_rms=0.01):
    """n excerpts of `dur` seconds from the loudest stretches of the clips."""
    L = int(round(dur * SR))
    out, tries = [], 0
    while len(out) < n and tries < n * 50:
        tries += 1
        x = clips[rng.integers(len(clips))]
        if len(x) <= L:
            continue
        s = int(rng.integers(0, len(x) - L))
        seg = x[s:s + L]
        if np.sqrt((seg ** 2).mean()) >= (min_rms if tries < n * 25 else 0):
            out.append(seg / (np.abs(seg).max() + 1e-9) * 0.5)
    if len(out) < n:
        raise RuntimeError(f"could not cut {n} excerpts of {dur} s from the material")
    return out


def sequence(segs, order, fade=80):
    """Concatenate segments in `order` with short raised-cosine fades at the joints."""
    w = np.ones(len(segs[0]), dtype=np.float32)
    r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))
    w[:fade], w[-fade:] = r, r[::-1]
    return np.concatenate([segs[i] * w for i in order])


def cross_context(RA, RB, onA, onB, max_lag):
    """RA, RB: [n_seq][cols, units] responses; onA/onB: [n_seq][segment -> onset column].
    Returns cc[lag] = mean over units of corr over segments of (A(s, lag), B(s, lag))."""
    cc = []
    for lag in range(max_lag):
        a, b = [], []
        for q in range(len(RA)):
            for s in range(len(onA[q])):
                ia, ib = onA[q][s] + lag, onB[q][s] + lag
                if ia < RA[q].shape[0] and ib < RB[q].shape[0]:
                    a.append(RA[q][ia])
                    b.append(RB[q][ib])
        if len(a) < 8:
            break
        A, B = np.array(a), np.array(b)
        A, B = A - A.mean(0), B - B.mean(0)
        den = np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0)) + 1e-12
        ok = den > 1e-9
        cc.append(float(((A * B).sum(0)[ok] / den[ok]).mean()))
    return np.array(cc)


def window_from_peaks(durs, peaks, thr=0.75):
    """Smallest duration whose peak cross-context correlation reaches thr (log-interpolated)."""
    for k, (d, p) in enumerate(zip(durs, peaks)):
        if p >= thr:
            if k == 0:
                return d
            d0, p0 = durs[k - 1], peaks[k - 1]
            f = (thr - p0) / (p - p0 + 1e-12)
            return float(np.exp(np.log(d0) + f * (np.log(d) - np.log(d0))))
    return float("inf")


# ------------------------------------------------------------------ AST responses
def ast_layers(ast, proc, waves, dev, n_freq=12):
    """[layer][wave] -> [cols, 768] patch states averaged over frequency."""
    from receivers import audio_batches
    out = None
    with torch.no_grad():
        for b in audio_batches(proc, waves, batch=4):
            hs = ast.model(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states
            if out is None:
                out = [[] for _ in hs]
            for li, h in enumerate(hs):
                p = h[:, ast.n_prefix:, :].float()
                p = p.reshape(p.shape[0], n_freq, -1, p.shape[-1]).mean(1)              # [B, cols, d]
                out[li] += [x.cpu().numpy() for x in p]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--senses", default="runs/senses.npz")
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--clips", type=int, default=400, help="ESC-50 clips used as material")
    ap.add_argument("--min-segments", type=int, default=60)
    ap.add_argument("--out", default="results/tci.json")
    a = ap.parse_args()
    from listen import get_esc
    from receivers import load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(a.meta, encoding="utf-8"))
    t0 = time.time()
    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])
    clips = [x for _, x in get_esc(max(1, a.clips // 50), seed=3)]
    order = np.random.default_rng(1).permutation(len(clips))
    streams = [np.concatenate([clips[i] for i in order[k:k + 4]]) for k in range(0, len(clips), 4)]
    print(f"[material] {len(clips)} ESC-50 clips joined into {len(streams)} streams of ~20 s")

    # Qwen-word units for the translated stream: hearing -> language J-map, all shared words
    S = load_senses(a.senses)
    iA = {w: i for i, w in enumerate(S["A"]["words"])}
    iL = {w: i for i, w in enumerate(S["L"]["words"])}
    ws = [w for w in S["A"]["words"] if w in iL]
    X, Y = S["A"]["V"][[iA[w] for w in ws]], S["L"]["V"][[iL[w] for w in ws]]
    R = procrustes(X - X.mean(0), Y - Y.mean(0))
    VL = S["L"]["V"] - S["L"]["V"].mean(0)
    VLn = VL / np.linalg.norm(VL, axis=1, keepdims=True)
    lens = ast.li + 1                                   # hidden_states[0] = embeddings

    rep = dict(durations=DURS, threshold=0.75, conditions={})
    for cond, factor in (("natural", 1.0), ("stretched", np.sqrt(3)), ("compressed", 1 / np.sqrt(3))):
        rng = np.random.default_rng(0)
        mat = [time_stretch(x, factor) for x in streams]
        peaks = {}                                     # unit set -> [peak per duration]
        curves = {}
        for D in DURS:
            per_seq = max(1, int(10.0 // D))
            n_seq = int(np.ceil(a.min_segments / per_seq))
            WA, WB, onA, onB = [], [], [], []
            for _ in range(n_seq):
                segs = loud_excerpts(mat, D, per_seq, rng)
                pa, pb = rng.permutation(per_seq), rng.permutation(per_seq)
                WA.append(sequence(segs, pa))
                WB.append(sequence(segs, pb))
                cols = int(round(D / COL))
                posA = np.empty(per_seq, int)
                posB = np.empty(per_seq, int)
                posA[pa] = np.arange(per_seq) * cols
                posB[pb] = np.arange(per_seq) * cols
                onA.append(posA)
                onB.append(posB)
            LA, LB = ast_layers(ast, proc, WA, dev), ast_layers(ast, proc, WB, dev)
            max_lag = int(round(D / COL)) + 10
            for li in range(len(LA)):
                cc = cross_context(LA[li], LB[li], onA, onB, max_lag)
                peaks.setdefault(f"layer {li}", []).append(float(cc.max()) if len(cc) else 0.0)
                curves.setdefault(f"layer {li}", {})[str(D)] = cc.tolist()
            # translated: lens-block states -> Qwen word cosines
            TA = [((h - h.mean(0)) @ R.T) @ VLn.T for h in LA[lens]]
            TB = [((h - h.mean(0)) @ R.T) @ VLn.T for h in LB[lens]]
            cc = cross_context(TA, TB, onA, onB, max_lag)
            peaks.setdefault("translated (Qwen-word units)", []).append(float(cc.max()) if len(cc) else 0.0)
            curves.setdefault("translated (Qwen-word units)", {})[str(D)] = cc.tolist()
        wins = {k: window_from_peaks(DURS, v) for k, v in peaks.items()}
        rep["conditions"][cond] = dict(factor=float(factor), peaks=peaks, windows=wins, curves=curves)
        print(f"[{cond}] {time.time() - t0:.0f}s")

    print(f"\nintegration window (s) per AST layer: smallest segment with cross-context r >= 0.75 "
          f"(lens block = layer {lens})")
    print(f"{'':30s} {'natural':>9s} {'stretched':>10s} {'compressed':>11s} {'yoking':>8s}")
    rep["yoking"] = {}
    for k in rep["conditions"]["natural"]["windows"]:
        w = [rep["conditions"][c]["windows"][k] for c in ("natural", "stretched", "compressed")]
        y = float(np.log(w[1] / w[2]) / np.log(3)) if all(np.isfinite(w[1:])) else None
        rep["yoking"][k] = y
        f = lambda v: f"{v:.2f}" if np.isfinite(v) else ">3.2"  # noqa: E731
        print(f"{k:30s} {f(w[0]):>9s} {f(w[1]):>10s} {f(w[2]):>11s} {('%+.2f' % y) if y is not None else '-':>8s}")
    print("yoking: 0 = absolute time (auditory cortex), 1 = sound structure (late DeepSpeech2 layers)")
    save_json(rep, a.out)
    print(f"[saved] {a.out}")


if __name__ == "__main__":
    main()
