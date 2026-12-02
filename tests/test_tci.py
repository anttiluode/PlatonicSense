"""CPU checks for tci.py: the phase vocoder keeps pitch and scales length; the cross-context
machinery recovers a planted integration window (a moving average over W columns)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from tci import COL, DURS, cross_context, time_stretch, window_from_peaks


def test_stretch():
    t = np.arange(16000 * 2) / 16000
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    for f in (np.sqrt(3), 1 / np.sqrt(3)):
        y = time_stretch(x, f)
        mid = y[len(y) // 4: len(y) // 4 + 8192]
        peak = np.argmax(np.abs(np.fft.rfft(mid * np.hanning(len(mid))))) * 16000 / len(mid)
        print(f"stretch {f:.2f}: length x{len(y) / len(x):.2f}, pitch {peak:.0f} Hz")
        assert abs(len(y) / len(x) - f) < 0.05 and abs(peak - 440) < 10


def planted_window(W, rng):
    """Model whose response at column t is the mean of input features over the last W columns."""
    peaks = []
    for D in DURS:
        cols = int(round(D / COL))
        per_seq = max(1, int(10.0 // D))
        RA, RB, oA, oB = [], [], [], []
        for _ in range(int(np.ceil(60 / per_seq))):
            segs = [rng.normal(size=(cols, 16)) for _ in range(per_seq)]
            pa, pb = rng.permutation(per_seq), rng.permutation(per_seq)
            for order, R, on in ((pa, RA, oA), (pb, RB, oB)):
                x = np.concatenate([segs[i] for i in order])
                r = np.array([x[max(0, t - W + 1):t + 1].mean(0) for t in range(len(x))])
                R.append(r)
                pos = np.empty(per_seq, int)
                pos[order] = np.arange(per_seq) * cols
                on.append(pos)
        peaks.append(cross_context(RA, RB, oA, oB, cols + 10).max())
    return window_from_peaks(DURS, peaks)


if __name__ == "__main__":
    test_stretch()
    rng = np.random.default_rng(0)
    for W in (1, 3, 8):
        est = planted_window(W, rng)
        print(f"planted window {W * COL:.1f} s -> estimated {est:.2f} s")
        assert W * COL * 0.6 <= est <= W * COL * 2.5
    print("tci checks OK")
