"""CPU checks for listen.py's pure parts on a planted world (no models, no downloads).

Hearing STATES are a different linear image of the same latent than hearing J-VECTORS.
  * state-fit (fitted on other classes' state centroids) must name held-out classes;
  * state-J (the J-space map applied to states) must fail here, because states and J-vectors
    are deliberately in different geometries - the failure listen.py is built to detect;
  * when states ARE in the J-geometry, state-J must work too.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from listen import Map, j_map, rank_best, state_map, summarise


def world(same_geometry, seed=0):
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(80)]
    lat = rng.normal(size=(80, 16))
    EA, EL, ES = rng.normal(size=(48, 16)), rng.normal(size=(64, 16)), rng.normal(size=(48, 16))
    S = {"A": dict(words=words, V=lat @ EA.T + 0.1 * rng.normal(size=(80, 48))),
         "L": dict(words=words, V=lat @ EL.T + 0.1 * rng.normal(size=(80, 64)))}
    classes = words[:30]
    E = EA if same_geometry else ES
    cents = {c: lat[i] @ E.T for i, c in enumerate(classes)}
    clips = [(c, cents[c] + 0.3 * rng.normal(size=48)) for c in classes for _ in range(3)]
    return S, classes, cents, clips


def run(same_geometry):
    S, classes, cents, clips = world(same_geometry)
    iL = {w: i for i, w in enumerate(S["L"]["words"])}
    VL = S["L"]["V"]
    mu = VL.mean(0)
    VLn = (VL - mu) / np.linalg.norm(VL - mu, axis=1, keepdims=True)
    LV = {c: (c, VL[iL[c]]) for c in classes}
    H = np.array([x for _, x in clips])
    dH = H - H.mean(0)
    out = {}
    for route in ("state-J", "state-fit"):
        ranks = []
        for i, (c, _) in enumerate(clips):
            if route == "state-J":
                M, _ = j_map(S, {c})
                v = M.disp(dH[i])
            else:
                M, _ = state_map({k: cents[k] - H.mean(0) for k in classes}, LV, classes, c, {c})
                v = M.point(dH[i])
            ranks.append(rank_best(VLn @ (v / np.linalg.norm(v)), iL, [c]))
        out[route] = summarise(ranks)
    return out


if __name__ == "__main__":
    assert rank_best(np.array([0.1, 0.9, 0.5]), {"a": 0, "b": 1, "c": 2}, ["c", "a"]) == 1
    diff, same = run(False), run(True)
    print("states in a different geometry:", {k: (v["median_rank"], v["top10"]) for k, v in diff.items()})
    print("states in the J-geometry:      ", {k: (v["median_rank"], v["top10"]) for k, v in same.items()})
    assert diff["state-fit"]["top10"] > 0.8 and diff["state-J"]["top10"] < 0.4
    assert same["state-J"]["top10"] > 0.8
    print("listen checks OK")
