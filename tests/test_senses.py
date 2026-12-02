"""CPU checks, no downloads.

1. Tiny random ViT and AST: the J-lens vector predicts the first-order logit change of
   adding a small delta to every patch at the chosen block (finite differences), and the
   steering hook touches only patch tokens.
2. Label matching: head nouns, traps and sound aliases.
3. A planted world for analyze.py: three "senses" that are different rotations of one
   shared latent (kind part + residue part) plus private noise. The analysis must find the
   shared geometry, beat the shuffled controls, and send words round the triangle.
4. steer.run_direction on linear stand-in receivers: own vector is the ceiling, rotation
   beats shuffled and random.
"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np
import torch

from common import head_words, match_concepts, SOUND_ALIASES, kind_of
from receivers import SenseModel


def tiny_models():
    from transformers import ViTConfig, ViTForImageClassification, ASTConfig, ASTForAudioClassification
    torch.manual_seed(0)
    vit = ViTForImageClassification(ViTConfig(hidden_size=32, num_hidden_layers=6, num_attention_heads=4,
                                              intermediate_size=64, image_size=32, patch_size=8, num_labels=7))
    ast = ASTForAudioClassification(ASTConfig(hidden_size=32, num_hidden_layers=6, num_attention_heads=4,
                                              intermediate_size=64, num_mel_bins=32, max_length=48, num_labels=7))
    return vit, ast


def test_jlens():
    vit, ast = tiny_models()
    for name, model, npre, batch in (
            ("vit", vit, 1, {"pixel_values": torch.randn(4, 3, 32, 32)}),
            ("ast", ast, 2, {"input_values": torch.randn(4, 48, 32)})):
        s = SenseModel(model.double(), npre, {i: str(i) for i in range(7)}, "cpu", depth=0.73)
        batches = [{k: v.double() for k, v in batch.items()}]
        V = s.jlens(batches, [0, 3, 5])
        base = s.logits(batches)
        delta = np.random.default_rng(1).normal(size=V.shape[1]) * 1e-4
        dz = (s.logits(batches, delta) - base).mean(0)[[0, 3, 5]]
        pred = V @ delta
        err = np.abs(dz - pred).max() / (np.abs(pred).max() + 1e-12)
        print(f"{name}: block {s.li}, J-lens first-order error {err:.2e}")
        assert err < 1e-3
        # hook adds to patches only: CLS/distillation positions untouched at the block output
        s._add = torch.ones(32, dtype=torch.float64)
        s._forward(batches[0]); h_add = s.h.clone()
        s._add = None
        s._forward(batches[0]); h0 = s.h.clone()
        diff = (h_add - h0).abs().sum(-1)[0]
        assert torch.all(diff[:npre] == 0) and torch.all(diff[npre:] > 0)


def test_matching():
    assert "cat" in head_words("tabby, tabby cat")
    assert "dog" not in head_words("hotdog, hot dog, red hot")
    assert "guitar" in head_words("acoustic guitar")
    assert "dog" in head_words("Bark", SOUND_ALIASES) and "bark" in head_words("Bark", SOUND_ALIASES)
    m = match_concepts({0: "Church bell", 1: "Bell", 2: "Meow", 3: "Cat"}, SOUND_ALIASES)
    assert set(m["bell"]) == {0, 1} and set(m["cat"]) == {2, 3}
    print("matching ok:", {k: v for k, v in m.items()})


def planted(seed=0, d_lat=24, noise=0.4):
    """Three senses = three random linear embeddings of one latent, with private noise."""
    rng = np.random.default_rng(seed)
    kinds = kind_of()
    pool = [w for w in kinds if kinds[w] in ("animal", "instrument", "vehicle", "nature", "household")][:120]
    kc = {k: rng.normal(size=d_lat) * 1.5 for k in sorted(set(kinds.values()))}
    lat = {w: kc[kinds[w]] + rng.normal(size=d_lat) for w in pool}
    S = {}
    have = {"L": pool, "V": pool[:90], "A": pool[30:]}     # L-V 90, L-A 90, V-A 60, triangle 60
    for s, dim in (("L", 64), ("V", 48), ("A", 40)):
        Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        E = Q[:, :d_lat] * 3.0
        S[s] = dict(words=have[s], V=np.array([E @ lat[w] + noise * rng.normal(size=dim) for w in have[s]]))
    return S


def test_analysis():
    import analyze
    S = planted()
    tri = analyze.triangle(S, kind_of())
    print("triangle:", {a: (round(tri[a]["top1"], 2), round(tri[a]["kind_ok"], 2)) for a in ("cycle", "cycle_shuffled")})
    assert tri["cycle"]["top1"] > 0.5 > tri["cycle_shuffled"]["top1"]
    ws, X, Y = analyze.shared(S, "V", "A")
    g = analyze.gram_test(X, Y, np.random.default_rng(0), 100)
    m = analyze.heldout_maps(X, Y)
    print("V-A:", g, {k: round(m[k]["top1"], 2) for k in ("procrustes", "shuffled")})
    assert g["gram"] > g["null99"] and m["procrustes"]["top1"] > m["shuffled"]["top1"]
    gr = analyze.grain(X, Y, [kind_of()[w] for w in ws])
    print("grain:", {k: gr[k] for k in ("kind_cos", "kind_cos_null", "residue_cos")})
    assert gr["kind_cos"] > gr["residue_cos"]


def test_steer():
    import steer
    S = planted(1, noise=0.2)
    W = {s: S[s]["V"] for s in S}

    def receiver(dst):
        idx = {w: i for i, w in enumerate(S[dst]["words"])}
        return lambda add, cand: np.zeros(len(cand)) if add is None else np.array([W[dst][idx[w]] @ add for w in cand])

    r = steer.run_direction("L", "A", S, receiver("A"), 1.0, W["A"].shape[1], 5, 40, 0)
    print({k: (round(r[k]["rel"], 2), round(r[k]["top1"], 2)) for k in ("rotation", "own", "shuffled", "random")})
    assert r["own"]["top1"] >= r["rotation"]["top1"] - 0.1 and r["rotation"]["top1"] > r["shuffled"]["top1"] + 0.3
    assert r["rotation"]["rel"] > r["random"]["rel"]


if __name__ == "__main__":
    test_matching(); test_jlens(); test_analysis(); test_steer(); print("ALL OK")
