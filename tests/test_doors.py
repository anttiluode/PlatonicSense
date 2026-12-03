"""CPU checks for doors.py (no downloads): swap index and anchored bridges on planted numbers, the embedding patcher
and the late swap on a tiny Qwen3, then one end-to-end run with a stand-in J-lens.  python tests/test_doors.py"""
import json
import os
import sys
import tempfile
import types
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")
import numpy as np
import torch

import doors as D
from test_sequence import WordTok, fake_clips, tiny_qwen


class Tok(WordTok):
    def decode(self, ids):
        inv = {v: k for k, v in self.v.items()}
        return "".join(inv.get(i, "") for i in ids)

    def __len__(self):
        return len(self.v)


def test_pure():
    assert D.swap_index(2.0, -2.0) == -1 and D.swap_index(2.0, 2.0) == 1 and np.isnan(D.swap_index(0.0, 1.0))
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(10, 6)), rng.normal(size=(10, 4))
    xe, ye = rng.normal(size=6) * 5, rng.normal(size=4) * 5
    b = D.anchored(X, Y, xe, ye)
    bs = D.anchored(X, Y, xe, ye, np.random.default_rng(1))
    assert np.allclose(b.Y[-1], ye) and np.allclose(bs.Y[-1], ye)          # the anchor survives shuffling
    assert np.linalg.norm(b(xe) - ye) < np.linalg.norm(Bridge0(X, Y)(xe) - ye)


def Bridge0(X, Y):
    from sequence import Bridge
    return Bridge(X, Y)


def test_patchers():
    lm = tiny_qwen()
    P = D.PosPatcher(lm.model.embed_tokens)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        l0 = lm(ids).logits
        P.T, P.pos = lm.model.embed_tokens.weight[[9]][None].clone(), [2]
        l1 = lm(ids).logits
        P.T = None
        l2 = lm(torch.tensor([[1, 2, 9, 4, 5]])).logits
    assert torch.allclose(l1, l2, atol=1e-5) and not torch.allclose(l0, l1)    # patching the embedding = swapping the token


def test_main():
    from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification
    import receivers
    from receivers import SenseModel
    torch.manual_seed(1)
    ast = ASTForAudioClassification(ASTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                              intermediate_size=64, num_labels=10))
    receivers.load_audio = lambda name, dev, depth: (SenseModel(ast, 2, {i: str(i) for i in range(10)}, "cpu", 0.73),
                                                     ASTFeatureExtractor())
    tok, lm = Tok(), tiny_qwen(layers=6)
    for w in ["silence", "cow", "moo"]:
        tok.encode(" " + w)
    d = lm.config.hidden_size
    sys.modules["jlens"] = types.SimpleNamespace(
        load_lm=lambda name, dev: (tok, lm),
        Taps=lambda model, l: types.SimpleNamespace(remove=lambda: None),
        compute_J=lambda *x, **k: torch.eye(d),
        effective_readout=lambda model, ids: model.lm_head.weight.detach().float()[ids],
        get_contexts=lambda *x, **k: None)
    D.get_esc_split = fake_clips
    tmp = tempfile.mkdtemp()
    open(f"{tmp}/jlens.py", "w").write("")
    json.dump(dict(language=dict(model="-"), hearing=dict(model="-"), depth=0.73), open(f"{tmp}/meta.json", "w"))
    out = f"{tmp}/doors.json"
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        sys.argv = ["doors.py", "--meta", f"{tmp}/meta.json", "--projector", tmp, "--fit-per-class", "3",
                    "--test-per-class", "2", "--ast-layer", "2", "--read-layers", "2,3", "--perms", "2",
                    "--d-shuffles", "1", "--batch", "8", "--out", out]
        D.main()
    finally:
        os.chdir(cwd)
    rep = json.load(open(out))
    assert set(rep["A"]["median_swap_index"]) == {"L0", "L2", "L4"}
    assert set(rep["B"]) == {"embedding", "L0"}
    assert set(rep["C"]) == {"close or far", "long time passed"} and len(rep["C"]["close or far"]) == 3
    assert set(rep["D"]["L0"]) >= {"sound", "shuffled 0", "oracle"} and "L3 last" in rep["D"]["words written in"]
    print("swap:", {k: round(v, 2) for k, v in rep["A"]["median_swap_index"].items()})


if __name__ == "__main__":
    test_pure()
    test_patchers()
    test_main()
    print("doors checks OK")
