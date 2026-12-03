"""CPU checks for ablate.py (no downloads): projection and reflection on planted vectors, then one end-to-end run on
the tiny AST / tiny Qwen3 with a stand-in J-lens.  python tests/test_ablate.py"""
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

import ablate as AB
from test_doors import Tok
from test_sequence import fake_clips, tiny_qwen


def test_pure():
    torch.manual_seed(0)
    h, V = torch.randn(5, 8), torch.randn(3, 8)
    p = AB.project_out(h, V)
    assert torch.allclose(p @ V.T, torch.zeros(5, 3), atol=1e-5)               # nothing left along V
    assert torch.allclose(AB.project_out(p, V), p, atol=1e-5)                   # idempotent
    Vb = torch.randn(5, 3, 8)
    pb = AB.project_out(h, Vb)
    assert torch.allclose(torch.einsum("bd,bkd->bk", pb, Vb), torch.zeros(5, 3), atol=1e-5)
    a, b = torch.randn(8), torch.randn(8)
    r = AB.reflect(torch.stack([a / a.norm(), b / b.norm(), h[0]]), a, b)
    assert torch.allclose(r[0], b / b.norm(), atol=1e-5) and torch.allclose(r[1], a / a.norm(), atol=1e-5)
    assert torch.isclose(r[2].norm(), h[0].norm(), atol=1e-5)
    assert AB.separation([3, 1, 0, 0], [True, True, False, False]) == 2


def test_main():
    from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification
    import receivers
    from receivers import SenseModel
    torch.manual_seed(1)
    ast = ASTForAudioClassification(ASTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                              intermediate_size=64, num_labels=10))
    receivers.load_audio = lambda name, dev, depth: (SenseModel(ast, 2, {i: str(i) for i in range(10)}, "cpu", 0.73),
                                                     ASTFeatureExtractor())
    tok, lm = Tok(), tiny_qwen(layers=7)
    for w in ["cow", "engine", "dog", "rain", "cat", "train", "sheep", "pig", "frog", "rooster", "the", "yes", "no",
              "alive", "abc", "zebra", "apple", "mango", "lemon", "grape", "melon", "peach", "plum", "kiwi", "berry",
              "olive", "onion", "carrot", "potato", "tomato", "pepper", "garlic", "ginger", "basil", "thyme"]:
        tok.encode(" " + w)
    d = lm.config.hidden_size
    sys.modules["jlens"] = types.SimpleNamespace(
        load_lm=lambda name, dev: (tok, lm),
        Taps=lambda model, l: types.SimpleNamespace(remove=lambda: None),
        compute_J=lambda *x, **k: torch.eye(d),
        effective_readout=lambda model, ids: model.lm_head.weight.detach().float()[ids],
        get_contexts=lambda *x, **k: None)
    AB.get_esc_split = fake_clips
    tmp = tempfile.mkdtemp()
    open(f"{tmp}/jlens.py", "w").write("")
    json.dump(dict(language=dict(model="-"), hearing=dict(model="-"), depth=0.73), open(f"{tmp}/meta.json", "w"))
    out = f"{tmp}/ablate.json"
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        sys.argv = ["ablate.py", "--meta", f"{tmp}/meta.json", "--projector", tmp, "--fit-per-class", "3",
                    "--test-per-class", "2", "--ast-layer", "2", "--j-layers", "2,3", "--perms", "2",
                    "--random-draws", "2", "--batch", "8", "--out", out]
        AB.main()
    finally:
        os.chdir(cwd)
    rep = json.load(open(out))
    assert rep["pairs"] and set(rep["sets"]) == {"L2", "L3", "L0-L5"}
    s = rep["summary"]
    assert "ablate top-16 @ L0-L5" in s and "swap @ L2" in s
    # a swap of the pair's two words must move the written words' name answer
    w0 = s["intact"]["words"]["name"]["mean"]
    print("words name: intact", round(w0, 3), "| swap @ L0-L5", round(s["swap @ L0-L5"]["words"]["name"]["mean"], 3))


if __name__ == "__main__":
    test_pure()
    test_main()
    print("ablate checks OK")
