"""CPU checks for gaptime.py (no downloads): layouts, cuts and spans on planted numbers, then one end-to-end run on
the tiny AST / tiny Qwen3 / word tokenizer of test_sequence.py.  python tests/test_gaptime.py"""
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

import gaptime as G
from test_sequence import WordTok, fake_clips, tiny_qwen


def test_pure():
    for g in G.GAPS:
        ia, ig, ib = G.gap_layout(g)
        assert ig == list(range(ia + 1, ib)) and len(ig) == g and 0 <= ia and ib < G.N_PLACE
    x = np.zeros(5 * G.SR, np.float32)
    x[G.SR:] = 0.5
    y = G.cut_after_onset(x, 1.0, np.random.default_rng(0))
    assert len(y) == len(x) and (y[G.SR:2 * G.SR] == 0.5).all() and np.abs(y[2 * G.SR + 10:]).max() < 1e-3
    Y = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 0]])
    assert np.isclose(G.span_share(np.array([1.0, -1.0, 0]), Y), 1.0)
    assert np.isclose(G.span_share(np.array([0, 0, 1.0]), Y), 0.0)


def test_main():
    from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification
    import receivers
    from receivers import SenseModel
    torch.manual_seed(1)
    ast = ASTForAudioClassification(ASTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                              intermediate_size=64, num_labels=10))
    receivers.load_audio = lambda name, dev, depth: (SenseModel(ast, 2, {i: str(i) for i in range(10)}, "cpu", 0.73),
                                                     ASTFeatureExtractor())
    tok, lm = WordTok(), tiny_qwen(layers=4)
    sys.modules["jlens"] = types.SimpleNamespace(load_lm=lambda name, dev: (tok, lm))
    G.get_esc_split = fake_clips
    tmp = tempfile.mkdtemp()
    open(f"{tmp}/jlens.py", "w").write("")
    json.dump(dict(language=dict(model="-"), hearing=dict(model="-"), depth=0.73), open(f"{tmp}/meta.json", "w"))
    out = f"{tmp}/gaptime.json"
    sys.argv = ["gaptime.py", "--meta", f"{tmp}/meta.json", "--projector", tmp, "--fit-per-class", "3",
                "--test-per-class", "2", "--ast-layer", "2", "--sweep", "0,2", "--gap-layer", "1", "--dur-layers", "1,3",
                "--perms", "2", "--batch", "8", "--out", out]
    G.main()
    rep = json.load(open(out))
    assert set(rep["A"]) == {"L0", "L2"} and set(rep["B"]) == {"silence", "empty"}
    assert set(rep["C"]) == {"L1", "L3"} and set(rep["C"]["L1"]["short or long"]) == {"duration", "energy", "cut"}
    assert set(rep["D"]["L3"]["span_share"]) == {"long-short", "lasted", "loud-quiet", "burst-steady", "happy-sad"}
    print("B:", {k: round(v["all"]["effect"], 4) for k, v in rep["B"].items()})


if __name__ == "__main__":
    test_pure()
    test_main()
    print("gaptime checks OK")
