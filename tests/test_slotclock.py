"""CPU checks for slotclock.py (no downloads): windows, cuts and the 2 x 2 effects on planted numbers, then one
end-to-end run on the tiny AST / tiny Qwen3 / word tokenizer of test_sequence.py.  python tests/test_slotclock.py"""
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

import slotclock as SC
from test_sequence import WordTok, fake_clips, tiny_qwen


def test_pure():
    cols = np.arange(12, dtype=float)[None, :, None].repeat(2, 2)            # column t holds t
    w = SC.windows(cols, 3, 4)
    assert np.allclose(w[0, :, 0], [1.5, 5.5, 9.5])
    x = np.ones(SC.SR * 2, np.float32)
    y = SC.cut_at(x, 100, 0.8, np.random.default_rng(0))
    assert len(y) == 3 * SC.SR and (y[:int(0.8 * SC.SR)] == 1).all() and np.abs(y[int(0.8 * SC.SR):]).max() < 1e-3
    # a margin that only follows duration, then one that only follows density
    D0, D1 = SC.B_DUR
    N0, N1 = SC.B_N
    m = {(D0, N0): np.array([2.0]), (D0, N1): np.array([2.0]), (D1, N0): np.array([0.0]), (D1, N1): np.array([0.0])}
    dur, den, inter = SC.main_effects(m)
    assert dur[0] == 2 and den[0] == 0 and inter[0] == 0
    m = {(D0, N0): np.array([1.0]), (D0, N1): np.array([0.0]), (D1, N0): np.array([1.0]), (D1, N1): np.array([0.0])}
    dur, den, _ = SC.main_effects(m)
    assert dur[0] == 0 and den[0] == 1
    assert np.isclose(SC.mean_cos(np.array([[1.0, 0], [0, 1]]), np.array([1.0, 0])), 0.5)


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
    SC.get_esc_split = fake_clips
    tmp = tempfile.mkdtemp()
    open(f"{tmp}/jlens.py", "w").write("")
    json.dump(dict(language=dict(model="-"), hearing=dict(model="-"), depth=0.73), open(f"{tmp}/meta.json", "w"))
    out = f"{tmp}/slotclock.json"
    sys.argv = ["slotclock.py", "--meta", f"{tmp}/meta.json", "--projector", tmp, "--fit-per-class", "3",
                "--test-per-class", "3", "--ast-layer", "2", "--qwen-layer", "1", "--entry-layers", "0,1",
                "--perms", "2", "--max-dur", "5", "--batch", "8", "--out", out]
    SC.main()
    rep = json.load(open(out))
    assert len(rep["A"]) == 3 * 2 and set(rep["B"]) == {"short or long", "quiet or loud"}
    assert set(rep["C"]) == {"L0", "L1"} and set(rep["D"]) >= {"duration", "loudness"}
    assert rep["silence"]
    print("A keys:", sorted(rep["A"])[:3], "| C:", {k: round(v["all"]["oracle_median"], 3) for k, v in rep["C"].items()})


if __name__ == "__main__":
    test_pure()
    test_main()
    print("slotclock checks OK")
