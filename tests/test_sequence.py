"""CPU checks for sequence.py (no downloads): the pure parts on planted data, the slot patcher on a tiny
random Qwen3, and one end-to-end run of main() on a tiny AST, a tiny Qwen3, a word-level tokenizer and
synthetic clips.  python tests/test_sequence.py"""
import json
import os
import re
import sys
import tempfile
import types
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")
import numpy as np
import torch

import sequence as S


def test_columns():
    B, d, F, T = 2, 3, 4, 7
    C = torch.zeros(B, d, F, T)
    C += torch.arange(T).float()                    # every cell holds its time index
    C[:, :, 2] += 100                               # one frequency row differs: must average out evenly
    h = C.flatten(2).transpose(1, 2)                # ASTPatchEmbeddings' order: frequency-major
    cols = S.column_states(h, F, T)
    assert torch.allclose(cols[0, :, 0], torch.arange(T).float() + 25)
    sl = S.slice_states(cols, 3, 2)
    assert torch.allclose(sl[0, :, 0], torch.tensor([0.5, 2.5, 4.5]) + 25)


def test_cut_and_onset():
    sr, w = S.SR, int(S.SLICE * S.SR)
    x = np.zeros(10 * w, np.float32)
    x[2 * w:9 * w] = 0.5 * np.sin(np.arange(7 * w) * 0.1)           # sounds in slices 2..8
    on, ok = S.onset_ok(x)
    assert on == 2 and ok
    on2, ok2 = S.onset_ok(np.concatenate([x[:5 * w], np.zeros(5 * w, np.float32)]))
    assert on2 == 2 and not ok2                                       # only 3 sounding slices
    y = S.hard_cut(x, on, 3, np.random.default_rng(0))
    r = S.slice_rms(y, S.N_SLOTS)
    assert len(y) == S.N_SLOTS * w and (r[:3] > 0.3).all() and (r[3:] < 1e-3).all()


def test_order_and_slopes():
    # Qwen reads order: first prefers the first slot, last the second; plus a primacy bias of +0.5
    e_first, e_last = np.array([2.0 + 0.5]), np.array([-2.0 + 0.5])
    read, sal = S.order_parts(e_first, e_last)
    assert np.isclose(read[0], 2.0) and np.isclose(sal[0], 0.5)
    M = np.array([[3.0, 2.0, 1.0], [0.0, 0.0, 0.0]])
    assert np.allclose(S.slopes([1, 2, 3], M), [-1.0, 0.0])


def test_bridge_gain():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(40, 6))
    X = Z @ rng.normal(size=(6, 30)) + 1.5 * rng.normal(size=(40, 30))
    Y = Z @ rng.normal(size=(6, 50))
    b = S.Bridge(X, Y)
    g = b.loo_gain()
    assert g > 1.2, g                                                 # ridge shrinks held-out predictions
    h = X[0]
    assert np.allclose(b(h, g) - b.my, g * (b(h) - b.my))


def tiny_qwen(layers=3, vocab=400):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=vocab, hidden_size=32, num_hidden_layers=layers,
                                        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
                                        head_dim=8)).eval()


def test_patcher():
    lm = tiny_qwen()
    P = S.SlotPatcher(lm, 1)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    with torch.no_grad():
        l0 = lm(ids).logits
        P.T, P.pos = 5 * torch.randn(1, 2, 32), [2, 4]
        l1 = lm(ids).logits
        P.T = None
        l2 = lm(ids).logits
    ch = (l1 - l0).abs().sum(-1)[0] > 1e-6
    assert not ch[:2].any() and ch[2:].all() and torch.allclose(l0, l2)


class WordTok:
    """Word-level stand-in for Qwen's tokenizer: ' cow', ' X', '\\n', '?', ':' are single tokens."""

    def __init__(self, size=400):
        self.v, self.size = {}, size

    def encode(self, text, add_special_tokens=False):
        out = []
        for p in re.findall(r" ?\w+| ?[^\w\s]|\n", text):
            if p not in self.v:
                assert len(self.v) < self.size
                self.v[p] = len(self.v)
            out.append(self.v[p])
        return out

    def __call__(self, text, return_tensors=None):
        return types.SimpleNamespace(input_ids=torch.tensor([self.encode(text)]))


def fake_clips(per_class, seed=0, **kw):
    """Steady tones for some classes (they pass the slots filter), bursts for others; 5 s at 16 kHz."""
    classes = ["cow", "engine", "dog", "rain", "cat", "sheep", "rooster", "train", "sea_waves", "church_bells",
               "vacuum_cleaner", "wind", "pig", "frog"]
    rng = np.random.default_rng(seed)
    t = np.arange(5 * S.SR) / S.SR
    out = []
    for j, c in enumerate(classes):
        for k in range(per_class):
            x = 0.3 * np.sin(2 * np.pi * (150 + 90 * j) * t) + 0.05 * rng.standard_normal(len(t))
            if j % 3 == 2:
                x *= (np.sin(2 * np.pi * 2 * t) > 0.6)                  # bursts
            out.append((c, x.astype(np.float32)))
    return out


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
    S.get_esc_split = fake_clips
    tmp = tempfile.mkdtemp()
    open(f"{tmp}/jlens.py", "w").write("")                          # the projector check; sys.modules wins
    json.dump(dict(language=dict(model="-"), hearing=dict(model="-"), depth=0.73), open(f"{tmp}/meta.json", "w"))
    out = f"{tmp}/sequence.json"
    sys.argv = ["sequence.py", "--meta", f"{tmp}/meta.json", "--projector", tmp, "--fit-per-class", "3",
                "--test-per-class", "3", "--ast-layer", "2", "--qwen-layer", "1", "--perms", "3", "--max-dur", "6",
                "--batch", "8", "--out", out]
    S.main()
    rep = json.load(open(out))
    assert rep["order"] and rep["order_all"] and rep["same_all"]
    for k in ("cow/engine", "dog/cat"):
        r = rep["order"][k]
        assert set(r) >= {"order gain 1", "order gain auto", "same gain 1", "order oracle", "order text"}
    assert len(rep["slots"]) == 2 * 2 * 2                            # whole/slots x gain x question
    print("order:", {g: round(v["reading"], 3) for g, v in rep["order_all"].items()},
          "| slots keys:", sorted(rep["slots"])[:2])


if __name__ == "__main__":
    test_columns()
    test_cut_and_onset()
    test_order_and_slopes()
    test_bridge_gain()
    test_patcher()
    test_main()
    print("sequence checks OK")
