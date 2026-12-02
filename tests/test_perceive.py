"""CPU smoke test of perceive.py and dreams.py on tiny random models (no downloads).

1. Dreams raise the state cosine they optimise, for a tiny ViT and a tiny AST.
2. Mel inversion: a synthetic sweep survives fbank -> wave -> fbank (correlation > 0.9), and the
   differentiable front end (ast_fbank_torch) matches ASTFeatureExtractor.
3. The relay runs end to end through vision and hearing stops, from a word, a sound file
   and an image file, with dreams, and writes report.txt / report.html.
   (Language stops need Qwen and are only exercised on the real run.)
"""
import os
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
warnings.simplefilter("ignore")
import numpy as np
import torch

import receivers
from receivers import SenseModel

D = 768


def tiny_vit():
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
    torch.manual_seed(0)
    m = ViTForImageClassification(ViTConfig(hidden_size=D, num_hidden_layers=3, num_attention_heads=4,
                                            intermediate_size=256, image_size=224, patch_size=32, num_labels=1000))
    return SenseModel(m, 1, {i: f"img{i}" for i in range(1000)}, "cpu", 0.73), ViTImageProcessor()


def tiny_ast():
    from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification
    torch.manual_seed(1)
    m = ASTForAudioClassification(ASTConfig(hidden_size=D, num_hidden_layers=3, num_attention_heads=4,
                                            intermediate_size=256, frequency_stride=32, time_stride=64,
                                            num_labels=527))
    return SenseModel(m, 2, {i: f"snd{i}" for i in range(527)}, "cpu", 0.73), ASTFeatureExtractor()


def fake_images(n, folder=None, seed=0):
    from PIL import Image
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 255, (240, 240, 3), dtype=np.uint8)) for _ in range(n)]


def fake_audio(n, folder=None, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return [(0.1 * rng.normal(size=16000 * 3)).astype(np.float32) for _ in range(n)]


def test_dreams():
    from dreams import dream_image, dream_sound, dream_wave, mean_patch_state
    for name, (s, proc), make in (("vit", tiny_vit(), lambda s, d, mu, k: dream_image(s, d, mu, steps=k)),
                                  ("ast", tiny_ast(), lambda s, d, mu, k: dream_sound(s, d, mu, steps=k)),
                                  ("ast-wave", tiny_ast(), lambda s, d, mu, k: dream_wave(s, d, mu, steps=k,
                                                                                         seconds=3))):
        bt = (receivers.image_batches(proc, fake_images(2)) if name == "vit"
              else receivers.audio_batches(proc, fake_audio(2)))
        mu = mean_patch_state(s, bt)
        d = np.random.default_rng(3).normal(size=D)
        c0 = make(s, d, mu, 1)[1]
        c1 = make(s, d, mu, 40)[1]
        print(f"{name} dream: state cos {c0:+.3f} after 1 step -> {c1:+.3f} after 40")
        assert c1 > c0 + 0.02


def test_inversion():
    from transformers import ASTFeatureExtractor
    from dreams import fbank_to_wave
    fe = ASTFeatureExtractor()
    t = np.arange(16000 * 4) / 16000
    x = (0.3 * np.sin(2 * np.pi * (300 + 500 * t) * t)).astype(np.float32)
    f = fe(x, sampling_rate=16000, return_tensors="np")["input_values"][0][:400]
    f2 = fe(fbank_to_wave(f), sampling_rate=16000, return_tensors="np")["input_values"][0][:400]
    r = np.corrcoef(f.ravel(), (f2 + (f - f2).mean()).ravel())[0, 1]
    print(f"mel inversion round trip: correlation {r:.3f}")
    assert r > 0.9
    from dreams import ast_fbank_torch
    err = np.abs(fe(x, sampling_rate=16000, return_tensors="np")["input_values"][0]
                 - ast_fbank_torch(torch.tensor(x)).numpy()).max()
    print(f"differentiable AST front end vs ASTFeatureExtractor: max abs difference {err:.1e}")
    assert err < 1e-3


def planted_files(tmp):
    """senses.npz / concepts.json / meta for a world of 40 words seen and heard."""
    rng = np.random.default_rng(0)
    words = ["dog", "cat", "bell", "drum", "car", "bus", "rain", "bird", "horse", "piano"] + [f"w{i}" for i in range(30)]
    lat = rng.normal(size=(len(words), 24))
    Ss = {}
    for s, dim in (("L", 64), ("V", D), ("A", D)):
        E = rng.normal(size=(dim, 24))
        Ss[s] = lat @ E.T + 0.3 * rng.normal(size=(len(words), dim))
    np.savez(os.path.join(tmp, "senses.npz"), words_L=np.array(words), V_L=Ss["L"], tok_L=np.arange(len(words)),
             words_V=np.array(words), V_V=Ss["V"], words_A=np.array(words), V_A=Ss["A"])
    import json
    con = dict(vision_ids={w: [i, i + 500] for i, w in enumerate(words)},
               hearing_ids={w: [i, i + 300] for i, w in enumerate(words)})
    json.dump(con, open(os.path.join(tmp, "concepts.json"), "w"))
    json.dump(dict(language=dict(model="-", layer=0), vision=dict(model="-"), hearing=dict(model="-"), depth=0.73),
              open(os.path.join(tmp, "meta.json"), "w"))


def test_relay():
    import perceive
    vit, ast = tiny_vit(), tiny_ast()
    receivers.load_vision = lambda name, dev, depth: vit
    receivers.load_audio = lambda name, dev, depth: ast
    receivers.get_images = fake_images
    receivers.get_audio = fake_audio
    tmp = tempfile.mkdtemp()
    planted_files(tmp)
    proj = os.path.join(tmp, "proj")
    os.makedirs(proj)
    open(os.path.join(proj, "jlens.py"), "w").write("")
    import soundfile as sf
    sf.write(os.path.join(tmp, "clip.wav"), fake_audio(1, seed=5)[0], 16000)
    fake_images(1, seed=5)[0].save(os.path.join(tmp, "pic.png"))
    common = ["--senses", f"{tmp}/senses.npz", "--concepts", f"{tmp}/concepts.json", "--meta", f"{tmp}/meta.json",
              "--projector", proj, "--out", f"{tmp}/out", "--n", "2", "--dream-steps", "3"]
    for args in (["--word", "dog", "--from", "V", "--path", "VAV", "--dream"],
                 ["--sound", f"{tmp}/clip.wav", "--path", "A>V"],
                 ["--image", f"{tmp}/pic.png", "--path", "V>A", "--dream"]):
        sys.argv = ["perceive.py"] + args + common
        perceive.main()
    outs = sorted(os.listdir(f"{tmp}/out"))
    print("relay outputs:", outs)
    assert len(outs) == 3
    for o in outs:
        assert os.path.exists(f"{tmp}/out/{o}/report.html")
    assert any(f.endswith(".wav") for f in os.listdir(f"{tmp}/out/dog_V-A-V"))
    assert any(f.endswith(".png") for f in os.listdir(f"{tmp}/out/dog_V-A-V"))


if __name__ == "__main__":
    test_inversion()
    test_dreams()
    test_relay()
    print("all perceive checks OK")
