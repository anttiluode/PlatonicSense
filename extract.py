"""Stage 1 - the three senses' J-spaces, over shared words. (GPU, ~10 min)

  language : Qwen3-1.7B, the J already computed by PlatonicDreamProjector (layer 23 of 28,
             87% depth); v_w = J^T u_w for every concept word
  vision   : an ImageNet ViT that never saw text (google/vit-base-patch16-224), J-lens at
             73% depth, averaged over real photos (Imagenette, or --images folder)
  hearing  : an AudioSet Audio Spectrogram Transformer that never saw text
             (MIT/ast-finetuned-audioset-10-10-0.4593), J-lens at 73% depth, averaged over
             real sound clips (ESC-50, or --audio folder)

Concepts are matched from the classifiers' own label lists (head nouns + a short list
of sound aliases, see common.py); only words that are one Qwen token are kept.

Writes runs/senses.npz and runs/concepts.json (every word -> the labels it came from;
read it, fix common.py if a match is wrong, rerun).

    python extract.py
    python extract.py --images D:\\THINGS --audio D:\\sounds
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from common import DEFAULT_PROJECTOR, SOUND_ALIASES, add_projector_to_path, match_concepts, save_json
from receivers import audio_batches, get_audio, get_images, image_batches, load_audio, load_vision


def unit_mean(V, rows):
    U = V[rows] / (np.linalg.norm(V[rows], axis=1, keepdims=True) + 1e-12)
    return U.mean(0)


def sense_vectors(sense, batches, word2ids, tag):
    ids = sorted({c for v in word2ids.values() for c in v})
    t0 = time.time()
    Vc = sense.jlens(batches, ids)
    print(f"[{tag}] J-lens for {len(ids)} classes at block {sense.li}: {time.time() - t0:.0f}s")
    pos = {c: i for i, c in enumerate(ids)}
    words = sorted(word2ids)
    V = np.array([unit_mean(Vc, [pos[c] for c in word2ids[w]]) for w in words])
    r = sense.patch_norm(batches[:2])
    return words, V, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--run", default=None, help="projector run with Qwen's J (default <projector>/runs/qwen17)")
    ap.add_argument("--vision", default="google/vit-base-patch16-224")
    ap.add_argument("--audio-model", default="MIT/ast-finetuned-audioset-10-10-0.4593")
    ap.add_argument("--depth", type=float, default=0.73)
    ap.add_argument("--images", default=None)
    ap.add_argument("--audio", default=None)
    ap.add_argument("--n", type=int, default=64, help="inputs averaged per sense")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    run = a.run or os.path.join(a.projector, "runs", "qwen17")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    # ---- vision
    vis, vproc = load_vision(a.vision, device, a.depth)
    w2v = match_concepts(vis.labels)
    # ---- hearing (labels only for now, to fix the word list)
    aud, aproc = load_audio(a.audio_model, device, a.depth)
    w2a = match_concepts(aud.labels, SOUND_ALIASES)

    # ---- language: keep words that are one Qwen token
    from jlens import effective_readout, load_lm
    meta = json.load(open(os.path.join(run, "jspace.json")))
    tok, lm = load_lm(meta["model"], "cpu")
    single = {}
    for w in sorted(set(w2v) | set(w2a)):
        t = tok.encode(" " + w, add_special_tokens=False)
        if len(t) == 1:
            single[w] = t[0]
    w2v = {w: v for w, v in w2v.items() if w in single}
    w2a = {w: v for w, v in w2a.items() if w in single}
    words_L = sorted(set(w2v) | set(w2a))
    J = torch.as_tensor(np.load(os.path.join(run, "jspace.npz"))["J"]).float()
    U = effective_readout(lm, [single[w] for w in words_L])
    V_L = (U @ J).numpy().astype(np.float64)
    del lm
    print(f"[language] {meta['model']} layer {meta['layer']}: {len(words_L)} words "
          f"({len(w2v)} seen, {len(w2a)} heard, {len(set(w2v) & set(w2a))} both)")

    concepts = dict(
        vision={w: [vis.labels[c] for c in ids] for w, ids in sorted(w2v.items())},
        hearing={w: [aud.labels[c] for c in ids] for w, ids in sorted(w2a.items())},
        vision_ids={w: ids for w, ids in w2v.items()},
        hearing_ids={w: ids for w, ids in w2a.items()},
    )
    imgs = get_images(a.n, a.images)
    words_V, V_V, r_V = sense_vectors(vis, image_batches(vproc, imgs), w2v, "vision")
    li_V = vis.li
    del vis
    if device == "cuda":
        torch.cuda.empty_cache()
    waves = get_audio(a.n, a.audio)
    words_A, V_A, r_A = sense_vectors(aud, audio_batches(aproc, waves), w2a, "hearing")

    np.savez(os.path.join(a.out, "senses.npz"),
             words_L=np.array(words_L), V_L=V_L, tok_L=np.array([single[w] for w in words_L]),
             words_V=np.array(words_V), V_V=V_V, words_A=np.array(words_A), V_A=V_A)
    save_json(concepts, os.path.join(a.out, "concepts.json"))
    save_json(dict(language=dict(model=meta["model"], layer=meta["layer"]),
                   vision=dict(model=a.vision, block=li_V, patch_norm=r_V),
                   hearing=dict(model=a.audio_model, block=aud.li, patch_norm=r_A),
                   depth=a.depth, n_inputs=a.n, images=a.images or "frgfm/imagenette",
                   audio=a.audio or "ashraq/esc50"),
              os.path.join(a.out, "senses_meta.json"))
    print(f"[saved] {a.out}/senses.npz, concepts.json, senses_meta.json")


if __name__ == "__main__":
    main()
