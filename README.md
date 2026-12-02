# PlatonicSense

**Do a model that reads, a model that sees and a model that hears share one geometry, when none of them was taught to talk to the others?**

PerceptionLab / Antti Luode, with Claude (Opus 5.5) and Sol (ChatGPT). Helsinki, 2 December 2026.

> Do not hype. Do not lie. Just show.

## The question

Murphy & Brostow ([arXiv 2611.33304](https://arxiv.org/abs/2611.33304)) showed that a model's **J-space**, the
directions that push its outputs, agrees across models up to a rotation:

- between language models;
- from language into Qwen3-VL's visual patches and SDXL's conditioning;
- between language models and ImageNet ViTs that never saw text;
- between video classifiers.

They did not test **hearing**.

This repo adds a third sense and closes the loop:

- **language:** Qwen3-1.7B, using the J already computed by [PlatonicDreamProjector](https://github.com/anttiluode/PlatonicDreamProjector);
- **vision:** an ImageNet ViT trained on pixels and class indices only (`google/vit-base-patch16-224`);
- **hearing:** an AudioSet Audio Spectrogram Transformer trained on spectrograms and class indices only (`MIT/ast-finetuned-audioset-10-10-0.4593`).

None of the three was trained with the others or on paired data.

Sol's picture: a bell. Vision knows its shape and metal. Hearing knows its strike, ring and decay. Language knows
that a bell is struck and rings. Each sees a different projection of one cause. Is there one geometry underneath?

## Where this sits

- **Murphy & Brostow** used text, images and video, with causal steering. No audio.
- **[Shared Geometry As A Rosetta Stone](https://arxiv.org/abs/2610.09411)** (Oct 2026) aligns independently trained *embeddings* without paired data: vision–language, biology, fMRI. No audio experiments, no steering.
- **ImageBind** binds six senses, including audio, but it is trained jointly with image-paired data. That is the opposite of independent.

We found no prior work that does **J-space alignment with hearing, with causal steering, and a three-sense cycle**.
That search was quick, not exhaustive.

## What it measures

**Stage 1, `extract.py` (GPU, ~10 min).** Each classifier's own label list names its concepts. ImageNet's
"acoustic guitar" gives *guitar*; AudioSet's "Church bell" gives *bell*; "Bark" gives *bark*, and through a short
alias list also *dog*. Only words that are a single Qwen token are kept. Each sense's vector for a word is the mean of
its classes' J-lens vectors:

- in the ViT and the AST: v_c = E_x[Σ_p ∂ logit_c / ∂ h_{ℓ,p}] at 73% depth, averaged over real photos (Imagenette from its parquet branch, falling back to CIFAR-10) and real sound clips (ESC-50);
- in Qwen: v_w = Jᵀu_w at layer 23.

Every match is written to `runs/concepts.json`, to read and correct by hand.

**Stage 2, `analyze.py` (CPU, seconds).** For each pair of senses on the words both have:

1. **Map-free agreement:** the Gram correlation of word-to-word cosines, against a shuffled-label 99th percentile. No map is fitted, so this cannot be a fitting artifact.
2. **Held-out maps:** Procrustes and ridge fitted on 5/6 of the words. On the held-out sixth: cosine with the receiver's own vector, and top-1/top-5 retrieval of the right word. A rotation fitted on shuffled pairs is the null.
3. **Grain:** each word split into its *kind* (animal, instrument, vehicle, nature, household, tool, human, event) and its *residue*, against random groups of equal size. This is [MustDoCombos](https://github.com/anttiluode/MustDoCombos) combo 1 between senses instead of between a language model and an image generator.

Then **the triangle**: every word all three senses have is held out of all three maps and sent
language → vision → hearing → language. Where it comes back is ranked among all language words, with the right-kind
rate, against the same cycle through shuffled maps and against the direct one-hop returns.

**Stage 3, `steer.py` (GPU, ~15 min).** The causal test, in all six directions. A held-out word's vector is
rotated into the receiver and added to every patch (AST, ViT) or every position ≥ 16 (Qwen). The score is the paper's
Δrel: how much that word's logit rises above the other candidates, in nats, and how often it rises most. The
arms are the rotation, the receiver's own vector (the ceiling), a rotation fitted on shuffled pairs, and a random
direction, all at the same push size.

The headline test is **language → hearing**: does Qwen's held-out *dog* make a text-free audio model hear a dog in
clips of rain and engines?

## Predictions, written before any run

1. Language–hearing agrees above its shuffled null (map-free), but less than language–vision. The paper's text-free ViT↔LM Gram correlation was 0.24, against 0.77 between language models.
2. Held-out retrieval language → hearing is far above chance for animals and instruments, where the sound names the thing. Event words (*bark*, *splash*, *thunder*) align as well as objects, or better: Sol's point that sight and sound are bound by events.
3. In every pair the **kind crosses better than the residue**, as between Qwen and SDXL.
4. Vision–hearing without language is above its null and the weakest pair.
5. In the triangle, words come back in the **right kind** far above chance, but rarely as the exact word. Each crossing keeps the kind and loses the residue, and the cycle loses more than any single hop.
6. Steering language → hearing gives a positive Δrel, far above shuffled and random, at roughly 20–30% of the receiver's own vector (the paper's ViT figure was 20–23%).

Any of these failing is a result. The low-rank caveat applies throughout: a map fitted on F words acts on at most
F − 1 dimensions, and vision–hearing will have the fewest shared words, so every printout gives F.

## Run (Windows, RTX 3060)

Clone this repo next to `PlatonicDreamProjector`, whose `runs\qwen17\jspace.npz` holds Qwen's J. Then:

```
pip install -r requirements.txt
python3.13 extract.py      REM downloads the ViT (~350 MB), the AST (~350 MB), Imagenette and ESC-50 parts
python3.13 analyze.py
python3.13 steer.py        REM or --dirs L>A,A>L for just language <-> hearing
```

or `run_all.bat`. Your own photos or sounds can replace the datasets: `--images D:\THINGS`, `--audio D:\sounds`
(wav/flac/ogg). Results go to `results/` (commit those), and the heavy vectors to `runs/` (git-ignored).

## Checks (CPU, no downloads): `python tests/test_senses.py`

- On tiny random ViT and AST models, the J-lens vector predicts the first-order logit change of a small push added to every patch (relative error ~1e-4), and the steering hook touches patch tokens only, never CLS or distillation tokens.
- Label matching: head nouns, traps (*hot dog* is not a dog) and sound aliases (*Bark* → dog).
- On a planted world (three senses as different linear embeddings of one latent with private noise), the analysis finds the shared geometry, beats every shuffled control, and sends words round the triangle. Shuffled maps do not.
- Steering on linear stand-in receivers: the rotation reaches the own-vector ceiling; shuffled and random stay near zero.

Not run here: real models and datasets. This machine cannot reach Hugging Face, so the dataset loaders (Imagenette,
ESC-50 decoding) are untested.

## Lineage

[PlatonicDreamProjector](https://github.com/anttiluode/PlatonicDreamProjector) (Qwen → SDXL),
[MustDoCombos](https://github.com/anttiluode/MustDoCombos) (grain, slots, context), SyntheticQualia's cross-sensory
binding question, TuftSheet (local contexts under one sheet), Sihti (what crosses and what stays private).
