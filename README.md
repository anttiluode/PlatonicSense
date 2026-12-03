# PlatonicSense

**Do a model that reads, a model that sees and a model that hears share one geometry, when none of them was taught to talk to the others?**

PerceptionLab / Antti Luode, with Claude (Opus 5.5), Sol and Astra (ChatGPT). Helsinki, 2 December 2026.

> Do not hype. Do not lie. Just show.

## The day in one page (2 December 2026)

One day, three papers, three AI collaborators. In the morning we rotated a dog into a horse in an image generator
([PlatonicDreamProjector](https://github.com/anttiluode/PlatonicDreamProjector)). By evening we were patching what a
frozen hearing model heard into a frozen language model's middle layers and asking it questions.

The three papers:

- **Murphy & Brostow, Nov 2026** ([arXiv 2611.33304](https://arxiv.org/abs/2611.33304)): models' J-spaces agree up to
  a rotation.
- **Norman-Haignere, Keshishian et al., Nature Neuroscience 2025**
  ([doi:10.1038/s41593-025-02060-8](https://doi.org/10.1038/s41593-025-02060-8)): auditory cortex integrates over
  80–270 ms of absolute time.
- **Gurnee, Sofroniew, …, Lindsey, Anthropic, Jul 2026** ([arXiv 2607.15495](https://arxiv.org/abs/2607.15495)): the
  J-space is a global workspace in the middle layers, with ignition at its onset.

The three models were trained separately, none on paired data:

- Qwen3-1.7B (language)
- an ImageNet ViT (vision)
- an AudioSet AST (hearing)

**What holds:**

1. **One geometry.** On the same 56 concepts, the map-free Gram correlations are language–vision 0.57,
   language–hearing 0.53 and vision–hearing 0.56. Shuffled controls reach about 0.06.
2. **Causal crossing.** A held-out word's direction, rotated into another model, raises that word at 16–23% of the
   receiver's own vector, in all six directions. Shuffled and random pushes give zero. Language → vision gives 22%,
   matching the paper's ViT figure.
3. **The triangle closes.** Language → vision → hearing → language returns at median rank 6–7.5 of 753, in the right
   kind 83–85% of the time. The three maps commute (0.43).
4. **The geometry finds labelling errors.**
   - The words that fail are homonyms: tool kit / drum kit, cowboy hat / hi-hat.
   - Qwen's *dog* became an axolotl in the ViT, because ImageNet's only "puppy" is "axolotl, mud puppy".
5. **Sound states, not labels, reach Qwen.** With no labels in the way, the AST's internal state for a real clip puts
   the class word at median rank 560 of 24,206 Qwen tokens. A shuffled map gives 6,700.
6. **The hearing model integrates like cortex.** By the paper's own TCI method, its windows grow from 0.16 to 0.36 s
   with depth, and they are tied to absolute time at every layer, as in auditory cortex and unlike a speech-recognition
   network. What crosses into Qwen keeps a 0.27 s window.
7. **States, not pushes.** Patching a predicted *activation* into Qwen beats pushing a J-vector, at every layer.
   - Deepest hearing layer (AST L12) → Qwen L8 is best: corrected rank 800, absolute rank 105 on fresh clips.
   - Qwen uses its own activations transplanted from other sentences almost perfectly. The receiver works; the
     translation is the weak part.
8. **Distinctions cross.** With *both* names held out of one bridge, fresh cow clips favour *cow* over *sheep* at
   AUC 0.96, and dog/cat reaches 0.95.
9. **One sound, several questions.** A bridge that only ever saw names answers "animal or machine?" at AUC 0.94 and
   "continuous or repeated?" at 0.67. A faded copy of a recording moves the "short or long?" margin toward *short*
   in 431 of 460 clips, beyond every shuffled bridge. That is a shift in the margin, not "short" becoming the winning
   word.
   - **Stage 10 separates duration from loudness.** With one bridge for every clip, the same patched state answers
     "short or long?" mainly by the recording's duration (+0.25 nats at equal loudness, p = 0.045 against 200
     shuffled bridges; loudness alone +0.03, p = 0.05). It answers "quiet or loud?" by its loudness (+0.30, beating
     all 200, p = 0.005). Each question is moved mostly by its own property; loudness also nudges "short" a little.
10. **Ignition is mostly strength.** Qwen sharpens its own text mixtures more than sound mixtures. Weakened to the
    sound's size, text sharpens like sound, and strengthened sound sharpens almost like text.

**What did not hold, or is not yet shown:**

- **Free speech is the weakest readout.** Qwen's generated sentences collapsed into two attractors ("a 10,569 Hz
  tone…", "a deep, low rumble…"). The cause was a fixed seed plus a push whose shared part dominated. Contrastive
  decoding is built but not yet judged.
- **No single hard pair is significant.** Against a permutation null of bridges, none reaches p < 0.05 (best 0.08).
  Crying baby/laughing comes out reversed (0.15), and fireworks/footsteps and helicopter/airplane sit at chance.
- **The J-space-component route failed as built.** The component is 3.6% of the squared norm and less predictable than the
  whole activation, and even the oracle is weak at natural size.
- **Failed predictions, kept in the record:**
  - event words aligning better
  - the cycle losing more than one hop
  - late AST layers integrating the whole clip
  - structure-yoking rising with depth
  - activation survival of 0.3–0.5 (it was 0.12–0.21)
  - Qwen's best layer at 14–20
  - "the fade will have no effect beyond shuffled bridges": it moved 431 of 460 clips toward *short*
  - "loudness is part of why the fade crossed" and "the duration effect will be small" (Stage 10: duration was the
    whole effect)
- **The bugs, found and fixed:**
  - a LAPACK-dependent Procrustes completion
  - ~60 head-noun label errors
  - a "grunt" hub
  - a Griffin-Lim inversion that turned bells into whales
  - a tie-scoring bug that made a control look perfect (Sol)
  - transformers 5 recording a layer before a patch

**Next.**

- A truly cut (not faded) short version, to separate duration from the lost tail; more clips, to tighten the
  duration null.
- The J-component at matched magnitude, as the paper did it.
- More clips per pair.
- Running the stream *inside* Qwen: act→act at L8, with each moment as its own token, so Qwen's attention holds the
  context instead of a vector computed outside it.
- Later, music (ACE-Step).

The stages below are in the order they happened, each with its predictions written before running.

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

## Results: first run (2 December 2026, RTX 3060)

The numbers come from `results/analysis.json` and `results/steer.json`. The run used Imagenette (`johnowhitaker/imagenette2-320`) and ESC-50, with 64 inputs per sense.

**One fix after the run.** Procrustes on F words is determined on at most F − 1 dimensions. The original code still
returned a full 768-dimensional rotation, and its undetermined part was an arbitrary, LAPACK-dependent completion:
re-running `analyze.py` on Linux moved *kit* in the triangle from rank 553 to 93. `common.procrustes` now keeps only
the determined part. `analysis.json` and the analysis numbers below are re-run with the fix (same `senses.npz`,
CPU, seconds). The steering table is still the first run, with the old map; rerun `steer.py` to update it. The old
map put part of every push in a random direction, so it should rise, not fall.

**Second fix: label errors out.** The first relays (below) showed Qwen's *dog* arriving in the ViT as an
**axolotl**. ImageNet's only "puppy" is "axolotl, mud puppy", so the map had been fitted with Qwen's *puppy* paired
with the ViT's axolotl. ImageNet's only "horse" is "hippopotamus, river horse". There were about 40 such head-noun
errors in vision and 17 in hearing (`common.EXCLUDE`, with the homonyms), and they are now dropped when the vectors
load. Everything gets cleaner. Current `analysis.json`:

| | language–vision | language–hearing | vision–hearing |
|---|---|---|---|
| shared words | 488 | 271 | 56 |
| map-free Gram (null 99th pct) | +0.295 (+0.007) | +0.367 (+0.013) | **+0.559** (+0.064) |
| held-out top-1, Procrustes (chance) | 0.49 (0.01) | 0.49 (0.02) | **0.70** (0.11) |
| same 56 words, Gram | +0.566 | +0.532 | +0.559 |

Triangle (56 words): cycle median rank 7.5, right kind 0.84 (shuffled: 303, 0.00). Composition commutes at +0.43.
Hearing → language returns the right kind 0.64, vision → language 0.95. The sections below were written on the
uncleaned word lists; their conclusions stand and the numbers move by a few hundredths. `--no-exclude` reproduces
them.

There are 753 single-token words: 531 seen, 288 heard, 66 in all three senses.

### The three senses share one geometry

All three pairs agree far above their shuffled nulls, before any map is fitted:

| pair | shared words | map-free Gram (null 99th pct) | held-out top-1, ridge (chance) |
|---|---|---|---|
| language–vision | 531 | **+0.279** (+0.006) | 0.40 (0.01) |
| language–hearing | 288 | **+0.343** (+0.011) | 0.45 (0.02) |
| vision–hearing | 66 | **+0.440** (+0.053) | 0.52 (0.09) |

Language–vision lands near the paper's text-free ViT↔LM figure (0.24).

Those three rows use different word sets, so they cannot be ranked against each other. On the **same 66 words**:

- **language–vision +0.535**, language–hearing +0.470, vision–hearing +0.440.
- With the ten homonyms below removed (56 words), all three are about equal: **+0.593, +0.555, +0.567**.

Two models that never saw a word, one trained on photos and one on spectrograms, agree with each other about as well as either agrees with a language model.

### Pushing language into hearing makes the AST hear it

Held-out words, pushed at the receiver's median state norm. The table gives Δrel in nats, with top-1 in brackets:

| direction | rotation | own vector (ceiling) | rotation / own | shuffled | random |
|---|---|---|---|---|---|
| **language → hearing** | **+2.90** (0.05) | +12.77 (0.85) | **23%** | −0.00 | +0.09 |
| vision → hearing | +2.09 (0.03) | +12.12 (0.97) | 17% | −0.25 | −0.02 |
| language → vision | +3.20 (0.06) | +14.49 (0.82) | 22% | +0.15 | +0.01 |
| hearing → vision | +2.26 (0.00) | +13.53 (0.97) | 17% | −0.29 | +0.10 |
| hearing → language | +6.43 (0.00) | +34.48 (0.93) | 19% | −0.17 | +0.07 |
| vision → language | +5.82 (0.00) | +37.38 (0.91) | 16% | +0.41 | +0.02 |

- Across the six directions, 88–96% of held-out words rise.
- Language → vision gives 22%, the paper's ViT figure (20–23%).
- Language → hearing works best for *rodents, gunfire, cattle, dogs, tools, laugh, insect, smash*.
- Hearing → language works best for *gunfire* (+24.7 nats), *laugh, bounce, animals, dishes, screaming*.
- Top-1 stays low. The target word rises, but its neighbours rise with it (see the grain result below).

### The kind crosses; the residue mostly doesn't

In every pair:

- The **kind** (animal, instrument, vehicle, …) crosses at cosine 0.95–0.98, above a random-group null of 0.91–0.94.
- The **residue** crosses at 0.20–0.27, below its null of 0.36–0.38. Remove the true kind and less is left to cross than when an arbitrary group is removed, so a good share of what crosses is the kind.

This is the same pattern MustDoCombos found between Qwen and SDXL. It now holds between hearing and sight.

### The triangle closes

66 words, each held out of all three maps, were sent language → vision → hearing → language. Each return was ranked among all 753 language words:

| route | median rank | top-5 | right kind (chance 0.12) |
|---|---|---|---|
| **cycle L→V→A→L** | **6** | 0.35 | **0.83** |
| cycle through shuffled maps | 342 | 0.00 | 0.04 |
| hearing's own vector → L | 27 | 0.20 | 0.58 |
| vision's own vector → L | 13 | 0.26 | 0.94 |

Why the cycle beats the single hops:

- The cycle starts from Qwen's own vector and never uses the word's true vision or hearing vectors.
- So it measures something different from the single hops: whether three maps, fitted independently, compose back to where they started.
- They do, even through the vision–hearing map, which is fitted on only 53 words.
- The composed L→V→A lands where L→A lands: held-out cosine **+0.44**, against −0.01 with a shuffled V→A map.
  Going round through sight reaches roughly the same place in hearing as going straight there.

What each sense actually holds about a word is in the single hops. There, vision carries the kind better than hearing (0.94 vs 0.58).

### The geometry found our labelling errors

The words that fail the triangle, and the worst steering words, are mostly cases where one string names different things in the label lists:

| word | ImageNet | AudioSet |
|---|---|---|
| kit (cycle rank 123 of 753) | carpenter's kit | Drum kit |
| glass (rank 145) | beer glass | Glass (the sound) |
| hat (rank 47) | cowboy hat | Hi-hat |
| signal | traffic signal | Busy signal |
| microphone | microphone | Wind noise (microphone) |
| unit | speaker unit | Effects unit |
| bowl | mixing / soup bowl | Singing bowl |
| cricket | the insect | the insect, but Qwen's *cricket* is the sport |

- *kit* and *glass* are the two worst triangle words, and *hat*, *cricket* and *unit* are among the next.
- *Microphone* is the single worst steering word in four of the six directions, and *signal*, *kit* and *hat* are among the worst into vision.
- Nobody told the analysis these were homonyms; the shared geometry flagged them.
- `analyze.py` now reports the same-word comparison with and without them.

### Predictions, checked

1. **Holds, on a fair comparison.** Language–hearing is above its null (+0.343 vs +0.011). It looks stronger than language–vision on the raw numbers, but those are different word sets. On the same 66 words it is lower: +0.470 vs +0.535.
2. **Half holds.** Retrieval is far above chance: top-1 0.45 vs 0.02. But event words do *not* align better: events 0.50, vehicles 0.57, household 0.73, animals 0.33 (small groups).
3. **Holds** in all three pairs.
4. **Above the null, holds. Weakest, a tie.** On the same 66 words vision–hearing is lowest by a little (+0.440 vs +0.470). Without the homonyms it is in the middle (+0.567).
5. **Right kind far above chance: holds (0.83). Rarely the exact word: holds (top-1 0.00, top-5 0.35). "The cycle loses more than any single hop": fails.** The cycle returns closer than either single hop, for the reason given above.
6. **Holds.** Language → hearing reaches 23% of the own-vector ceiling, with shuffled and random at zero.

## Stage 4: send something through and look, listen, read — `perceive.py`

```
python3.13 perceive.py --word dog --dream               Qwen thinks "dog": vision sees, hearing hears, Qwen speaks
python3.13 perceive.py --word bell --path LAL --dream    language -> hearing -> language
python3.13 perceive.py --sound D:\clips\bark.wav        the AST hears a clip -> Qwen says what it heard
python3.13 perceive.py --image D:\THINGS\cat.jpg        the ViT sees a photo -> the AST hears -> Qwen speaks
```

The path is a **relay through the models' own forward passes**, not a chain of matrix products. At each stop:

1. What arrives (rotated by a map fitted without the start word) is pushed into the receiver while it processes ordinary inputs.
2. The receiver's reaction is read over **all** its outputs: 527 AudioSet labels, 1000 ImageNet labels, or Qwen's whole vocabulary.
3. The average reaction to other words arriving through the same map is subtracted (this removes hubs).
4. That percept travels on as the weighted mean J-vector of its top words, which are then held out of every later map.

The last stop in Qwen also samples text with the push on the prompt, next to the same seed unpushed and pushed in a random direction.

With `--dream`, vision and hearing stops also paint or sing what they received:

- An input is optimised so the model's own state moves along the arriving vector. No text model and no generator are involved: the ViT paints, the AST sings.
- The dream is then fed back to the same model with no push, to see whether it recognises its own dream.
- Hearing dreams are waveforms optimised through a differentiable copy of the AST's feature extractor, then played back through the real one.
- Expect textures, not photographs or recordings.

Everything goes to `perceive/<name>/`: `report.txt`, `report.html` (images and audio players inline), `dream_V_*.png`, `dream_A_*.wav`.

## First relays (2 December 2026, `perceive/`)

Run with the first version of `perceive.py`, before the label-error fix.

- **Qwen's *dog* → vision → hearing → language.**
  - Vision saw *axolotl* (+11.6), newts, salamanders, a Komodo dragon, a hippo, then two dog breeds (Mexican
    hairless, Leonberg). That was the "mud puppy" label error, not geometry.
  - Hearing, given that amphibian-heavy percept, heard *Roaring cats, Wild animals, Frog, Caterwaul, Cat, Croak*.
  - Back in Qwen: *grunt, pets, animals, wolves, livestock, 宠物 (pets), 野生动物 (wild animals), dogs*. *dog* came
    back at #26 of 753.
  - The **kind** survived three crossings through two models that never read a word. The species did not.
- **Qwen's *bell* → hearing → language.**
  - The AST heard *Telephone bell ringing, Telephone, Ringtone, Alarm clock, Buzzer, Doorbell, Clang, Bell*.
  - Back in Qwen: *tone, dong, 钟 (Chinese for bell), signal, fork (tuning fork), 门 (door)*.
  - Qwen, pushed: "a signal from the alarm clock. It's either a beep or a tone… 2000 Hz".
- **Antti's vocoded "why worry" (FL Studio).**
  - The AST itself said *Boing, Grunt, **Speech synthesizer**, Speech*: right.
  - The label route then lost it, because neither *synthesizer* nor *boing* is a single Qwen token. What crossed was
    *grunt, children, narration, clicking, yell, ringing*.
  - Qwen still received a voice: *sigh, speaking, shout, screaming, chant, 说话 (speaking), crying*. Pushed, it wrote
    "…I felt I needed to speak out. I didn't know what I was going to say."
- **A photo of a cat → hearing → language.**
  - The ViT: *tabby, Egyptian cat, tiger cat* (right).
  - Hearing: *Wild animals, Roar, Roaring cats, Growling, Dog, Bark*.
  - Qwen: *grunt, pets, wolves, animals, livestock*. The animal kind was kept, the cat was not.

What the first version got wrong, now fixed:

- **"Everything is a bit like a child's toy."** That line was the *unpushed control*, with the same seed in every
  run, so it is always the same: it is Qwen's default continuation of the prompt.
- **The pushed lines collapsed into "grunt grunt grunt" and "sigh sigh sigh".** The push was added at every
  generated token, so one word took over. Now the push is on the prompt only (Qwen hears, then writes freely), with a
  repetition penalty, at scales 0.5, 1 and 2.
- **"grunt" topped every hearing → language arrival.** It is a hub of that map. Each stop now subtracts what *any*
  word arriving through the same map does, not only what a random push does.
- **Sound dreams.** The AST recognised its own dream spectrograms (*Roaring cats, Cat, Meow*; *Telephone bell ringing,
  Glockenspiel*). After Griffin-Lim inversion they became *Whale vocalization, Sonar*. The dream is now a waveform
  optimised through a differentiable copy of the AST's feature extractor, matching it to 5·10⁻⁴. What the AST hears
  in the dream is exactly what plays, with no inversion step.

## Stage 5: Sol's test — can Qwen hear a sound from the hearing model's *activations*? — `listen.py`

Sol pointed out, correctly, that every route above passes through the hearing model's class decisions. Its logits
name words, and the words' J-vectors cross. The "why worry" clip shows the cost: the AST knew it was a speech
synthesizer, and that never reached Qwen.

`listen.py` sends the AST's **internal state** for real ESC-50 clips instead: the mean patch state at the lens block,
minus the average clip. No label, no word list and no classifier output are in the way. Three routes, with the
class's own words (*dog/bark*, *bell/bells/church*, …) held out of every map:

| route | what crosses | map |
|---|---|---|
| label | logits → top words → their J-vectors | J-space map |
| **state-J** | the state | the same J-space map, never fitted on states |
| **state-fit** | the state | fitted on the state centroids of the *other* ESC-50 classes → Qwen's J-vectors of their names |

Readouts, with no candidate list given to Qwen:

- **Geometric:** the rank of the class's word among all of Qwen's concept words.
- **Causal:** Qwen is steered, and the rank of the class's word is taken among about 40,000 English word tokens of its
  whole vocabulary, against the average rise over all clips.
- **Speech** (`--gen`): Qwen continues "The sound I just heard was".

A further check inside the AST alone: do its states live in its own J-geometry? This is the Gram correlation of
class state centroids against the AST's J-vectors for those classes' words.

Sol's warning (citing "Are All Models Multimodal?", arXiv 2611.36942, which we have not read): a bridge fitted on one
kind of representation may not carry another. **state-J is exactly that test**, because J-vectors say how to change an
output and states say what is being processed. state-fit is the fallback that learns the state geometry from about 40
other classes. The CPU test plants both cases: state-J works when states share the J-geometry and fails when they do
not, and state-fit works either way.

```
python3.13 listen.py                     REM ~10 min, 4 clips per class
python3.13 listen.py --per-class 8 --gen REM and Qwen speaks for one clip per class
```

### Stage 5 result (2 December 2026, 200 ESC-50 clips, 46 classes)

**Unlabelled hearing states do reach Qwen, but far more weakly than the class labels.**

Inside the hearing model alone, its states partly live in its own J-geometry: the Gram correlation of class state
centroids against its J-vectors is +0.339 (null +0.095).

| route | geometric: median rank of 787 (chance ≈ 393) | top-100 | causal: median rank of 24,206 tokens (chance ≈ 12,100) | top-100 |
|---|---|---|---|---|
| label | **12** | 0.86 | **108** | 0.49 |
| state-fit | 45 | 0.70 | 560 | 0.23 |
| state-J | 96.5 | 0.51 | 1,695 | 0.14 |
| state-fit, shuffled map | 312.5 | 0.23 | 6,727 | 0.04 |
| state-J, shuffled map | 243.5 | 0.24 | 6,676 | 0.03 |

With no label and no word list, Qwen's most-raised words still often name the right kind of sound:

- **state-J**
  - *train* → wagon, subway, transport, metro
  - *dog* → wolves, pant, lions, wolf
  - *rain* → waterfall, surface, surf, trickle
  - *toilet_flush* → faucet, drip, washing, splash, liquid
  - *footsteps* → walk, walks
  - *chainsaw* → tool, engine
- **state-fit**
  - *cow* → sheep, lamb
  - *mouse_click* → typing, ticking
  - *keyboard_typing* → click
  - *train* → airplane, engine, helicopter
  - *vacuum_cleaner* → washing, saw, engine

Qwen speaking, with the push on the prompt only:

- *dog* (state-J): "wolves howling in the night"
- *rain* (state-J): "waterfall and the water sounds are very clear"
- *wind* (state-fit): "waves crashing on the shore… a gentle lapping of water against rocks"
- *mouse_click* (state-fit): "typing on the keyboard"
- *engine* (state-fit): "vacuum cleaner"

The failures:

- About 15 of the 46 state-J continuations fall into two canned openings: "a deep, low rumble…" (8) and "a 10,569 Hz
  tone…" (7).
- Several quiet clips arrive as *silence*.
- Sol's warning holds in part: a map never fitted on states carries them, but at half the strength of one that was.

## Stage 6: two papers combined — time (`tci.py`, `stream.py`)

Norman-Haignere, Keshishian et al., *Temporal integration in human auditory cortex is predominantly yoked to absolute
time*, Nature Neuroscience 2025
([doi:10.1038/s41593-025-02060-8](https://doi.org/10.1038/s41593-025-02060-8)), came before the Platonic J-space
paper. It supplies what the static vectors above lack: how long a sensory representation integrates.

- Human auditory cortex integrates over about **80 ms** near primary areas, **130 ms** in intermediate regions and
  **270 ms** further out.
- When speech was stretched or compressed by 3× (pitch kept), those windows moved by only about 5%: they are tied to
  absolute time, not to phonemes or words.
- A speech-recognition network (DeepSpeech2) instead moved from **time-yoked** windows to **structure-yoked** windows
  with depth.

**`tci.py`** runs their temporal context invariance (TCI) paradigm on the hearing model, at every layer:

1. The same segments of ESC-50 audio (0.1–3.2 s long) are played inside two different random orders.
2. The integration window is the shortest segment whose response is the same in both orders (cross-context
   correlation ≥ 0.75).
3. The whole thing is repeated with the material stretched and compressed by √3, which gives the paper's
   structure-yoking index.

It also measures **what crosses into Qwen**: the lens block's states sent through the J-map and read as Qwen-word
cosines. This is the first time-resolved look at a Platonic crossing.

The AST is a transformer with **global** attention, so any patch can see the whole 10 s. Does it have local windows
at all?

**`stream.py`** is Sol's "PlatonicStream":

1. Every 0.1 s the hearing model hears *only* the last W seconds, with the rest of its input silent. W is 0.3, 0.5 and
   1.0 s: the paper's 80 : 130 : 272 ladder, scaled to the AST's 100 ms patch columns.
2. Each window crosses into Qwen by its own map.
3. A slow context accumulates the crossings.
4. Qwen gets the trajectory as 8 placeholder tokens, one moment each, compared against the same moments in shuffled
   order, the whole-clip mean, and nothing.
5. For ESC-50 clips it prints when the class's word emerges in the context.

Predictions, written before any run:

1. The AST has finite windows in its early layers (about 0.2–0.4 s, because one patch is 160 ms wide), and they grow
   with depth, reaching the whole clip (over 3.2 s) in the late layers.
2. Early layers are time-yoked (index near 0), like cortex. Structure-yoking rises with depth, like DeepSpeech2,
   because the AST was trained to name 10-second events.
3. What crosses into Qwen keeps the lens block's window: the map is linear, so it should not lengthen it.
4. In the stream, a sound's word emerges in the context gradually, not at one step. The longest window names it
   first.
5. Qwen's speech differs more between "in order" and "nothing" than between "in order" and "shuffled order". With
   8 tokens, order is a weak signal; that is honest to expect.

```
python3.13 tci.py
python3.13 stream.py --sound .\whyworry.wav
python3.13 stream.py --esc church_bells
python3.13 stream.py --esc dog
```

### Stage 6 results (2 December 2026)

**`tci.py`: the hearing model integrates over about a third of a second, at every depth, and tracks clock time.**

Windows are in seconds (the material: 400 ESC-50 clips). Layer 8 is the lens block.

| AST layer | natural | stretched √3 | compressed √3 | yoking |
|---|---|---|---|---|
| 0 (patch embedding) | 0.18 | 0.25 | 0.19 | +0.23 |
| 1–3 | 0.16–0.18 | 0.17–0.19 | 0.16–0.18 | +0.04 to +0.05 |
| 4–6 | 0.19–0.26 | 0.23–0.44 | 0.19–0.46 | −0.05 to +0.15 |
| 7–8 (lens) | 0.31 | 0.51 | 0.50–0.51 | +0.01 to +0.02 |
| 9–12 | 0.34–0.36 | 0.61–0.68 | 0.55–0.58 | +0.10 to +0.14 |
| **translated into Qwen** | **0.27** | 0.41 | 0.35 | +0.13 |

Against the predictions:

1. **Half holds.** The windows are finite early (0.16–0.20 s) and grow with depth. But they do **not** reach the whole
   clip: even the last layer, which can attend to all 10 s, integrates over about 0.36 s. That is the same order as
   the cortex's 80 → 270 ms ladder, offset by the AST's 160 ms patch width.
2. **Fails in the interesting direction.** The AST is time-yoked at every depth, like auditory cortex and unlike
   DeepSpeech2. The layer-0 patch embedding, which is local by construction and must read 0, reads +0.23. So about
   ±0.2 is this estimate's noise, and the late +0.13 cannot be told from 0. The phase vocoder also costs something:
   from layer 5 up, *both* processed versions need longer segments than natural sound (0.51 s against 0.31 s).
3. **Holds roughly.** What crosses into Qwen keeps a lens-sized window (0.27 s against 0.31 s).

**`stream.py`: the trajectories move, and the speech copied itself.** Qwen's nearest words, moment by moment:

| sound | the AST's own label | what crosses into Qwen |
|---|---|---|
| piano F#5 | Ding, Tuning fork | knock, glass, bell, tick; *breathing, cough* as the note decays |
| Wurlitzer Maj7 chord | Music, Gong | bell, cow, thunder, knock |
| male aircraft dialogue | Speech | cough, laugh, baby, pig, cow |
| "why worry" (vocoded) | Boing, Speech | cow, frog, can, alarm, then knock, cough, breathing into the silence |
| church bells (class held out) | Church bell, Change ringing | horn, glass, cow. *bell* sits at rank 16–51 and never surfaces |

What limits these trajectories:

- **The state-fit map can only answer in the ~45 ESC-50 class names it was fitted on** (rank ≤ 44). Speech has no
  class, so it arrives as the nearest human sounds (*cough, laugh, baby*).
- **Silence arrives as *breathing*,** the quietest class.
- **A held-out class's own name is outside the map entirely,** so prediction 4 (gradual emergence) could not succeed
  for church bells.

**Why Qwen's text was nearly a copy every time.** Across the five streams and the listen run, 35 continuations fall
into two openings: "a 10,569 Hz tone…" and "a deep, low rumble…" (the second is also the unpushed default). Two causes:

1. **Same seed.** On purpose, every arm draws the same random numbers. The text changes only where the push changes
   a token's probability enough to cross the same draw.
2. **The push is mostly shared.** A push the size of the state on 8 placeholder tokens mostly tells Qwen "something
   odd is in the prompt". Its sound-specific part is small next to that, so all sounds fall into the same attractor.
   The token readouts never showed this, because they subtract the average push. The free text did not.

**The fix: contrastive speech**, in `stream.py` and `listen.py --gen`:

  logits = l(nothing) + γ · ( l(this sound) − l(the average ESC-50 sound) ),  γ = 1.5, 3 seeds

What every sound shares cancels. If nothing specific is left, Qwen says its unpushed sentence, which is an honest
null. `stream.py` also prints the cosine of each moment with the average sound, so the shared part has a number.
A check on a tiny Qwen confirms that pushing with the reference itself gives exactly the unpushed text.

## Stage 7: Sol's audit — a state Qwen can process, or only a push? (`audit.py`)

Sol read the code and the logs and named four real problems. Each one is right:

1. **The vocabulary was premade.** state-fit maps hearing states onto the J-vectors of about 45 ESC-50 class names.
   Its output lives in a span of at most 44 dimensions, so French cockpit speech can only come out as *cough, laugh,
   pig*.
2. **The stream's word columns were not Qwen thinking.** They were a numpy nearest-word search against Qwen's word
   vectors. The output now says so. (`listen.py`'s causal readout and all the speech *did* run Qwen.)
3. **A J-vector is not a thought.** J-space directions say which way to *push* Qwen to raise a word. They are not
   *activations*, the states Qwen is in while thinking of a dog. Stages 5–6 translated h_audio → d_Qwen. The original
   idea was h_audio → h_Qwen.
4. **Every push was blown up to Qwen's full state norm at layer 23.** That happened however little of the signal
   survived the map, and so late that only 4 layers were left to interpret it. The "slow context" also lived outside
   Qwen: the speech arm got 8 raw moments, never the context.

`audit.py` measures instead of polishing prose. It adds the missing route:

- **act→act.** The targets are Qwen's own activations for the class names in plain sentences ("I heard the sound of a
  dog.", 5 templates, read at the name's token). This needs calibration text, and that is stated openly.
- **The map.** A ridge map goes from the hearing model's state centroids of the *other* classes to those activations.
- **The patch.** A clip's predicted activation *replaces* the state of a placeholder token at layer 4, 8, 14, 20 or
  23, at whatever size the map predicts, with no renormalisation. Qwen then runs its remaining layers.
- **Readout.** Qwen's real next-token logits after "Sound: X / What made this sound? Answer: the", over about 24,000
  English tokens of its whole vocabulary. There is no candidate list and no nearest-word snapping. Ranks are given
  raw and against the route's average clip.
- **Survival.** For a held-out class, how close the predicted activation is to Qwen's true one (cosine, norm ratio),
  and how much of the clip's state lies in the span the map was fitted on.
- **Controls.**
  - The J routes, now added at the one placeholder position.
  - act→act with shuffled pairs.
  - The mean activation patched in, which carries no information.
  - **Oracle:** Qwen's own activation of the true class name, which is the ceiling of this readout.

Predictions, written before running:

1. act→act beats the J-vector push at some layer, best in the middle (8–14), where Qwen still has layers left to work
   with the state.
2. Survival is modest: held-out cosine with Qwen's true activation around 0.3–0.5. The norm ratio is below 1 (ridge
   shrinks), so the signal is weak and is no longer amplified to hide that.
3. The oracle lands near the top at every layer, which shows the readout works.
4. Shuffled maps and the mean activation sit near chance.

```
python3.13 audit.py
```

### Stage 7 result (2 December 2026)

**Patching a predicted activation into Qwen beats pushing a J-vector, at every layer. Only weakly, though, and the
class word still sits about a thousand places down.**

| Qwen layer | held-out cos with Qwen's true activation | norm ratio | corrected median rank of 24,206 | top-100 | shuffled bridge |
|---|---|---|---|---|---|
| 4 | +0.12 | 0.36 | 1,941 | 0.13 | 11,230 |
| 8 | +0.17 | 0.37 | 1,636 | 0.15 | 9,766 |
| 14 | **+0.18** | 0.37 | 1,852 | 0.15 | 10,667 |
| 20 | +0.14 | 0.37 | **1,297** | 0.16 | 10,703 |
| 23 | +0.14 | 0.36 | 1,716 | 0.12 | 11,160 |
| J push at the one placeholder, L23 | | | state-fit 3,478 / state-J 5,271 | 0.04 / 0.03 | 5,818 / 6,390 |

How the predictions did:

1. **Half holds.** act→act beats the J push at every layer. The best rank is at L20, not in the middle, although L8
   and L14 have the closest activations.
2. **Fails.** Survival is lower than predicted: cosine 0.12–0.18, not 0.3–0.5. The predicted activation comes out
   about a third of the true size, and only 63% of a held-out class's state lies in the span of the other classes.
3. **Holds, trivially.** The oracle ranks 0, but that only shows the supplied word rises.
4. **Holds for the shuffled bridges** (about 10,000 of 12,103). **The mean-activation control's "0" was a scoring
   bug**, found by Sol: identical scores tied, and ties counted as rank 0. Ties now count half, and `audit.py` also
   prints the **absolute** rank, which is what Qwen would actually say.

At L20, Qwen's most-raised next words swap within a kind:

- cow → *sheep, goat, pig*; sheep → *cow, calf, cattle*
- vacuum → *engine, motor, rotor*; engine → *vacuum*
- footsteps → *fireworks*; fireworks → *feet, footsteps*
- thunderstorm → *wind, breeze, gust*; wind → *waves, storms*; helicopter → *passengers, turbine, airplane*

There are also plain misses (water drops → *dog, cat*). This is the grain result again: the kind crosses and the
member mostly does not.

## Stage 8: which layers? (`layers.py`)

A third paper joins: Gurnee, Sofroniew, …, Lindsey, *Verbalizable Representations Form a Global Workspace in Language
Models* (Anthropic, arXiv 2607.15495, July 2026). It introduced the J-lens that everything here uses.

- **Three regions.** It divides a model into a sensory region (early), a workspace (middle) and a motor region (late).
  The J-space carries coherent content only in the middle band.
- **Ignition.** At the workspace onset, ambiguous input *ignites*. Give the model an input embedding mixed between
  two country names, and early layers track the mixture proportionally. From about a third of the way through the
  depth, the state snaps to one country or the other (their Fig. 29).

Astra's question: is the organ's information richer on some hearing layers, and at which Qwen depth can it be used?
Sol's: does the bridge carry *distinctions* that a headline rank hides?

1. **Grid.** Hearing layer {2, 6, 8 (lens), 10, 12} × Qwen layer {4, 8, 14, 20, 23}, each with its own act→act bridge.
   The grid answers: which hearing depth holds what crosses, and which Qwen depth can use it?
2. **Pairs.** Sol's cow/sheep test: **both** classes held out of **one** bridge, and the margin logit(cow) −
   logit(sheep) per clip.
   - Hard pairs: cow/sheep, engine/vacuum cleaner, fireworks/footsteps.
   - Easy pairs: cow/engine, dog/rain, church bells/clock alarm.
   - Scored as AUC in every grid cell, against a shuffled bridge.
   - A distinction can survive even when both words sit hundreds of places down.
3. **Ignition.** Two clips' hearing states are mixed, bridged and patched into Qwen at L4. The placeholder's state is
   then followed through every later layer: where does it sit between the pure-A and pure-B states?
   - The bridge is linear, so at L4 it follows the mixture exactly. Any snapping later is Qwen's own.
   - Two text controls on the same prompt: the paper's input-embedding mix, and the two names' activations mixed at
     L4 (the same layer as the sound).
   - The output is the transition width per layer (α needed to go from 10% to 90%): 0.80 means it follows the mixture
     exactly, near 0 means it snaps.

Layer outputs are recorded with our own hooks. In transformers 5, `output_hidden_states` can store a layer's output
*before* a patch hook has changed it. The CPU smoke test caught this: the patched layer showed no mixture at all.

Predictions, written before running:

1. The lens block (AST 8) or later is the best hearing layer, and AST 2 is clearly worse: class information is built
   with depth even though the window only grows from 0.16 to 0.36 s. On the Qwen side, 14–20 is best.
2. Easy pairs separate (AUC above 0.8). Hard pairs barely separate (0.5–0.65). Shuffled bridges sit near 0.5.
3. Both text mixes narrow sharply from about a third of Qwen's depth (layers 9–12 of 28). The sound mix narrows
   later and less, or not at all: the bridged states sit off Qwen's own manifold (cosine 0.18, a third of the size),
   so they may never reach the workspace's winner-take-all.

```
python3.13 layers.py
```

### Stage 8 result (2 December 2026)

**The deepest hearing layer works best at every Qwen depth, and the bridge carries distinctions the word lists hid.**

Corrected median rank of the class's word (absolute rank in Qwen's own next-token logits in brackets), of 24,206:

| AST \\ Qwen | L4 | L8 | L14 | L20 | L23 |
|---|---|---|---|---|---|
| L2 | 4,396 (220) | 3,409 (171) | 3,532 (154) | 2,665 (166) | 3,949 (170) |
| L6 | 2,439 (157) | 2,470 (142) | 1,951 (144) | 1,462 (162) | 2,563 (164) |
| L8 (lens) | 2,024 (130) | 1,791 (128) | 1,862 (133) | 1,231 (150) | 1,707 (160) |
| L10 | 1,700 (115) | 1,162 (116) | 1,534 (127) | 1,459 (146) | 2,045 (160) |
| **L12** | 1,093 (**82**) | **911** (93) | 924 (117) | 1,006 (146) | 1,425 (155) |

**Pairs, with both classes held out of one bridge** (AUC at AST12 → Q8; shuffled bridge in brackets, one
permutation):

| pair | AUC | shuffled |
|---|---|---|
| cow / sheep | 0.76 | (0.58) |
| engine / vacuum cleaner | 0.85 | (0.06) |
| fireworks / footsteps | 0.78 | (0.51) |
| cow / engine | 1.00 | (0.03) |
| dog / rain | 1.00 | (0.79) |
| church bells / clock alarm | 0.90 | (0.82) |

- **A reversal at the shallow layer.** With the same Qwen layer but hearing layer 2, cow/sheep comes out **0.04**: the
  clips separate, but the bridge points the separation at the wrong name.
- **Astra's correction stands.** "The kind crosses, the member doesn't" was too pessimistic. The member does cross,
  as a preference between two names, even while both names sit hundreds of places down Qwen's list.
- **The caveat.** Each cell is 6 + 6 clips, and the shuffled column is a single permutation; its values range from
  0.03 to 0.82. Stage 9 redoes this properly.

**Ignition.** Transition width; 0.80 = follows the mixture exactly. Mixed at Qwen L4 unless noted:

| | L4 | L8 | L10 | L14 | L20 | L22 | L27 |
|---|---|---|---|---|---|---|---|
| sound | 0.80 | 0.75 | 0.74 | 0.73 | 0.70 | 0.65 | 0.63 |
| text, activations mixed at L4 | 0.80 | 0.62 | 0.58 | 0.58 | 0.51 | 0.43 | 0.40 |
| text, the paper's input-embedding mix | 0.56 | 0.46 | 0.46 | 0.47 | 0.37 | 0.30 | 0.29 |

Against the predictions:

1. **Holds on the hearing side.** Deeper is better all the way to AST L12, the last layer; AST L2 is clearly worst.
   **Fails on the Qwen side.** Q8 and Q14 tie as best, not 14–20, and Q4 gives the best *absolute* rank (82).
2. **Easy pairs: holds. Hard pairs: better than predicted** (0.76–0.85, against 0.5–0.65). The shuffled bridges, being
   single permutations, were too noisy to call.
3. **Partly holds.** Qwen sharpens its own text mixtures steadily from L5, with the steepest drop around L19–22 (not
   abruptly at 9–12). Sound mixtures sharpen later and much less: 0.63 at the end, against 0.40. Sol's caveat: a
   sharp transition alone says nothing about whether it lands on the right concept. The pair test is what answers
   that.

## Stage 9: into the workspace (`workspace.py`)

Five follow-ups, from Astra and Sol:

1. **Pairs, done properly.** The bridge's class centroids come from ESC-50 clips 0–9 of each class. The pair clips
   are 10–19, so they are recordings the bridge never saw. The null is 50 shuffled bridges with a p-value, not one.
   Four more hard pairs are added (dog/cat, rain/sea waves, helicopter/airplane, crying baby/laughing), and the cell
   AST2×Q8 is tested to see whether the cow/sheep reversal replicates.
2. **Ignition at matched strength** (Astra). The translated endpoints are only ~0.36× as far apart as native text. So
   text endpoints are *shrunk* to the sound's distance, and sound endpoints are *stretched* to the text's distance.
   If shrunk text stops sharpening, strength explains the gap. If it still sharpens, the *direction* of the
   translated state is the suspect.
3. **The J-space component** (Sol, after the workspace paper's Fig. 8, where a concept activation's J-space part is a
   few percent of its variance but carries most of its verbal availability).
   - J is computed at Qwen L8, cached in `runs/jspace_L8.npz`.
   - Class-name activations are split into their component on their top-16 J-lens vectors and the rest.
   - Routes: act→act (the whole activation replaces the placeholder); **act→Jcomp** (the predicted J-component is
     *added* to the placeholder's own natural state, leaving the rest of it native); oracle Jcomp.
   - Plus: is the J-component more predictable from hearing than the whole activation?
4. **Several questions to one sound** (Sol, after the paper's flexible-generalisation test). The same patched clip is
   asked "animal or machine?" and "continuous or repeated?", each in both answer orders. The answer margin is scored
   as an AUC between classes that truly are animals or machines, continuous or repeated. These are properties never
   in the bridge's calibration, which only saw names. The null is 20 shuffled bridge sets.
5. **A property of this recording** (Astra's bell).
   - Every test clip is paired with a damped copy: the same onset, then an exponential fade.
   - Qwen is asked "was the sound short or long?", and the score is how far the damped copy moves the answer toward
     *short*.
   - Damping moves every state the same way, so a consistent shift alone means nothing. The p-value comes only from
     comparison with shuffled bridges.

Predictions, written before running:

1. On fresh clips with a proper null, at least 3 of the 7 hard pairs stay above chance at AST12×Q8 (AUC 0.65–0.8,
   p < 0.05). The AST2 cow/sheep reversal does not replicate.
2. Strength explains part of the ignition gap, not all of it: shrunk text sharpens less than full text but still more
   than sound.
3. The top-16 J-component is a small share of the activation (5–15% of the squared norm). It is *more* predictable
   from hearing than the whole activation (higher held-out cosine), and act→Jcomp is at least as good as act→act.
4. Animal/machine crosses (AUC > 0.7, p < 0.05), riding on the kind. Continuous/repeated is weaker (about 0.6).
5. Short/long does not cross beyond the shuffled bridges (p > 0.1). The bridge only ever saw names, and the whole-clip
   average dilutes duration.

```
python3.13 workspace.py
```

### Stage 9 result (2 December 2026; 20 clips per class: 10 fit the bridge, 10 fresh for testing)

**1. Pairs on recordings the bridge never saw.** AUC (p against 50 shuffled bridges):

| pair | AST12→Q8 | AST12→Q14 | AST8→Q8 | AST2→Q8 |
|---|---|---|---|---|
| cow / sheep | **0.96** (0.08) | 0.92 (0.12) | 0.71 | 0.54 |
| dog / cat | **0.95** (0.08) | 0.90 (0.08) | 0.81 | 0.56 |
| rain / sea waves | 0.71 | 0.91 (0.27) | 0.52 | 0.72 |
| engine / vacuum cleaner | 0.69 | 0.71 | 0.62 | 0.82 |
| church bells / clock alarm | 0.87 (0.12) | 0.80 | 0.63 | 0.81 |
| fireworks / footsteps | 0.48 | 0.41 | 0.27 | 0.34 |
| helicopter / airplane | 0.45 | 0.52 | 0.49 | 0.46 |
| crying baby / laughing | **0.15** (reversed) | 0.17 | 0.27 | 0.59 |
| cow / engine | 1.00 (0.10) | 1.00 | 1.00 (0.04) | 0.99 |
| dog / rain | 1.00 (0.18) | 1.00 | 0.98 | 0.93 |

- **On fresh recordings, cow/sheep and dog/cat get *stronger*,** at 0.96 and 0.95.
- **The AST2 reversal does not replicate.** It is 0.54 now; with 6 + 6 clips it was noise.
- **No single pair reaches p < 0.05.** A shuffled bridge also separates two well-separated sets of recordings; it only
  has to get the direction right, which it does by chance about half the time. With 10 + 10 clips, this null is wide.
  The honest summary is per pair:
  - 7 of 10 point the right way at the main cell, 2 sit at chance, and crying baby/laughing is clearly reversed.
  - The p-values for the best pairs (0.08) are close to what this design can reach.

**2. Ignition at matched strength.** The translated pair endpoints are 0.36× as far apart as native text. Transition
widths at Qwen layers 4, 10, 20 and 27:

| | L4 | L10 | L20 | L27 |
|---|---|---|---|---|
| sound | 0.80 | 0.74 | 0.71 | 0.68 |
| sound **stretched** to text distance | 0.80 | 0.68 | 0.60 | **0.54** |
| text | 0.80 | 0.62 | 0.56 | **0.48** |
| text **shrunk** to sound distance | 0.80 | 0.75 | 0.68 | **0.64** |

**Strength explains most of the gap.** Text weakened to the sound's strength sharpens like sound (0.64 against 0.68).
Sound strengthened to text's strength sharpens almost like text (0.54 against 0.48). What is left, about 0.05, is the
direction.

**3. The J-space component: the route failed as built.**

- The top-16 J-component is **3.6%** of a class-name activation's squared norm (the paper: ~7%).
- It is *less* predictable from hearing than the whole activation: held-out cosine **0.11 against 0.21**.
- Added to the placeholder's natural state at its natural size, it barely moves Qwen:

| route at AST12→Q8 | corrected median rank | absolute median rank |
|---|---|---|
| act→act (replace) | **800** | **105** |
| act→Jcomp (add) | 6,022 | 173 |
| act→Jcomp, shuffled | 7,007 | 170 |
| oracle Jcomp (add) | 2,000 | 159 |

Even the true component of the true class name is weak at that size. So the bottleneck is the delivery (3.6% of the
squared norm, added rather than rescaled), not only the hearing side. The paper rescaled its interventions to equal
magnitude. That is the fair next test, not a verdict on the route.

**4. Several questions to one sound.** The bridge only ever saw names. The same patched clip, AST12→Q8, with each class
held out of its own bridge and both answer orders:

| question | AUC | 20 shuffled bridges | p |
|---|---|---|---|
| animal or machine? | **0.94** | 0.49 | 0.048 (beats all 20) |
| continuous or repeated? | **0.67** | 0.42 | 0.048 (beats all 20) |

**5. A property of this recording (Astra's bell).** For each of 460 test clips, a damped copy (same onset, fast fade)
moved Qwen's answer to "was the sound short or long?" **toward *short* in 94% of clips** (mean +0.28 nats). The 20
shuffled bridges gave −0.18 to +0.09, so the real one beats all of them (p = 0.048, the floor with 20).

There is a confound to remove next. A damped copy is also *quieter* overall, so "short" may be riding on "less
sound". A loudness-matched control (the original clip turned down to the damped copy's energy) separates the two.

Against the predictions:

1. **Fails by its own criterion:** no hard pair reaches p < 0.05. But two hard pairs reach AUC 0.95–0.96 on fresh
   recordings, and the reversal did not replicate, as predicted.
2. **Holds, more strongly than predicted.** Strength is most of the ignition gap, not just part of it.
3. **Fails.** The J-component is 3.6% of the squared norm, it is *less* predictable than the whole activation, and act→Jcomp
   is far worse than act→act as built.
4. **Holds.** Animal/machine 0.94, continuous/repeated 0.67.
5. **Fails, in the good direction.** The precise prediction was "the fade will have no effect beyond shuffled
   bridges". It had one: an edit to one particular recording moved the answer consistently. Whether Qwen used the
   lost tail or the lower energy is open; Stage 10 asks.

Astra's notes on reading these:

- **Bridge choice.** In the category questions, each clip went through a bridge chosen by its class (with that class
  held out). That is right for testing transfer, but a live listener has no label to choose with. In the fade test the
  choice is identical for the original and the faded copy, so it cannot explain why 431 margins move the same way.
- **The class shortcut.** "Continuous or repeated" is scored with labels assigned per class, so recognising *rain*
  or *footsteps* could explain part of its 0.67.

## Stage 10: can Qwen tell a quiet long sound from a short one? (`quietshort.py`)

Astra's design separates duration from energy with four versions of every fresh test clip:

| | full length | short (faded after the onset) |
|---|---|---|
| **loud** | original | **boosted**: the faded copy scaled up to the original's whole-clip RMS |
| **quiet** | **quiet**: the original turned down to the faded copy's RMS | faded |

- Every version goes through AST L12 and **one** bridge into Qwen L8. The bridge is fitted on the fit clips of all
  classes, the same for every clip, as a live listener would need.
- The **same patched state** is asked "short or long?" and "quiet or loud?", each in both answer orders.
- For each question there are two main effects, against 20 shuffled bridges:
  - duration = [(faded + boosted) − (original + quiet)] / 2
  - energy = [(quiet + faded) − (original + boosted)] / 2
- **Double dissociation:** duration drives "short" more than energy does, *and* energy drives "quiet" more than
  duration does. That would mean Qwen reads two properties of one recording, according to the question. If energy
  drives both, the bridge carries loudness, and that is why the fade looked like duration.

Predictions, written before running:

1. Energy moves "quiet" (p < 0.05).
2. Energy also moves "short": loudness is part of why the fade crossed.
3. A duration effect on "short" survives at equal energy (boosted vs original), but it is smaller than energy's effect.
   That is a partial dissociation, not a clean one. The bridge was fitted on whole-clip averages of class names, and a
   short loud sound and a long quiet one leave similar averages.

```
python3.13 quietshort.py
```

### Stage 10 result (2–3 December 2026; 460 fresh clips, one bridge, AST12 → Qwen L8)

**A double dissociation in size, at the edge of significance for duration.** One patched state, two questions, and
each question answers mostly to its own property.

Shift of the answer margin from the original recording, in nats (with the share of clips moving that way):

| version | "short or long?" toward *short* | "quiet or loud?" toward *quiet* |
|---|---|---|
| quiet (full length, turned down) | +0.03 (50%) | **+0.26** (81%) |
| boosted (short, at the original's loudness) | **+0.25** (88%) | +0.16 (54%) |
| faded (short and quiet) | **+0.28** (90%) | **+0.50** (71%) |

Main effects, against **200** shuffled bridges (the morning rerun; the evening run used 20):

| | "short or long?" | "quiet or loud?" |
|---|---|---|
| duration effect | **+0.252**, 90% of clips; shuffled −0.38..+0.34; **p = 0.045** (8 of 200 at least as large) | +0.200, 59%; shuffled −3.41..+2.36; p = 0.41 |
| energy effect | +0.033, 61%; shuffled −0.05..+0.08; p = 0.050 (9 of 200) | **+0.303**, 88%; shuffled −0.37..+0.26; **p = 0.005** (none of 200) |

- **"Short" follows the lost tail, not the loudness.** A full-length recording turned down to the faded copy's
  loudness moves "short" by nothing (+0.03, half the clips each way). A short recording played as loud as the
  original moves it almost as far as the faded copy does (+0.25 against +0.28).
- **"Quiet" follows the loudness.** Turning a recording down moves "quiet" in 81% of clips, and the energy effect
  beats all 200 shuffled bridges (0.30 against at most 0.26).
- **So the fade in Stage 9 was duration, not loudness.** Qwen, asked two different questions of the same incoming
  state, reads two different properties of one particular recording. Neither property was ever in the bridge's
  calibration: it was fitted on class names only.

How the predictions did:

1. **Holds.** Energy moves "quiet" (p = 0.005, beating all 200 shuffled bridges).
2. **Holds, barely and small.** With 200 shuffles, energy's nudge on "short" (+0.03) reaches p = 0.05, against
   0.095 with 20. It is an eighth of the duration effect, so loudness is a small part of why the fade crossed.
3. **Fails, in the good direction.** The duration effect on "short" is not smaller than energy's: it is eight times
   larger. In size, the dissociation is nearly clean; statistically, both effects on "short" sit at p ≈ 0.05.

Caveats:

- **The duration result survives 200 shuffles, but only just** (p = 0.045; 8 shuffled bridges matched or beat it).
  Shuffled bridges also turn a consistent edit into a consistent shift, which is why "90% of clips" is not evidence
  by itself and why the null is wide (−0.38..+0.34). The loudness result is the solid one (p = 0.005).
- **Duration's effect on "quiet" cannot be read.** Its null spans −3.4..+2.4 nats: the fade moves the state a long
  way, along directions that the quiet/loud margin is very sensitive to for some bridges. +0.20 inside that range
  means nothing either way.
- **It is the margin that moves, not the answer.** Qwen leans toward "loud" for every version (margins −0.84 to −1.34)
  and toward "short" for every version. What moves is the margin, not the winning word.
- **Duration is confounded with the tail.** "Duration" here means "the tail is gone". The fade also removes the
  sustain and its spectrum. A clip that is truly shorter in time (cut, not faded) would separate those two.
- **Boosting clips some peaks.** The boosted copy's RMS reaches 0.072 against the original's 0.074.

## Stage 11: two sounds in Qwen's head — order, sameness, duration as slots (`sequence.py`)

*3 December 2026. Restarting from Murphy & Brostow, Sol, Neon and Astra each pointed at the same unused result.*

Every stage so far averaged a whole clip into **one** vector and put it into **one** placeholder. The paper's
strongest perception result is not a label: a rotated *elephant* added to the **left half** of Qwen3-VL's patches makes
it see an elephant on the left only (92%, ≤0.1% on the right), and video models still align on Something-Something v2,
where **frame order** defines the action. The hearing version of "left half" is "before and after". So the sounds keep
their positions inside Qwen, and Qwen's own attention has to bind them. All bridges are fitted on sound **names**
only (AST L12 → Qwen L8), never on order, sameness or duration.

1. **Order.** One fresh recording of class A and one of B, each bridged into its own placeholder:
   `Sound: X then X / Which came first, the A or the B? Answer: the` — and *came last*. Both slot orders, both name
   orders in the question. Per item, `effect = margin(AB) − margin(BA)` with `margin = logit(A) − logit(B)`:
   - **reading** = (effect_first − effect_last) / 2: order understood, because *first* and *last* must flip sign;
   - **salience** = (effect_first + effect_last) / 2: one slot simply counts more, whatever is asked.

   The bridge is fitted without A and B. Ceilings: Qwen's own class-name activations patched into the slots
   (oracle), and the words written in the prompt (text). 11 pairs: 7 across kinds (cow/engine, dog/rain…), 4 within
   (cow/sheep, dog/cat, engine/vacuum, rain/sea waves).
2. **Same or different.** Two recordings of one class against one of A and one of B: *"Were the two sounds made by
   the same kind of thing?"* (yes/no) and *"…the same or different?"*. AUC of the margin. A shuffled bridge is a
   linear map too, so it also keeps two cows closer together than a cow and an engine. If shuffled bridges match the
   real one, Qwen is comparing the **shape** of what arrived, not its meaning. Either answer is worth knowing.
3. **Duration as slots, cut not faded** (Sol's control, Neon's slot idea). Clips that sound for 3 s from their onset
   are cut after k = 1, 2, 3, 4 or 6 half-seconds, then near-silence up to 3 s. The six 0.5 s slices of the AST's
   own time columns go into six placeholders (`Sound: X X X X X X`), against the old way, the whole clip averaged into
   one X. Asked *short or long?* and *quiet or loud?*. Effect = how fast the margin falls per second of sound.
   Neon's reading of yesterday: averaging mixes sound with silence, so in the **whole** form k should move *quiet* as
   much as *short*; in the **slots** form each sounding slot is as loud as before, so k should move *short* more.

Every test runs at **gain 1** (the bridge as fitted) and at an **automatic gain** that undoes ridge's shrinkage on
held-out classes (leave-one-out ratio of true to predicted size; the audit measured 0.36×). Stage 9 showed the weak
size explains most of the ignition gap. p = share of shuffled-bridge runs at least as large, at the same gain.

### Predictions, written before any run

1. **Text and oracle read order easily** (reading > 1 nat). If the oracle fails, patched states at L8 do not carry
   their position for Qwen, and the test says nothing about sound.
2. **Sound reads order across kinds**: reading > 0 on most items, pooled p < 0.05 against shuffled bridges, at least
   at automatic gain. **Within kinds, near zero**: the identity has to cross before its position can matter.
3. **Salience is not zero**: one of the two slots (probably the later, nearer one) pulls the answer whatever is
   asked, in sound and in text alike.
4. **Sameness works with shuffled bridges too**: AUC well above 0.5 for both, so Qwen compares shapes. Within-kind
   pairs score lower than cross-kind ones.
5. **Duration:** in the whole form, k moves *short* and *quiet* about equally. In the slots form, k moves *short*
   (p < 0.05 at automatic gain) and *quiet* less. I am least sure of this one: six identical-looking placeholders
   are a strange thing to count.

```
python3.13 sequence.py
```

About 15–20 minutes on the 3060 (20 shuffled bridges; `--perms 100` for tighter p-values). `--skip slots` runs only
the two-sound tests.

### Stage 11 result (3 December 2026; AST12 → Qwen L8, 20 shuffled bridges, so p = 0.048 is the floor)

**Order crosses, across kinds only. Sameness is mostly shape. And the slots did not carry duration: Qwen read them
as amount of sound.** None of it needed the bridge to have seen order, sameness or time.

**1. Order.** Reading = (effect_first − effect_last) / 2, in nats; a reading only counts if *first* and *last* flip.

| | reading, gain 1 | items right | p | reading, auto gain (×2.8) |
|---|---|---|---|---|
| all 11 pairs | **+0.088** | 62% | **0.048** (beats all 20 shuffles; shuffled max +0.048) | +0.032 (p 0.048) |
| 7 cross-kind pairs | +0.137 | | | +0.051 |
| 4 within-kind pairs | +0.002 | | | −0.003 |
| oracle: Qwen's own activations in the slots | median +1.00 (0.56–1.66) | | | |
| text: the words in the prompt | median +3.88 (0.91–5.19) | | | |

- The clearest pairs: rooster/helicopter +0.38 (10 of 10 right), sheep/airplane +0.25 (9/10), cow/engine +0.20
  (10/10). Within a kind (cow/sheep, dog/cat, engine/vacuum, rain/sea waves) nothing: the identity has to cross
  before its position can matter.
- **The receiver is the bottleneck on order too.** Qwen's own class-name activations, patched into the same two slots,
  read order at about a quarter of the strength of the written words. A translated sound reaches about a tenth of the
  oracle overall, half of it on the best pair.
- **Salience is small for sound** (+0.015 nats: one slot does not simply win). For text it is large and changes sign
  from pair to pair (−3.0 to +2.5): written words pull the answer by their own pair-specific preferences.

**2. Same or different.** AUC of the margin, same-class pairs against A/B pairs, mean over pairs:

| | real bridge | shuffled bridges | cross-kind | within-kind |
|---|---|---|---|---|
| gain 1 | **0.82** | 0.74 (p 0.048) | 0.87 | 0.72 |
| auto gain | 0.63 | 0.63 (p 0.52) | 0.65 | 0.59 |

Most of the sameness is shape: two cows stay closer than a cow and an engine under any linear map, and Qwen can compare
them (0.74 with shuffled bridges). The correct pairing adds a little on top (0.82, beating all 20 shuffles).

**3. Duration as slots, hard cut.** Effect = how fast the margin toward *short* / *quiet* falls per second of sound:

| | "short or long?" | "quiet or loud?" |
|---|---|---|
| **whole** (one averaged X), gain 1 | **+0.073**, 94% of clips, **p 0.048** | +0.082, p 0.48 (null −0.74..+0.52) |
| **slots** (six 0.5 s X's), gain 1 | +0.073, 82%, p 0.43 | **+0.85**, 99% of clips, **p 0.048** |
| slots, auto gain | +0.136, p 0.19 | **+1.24**, 100% of clips, p 0.048 |

In the slots form the *quiet/loud* margin runs from −0.10 (one sounding slot) to −2.22 (six), and at auto gain from
+1.20 to −1.96: the answer flips from *quiet* to *loud*. **Qwen sums the slots** — *wrong, see Stage 12: it was the silence slots that crossed, as "quiet".* More sounding
slots means more sound, and it calls that loud. One averaged token, by contrast, carries duration, not loudness. In human hearing, a short sound
also seems quieter: loudness grows with duration up to a few hundred milliseconds. This is the same direction, but I am
not claiming the same mechanism.

How the predictions did:

1. **Half holds.** Text reads order easily (median 3.9 nats). The oracle reads it weakly (median 1.0; 5 of 11 pairs
   above 1).
2. **Holds at gain 1, fails at auto gain.** Order crosses across kinds (p 0.048, the floor), not within. Restoring the
   size made it *worse*.
3. **Fails for sound.** Salience is near zero; it is large only for written words.
4. **Holds.** Shuffled bridges also see sameness (0.74); within-kind pairs score lower. The real bridge adds a little.
5. **Fails, reversed.** In the whole form k moved *short*, not *quiet*. In the slots form it moved *quiet*, strongly,
   and *short* not significantly. Neon's reading of yesterday (averaging turns silence into quiet) was not what
   happened here; what happened is that separate slots get added up. (*Stage 12 overturned this: the silence
   slots, not the sounding ones, moved the answer.*)

Caveats:

- **More silence slots and fewer sound slots are the same thing here.** The silence slots carry the bridged AST state
  of near-silence, which may itself point toward quiet classes. Neon's control separates the two: drop the silence
  slots (fewer tokens), or leave them as plain unpatched X.
- **The automatic gain hurt everything relational** (order, sameness), while it helped the slots' loudness. Scaling the
  whole predicted deviation also scales its noisy residue (the 86% that does not cross; MustDoCombos combo 1). Ignition
  wanted more size; comparing two things wants less noise.
- 20 shuffled bridges cannot give p below 0.048, and 10 items per pair is few. `--perms 100` is the next run.

## Stage 12: what did the slots carry — time, amount, or silence? (`slotclock.py`)

*3 December 2026, morning.* Stage 11's surprise (six slots of sound moved *quiet or loud?*, one averaged slot moved
*short or long?*) left four questions, one from each of us. They all run in one script, on the same split and bridge.

- **A. Silence (Neon).** k of 6 slots sound, and the other 6 − k are either **patched** with the bridged AST state of
  near-silence (as in Stage 11), left **empty** as the plain placeholder, or **dropped** from the prompt. If *loud* grows
  with k in all three, Qwen sums the sounding slots. If it vanishes, the silence vectors were pulling toward *quiet*.
  The script also prints which class names the bridged silence lands nearest (`stream.py` found *breathing*).
- **B. Time against density (Sol).** The same sound cut at 0.8 s or 1.6 s, sent as 4 or 8 slots that split it evenly
  (each slot the mean of 1–4 of the AST's own 0.1 s time columns), always 8 placeholders. This is the event-density
  test from WidePresent (August 2026: a model counting events instead of reading a clock scored 94% on familiar density
  and 6% when density changed), reborn inside two frozen models. Duration effect = 0.8 s against 1.6 s; density effect
  = 4 slots against 8. In Antti's words, it is also a fidelity test: the same piece of time at two resolutions, as with
  the bits of a quantised model or the grains of a Sihti tree.
- **C. The entry layer (Neon).** Stage 11's order test entered at Qwen L4 as well as L8. Even Qwen's own activations
  read order weakly at L8 (median 1.0 nats, against 3.9 for written words). Is that the cost of skipping the early
  layers, where Qwen builds "first this, then that"?
- **D. The geometry of changes (Sol).** Does a *change* in a sound point the same way as the same change in words?
  For each clip: bridge(state(2.5 s cut) − state(0.5 s cut)) and bridge(state(original) − state(×0.1)), against Qwen's
  own act(*long*) − act(*short*), act(*loud*) − act(*quiet*) and an unrelated act(*happy*) − act(*sad*). The bridge only
  ever saw names. A 2 × 3 table of mean cosines, each against shuffled bridges; the diagonal is a change crossing as
  itself.

### Predictions, written before any run

1. **A:** *loud* still grows with k in the empty and dropped forms (p ≤ 0.05), at least half as fast as with patched
   silence. Qwen sums, and the silence vectors add a little. Bridged silence lands nearest *breathing*.
2. **B:** density beats duration on both questions. More slots means more *loud* and less *short*, whatever the clip's
   real length; the duration effect on *short* is not significant.
3. **C:** the oracle reads order better entering at L4 than at L8 (median above 1.5 nats). The sound does not improve,
   because the bridge, not the entry point, limits it.
4. **D:** loudness crosses as itself (diagonal p ≤ 0.05, the unrelated column near zero). Duration crosses more weakly.

```
python3.13 slotclock.py
```

About 20–30 minutes on the 3060; `--skip C` saves a third of it.

### Stage 12 result (3 December 2026; 150 clips that sound for 3 s, 20 shuffled bridges, p = 0.048 is the floor)

**Two corrections and one real gain.** Stage 11's "Qwen sums the slots" was wrong: the silence slots did it, and
silence crossed as *quiet*. Entering Qwen at L4 instead of L8 triples the order reading. And a change in loudness
crosses as itself, while a change in duration does not cross along Qwen's own word direction for it at all.

**A. Silence.** Effect on the *quiet/loud* margin per second of sound (+ = less sound → more *quiet*); margins by k:

| silence slots | effect | p | margin at k = 1, 2, 3, 4, 6 |
|---|---|---|---|
| **patched** (bridged near-silence) | **+0.93**, 99% of clips | **0.048** | −0.14, −0.59, −1.01, −1.42, −2.49 |
| empty (plain placeholder) | −0.06 | 0.24 | −2.49, −3.02, −3.05, −2.89, −2.49 |
| dropped | +0.22 | 0.52 | −1.29, −3.34, −2.83, −2.60, −2.49 |

With empty or dropped slots, Qwen says *loud* from the first half-second on, and more sound changes nothing. The
gradient only exists when bridged silence fills the gaps: **each silence slot pulls toward *quiet***. Bridged silence
lands nearest *crickets*, *mouse click*, *door knock*, *thunderstorm* and *clock tick*, not *breathing* as I predicted.
So silence did cross, and it crossed as a property, not as a class. No form moved *short or long* (all p ≥ 0.38).

**B. Time against density.** Neither moved anything. Duration effect on *short* +0.04 (p 0.33), density −0.02
(p 0.24); on *quiet*, duration +0.23 (p 0.43), density −0.36 (p 0.33). Cell means sit within 0.4 nats of each other.
At 0.8 against 1.6 s, Qwen reads neither the clock nor the count from a row of slots.

**C. The entry layer.** Order reading (*first* and *last* must flip), nats:

| entering at | sound, all 11 pairs | cross-kind | within-kind | oracle median (min) | pairs at p 0.048 |
|---|---|---|---|---|---|
| Qwen L8 (Stage 11, reproduced exactly) | +0.088 | +0.137 | +0.002 | 1.00 (0.56) | 2 |
| **Qwen L4** | **+0.263** (p 0.048) | **+0.375** | +0.066 | **2.06** (1.00) | **4** (dog/rain, rooster/helicopter, cat/train, church bells/sea waves) |

Entering before Qwen's early layers, where it builds "first this, then that", doubles the oracle and triples the
sound. Rooster/helicopter reaches +0.77 (10/10 right), dog/rain +0.59 (9/10). Within-kind pairs lean the right way
(60–80% of items) but stay small.

**D. The geometry of changes.** Mean cosine of the bridged sound change with Qwen's own word change, at Qwen L8:

| sound change \ Qwen change | long − short | loud − quiet | happy − sad |
|---|---|---|---|
| 2.5 s cut − 0.5 s cut | +0.003 (p 0.52) | −0.002 (p 0.33) | −0.003 (p 0.52) |
| original − ×0.1 | +0.052 (p 0.10) | **+0.045 (p 0.048)** | −0.003 (p 0.43) |

The cosines are small: one direction in 2048 dimensions, through a bridge fitted on 46 nouns. But the pattern is
clean. **Loudness crosses as itself** (beating all 20 shuffles, the unrelated column at zero). Its pull toward
*long − short* follows Qwen's own entanglement of the two words (cosine 0.14 between Qwen's *long − short* and
*loud − quiet*). **Duration does not cross at all along Qwen's word direction**, although a shorter sound does move
Qwen's *short or long?* answer (Stages 10 and 11). The landmarks align and loudness aligns; duration reaches the
answer by some other route. That is the shape Antti's idea predicts — each organ learns its own time axis, and a
rotation fitted on things does not line those axes up — but this run shows the shape, it does not prove the cause.

How the predictions did:

1. **Fails.** Qwen does not sum the sounding slots; the silence slots pull toward *quiet*. Silence lands nearest
   *crickets*, not *breathing*.
2. **Fails.** Density does not beat duration; neither moves anything.
3. **Half holds.** The oracle improves at L4 (median 2.06). The sound improves too, threefold, which I predicted it
   would not.
4. **Holds.** Loudness crosses as itself; duration does not.

Next, from this: run the order and duration tests entering at L4; and give silence its own place in the design
(a bridged silence is a *quiet* signal, not an absence). `--perms 100` is still owed.

## Stage 13: entering early, and time between events (`gaptime.py`)

*3 December 2026, late morning.* Neon's and Sol's next steps after Stage 12, in one run.

- **A. Entry sweep.** The order test entering Qwen at L0, L2, L4, L6, L8 and L14. L4 tripled L8; where is the peak?
- **B. Time between events (Neon).** Two different sounds with 1, 3 or 5 slots between them, nine placeholders always,
  entering at L4: *"Were the two sounds close together in time or far apart?"*. The gap is filled with bridged
  near-silence, which Stage 12 showed crosses as a signal, or left as empty placeholders, where only token distance can
  tell. Ceilings: Qwen's own activations for the two classes and for *silence*, and the words written in.
  This is the silence of PresentMoment and WidePresent made concrete. A gap filled with silence is evidence that
  nothing happened; an empty slot is no evidence at all. Sol's three states: sound, active silence, organ
  disconnected.
- **C. Duration entering early.** Stage 10's four versions plus a true hard cut (the sound stops 1 s after onset, the
  clip keeps its length), one averaged token, entering at L4 and L8.
- **D. Which "duration" does Qwen have? (Neon, Sol)** Qwen's own directions: the words *long − short*; whole sentences
  (*"The sound lasted for a long time."* against *"…was over in a moment."*, last token); *loud − quiet*;
  **burst − steady**, the mean class-name activation of impulsive ESC classes minus sustained ones (Neon's texture
  proxy: a knock is short, rain is long); and *happy − sad*. For each one:
  - how much of it the bridge can reach at all, i.e. its share inside the span of the 46 class names (burst − steady
    lies inside by construction);
  - its cosines with the others;
  - the bridged sound changes along it (original − hard cut, original − quiet), against shuffled bridges.

### Predictions, written before any run

1. **A:** the order reading peaks at L2–L4. L14 is the lowest; L0 is below L4.
2. **B:** a longer bridged-silence gap reads as *farther apart* (p ≤ 0.05). Empty gaps do less. The written words do it
   clearly.
3. **C:** entering at L4, the hard cut moves *short* (p ≤ 0.05) and the duration effect is larger than at L8. Energy
   still drives *quiet* at both layers.
4. **D:** *long − short* lies mostly outside the class-name span (share below 0.3), and its cosine with *lasted* is low
   (below 0.3), because Qwen's *long* is mostly spatial. The bridged duration change points along *burst − steady* more
   than along either duration direction: duration crosses through the kind of sound.

```
python3.13 gaptime.py
```

About 30–40 minutes; `--skip A` saves about a third.

### Stage 13 result (3 December 2026; 20 shuffled bridges, p = 0.048 is the floor)

**Order reads best when the sound enters at the very bottom of Qwen, and fades through the sensory band.** Silence
without a name read as *closer*, not farther. Duration moves *short* more when entering early, but no more surely.
And the bridge cannot reach Qwen's words for duration at all.

**A. Entry sweep** (order reading, nats; *first* and *last* must flip):

| entering at | sound, all pairs | cross-kind | pairs at the floor | oracle median |
|---|---|---|---|---|
| **L0** (after block 0) | **+0.355** | **+0.441** | **6** | 3.00 |
| L2 | +0.194 | +0.258 | 3 | **3.06** |
| L4 | +0.263 | +0.375 | 4 | 2.06 |
| L6 | +0.186 | +0.282 | 4 | 1.53 |
| L8 | +0.088 | +0.137 | 2 | 1.00 |
| L14 | +0.032 | +0.043 | 2 | 0.22 |

Every layer beats all 20 shuffles; the size falls fourfold from L0 to L8 and elevenfold to L14. Qwen's own
activations fall the same way. On Gurnee et al.'s map this is the sensory band: Qwen3-1.7B has 28 layers, so L8 is
near where the sensory band ends and L14 is inside the workspace. A sound that arrives after the parsing has been done
is bound into "first … then …" badly or not at all. The dip at L2 (sound down while the oracle peaks) is unexplained.

**B. Time between events.** Effect = how fast the margin toward *close* falls per gap slot (+ = longer gap → farther):

| gap | sound | shuffled | p | Qwen's own *silence* | words written in |
|---|---|---|---|---|---|
| bridged silence | **−0.200** | −0.123 (max −0.070) | 1.00 | +0.084 | +0.022 |
| empty | −0.023 | −0.028 | 0.24 | −0.029 | −0.015 |

Reversed, and below every shuffle: five slots of bridged silence make the two sounds *closer*. The bridge has no word
for silence, so silence lands on quiet *sound* classes (Stage 12: crickets, mouse click), and a gap full of faint
sounds is not a gap. Shuffled bridges go the same way, more weakly. Qwen's own *silence* moves the right way. But
even the written words barely read this gap (+0.02 nats per slot), so the question itself is weak.

**C. Duration entering early** (one averaged token, one bridge for every clip; shift toward *short* / *quiet*):

| | duration → *short* | hard cut → *short* | energy → *quiet* |
|---|---|---|---|
| L4 | **+0.41**, 87%, p 0.095 | +0.23, 76%, p 0.095 | **+0.34**, 80%, **p 0.048** |
| L8 | +0.24, 90%, p 0.095 | +0.16, 78%, **p 0.048** | **+0.30**, 87%, **p 0.048** |

Entering at L4 makes duration's effect larger, but the shuffled bridges spread wider too, so it is no surer. A true
hard cut moves *short* like the fade does, which means it is duration, not the shape of a fade. Loudness → *quiet*
is the solid one at both layers, as in Stage 10.

**D. Which "duration" does Qwen have?**

| Qwen direction | share inside the bridge's reach (L4 / L8) |
|---|---|
| *long − short* (the words) | 0.08 / 0.08 |
| *lasted* (whole sentences) | 0.02 / 0.04 |
| *loud − quiet* | 0.07 / 0.10 |
| *happy − sad* | 0.07 / 0.09 |
| *burst − steady* (class names) | 1.00 / 1.00 (by construction) |

**The bridge can reach only 2–10% of any of Qwen's word directions.** It was fitted on 46 sound names, so its output
lives in their span, and Qwen's *long*, *lasted*, *loud* lie almost entirely outside it. So "a duration change does
not point along *long − short*" (Stage 12) says more about a noun-fitted bridge than about the organs' clocks. Qwen's
*long − short* and *lasted* are nearly unrelated directions (cosine 0.03 at L4, 0.18 at L8): the single word *long* is
mostly not about time.

The bridged duration change (original − hard cut) has cosine −0.23 (L4) / −0.21 (L8) with *burst − steady*: the
full-length sound leans *steady* and the cut leans *burst*, Neon's texture route. But shuffled bridges come close (1 of
20 more extreme at L4, 2 at L8), because anything mapped into the class-name span has a large projection on a
direction built from class names. The loudness change leans *steady* too (−0.15 / −0.17). Loudness along
*loud − quiet* at L8 repeats Stage 12 (+0.045, p 0.048).

How the predictions did:

1. **Fails for the peak** (L0, not L2–L4). **Holds for L14**, the lowest.
2. **Fails, reversed.** Bridged silence makes the gap read *closer*. Empty gaps do nothing. The words barely do it.
3. **Half holds.** The duration effect is larger at L4, but the hard cut reaches p 0.048 only at L8.
4. **Holds as numbers, not as an answer.** *long − short* lies almost entirely outside the bridge's reach, and its
   cosine with *lasted* is low. The duration change leans along *burst − steady*, but not beyond what shuffled
   bridges do.

## Stage 14: two doors — where a sense enters, and whether it reaches the workspace (`doors.py`)

*3 December 2026, noon.* Stage 13 put the door at the bottom of Qwen. Sol's reading: a representation that is ready to
be *sent* is not necessarily one that is ready to be *received*. The organ supplies evidence, and the receiver's own
early layers turn it into a concept. Four tests:

- **A. Late swap.** Separates "binding happens early" from "deep activations carry their source sentence". The words
  *cow then engine* are written in. At layer l the states of the two word positions are swapped, and Qwen runs on.
  - A swap index of +1 means the swap changed nothing: the order was already bound elsewhere.
  - A swap index of −1 means the answer flipped: identity is still read from those positions.
  - Layers: L0, L2, L4, L8, L14, L20.
- **B. The true embedding.** The sound enters as a row of the embedding table, with the bridge aimed at the class
  name's own embedding (no calibration sentence at all), against L0. Is a sound becoming a pseudo-word?
- **C. Silence gets a name.** The gap test at L0 with one extra anchor in the bridge: AST near-silence → Qwen's own
  *silence*. Anchored silence, unanchored silence and empty gaps, under two questions (*close or far?* and *did a long
  time pass?*), each beside the written words, so that a weak question shows as weak.
- **D. Does the sound reach the workspace? (Neon, Sol)** *"Sound: X / What made this sound?"*, with no candidate names
  in the prompt.
  - The sound enters at the embedding or at L0, through a bridge fitted without its own class.
  - The J-lens reads the slot and the last position at L8, L14 and L18 (J for L14 and L18 is computed once, then
    cached).
  - The score is the rank of the class's word among ~24k words, against shuffled bridges, the bare placeholder, Qwen's
    own activation in the slot, and the word itself written in.
  - Detection is not mediation: ablating the word that rises is the step after.

### Predictions, written before any run

1. **A:** the swap index is negative at L0–L2 and crosses zero by L8: "first … then …" is fixed in the sensory band.
   By L14 a swap barely matters (index above +0.5).
2. **B:** the embedding is at least as good as L0 for order. Its oracle is the written word itself, so the oracle is
   the highest yet.
3. **C:** with *silence* anchored, a longer gap reads as farther (positive). Unanchored stays negative, as in Stage 13.
   *Did a long time pass?* is more readable from the words than *close or far?*.
4. **D:** from the L0 door, the class's word rises in the J-lens at L14 at the slot, well above shuffled bridges
   (median corrected rank under 1,000 against several thousand), but far below the written word.

```
python3.13 doors.py
```

About 45–70 minutes on the 3060 (most of it computing J at L14 and L18 the first time); `--skip D` makes it 20 minutes.

### Stage 14 result (3 December 2026; 20 shuffled bridges in A–C, 3 shuffled sets in D)

**The sound reaches Qwen's workspace on its own.** Entering as a row of the embedding table, with no candidate names in
the prompt, the right class word rises in the middle layers' J-lens at the sound's slot, deeper layer by deeper layer,
far above shuffled bridges. The late swap also places where "first … then …" gets fixed: between L8 and L14, at the
edge of the workspace. The gap test is dead at this model size: even the written words cannot read it.

**A. Late swap** (the words written in; reading before any swap: median +3.88 nats). Swap index = reading after the
two word positions swap states at layer l, divided by before:

| swap at | L0 | L2 | L4 | L8 | L14 | L20 |
|---|---|---|---|---|---|---|
| median swap index | **−0.94** | **−0.98** | **−0.89** | −0.38 | **+0.74** | +0.98 |

The same in all 11 pairs. Up to L4 the answer is still read straight from the two word positions: swap them and the
answer flips. By L14 the order sits somewhere else, and a swap barely matters. The crossing falls between L8 and L14,
which for Qwen3-1.7B (28 layers) is where Gurnee et al. put the edge between the sensory band and the workspace.

So both readings of Stage 13's falling oracle were partly right. At L14 a patch is too late: the order is already
bound elsewhere, and that explains the oracle's 0.22. At L8 the positions still carry most of the identity (index
−0.38), yet the oracle there read only 1.0 of the words' 3.9. That part is the context its activations carry from the
calibration sentence.

**B. The true embedding** (order reading, nats):

| entering at | sound, all pairs | cross-kind | within-kind | pairs at the floor | oracle |
|---|---|---|---|---|---|
| **embedding** | **+0.442** | **+0.686** | +0.016 | 6 | **3.88 = the written words** |
| L0 (after block 0) | +0.355 | +0.441 | +0.206 | 6 | 3.00 |

Patching the embedding is exactly writing the word (the oracle equals the text reading, to the last digit), so a
sound entering there is a pseudo-word. Across kinds it reads order at 18% of a real word. Within kinds it does nothing
at the embedding, but +0.21 at L0: block 0 adds something that helps close pairs, and I do not know what.

**C. Silence gets a name.** Nothing moved. Anchored silence −0.04 nats/slot (p 0.57), unanchored −0.10 (below every
shuffle), empty +0.06 (p 0.81). The cause is upstream: with the words written in, *close or far?* moves +0.02 per slot
and *did a long time pass?* −0.07, the wrong way. Qwen3-1.7B does not read the length of a gap from this prompt even in
its own language. Whether a bridge carries time between events cannot be tested with this receiver and this question.

**D. Does the sound reach the workspace?** *"Sound: X / What made this sound?"*, no names. The bridge is fitted without
the clip's own class. Corrected median rank of the class's word among 24,148 words in the J-lens (absolute rank, and
share of clips in the top 100, in brackets):

| door | read at the slot | L8 | L14 | L18 |
|---|---|---|---|---|
| **embedding** | sound | 2,537 (349; 27%) | 1,834 (185; 41%) | **1,267 (134; 45%)** |
| | shuffled (3 sets) | 9,100–10,300 (1,080; 4%) | 8,700–9,900 (599; 7%) | 8,700–9,600 (632; 15%) |
| L0 | sound | 2,870 (767; 20%) | 2,748 (268; 34%) | 1,779 (233; 35%) |
| | shuffled | 9,200–10,800 | 8,700–9,900 | 9,100–9,500 |
| | the word written in | 0 | 0 | 0 |

The class's word rises in the J-lens as the sound moves up through Qwen, from L8 to L18, from either door. At L18,
with the sound entering at the embedding, the right word is among the top 100 of 24,148 for 45% of clips by absolute
rank (24% by corrected rank); shuffled bridges reach it for 15%, and the bare placeholder for 4%. Nothing in the prompt names it. Read at the last position (the end of the question) the
signal is weak (corrected 4,300–9,800), but there even the written word reaches only 537 at L18, so the question's end
is not where Qwen holds the answer at this size.

This is what Neon and Sol asked for: a sound that enters at the bottom shows up in the workspace as its concept, the
way a word does, and more so with depth. It is detection, not mediation. Whether that J-space content is what Qwen
uses to answer is the ablation test, still to run.

How the predictions did:

1. **Half holds.** The swap index is about −0.9 through L4 and +0.74 at L14, but it does not cross zero by L8
   (−0.38): the binding happens between L8 and L14, later than I said.
2. **Holds.** The embedding beats L0 for order, and its oracle is exactly the written word.
3. **Fails.** Anchoring silence did not make a longer gap read as farther. Neither question is readable even from the
   words.
4. **Half holds.** The class word rises far above shuffled bridges, and far below the written word. But its median
   corrected rank at L14 is 1,834 (embedding) and 2,748 (L0), not under 1,000; only by L18 does it approach that
   (1,267).

## Stage 15: does Qwen *use* the sound's concept? (`ablate.py`)

*3 December 2026, afternoon.* Stage 14 detected the concept; this tests use. Gurnee et al.'s strongest evidence for a
workspace is that swapping the internal *spider* for *ant* changes the answer to "how many legs?" from eight to six,
with neither animal named. Sol's version for a sound:

- **The input.** The sound of an animal or a machine enters at the embedding, through one bridge per pair fitted
  without both classes, so the choice of bridge carries no identity (Sol's control). There are 8 pairs: cow/engine,
  dog/rain, rooster/helicopter, cat/train, crying baby/chainsaw, sheep/airplane, pig/vacuum, frog/washing machine.
- **The questions.** Qwen is asked about a **property**, never naming anything: *"Was the thing that made this sound
  alive?"* (two phrasings, yes/no). Separately it is asked to name it (*"What made this sound? Answer: the"*,
  margin of the pair's two names). Separation = the animal clips' margin minus the machine clips'.
- **Interventions,** through the J-lens directions of the nearest cached J:
  - **ablate pair:** project out the two class words' directions;
  - **ablate top-16:** project out the 16 directions most active at the slot (label-free);
  - **swap:** a norm-keeping reflection that turns the animal's direction into the machine's and back;
  - each against its own **random-word** control (2 words, 16 words, a swap between two random words; 5 draws each).
- **Where.** At L8, L14, L18, and at every layer L6–L20 (does Qwen regenerate a concept removed once?). Over the slot
  alone, and for the fixed-direction kinds also over the slot *and every position after it*, since Stage 14's late
  swap showed the content leaves the slot between L8 and L14.
- **The native oracle.** The same interventions on the word written in the slot (*"Sound: cow"*). If ablation breaks
  the written word too, it is breaking Qwen's language, not only our bridge.

### Predictions, written before any run

1. **The property crosses intact:** animal sounds get more *alive* than machine sounds (p ≤ 0.05 against shuffled
   bridges). The name separation is positive too.
2. **Naming is fragile, the property is not.** Ablating the pair's two directions cuts the name separation by half or
   more, but the *alive* separation keeps most of it (retention above 0.6), because many directions carry "animal".
   Ablating the top 16 does more to both. Random-word controls keep both above 0.8.
3. **Once is not enough.** One layer at the slot does little; every layer from L6 to L20 does much more, and "+after"
   more than the slot alone at L14 and L18.
4. **The swap redirects the property** in part: *alive* retention below 0.5 at L6–L20 +after, the random swap above
   0.8. That would be the spider-and-ant result for a sound.
5. **The written words behave the same way, more strongly.** If they do not move under an intervention that moves the
   sound, the sound's concept is more fragile than a word's.

```
python3.13 ablate.py
```

About 20–40 minutes; it reuses the J of Stages 9 and 14 (L8, L14, L18).

### Stage 15 result (3 December 2026; 8 animal/machine pairs, 20 shuffled bridges, 5 draws per random control)

**The property crosses almost as well as a word, and it does not travel through the sound's name.** Animal sounds make
Qwen say *alive*, machine sounds *not alive*, at 85% of the separation the written words give. Swapping or removing the
class words' directions in the J-lens breaks the *naming* (down to 12% of intact) and leaves *alive* untouched (92–100%).

**Intact** (separation = animal clips' margin minus the other's, nats; one bridge per pair, without both classes):

| | *alive?* (yes − no) | name (animal − other) |
|---|---|---|
| sound | **+1.79** (p 0.048; AUC 0.94–1.00 in every pair; 6 of 8 pairs at the floor) | +3.32 (p 0.048) |
| words written in | +2.11 | +16.3 |

The sound's *alive* separation is 85% of the word's. Its name separation is 20% of the word's. Nothing in the prompt
named either thing. This is the strongest single result of the project so far: a sound made Qwen reason about a
property of its source, nearly as well as reading the source's name.

**Interventions** (retention = separation after / intact; random controls are the mean of 5 draws):

| intervention | sound *alive* | sound name | words *alive* | words name |
|---|---|---|---|---|
| ablate the pair's 2 directions, every layer L6–L20 | 1.02 | **0.34** | 0.90 | 0.66 |
| … over the slot and every later position | 1.61 * | **0.27** | 1.57 * | 1.07 * |
| random 2 words, L6–L20 | 1.02 | 1.00 | 0.99 | 1.01 |
| ablate the top 16 at the slot, L6–L20 | 0.92 | 0.94 | 0.93 | 0.88 |
| random 16 words, L6–L20 | 0.95 | 0.89 | 0.91 | 0.98 |
| **swap** animal ↔ machine, L8 only | 0.97 | 0.46 | **0.62** | 0.54 |
| **swap**, L18 slot and after | 0.98 | **0.12** | 0.96 | 0.47 |
| **swap**, L6–L20 | 0.95 | 0.30 | 0.81 | 0.52 |
| **swap**, L6–L20 slot and after | 0.92 | 0.24 | 0.79 | 0.50 |
| random swap, any layer set | 0.97–1.01 | 0.97–0.99 | 0.96–1.02 | 0.99–1.01 |

\* Removing any two J-directions over the question and answer positions inflates every margin; the random-2 control
does it too (1.43–1.91), so those rows say nothing about the concept.

What it shows:

- **The naming runs through the class words' directions.** Swapping *cow* ↔ *engine* in the J-lens cuts the sound's
  name separation to 12–46%; random swaps leave it at 97–99%. This was expected: J-lens directions are built to move
  the next word.
- **The property does not.** No intervention moves the sound's *alive* separation beyond its random control. The
  animal-ness of the sound reaches the answer by some route other than *cow*'s workspace direction.
- **For written words, partly the same.** At L8 the swap cuts the words' *alive* to 62%, but from L14 on it does
  nothing (0.96–1.03): by then Qwen holds *alive* elsewhere for its own words too. So the single-direction swap is a
  weak tool for a property at this size, and the sound and the word differ at one place only: at L8 the word's
  property still runs partly through its name, and the sound's does not (0.97).

This fits everything since MustDoCombos: the **kind** crosses (animal, machine) and the **member** less (*cow*). The
sound carries "animal" in directions that are not *cow*. The spider→ant test swapped one animal for another, where the
property (legs) belongs to the member. Here the property belongs to the kind, and we swapped members.

How the predictions did:

1. **Holds.** *alive* crosses strongly (p 0.048), and so does the name.
2. **Half holds.** Naming is fragile (34% after ablating the pair at L6–L20) and the property is not (102%). Random
   controls stay above 0.8. But ablating the top 16 did *not* do more to either (0.92, 0.94).
3. **Holds for naming only.** Every layer beats one layer (34% against 69–75%), and slot-and-after is what drives the
   L18 swap down to 12%. The property does not move under any of them.
4. **Fails.** The swap did not redirect the property (92–100% retained). There was no spider→ant result for *alive*.
5. **Mixed.** The written word's *alive* moves at L8 where the sound's does not. The sound's name is more fragile than
   the word's (12–46% against 47–64%).

**Next:** swap the **kind**, not the member. Use the J-lens direction of *animal* against *machine* (or the mean of the
animal class words against the machine ones), and test whether *alive* follows.

## Where we stopped (3 December 2026) — for whoever picks this up

Two days, fifteen stages, one RTX 3060, frozen models only. Antti ran everything. Sol, Astra and Neon reviewed every
result, and Claude wrote the code. What we would bet on, what leaks, and what is open:

**Holds (beats shuffled bridges, replicated or controlled):**
- A sound can enter a frozen language model through a bridge fitted only on sound *names* and change its answers about
  things the bridge never saw. Turning down **the same recording** moves Qwen toward *quiet* (p 0.005, 0 of 200
  shuffles). Animal against machine sounds move *"was it alive?"* at 85% of the written word's separation, with
  nothing named in the prompt and both classes held out of the bridge.
- **Where it enters matters more than where it aligns.** The order of two sounds reads 4× better at the input
  embedding than at L8 and 11× better than at L14. A late swap on written words shows why: "first … then …" leaves
  the word positions between L8 and L14.
- A sound entering at the bottom becomes readable as its class word in the middle layers' J-lens (rank ~1,300 of
  24k at L18, against ~9,000 shuffled), more so with depth.
- **The kind crosses, the member less.** This held in every form we measured it (MustDoCombos to Stage 15). Naming
  runs through the class word's J-direction; *alive* does not.

**Leaks we know of (Neon's and Astra's audit):**
- The hearing model (AST) was initialized from ImageNet vision weights, so the vision–hearing agreement is not two
  independent learners.
- AudioSet's labels include *Animal*, *Vehicle* and *Livestock*. The ear was taught human kinds, so "alive crosses"
  is partly our vocabulary in the ear. The bridge is anchored on human words too.
- The physical edits (loudness, duration) and the order results do not depend on either leak.

**Overturned on the way** (kept in the stages above): "Qwen sums slots into loudness" (it was the silence vectors);
"the early layer reverses cow/sheep" (noise); "duration does not cross along Qwen's word" says more about a bridge
that reaches only 2–10% of Qwen's duration words than about clocks.

**Open, in the order we would do them:**
1. **A clean ear.** Swap AST for EnCodec (trained only to compress sound: no labels, no ImageNet) and a plain
   spectrogram baseline, then rerun *alive?*, loudness and naming. This separates the world from our taxonomy.
2. **Both axes of the map.** Anchor the bridge on quality words (hum, hiss, rumble, clang) as well as sources, and
   ask a quality question and a source question of the same sound.
3. **The kind swap.** Swap *animal* ↔ *machine* (directions built from other classes) and see whether *alive*
   follows: the spider→ant test at the level where the sound carries its meaning.
4. **Curvature of the correspondence.** Fit local rotations between senses per region (animals, vehicles,
   instruments) and carry a change around a loop. The leftover turn (holonomy) measures where senses carve the world
   differently. Also look for a BBP-style knee in transfer against eigenvalue.
5. **Time between events** needs a bigger receiver. Qwen3-1.7B cannot read the length of a gap even from written words.

Do not hype. Do not lie. Just show. Good luck.

## Run (Windows, RTX 3060)

Clone this repo next to `PlatonicDreamProjector`, whose `runs\qwen17\jspace.npz` holds Qwen's J. Then:

```
pip install -r requirements.txt
python3.13 extract.py      REM downloads the ViT (~350 MB), the AST (~350 MB), Imagenette and ESC-50 parts
python3.13 analyze.py
python3.13 steer.py        REM or --dirs LA,AL for just language <-> hearing
python3.13 perceive.py --word dog --dream
python3.13 listen.py --gen
python3.13 tci.py
python3.13 stream.py --esc church_bells
python3.13 audit.py
python3.13 layers.py
python3.13 workspace.py    REM computes and caches Qwen's J at layer 8 the first time
python3.13 quietshort.py
python3.13 sequence.py
python3.13 slotclock.py
python3.13 gaptime.py
python3.13 doors.py
python3.13 ablate.py
```

or `run_all.bat`. Your own photos or sounds can replace the datasets: `--images D:\THINGS`, `--audio D:\sounds`
(wav/flac/ogg). Results go to `results/` (commit those), and the heavy vectors to `runs/` (git-ignored).

## Checks (CPU, no downloads): `python tests/test_senses.py`

- On tiny random ViT and AST models, the J-lens vector predicts the first-order logit change of a small push added to every patch (relative error ~1e-4), and the steering hook touches patch tokens only, never CLS or distillation tokens.
- Label matching: head nouns, traps (*hot dog* is not a dog) and sound aliases (*Bark* → dog).
- On a planted world (three senses as different linear embeddings of one latent with private noise), the analysis finds the shared geometry, beats every shuffled control, and sends words round the triangle. Shuffled maps do not.
- Steering on linear stand-in receivers: the rotation reaches the own-vector ceiling; shuffled and random stay near zero.

`python tests/test_perceive.py`: on tiny random models, dreams raise the state cosine they optimise, the
differentiable front end matches the real extractor, and the relay runs end to end from a word, a sound file and an image through vision and
hearing stops. Language stops need Qwen and run only on the real machine.
`python tests/test_listen.py`: the state routes on a planted world (above).
`python tests/test_speech.py`: contrastive speech on a tiny Qwen3 (reference push = unpushed text exactly).
`python tests/test_sequence.py`: AST time columns are read in the right order, hard cuts and onsets are
placed correctly, order reading/salience and slopes have the right signs, the slot patcher changes only the
patched positions and what comes after, and `sequence.py` runs end to end on a tiny AST and a tiny Qwen3.
`python tests/test_slotclock.py`: time windows, cuts and the 2 × 2 main effects on planted numbers, then an end-to-end
run on the same tiny models.
`python tests/test_gaptime.py`: gap layouts, hard cuts and span shares on planted numbers, then an end-to-end run on
the same tiny models.
`python tests/test_doors.py`: swap index and anchored bridges on planted numbers; patching the embedding equals
writing the token (exactly); the late swap and an end-to-end run on a tiny Qwen3 with a stand-in J-lens.
`python tests/test_ablate.py`: projection leaves nothing along the removed directions, the reflection swaps two
directions and keeps norms, and an end-to-end run on a tiny Qwen3 where the swap flips the written word's name.
`python tests/test_tci.py`: the phase vocoder keeps pitch (439 Hz) while scaling length by √3 either way, and the
cross-context machinery recovers planted moving-average windows (0.1/0.3/0.8 s → 0.10/0.23/0.55 s). The simple 0.75
threshold under-reads long windows by about a third. The paper uses a parametric fit, and the windows here should be
read as a monotone index.

## Lineage

[PlatonicDreamProjector](https://github.com/anttiluode/PlatonicDreamProjector) (Qwen → SDXL),
[MustDoCombos](https://github.com/anttiluode/MustDoCombos) (grain, slots, context), SyntheticQualia's cross-sensory
binding question, WidePresent and PresentMoment (event density is not a clock; time as the shape of the
present state), TuftSheet (local contexts under one sheet), Sihti (what crosses and what stays private).
