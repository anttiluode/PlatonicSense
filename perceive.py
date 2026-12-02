"""Stage 4 - send one thing through the senses and look, listen and read what arrives. (GPU)

    python perceive.py --word dog                       Qwen thinks "dog" -> vision -> hearing -> Qwen
    python perceive.py --word bell --path LAL           language -> hearing -> language
    python perceive.py --sound D:\\clips\\bark.wav       the hearing model hears a clip -> Qwen speaks
    python perceive.py --image D:\\THINGS\\cat.jpg       the vision model sees a photo  -> hearing -> Qwen
    python perceive.py --word dog --dream              + paint and sing what vision and hearing received

The path is a relay. At every stop the arriving vector is real input to that model's
forward pass, not just a matrix product:

  start      L word : its J-space vector in Qwen
             sound  : the AST's own reaction to the clip (logits minus the average reaction
                      to ordinary clips), written as the weighted mean of its words' J-vectors
             image  : the same for the ViT
  crossing   a Procrustes map fitted WITHOUT the start word (or its plural/singular), nor any
             word that an earlier stop perceived; the push is r * d/|d|, r = the receiver's
             median state norm (steer.py's push), times --scale
  each stop  the receiver is steered on ordinary inputs (ESC-50 clips, Imagenette photos,
             WikiText windows). What it now perceives = rise of every output (all 527 AudioSet
             labels, all 1000 ImageNet labels, Qwen's whole vocabulary) MINUS the average rise
             when other source words arrive through the same map at the same size, so hubs
             ("anything from hearing raises grunt") are removed.
             That percept, as the weighted mean J-vector of its top words, crosses on.
  last stop  in Qwen: the most-raised tokens, and sampled text with the push on the prompt
             (Qwen then writes freely), next to the same seed unpushed and pushed randomly.
  --dream    at vision and hearing stops: an image / a waveform optimised so the model's own
             state moves along what it received (dreams.py; the waveform through a differentiable
             copy of the AST's feature extractor, so no inversion), then fed back to the same
             model unpushed through its real preprocessing: does it recognise its dream?

Everything goes to perceive/<name>/: report.txt, report.html (open it: pictures, players,
text), dream_V.png, dream_A.wav.
"""

import argparse
import base64
import html
import io
import json
import os
import re

import numpy as np
import torch

from common import DEFAULT_PROJECTOR, add_projector_to_path, kind_of
from analyze import Hop

NAMES = {"L": "language", "V": "vision", "A": "hearing"}
PROMPTS = {"A": "The sound I just heard was", "V": "In the picture I saw", "L": "I keep thinking about"}


class Log:
    def __init__(self):
        self.lines, self.html = [], []

    def __call__(self, s=""):
        print(s, flush=True)
        self.lines.append(s)
        self.html.append(f"<pre>{html.escape(s)}</pre>")

    def raw(self, h):
        self.html.append(h)


def stems(w):
    out = {w, w + "s", w + "es"}
    if w.endswith("es"):
        out.add(w[:-2])
    if w.endswith("s"):
        out.add(w[:-1])
    return out


# ------------------------------------------------------------------ receivers
class Senses:
    """Lazily loaded receivers with their ordinary inputs and random-push baselines."""

    def __init__(self, a, S, con, meta, device):
        self.a, self.S, self.con, self.meta, self.dev = a, S, con, meta, device
        self.cache = {}

    def get(self, s):
        if s in self.cache:
            return self.cache[s]
        from receivers import (QwenReceiver, audio_batches, get_audio, get_images, image_batches,
                               load_audio, load_vision)
        a, meta = self.a, self.meta
        R = dict(sense=s)
        if s == "A":
            m, proc = load_audio(meta["hearing"]["model"], self.dev, meta["depth"])
            R.update(model=m, proc=proc, batches=audio_batches(proc, get_audio(a.n, a.audio_set, seed=1)),
                     labels=m.labels, ids=self.con["hearing_ids"])
        elif s == "V":
            m, proc = load_vision(meta["vision"]["model"], self.dev, meta["depth"])
            R.update(model=m, proc=proc, batches=image_batches(proc, get_images(a.n, a.image_set, seed=1)),
                     labels=m.labels, ids=self.con["vision_ids"])
        else:
            from jlens import get_contexts, load_lm
            tok, lm = load_lm(meta["language"]["model"], self.dev)
            q = QwenReceiver(lm, meta["language"]["layer"], self.dev)
            ctx = get_contexts(tok, 4, 128, seed=1)
            tokL = {w: int(t) for w, t in zip(self.S["L"]["words"], self.S["L"]["tok"])}
            R.update(model=q, tok=tok, ctx=ctx, tokL=tokL)
        R["r"] = self.norm(R)
        R["base"] = self.react(R, None)
        rng = np.random.default_rng(123)
        dim = self.S[s]["V"].shape[1]
        rand = []
        for _ in range(4):
            v = rng.normal(size=dim)
            rand.append(self.react(R, R["r"] * a.scale * v / np.linalg.norm(v)) - R["base"])
        R["rand"] = np.mean(rand, 0)
        if s in "AV":
            from dreams import mean_patch_state
            R["mu"] = mean_patch_state(R["model"], R["batches"]).to(self.dev)
        self.cache[s] = R
        return R

    def norm(self, R):
        if R["sense"] == "L":
            return R["model"].state_norm(R["ctx"])
        return R["model"].patch_norm(R["batches"])

    def react(self, R, add):
        if R["sense"] == "L":
            return R["model"].mean_logits(R["ctx"], add)
        return R["model"].logits(R["batches"], add).mean(0)


def word_scores(R, S, spec):
    s = R["sense"]
    if s == "L":
        return {w: float(spec[t]) for w, t in R["tokL"].items()}
    return {w: float(np.mean([spec[c] for c in R["ids"][w]])) for w in S[s]["words"] if w in R["ids"]}


def top_outputs(R, spec, k=12):
    idx = np.argsort(-spec)[:k]
    if R["sense"] == "L":
        return [(R["tok"].decode([int(i)]).strip() or repr(R["tok"].decode([int(i)])), float(spec[i])) for i in idx]
    return [(R["labels"][int(i)], float(spec[i])) for i in idx]


def percept_vector(S, s, scores, k, hold):
    """Weighted mean J-vector of the k most-raised words (positive rises only)."""
    top = [(w, v) for w, v in sorted(scores.items(), key=lambda t: -t[1]) if v > 0][:k]
    if not top:
        return None, []
    idx = {w: i for i, w in enumerate(S[s]["words"])}
    W = np.array([v for _, v in top])
    x = (W[:, None] * S[s]["V"][[idx[w] for w, _ in top]]).sum(0) / W.sum()
    return x, top


# ------------------------------------------------------------------ main relay
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--word", help="a word Qwen knows (see runs/concepts.json); --from picks its sense")
    src.add_argument("--sound", help="a wav/flac/ogg file")
    src.add_argument("--image", help="a jpg/png file")
    ap.add_argument("--from", dest="src", default="L", choices="LVA", help="sense of --word (default L)")
    ap.add_argument("--path", default=None, help="e.g. LVAL (default: word LVAL, sound AL, image VAL)")
    ap.add_argument("--scale", type=float, default=1.0, help="push = scale * receiver's median state norm")
    ap.add_argument("--k", type=int, default=6, help="percept words carried to the next stop")
    ap.add_argument("--dream", action="store_true", help="paint / sing what vision and hearing received")
    ap.add_argument("--dream-steps", type=int, default=256)
    ap.add_argument("--dream-jitter", type=int, default=8, help="pixels of random shift per step (0 = sharper "
                    "for the model, noisier for you)")
    ap.add_argument("--gen-scales", default="0.5,1,2", help="push sizes for Qwen's sampled text (prompt only)")
    ap.add_argument("--hub", type=int, default=6, help="source words whose crossing is averaged as the baseline")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--senses", default="runs/senses.npz")
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--concepts", default="runs/concepts.json")
    ap.add_argument("--images", dest="image_set", default=None, help="folder of ordinary photos for vision stops")
    ap.add_argument("--audio", dest="audio_set", default=None, help="folder of ordinary clips for hearing stops")
    ap.add_argument("--n", type=int, default=16, help="ordinary inputs per stop")
    ap.add_argument("--out", default="perceive")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    from common import load_senses
    S = load_senses(a.senses)
    con = json.load(open(a.concepts, encoding="utf-8"))
    meta = json.load(open(a.meta, encoding="utf-8"))
    kinds = kind_of()
    senses = Senses(a, S, con, meta, dev)

    if a.word:
        first, path = a.src, a.path or ("LVAL" if a.src == "L" else f"{a.src}L")
        name = a.word
    elif a.sound:
        first, path, name = "A", a.path or "AL", os.path.splitext(os.path.basename(a.sound))[0]
    else:
        first, path, name = "V", a.path or "VAL", os.path.splitext(os.path.basename(a.image))[0]
    stops = [c for c in path.upper() if c in "LVA"]           # "LAL", "L-A-L" or "L>A>L" (quote > in a shell)
    if stops[0] != first or any(s not in NAMES for s in stops) or len(stops) < 2:
        raise SystemExit(f"--path must start with {first} and use L, V, A, e.g. LVAL (got {path})")
    out = os.path.join(a.out, re.sub(r"[^\w.-]+", "_", f"{name}_{'-'.join(stops)}"))
    os.makedirs(out, exist_ok=True)
    log = Log()
    log(f"PlatonicSense relay: {name}  path {' -> '.join(NAMES[s] for s in stops)}  push {a.scale} x median norm")

    # ---- the start
    hold = set()
    if a.word:
        w = a.word.lower()
        if w not in S[first]["words"]:
            near = [x for x in S[first]["words"] if x.startswith(w[:3])][:12]
            raise SystemExit(f"'{w}' is not a {NAMES[first]} word here. Similar: {near}")
        hold |= stems(w)
        x = S[first]["V"][S[first]["words"].index(w)]
        target = w
        log(f"\n[start] {NAMES[first]}'s J-vector for '{w}' (kind: {kinds.get(w, '-')}); "
            f"every map below is fitted without {sorted(hold & set(sum((S[s]['words'] for s in 'LVA'), [])))}")
    else:
        R = senses.get(first)
        m = R["model"]
        from receivers import audio_batches, image_batches
        if a.sound:
            import soundfile as sf
            from scipy.signal import resample_poly
            wav, sr = sf.read(a.sound, dtype="float32")
            wav = wav.mean(1) if wav.ndim > 1 else wav
            if sr != 16000:
                g = np.gcd(int(sr), 16000)
                wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
            b = audio_batches(R["proc"], [wav])
        else:
            from PIL import Image
            img = Image.open(a.image).convert("RGB")
            b = image_batches(R["proc"], [img])
            buf = io.BytesIO()
            img.thumbnail((320, 320))
            img.save(buf, "PNG")
            log.raw(f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">')
        spec = m.logits(b).mean(0) - R["base"]
        log(f"\n[start] what {NAMES[first]} itself makes of the input (rise over its ordinary inputs):")
        log("   " + ", ".join(f"{l} {v:+.1f}" for l, v in top_outputs(R, spec, 8)))
        x, top = percept_vector(S, first, word_scores(R, S, spec), a.k, hold)
        target = top[0][0] if top else None
        for t, _ in top:
            hold |= stems(t)
        log(f"   carried on as its words: {', '.join(f'{t} ({v:+.1f})' for t, v in top)}"
            f"  (all held out of the maps below)")

    # ---- the relay
    summary = []
    for hop, (s0, s1) in enumerate(zip(stops[:-1], stops[1:]), 1):
        H = Hop(S, s0, s1, hold)
        dvec = (x - H.mx) @ H.R.T
        R = senses.get(s1)
        push = R["r"] * a.scale * dvec / (np.linalg.norm(dvec) + 1e-12)
        dz = senses.react(R, push) - R["base"]
        # baseline: what ANY word arriving through this same map does (hubs such as 'grunt')
        rngh = np.random.default_rng(11 + hop)
        pool = [w for w in S[s0]["words"] if w in set(S[s1]["words"]) and w not in hold]
        hub = []
        for w in rngh.choice(pool, min(a.hub, len(pool)), replace=False):
            v = (S[s0]["V"][S[s0]["words"].index(w)] - H.mx) @ H.R.T
            hub.append(senses.react(R, R["r"] * a.scale * v / (np.linalg.norm(v) + 1e-12)) - R["base"])
        hub = np.mean(hub, 0)
        spec = dz - hub
        log(f"\n[stop {hop}] {NAMES[s0]} -> {NAMES[s1]}  (map fitted on {H.n} shared words)")
        log(f"   what {NAMES[s1]} now perceives, beyond what any word arriving from {NAMES[s0]} does:")
        for l, v in top_outputs(R, spec, 12):
            log(f"      {v:+7.2f}  {l}")
        log("   any random push raises:          " + ", ".join(l for l, _ in top_outputs(R, R["rand"], 5)))
        log(f"   any word from {NAMES[s0]} raises: " + ", ".join(l for l, _ in top_outputs(R, hub, 5)))
        sc = word_scores(R, S, spec)
        if target and target in sc:
            rank = 1 + sum(v > sc[target] for v in sc.values())
            log(f"   '{target}' is #{rank} of {len(sc)} {NAMES[s1]} words")
            summary.append(f"{NAMES[s1]}: '{target}' #{rank}/{len(sc)}")
        if target and kinds.get(target):
            kk = kinds[target]
            topw = sorted(sc, key=lambda t: -sc[t])[:10]
            same = [t for t in topw if kinds.get(t) == kk]
            log(f"   of its 10 top words, {len(same)} are {kk}s: {', '.join(same) or '-'}")

        if a.dream and s1 in "AV":
            from dreams import dream_image, dream_wave
            m = R["model"]
            if s1 == "V":
                img, c, z = dream_image(m, dvec, R["mu"], steps=a.dream_steps, jitter=a.dream_jitter)
                p = os.path.join(out, f"dream_V_stop{hop}.png")
                img.save(p)
                zz = z - R["base"]
                log(f"   [dream] {p}: state cos with what arrived {c:+.2f}; the ViT, unpushed, sees: "
                    + ", ".join(f"{l} {v:+.1f}" for l, v in top_outputs(R, zz, 5)))
                buf = io.BytesIO()
                img.save(buf, "PNG")
                log.raw(f'<p>vision dream, stop {hop}</p><img src="data:image/png;base64,'
                        f'{base64.b64encode(buf.getvalue()).decode()}">')
            else:
                wav, c, z = dream_wave(m, dvec, R["mu"], steps=a.dream_steps)
                p = os.path.join(out, f"dream_A_stop{hop}.wav")
                import soundfile as sf
                sf.write(p, wav, 16000)
                from receivers import audio_batches
                z2 = m.logits(audio_batches(R["proc"], [wav])).mean(0) - R["base"]   # the real extractor
                log(f"   [dream] {p}: state cos with what arrived {c:+.2f}")
                log("      the AST, unpushed, hears the wave as: "
                    + ", ".join(f"{l} {v:+.1f}" for l, v in top_outputs(R, z2, 6)))
                buf = io.BytesIO()
                sf.write(buf, wav, 16000, format="WAV")
                log.raw(f'<p>hearing dream, stop {hop}</p><audio controls src="data:audio/wav;base64,'
                        f'{base64.b64encode(buf.getvalue()).decode()}"></audio>')

        if s1 == "L" and hop == len(stops) - 1:
            q, tok = R["model"], R["tok"]
            prompt = a.prompt or PROMPTS[s0]
            rng = np.random.default_rng(7)
            rv = rng.normal(size=dvec.shape[0])
            log(f"\n   Qwen, sampled (same seed in every line; the push is on the prompt only), prompt: \"{prompt}\"")
            log(f"      unpushed      : {q.generate(tok, prompt).strip()}")
            for g in [float(t) for t in a.gen_scales.split(",")]:
                gp = R["r"] * g * dvec / np.linalg.norm(dvec)
                log(f"      push {g:<4}     : {q.generate(tok, prompt, gp).strip()}")
            g = max(float(t) for t in a.gen_scales.split(","))
            log(f"      random {g:<4}   : {q.generate(tok, prompt, R['r'] * g * rv / np.linalg.norm(rv)).strip()}")

        if hop < len(stops) - 1:
            x, top = percept_vector(S, s1, sc, a.k, hold)
            if x is None:
                log("   nothing rose; the relay stops here")
                break
            log(f"   carried on: {', '.join(f'{t} ({v:+.1f})' for t, v in top)}  (now held out too)")
            for t, _ in top:
                hold |= stems(t)

    if summary:
        log("\n[summary] " + " | ".join(summary))
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log.lines) + "\n")
    with open(os.path.join(out, "report.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset=utf-8><title>PlatonicSense relay</title><style>"
                "body{font:14px/1.4 system-ui;max-width:900px;margin:24px auto;padding:0 16px;background:#fafaf7}"
                "pre{margin:0;white-space:pre-wrap}img{max-width:320px;margin:8px 0;border:1px solid #ccc}"
                "audio{display:block;margin:8px 0}</style>" + "\n".join(log.html))
    print(f"\n[saved] {out}/report.txt and report.html")


if __name__ == "__main__":
    main()
