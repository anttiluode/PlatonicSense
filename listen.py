"""Stage 5 - Sol's test: can Qwen hear a real sound from the hearing model's ACTIVATIONS? (GPU)

Up to now a sound reached Qwen through the hearing model's class decisions (its logits named
words, the words' J-vectors crossed). Here the AST's internal state for a real ESC-50 clip
crosses with no label, no word list and no classifier output in the way:

  route        what leaves the hearing model                     map into Qwen
  -----------  ------------------------------------------------  ------------------------------------------
  label        its logits -> top words -> their J-vectors         J-space map (Procrustes), class words out
  state-J      the clip's mean patch state at the lens block,     the SAME J-space map, never fitted on states
               minus the average clip                             (does J-geometry carry activations?)
  state-fit    the same state                                     a map fitted on the state centroids of the
                                                                  OTHER ESC-50 classes -> Qwen's J-vectors of
                                                                  their names (leave-one-class-out, ~40 pairs)

For every clip the class's own words (dog/bark for 'dog', bell/bells/church for 'church_bells',
...) are held out of every map. Then, with no candidate list given to Qwen:

  geometric : where the vector lands among all of Qwen's concept words (rank of the best of
              the class's words)
  causal    : Qwen steered with it on WikiText; which tokens of its WHOLE vocabulary rise most,
              against the average rise over all clips of that route (so "anything from
              hearing raises grunt" is removed); rank of the class's best word among ~English
              word tokens
  speech    : (--gen) for one clip per class, Qwen continues "The sound I just heard was" with the
              push on the prompt, contrastively: l(nothing) + gamma (l(this clip) - l(average clip))

And inside the hearing model alone: do its states live in its J-geometry? Gram correlation
between class state centroids and the AST's own J-vectors for those classes' words.

Controls: the same maps fitted on shuffled pairs (geometric and causal).

    python listen.py                       (4 clips per class, ~10 min)
    python listen.py --per-class 8 --gen   (and let Qwen speak for one clip per class)
"""

import argparse
import io
import json
import os
import re
import time

import numpy as np
import torch

from common import DEFAULT_PROJECTOR, add_projector_to_path, gram_corr, load_senses, procrustes, save_json

# ESC-50 class -> words that count as Qwen naming it (first single-token one is the class's name)
ESC_WORDS = {
    "dog": ["dog", "bark", "barking"], "rooster": ["rooster", "cock", "crow"], "pig": ["pig", "oink", "hog"],
    "cow": ["cow", "moo", "cattle"], "frog": ["frog", "croak", "toad"], "cat": ["cat", "meow", "kitten"],
    "hen": ["hen", "chicken", "cluck"], "insects": ["insect", "insects", "buzz", "bee", "fly"],
    "sheep": ["sheep", "bleat", "lamb"], "crow": ["crow", "caw", "raven"], "rain": ["rain", "rainfall"],
    "sea_waves": ["waves", "wave", "sea", "ocean", "surf"], "crackling_fire": ["fire", "crackle", "crackling"],
    "crickets": ["cricket", "crickets"], "chirping_birds": ["birds", "bird", "chirp", "chirping"],
    "water_drops": ["drip", "drops", "drop", "dripping"], "wind": ["wind", "windy"],
    "pouring_water": ["pour", "pouring", "water"], "toilet_flush": ["toilet", "flush"],
    "thunderstorm": ["thunder", "storm", "thunderstorm"], "crying_baby": ["baby", "crying", "cry", "infant"],
    "sneezing": ["sneeze", "sneezing"], "clapping": ["clap", "clapping", "applause"],
    "breathing": ["breathing", "breath", "breathe"], "coughing": ["cough", "coughing"],
    "footsteps": ["footsteps", "steps", "walking"], "laughing": ["laugh", "laughter", "laughing"],
    "brushing_teeth": ["teeth", "brushing", "toothbrush"], "snoring": ["snoring", "snore"],
    "drinking_sipping": ["drinking", "sip", "sipping", "drink"], "door_wood_knock": ["knock", "knocking"],
    "mouse_click": ["click", "clicking", "mouse"], "keyboard_typing": ["typing", "keyboard"],
    "door_wood_creaks": ["creak", "creaking", "squeak"], "can_opening": ["can", "opening"],
    "washing_machine": ["washing", "washer", "laundry"], "vacuum_cleaner": ["vacuum", "cleaner", "hoover"],
    "clock_alarm": ["alarm", "beeping", "beep"], "clock_tick": ["tick", "ticking", "clock"],
    "glass_breaking": ["glass", "shatter", "breaking"], "helicopter": ["helicopter"],
    "chainsaw": ["chainsaw", "saw"], "siren": ["siren", "sirens"], "car_horn": ["horn", "honk", "honking"],
    "engine": ["engine", "motor"], "train": ["train", "railway"], "church_bells": ["bell", "bells", "church"],
    "airplane": ["airplane", "plane", "aircraft", "jet"], "fireworks": ["fireworks", "firework", "explosion"],
    "hand_saw": ["saw", "sawing"],
}


def stems(w):
    out = {w, w + "s", w + "es"}
    if w.endswith("es"):
        out.add(w[:-2])
    if w.endswith("s"):
        out.add(w[:-1])
    return out


# ------------------------------------------------------------------ pure parts (tested on CPU)
class Map:
    """Procrustes between centred sets; apply() takes a displacement in the source."""

    def __init__(self, X, Y, shuffle=None):
        if shuffle is not None:
            Y = Y[shuffle.permutation(len(Y))]
        self.mx, self.my = X.mean(0), Y.mean(0)
        self.R = procrustes(X - self.mx, Y - self.my)

    def point(self, x):
        return (x - self.mx) @ self.R.T

    def disp(self, dx):
        return dx @ self.R.T


def j_map(S, hold, shuffle=None):
    """The hearing -> language J-space map on shared words minus the held-out ones."""
    iA = {w: i for i, w in enumerate(S["A"]["words"])}
    iL = {w: i for i, w in enumerate(S["L"]["words"])}
    ws = [w for w in S["A"]["words"] if w in iL and w not in hold]
    return Map(S["A"]["V"][[iA[w] for w in ws]], S["L"]["V"][[iL[w] for w in ws]], shuffle), len(ws)


def state_map(cents, LV, classes, held, hold, shuffle=None):
    """Fit class state centroids -> Qwen J-vectors of the class names, leaving `held` out and any
    class whose name is one of the held-out words."""
    tr = [c for c in classes if c != held and LV[c] is not None and not (LV[c][0] in hold)]
    return Map(np.array([cents[c] for c in tr]), np.array([LV[c][1] for c in tr]), shuffle), len(tr)


def rank_best(scores, cands, targets):
    """Rank (0 = top) of the best-placed target among candidate scores. Ties count half (a constant
    score vector gives every target the middle rank, not 0 - Sol caught the audit's mean-activation
    control scoring 0 for exactly that reason)."""
    best = None
    for t in targets:
        if t in cands:
            v = scores[cands[t]]
            r = float((scores > v).sum() + 0.5 * ((scores == v).sum() - 1))
            best = r if best is None else min(best, r)
    return best


def summarise(ranks, k=(1, 10, 100)):
    r = np.array([x for x in ranks if x is not None])
    if not len(r):
        return dict(n=0)
    out = dict(n=int(len(r)), median_rank=float(np.median(r)))
    for kk in k:
        out[f"top{kk}"] = float((r < kk).mean())
    return out


# ------------------------------------------------------------------ data
def get_esc(per_class, seed=0, hf="ashraq/esc50"):
    import soundfile as sf
    from datasets import Audio, load_dataset
    from scipy.signal import resample_poly
    ds = load_dataset(hf, split="train").cast_column("audio", Audio(decode=False))
    cats = ds["category"]
    rng = np.random.default_rng(seed)
    clips = []
    for c in sorted(set(cats)):
        idx = [i for i, x in enumerate(cats) if x == c]
        for i in rng.permutation(idx)[:per_class]:
            a = ds[int(i)]["audio"]
            x, r = sf.read(io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"], dtype="float32")
            x = x.mean(1) if x.ndim > 1 else x
            if r != 16000:
                g = np.gcd(int(r), 16000)
                x = resample_poly(x, 16000 // g, int(r) // g).astype(np.float32)
            clips.append((c, x))
    return clips


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--run", default=None, help="projector run with Qwen's J (default <projector>/runs/qwen17)")
    ap.add_argument("--senses", default="runs/senses.npz")
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--concepts", default="runs/concepts.json")
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--k", type=int, default=6, help="words in the label route's percept")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--gen", action="store_true", help="let Qwen speak for one clip per class")
    ap.add_argument("--gamma", type=float, default=1.5, help="contrastive speech strength")
    ap.add_argument("--out", default="results/listen.json")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    from jlens import effective_readout, get_contexts, load_lm
    from receivers import QwenReceiver, audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = a.run or os.path.join(a.projector, "runs", "qwen17")
    S = load_senses(a.senses)
    con = json.load(open(a.concepts, encoding="utf-8"))
    meta = json.load(open(a.meta, encoding="utf-8"))
    t0 = time.time()

    # ---- the hearing model on real clips: logits and states
    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])
    clips = get_esc(a.per_class)
    Z, H = [], []
    with torch.no_grad():
        for b in audio_batches(proc, [x for _, x in clips]):
            Z.append(ast._forward(b).cpu().numpy())
            H.append(ast.h[:, ast.n_prefix:, :].float().mean(1).cpu().numpy())
    ast.h = None
    Z, H = np.concatenate(Z), np.concatenate(H).astype(np.float64)
    cls = [c for c, _ in clips]
    dZ, dH = Z - Z.mean(0), H - H.mean(0)
    print(f"[hearing] {len(clips)} ESC-50 clips, {len(set(cls))} classes, states at block {ast.li} "
          f"({time.time() - t0:.0f}s)")
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()

    # ---- Qwen: vocabulary, class words, J-vectors for any word
    tok, lm = load_lm(meta["language"]["model"], dev)
    J = torch.as_tensor(np.load(os.path.join(run, "jspace.npz"))["J"]).float()

    def one_token(w):
        t = tok.encode(" " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(w) for w in ESC_WORDS[c])]
    targets = {c: [w for w in ESC_WORDS[c] if one_token(w)] for c in classes}
    words = list(S["L"]["words"])
    for c in classes:
        words += [w for w in targets[c] if w not in words]
    VL = (effective_readout(lm, [one_token(w) for w in words]) @ J).numpy().astype(np.float64)
    iW = {w: i for i, w in enumerate(words)}
    muL = VL.mean(0)
    VLn = (VL - muL) / (np.linalg.norm(VL - muL, axis=1, keepdims=True) + 1e-12)
    LV = {c: (targets[c][0], VL[iW[targets[c][0]]]) for c in classes}
    print(f"[language] {len(classes)} classes with a single-token name; {len(words)} candidate words")

    # ---- inside the hearing model: do states live in its own J-geometry?
    cents = {c: dH[[i for i, x in enumerate(cls) if x == c]].mean(0) for c in classes}
    iA = {w: i for i, w in enumerate(S["A"]["words"])}
    both = [c for c in classes if any(w in iA for w in targets[c])]
    Xs = np.array([cents[c] for c in both])
    Ys = np.array([S["A"]["V"][iA[next(w for w in targets[c] if w in iA)]] for c in both])
    rng = np.random.default_rng(0)
    g_real = gram_corr(Xs, Ys)
    g_null = float(np.percentile([gram_corr(Xs, Ys[rng.permutation(len(Ys))]) for _ in range(500)], 99))
    inside = dict(classes=len(both), gram=g_real, null99=g_null)
    print(f"[inside hearing] state centroids vs the AST's own J-vectors, {len(both)} classes: "
          f"Gram {g_real:+.3f} (shuffled 99th pct {g_null:+.3f})")

    # ---- the three routes, plus shuffled controls (geometric)
    routes = ("label", "state-J", "state-fit", "state-J shuffled", "state-fit shuffled")
    vec = {r: {} for r in routes}
    idsA = con["hearing_ids"]
    keep = [i for i, c in enumerate(cls) if c in classes]
    for c in classes:
        hold = set().union(*[stems(w) for w in targets[c]])
        Mj, nj = j_map(S, hold)
        Mjs, _ = j_map(S, hold, np.random.default_rng(1))
        Ms, ns = state_map(cents, LV, classes, c, hold)
        Mss, _ = state_map(cents, LV, classes, c, hold, np.random.default_rng(2))
        for i in [i for i in keep if cls[i] == c]:
            sc = {w: float(np.mean([dZ[i, k] for k in idsA[w]])) for w in S["A"]["words"] if w in idsA}
            top = [(w, v) for w, v in sorted(sc.items(), key=lambda t: -t[1]) if v > 0][:a.k]
            if top:
                Wt = np.array([v for _, v in top])
                x = (Wt[:, None] * S["A"]["V"][[iA[w] for w, _ in top]]).sum(0) / Wt.sum()
                vec["label"][i] = Mj.point(x)
            vec["state-J"][i] = Mj.disp(dH[i])
            vec["state-J shuffled"][i] = Mjs.disp(dH[i])
            vec["state-fit"][i] = Ms.point(dH[i])
            vec["state-fit shuffled"][i] = Mss.point(dH[i])
    print(f"   maps: J-space on ~{nj} words, state map on {ns} classes")

    rep = dict(inside_hearing=inside, n_clips=len(keep), classes=classes, geometric={}, causal={},
               per_class={}, speech={})
    print(f"\n== geometric: rank of the class's best word among {len(words)} Qwen words (0 = top)")
    for r in routes:
        ranks = []
        for i, v in vec[r].items():
            s = VLn @ (v / (np.linalg.norm(v) + 1e-12))
            ranks.append(rank_best(s, iW, targets[cls[i]]))
        rep["geometric"][r] = summarise(ranks)
        g = rep["geometric"][r]
        print(f"   {r:20s} median {g['median_rank']:6.1f}  top-1 {g['top1']:.2f}  top-10 {g['top10']:.2f}"
              f"  top-100 {g['top100']:.2f}  ({g['n']} clips)")

    # ---- causal: Qwen's whole vocabulary
    q = QwenReceiver(lm, meta["language"]["layer"], dev)
    ctx = get_contexts(tok, 4, 128, seed=1)
    rq = q.state_norm(ctx)
    base = q.mean_logits(ctx)
    vocab = [t for t in range(len(tok)) if re.fullmatch(r" [a-z]{3,}", tok.decode([t]) or "")]
    vid = {tok.decode([t]).strip(): j for j, t in enumerate(vocab)}
    print(f"\n== causal: Qwen steered (push {a.scale} x {rq:.0f}); rank among {len(vocab)} English word tokens,"
          " against the route's average rise")
    for r in ("label", "state-J", "state-fit", "state-J shuffled", "state-fit shuffled"):
        idx = sorted(vec[r])
        D = np.stack([(q.mean_logits(ctx, rq * a.scale * vec[r][i] / np.linalg.norm(vec[r][i])) - base)[vocab]
                      for i in idx])
        spec = D - D.mean(0)
        ranks = [rank_best(spec[j], vid, targets[cls[i]]) for j, i in enumerate(idx)]
        rep["causal"][r] = summarise(ranks)
        g = rep["causal"][r]
        print(f"   {r:20s} median {g['median_rank']:7.1f}  top-1 {g['top1']:.2f}  top-10 {g['top10']:.2f}"
              f"  top-100 {g['top100']:.2f}")
        for j, i in enumerate(idx):
            c = cls[i]
            if c not in rep["per_class"].get(r, {}):
                topw = [tok.decode([vocab[k]]).strip() for k in np.argsort(-spec[j])[:8]]
                rep["per_class"].setdefault(r, {})[c] = dict(rank=ranks[j], top=topw)
    print("\n   one clip per class, Qwen's most-raised words (state-J | state-fit):")
    for c in classes:
        p1, p2 = rep["per_class"]["state-J"].get(c, {}), rep["per_class"]["state-fit"].get(c, {})
        print(f"   {c:17s} {', '.join(p1.get('top', [])[:5]):45s} | {', '.join(p2.get('top', [])[:5])}")

    if a.gen:
        from receivers import PromptAdder, contrastive_generate
        adder = PromptAdder(lm, meta["language"]["layer"])
        prompt = "The sound I just heard was"
        ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        n = ids.shape[1]

        def place(v):
            A = np.zeros((n, v.shape[0]))
            A[1:] = rq * a.scale * v / np.linalg.norm(v)
            return torch.as_tensor(A, dtype=torch.float32, device=dev)

        hubs = {r: np.mean([v / np.linalg.norm(v) for v in vec[r].values()], 0) for r in ("state-J", "state-fit")}
        print(f"\n== speech: \"{prompt}\", push on the prompt only. Plain pushed text was nearly the same for "
              f"every sound, so: contrastive, l(nothing) + {a.gamma} (l(this clip) - l(the average clip)), seed 0")
        print(f"   unpushed: {contrastive_generate(lm, adder, tok, ids, None, None)}")
        for c in classes:
            i = next(i for i in sorted(vec["state-J"]) if cls[i] == c)
            out = {r: contrastive_generate(lm, adder, tok, ids, place(vec[r][i]), place(hubs[r]), a.gamma)
                   for r in ("state-J", "state-fit")}
            rep["speech"][c] = out
            print(f"   [{c}]\n      state-J  : {out['state-J']}\n      state-fit: {out['state-fit']}")
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
