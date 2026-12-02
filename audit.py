"""Stage 7 - Sol's audit: is a sound reaching Qwen as a STATE it can process, or only as a push? (GPU)

Sol's critique of stages 5-6, which this answers with measurements instead of better prose:
  * state-fit maps hearing states onto ~45 J-vectors of ESC-50 class names: a narrow, premade
    vocabulary;
  * the stream's word columns were a numpy nearest-word search, not Qwen running;
  * a J-vector says which way to PUSH Qwen to raise a word; it is not an ACTIVATION, a state
    Qwen would itself be in while thinking of a dog. h_audio -> d_Qwen is not h_audio -> h_Qwen;
  * every push was normalised to Qwen's full state norm at layer 23, however little of the signal
    survived the map, and so late that only 4 layers were left to make sense of it.

So, on ESC-50 clips (each clip's class held out of every fitted map):

  act->act  NEW. Qwen's own activations at layer l for the class names in plain sentences
            ("I heard the sound of a dog.", 5 templates, at the name's token) are the targets; a
            ridge map from the hearing model's state centroids of the OTHER classes to those
            activations. The clip's predicted activation REPLACES the state of a placeholder token
            "X" at layer l (activation patching, magnitude as the map predicts it - no
            renormalisation), and Qwen runs its remaining layers. l = 4, 8, 14, 20, 23.
  state-J   the J-space map (never fitted on states), ADDED at the placeholder at layer 23, push =
            median state norm (the stage-5 route, now at one position so it is comparable)
  state-fit the stage-5 state -> J-vector map, the same way
  controls  act->act with shuffled class pairs; the mean activation patched in (no information);
            oracle: Qwen's own activation of the true class name (the ceiling of this readout)

Readout: Qwen's actual next-token logits after "Sound: X\\nWhat made this sound? Answer: the",
over ~24k English word tokens of its whole vocabulary - no candidate list, no nearest-word
snapping. Rank of the class's best word, both raw and against the route's average clip.

Survival: for act->act, how close the predicted activation of a held-out class is to Qwen's
true activation for it (cosine, norm ratio); for every route, the fraction of the clip's state
that lies in the span the map was fitted on.

    python audit.py                  (~5 min; results/audit.json)
"""

import argparse
import json
import os
import re
import time

import numpy as np
import torch

from common import DEFAULT_PROJECTOR, add_projector_to_path, load_senses, save_json
from listen import ESC_WORDS, get_esc, j_map, rank_best, state_map, stems, summarise

TEMPLATES = ["I heard the sound of a {w}.", "There was a {w} somewhere nearby.", "The {w} was loud.",
             "Listen to the {w}.", "This is a recording of a {w}."]
PROMPT_PRE, PROMPT_POST = "Sound:", "\nWhat made this sound? Answer: the"


def ridge_fit(X, Y, lam0=1.0):
    """Y ~ (X - mx) W^T + my, dual-form ridge (few pairs, many dims)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    G = Xc @ Xc.T
    lam = lam0 * np.trace(G) / len(X)
    W = Yc.T @ np.linalg.solve(G + lam * np.eye(len(X)), Xc)
    return mx, my, W


def span_fraction(X, v):
    """|P v|^2 / |v|^2, P = projection onto the row span of centred X."""
    U, s, _ = np.linalg.svd((X - X.mean(0)).T, full_matrices=False)
    U = U[:, s > s[0] * 1e-8]
    p = U.T @ v
    return float(p @ p / (v @ v + 1e-12))


class Patcher:
    """At layer li: replace (mode 'set') or add to (mode 'add') the state at one position, per batch row."""

    def __init__(self, model, li):
        self.li, self.T, self.pos, self.mode = li, None, None, None
        model.model.layers[li].register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        if self.T is None:
            return out
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        h = h.clone()
        T = self.T.to(h.dtype)
        if self.mode == "set":
            h[:, self.pos] = T
        else:
            h[:, self.pos] += T
        return (h,) + tuple(out[1:]) if is_tuple else h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--run", default=None)
    ap.add_argument("--senses", default="runs/senses.npz")
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--layers", default="4,8,14,20,23")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/audit.json")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    from jlens import effective_readout, get_contexts, load_lm
    from receivers import QwenReceiver, audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = a.run or os.path.join(a.projector, "runs", "qwen17")
    meta = json.load(open(a.meta, encoding="utf-8"))
    S = load_senses(a.senses)
    layers = [int(x) for x in a.layers.split(",")]
    t0 = time.time()

    # ---- hearing states for real clips
    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])
    clips = get_esc(a.per_class)
    H = []
    with torch.no_grad():
        for b in audio_batches(proc, [x for _, x in clips]):
            ast._forward(b)
            H.append(ast.h[:, ast.n_prefix:, :].float().mean(1).cpu().numpy())
    ast.h = None
    H = np.concatenate(H).astype(np.float64)
    dH = H - H.mean(0)
    cls = [c for c, _ in clips]
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()

    # ---- Qwen: class names, their natural activations, their J-vectors
    tok, lm = load_lm(meta["language"]["model"], dev)

    def one_token(w):
        t = tok.encode(" " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(w) for w in ESC_WORDS[c])]
    targets = {c: [w for w in ESC_WORDS[c] if one_token(w)] for c in classes}
    name = {c: targets[c][0] for c in classes}
    keep = [i for i, c in enumerate(cls) if c in classes]
    cents = {c: dH[[i for i in keep if cls[i] == c]].mean(0) for c in classes}

    acts = {li: {} for li in layers}                       # natural activations of each class name
    with torch.no_grad():
        for c in classes:
            per = {li: [] for li in layers}
            for tpl in TEMPLATES:
                ids = tok(tpl.format(w=name[c]), return_tensors="pt").input_ids
                pos = [k for k, t in enumerate(ids[0].tolist()) if t == one_token(name[c])]
                if not pos:
                    continue
                hs = lm(input_ids=ids.to(dev), output_hidden_states=True).hidden_states
                for li in layers:
                    per[li].append(hs[li + 1][0, pos[0]].float().cpu().numpy())
            for li in layers:
                acts[li][c] = np.mean(per[li], 0)
    J = torch.as_tensor(np.load(os.path.join(run, "jspace.npz"))["J"]).float()
    LV = {c: (name[c], (effective_readout(lm, [one_token(name[c])]) @ J)[0].numpy().astype(np.float64))
          for c in classes}
    print(f"[setup] {len(keep)} clips, {len(classes)} classes; Qwen activations at layers {layers} "
          f"({time.time() - t0:.0f}s)")

    # ---- readout machinery
    vocab = [t for t in range(len(tok)) if re.fullmatch(r" [a-z]{3,}", tok.decode([t]) or "")]
    vid = {tok.decode([t]).strip(): j for j, t in enumerate(vocab)}
    vocab_t = torch.tensor(vocab, device=dev)
    pre = tok.encode(PROMPT_PRE, add_special_tokens=False)
    post = tok.encode(PROMPT_POST, add_special_tokens=False)
    X_ID = tok.encode(" X", add_special_tokens=False)[0]
    ids = torch.tensor([pre + [X_ID] + post], device=dev)
    pos = len(pre)
    patchers = {li: Patcher(lm, li) for li in set(layers) | {meta["language"]["layer"]}}
    jl = meta["language"]["layer"]
    q = QwenReceiver(lm, jl, dev)
    rq = q.state_norm(get_contexts(tok, 2, 128, seed=1))

    @torch.no_grad()
    def read(li, mode, vecs):
        """vecs: [n, d] -> next-token logits over vocab, [n, len(vocab)]."""
        P = patchers[li]
        out = []
        for s in range(0, len(vecs), a.batch):
            V = torch.as_tensor(np.array(vecs[s:s + a.batch]), dtype=torch.float32, device=dev)
            P.T, P.pos, P.mode = V, pos, mode
            lg = lm(input_ids=ids.repeat(len(V), 1)).logits[:, -1].float()
            out.append(lg[:, vocab_t].cpu().numpy())
        P.T = None
        return np.concatenate(out)

    with torch.no_grad():
        base = lm(input_ids=ids).logits[0, -1].float()[vocab_t].cpu().numpy()

    def score(L):
        raw = [rank_best(L[j] - base, vid, targets[cls[i]]) for j, i in enumerate(keep)]
        absolute = [rank_best(L[j], vid, targets[cls[i]]) for j, i in enumerate(keep)]   # what Qwen would say
        spec = L - L.mean(0)
        cor = [rank_best(spec[j], vid, targets[cls[i]]) for j, i in enumerate(keep)]
        tops = {}
        for j, i in enumerate(keep):
            if cls[i] not in tops:
                tops[cls[i]] = [tok.decode([vocab[k]]).strip() for k in np.argsort(-spec[j])[:6]]
        return dict(raw=summarise(raw), corrected=summarise(cor), absolute=summarise(absolute), top=tops)

    rep = dict(layers=layers, n_clips=len(keep), classes=classes, routes={}, survival={})

    # ---- act -> act, per layer
    for li in layers:
        preds, shuf, survival = [], [], []
        Yall = np.array([acts[li][c] for c in classes])
        for c in classes:
            hold = set().union(*[stems(w) for w in targets[c]])
            tr = [k for k in classes if k != c and name[k] not in hold]
            X = np.array([cents[k] for k in tr])
            Y = np.array([acts[li][k] for k in tr])
            mx, my, W = ridge_fit(X, Y)
            _, _, Ws = ridge_fit(X, Y[np.random.default_rng(len(tr)).permutation(len(tr))])
            pc = my + (cents[c] - mx) @ W.T
            true = acts[li][c] - my
            survival.append(dict(cos=float((pc - my) @ true / (np.linalg.norm(pc - my) * np.linalg.norm(true) + 1e-12)),
                                 norm_ratio=float(np.linalg.norm(pc - my) / (np.linalg.norm(true) + 1e-12)),
                                 span=span_fraction(X, cents[c])))
            for i in [i for i in keep if cls[i] == c]:
                preds.append(my + (dH[i] - mx) @ W.T)
                shuf.append(my + (dH[i] - mx) @ Ws.T)
        order = [i for c in classes for i in keep if cls[i] == c]
        reorder = [order.index(i) for i in keep]
        preds, shuf = [preds[k] for k in reorder], [shuf[k] for k in reorder]
        sv = {k: float(np.mean([s[k] for s in survival])) for k in survival[0]}
        rep["survival"][f"act->act L{li}"] = sv
        for tag, vecs in ((f"act->act L{li}", preds), (f"act->act shuffled L{li}", shuf),
                          (f"mean activation L{li}", [Yall.mean(0)] * len(keep)),
                          (f"oracle L{li}", [acts[li][cls[i]] for i in keep])):
            rep["routes"][tag] = score(read(li, "set", vecs))
        print(f"[act->act L{li}] held-out class: cos with Qwen's true activation {sv['cos']:+.2f}, "
              f"norm ratio {sv['norm_ratio']:.2f}, state in fitted span {sv['span']:.2f}  ({time.time() - t0:.0f}s)")

    # ---- the J routes, added at the placeholder at the lens layer
    for tag in ("state-J", "state-fit", "state-J shuffled", "state-fit shuffled"):
        vecs, spans = [], []
        for c in classes:
            hold = set().union(*[stems(w) for w in targets[c]])
            rng = np.random.default_rng(5) if "shuffled" in tag else None
            if tag.startswith("state-J"):
                M, _ = j_map(S, hold, rng)
                f = M.disp
            else:
                M, _ = state_map(cents, LV, classes, c, hold, rng)
                f = M.point
            for i in [i for i in keep if cls[i] == c]:
                v = f(dH[i])
                vecs.append((i, rq * v / (np.linalg.norm(v) + 1e-12)))
                if "shuffled" not in tag and tag == "state-fit":
                    tr = [k for k in classes if k != c and name[k] not in hold]
                    spans.append(span_fraction(np.array([cents[k] for k in tr]), dH[i]))
        vecs = [v for _, v in sorted(vecs, key=lambda t: keep.index(t[0]))]
        rep["routes"][f"{tag} L{jl} (push)"] = score(read(jl, "add", vecs))
        if spans:
            rep["survival"]["state-fit"] = dict(span=float(np.mean(spans)))

    print(f"\nQwen's own next token after '{PROMPT_PRE} X{PROMPT_POST!r}', rank of the class's word among "
          f"{len(vocab)} English tokens (0 = top; chance median ~{len(vocab) // 2})")
    print(f"{'route':34s} {'absolute':>9s} {'raw median':>11s} {'top-100':>8s} {'corrected':>10s} {'top-10':>7s}"
          f" {'top-100':>8s}")
    for k, r in rep["routes"].items():
        print(f"{k:34s} {r['absolute']['median_rank']:9.0f} {r['raw']['median_rank']:11.0f} {r['raw']['top100']:8.2f}"
              f" {r['corrected']['median_rank']:10.0f} {r['corrected']['top10']:7.2f} {r['corrected']['top100']:8.2f}")
    print("absolute = rank in Qwen's own next-token logits (what it would say); raw = rise over the unpatched "
          "prompt; corrected = rise over the route's average clip")
    best = min((k for k in rep["routes"] if k.startswith("act->act L")),
               key=lambda k: rep["routes"][k]["corrected"]["median_rank"])
    print(f"\n[{best}] Qwen's most-raised next words, one clip per class:")
    for c, w in rep["routes"][best]["top"].items():
        print(f"   {c:17s} {', '.join(w)}")
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
