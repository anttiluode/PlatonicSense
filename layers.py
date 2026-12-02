"""Stage 8 - which layers? Hearing depth x Qwen depth, pair discrimination, and ignition. (GPU, ~10 min)

Three papers meet here:
  * Murphy & Brostow (J-space is shared across models),
  * Norman-Haignere, Keshishian et al. 2025 (auditory integration windows grow with depth;
    tci.py found the AST's grow from ~0.16 s at layer 2 to ~0.36 s at layer 10),
  * Gurnee, Sofroniew, ..., Lindsey 2026, "Verbalizable Representations Form a Global Workspace in
    Language Models" (arXiv 2607.15495): the J-space carries coherent content only in a middle band
    of layers - sensory (early), workspace (middle), motor (late) - and at the workspace onset an
    ambiguous input "ignites": an embedding mixed between two concepts is tracked proportionally in
    early layers, then snaps to one or the other (their Fig. 29).

Astra's and Sol's questions after audit.py: is the organ's information on some hearing layers more
than others, at which Qwen depth can it be used, and does the bridge carry DISTINCTIONS (cow vs
sheep) that a headline rank hides?

  A. grid    hearing layer {2, 6, 8 (lens), 10, 12} x Qwen layer {4, 8, 14, 20, 23}: the act->act
             bridge of audit.py (ridge from other classes' state centroids to Qwen's activations of
             their names, leave-one-class-out), patched into the placeholder; Qwen's own next-token
             logits; median rank of the class's word (corrected, ties fixed) and absolute rank
  B. pairs   cow/sheep, engine/vacuum_cleaner, fireworks/footsteps (hard) and cow/engine,
             dog/rain, church_bells/clock_alarm (easy): BOTH held out of ONE bridge; per clip the
             margin logit(name A) - logit(name B); AUC of A clips vs B clips (0.5 = no distinction);
             against a bridge fitted on shuffled pairs
  C. ignition at the best grid cell, for each pair, mix the two clips' hearing states
             h(a) = (1 - a) h_A + a h_B, bridge, patch into Qwen at the early layer, and follow the
             placeholder's state through every later layer: its share along the line from the
             pure-A to the pure-B state. The bridge is linear, so at the patch layer the share is
             exactly a; any snapping later is Qwen's. Transition width (a from 10% to 90% share) per
             layer, beside two text controls on the same prompt: the paper's own (the X token's input
             embedding mixed between the two names) and the names' activations mixed at the patch
             layer (same layer as the sound, apples to apples).

    python layers.py              (results/layers.json)
"""

import argparse
import json
import os
import re
import time

import numpy as np
import torch

from audit import PROMPT_POST, PROMPT_PRE, TEMPLATES, Patcher, ridge_fit
from common import DEFAULT_PROJECTOR, add_projector_to_path, save_json
from listen import ESC_WORDS, get_esc, rank_best, stems, summarise

PAIRS = [("cow", "sheep"), ("engine", "vacuum_cleaner"), ("fireworks", "footsteps"),
         ("cow", "engine"), ("dog", "rain"), ("church_bells", "clock_alarm")]
ALPHAS = np.linspace(0, 1, 11)


class Recorder:
    """Stores each layer's OUTPUT at one position (after any patch hook registered earlier on that layer).
    output_hidden_states is not used: in transformers 5 it can record a layer's output before a patch
    hook has changed it."""

    def __init__(self, model, first):
        self.on, self.pos, self.store = False, None, {}
        for l in range(first, len(model.model.layers)):
            model.model.layers[l].register_forward_hook(self._make(l))

    def _make(self, l):
        def hook(mod, inp, out):
            if self.on:
                h = out[0] if isinstance(out, tuple) else out
                self.store[l] = h[:, self.pos].float().cpu().numpy()
        return hook

    def stacked(self):
        return np.stack([self.store[l] for l in sorted(self.store)], 1)          # [batch, layers, d]


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def share(X, x0, x1):
    d = x1 - x0
    return (X - x0) @ d / (d @ d + 1e-12)


def width(alphas, s):
    """alpha needed for the share to go from 0.1 to 0.9 (monotone envelope, linear interpolation)."""
    s = np.maximum.accumulate(np.clip(s, -1, 2))
    if s[-1] < 0.9 or s[0] > 0.1:
        return np.nan
    return float(np.interp(0.9, s, alphas) - np.interp(0.1, s, alphas))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--ast-layers", default="2,6,8,10,12", help="hidden_states index; 8 = the lens block's output")
    ap.add_argument("--qwen-layers", default="4,8,14,20,23")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/layers.json")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    from jlens import load_lm
    from receivers import audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(a.meta, encoding="utf-8"))
    A_L = [int(x) for x in a.ast_layers.split(",")]
    Q_L = [int(x) for x in a.qwen_layers.split(",")]
    t0 = time.time()

    # ---- hearing states at several depths
    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])
    clips = get_esc(a.per_class)
    HS = {l: [] for l in A_L}
    with torch.no_grad():
        for b in audio_batches(proc, [x for _, x in clips]):
            hs = ast.model(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states
            for l in A_L:
                HS[l].append(hs[l][:, ast.n_prefix:].float().mean(1).cpu().numpy())
    HS = {l: np.concatenate(v).astype(np.float64) for l, v in HS.items()}
    HS = {l: v - v.mean(0) for l, v in HS.items()}
    cls = [c for c, _ in clips]
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()

    # ---- Qwen
    tok, lm = load_lm(meta["language"]["model"], dev)
    n_layers = len(lm.model.layers)

    def one_token(w):
        t = tok.encode(" " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(w) for w in ESC_WORDS[c])]
    targets = {c: [w for w in ESC_WORDS[c] if one_token(w)] for c in classes}
    name = {c: targets[c][0] for c in classes}
    keep = [i for i, c in enumerate(cls) if c in classes]
    acts = {li: {} for li in Q_L}
    with torch.no_grad():
        for c in classes:
            per = {li: [] for li in Q_L}
            for tpl in TEMPLATES:
                ids = tok(tpl.format(w=name[c]), return_tensors="pt").input_ids
                pos = [k for k, t in enumerate(ids[0].tolist()) if t == one_token(name[c])]
                if pos:
                    hs = lm(input_ids=ids.to(dev), output_hidden_states=True).hidden_states
                    for li in Q_L:
                        per[li].append(hs[li + 1][0, pos[0]].float().cpu().numpy())
            for li in Q_L:
                acts[li][c] = np.mean(per[li], 0)
    vocab = [t for t in range(len(tok)) if re.fullmatch(r" [a-z]{3,}", tok.decode([t]) or "")]
    vid = {tok.decode([t]).strip(): j for j, t in enumerate(vocab)}
    vocab_t = torch.tensor(vocab, device=dev)
    pre = tok.encode(PROMPT_PRE, add_special_tokens=False)
    post = tok.encode(PROMPT_POST, add_special_tokens=False)
    X_ID = tok.encode(" X", add_special_tokens=False)[0]
    ids = torch.tensor([pre + [X_ID] + post], device=dev)
    pos = len(pre)
    patchers = {li: Patcher(lm, li) for li in Q_L}
    rec = Recorder(lm, min(Q_L))                     # registered after the patchers: sees patched outputs
    rec.pos = pos
    print(f"[setup] {len(keep)} clips, {len(classes)} classes ({time.time() - t0:.0f}s)")

    @torch.no_grad()
    def run(li, vecs, hidden=False):
        P = patchers[li]
        L, Hs = [], []
        for s in range(0, len(vecs), a.batch):
            V = torch.as_tensor(np.array(vecs[s:s + a.batch]), dtype=torch.float32, device=dev)
            P.T, P.pos, P.mode = V, pos, "set"
            rec.on, rec.store = hidden, {}
            o = lm(input_ids=ids.repeat(len(V), 1))
            L.append(o.logits[:, -1].float()[:, vocab_t].cpu().numpy())
            if hidden:
                Hs.append(rec.stacked()[:, li - min(Q_L):])
        P.T, rec.on = None, False
        return np.concatenate(L), (np.concatenate(Hs) if hidden else None)

    def bridge(al, li, held, shuffle=None):
        hold = set().union(*[stems(w) for c in held for w in targets[c]])
        tr = [k for k in classes if k not in held and name[k] not in hold]
        X = np.array([HS[al][[i for i in keep if cls[i] == k]].mean(0) for k in tr])
        Y = np.array([acts[li][k] for k in tr])
        if shuffle is not None:
            Y = Y[shuffle.permutation(len(Y))]
        mx, my, W = ridge_fit(X, Y)
        return lambda h: my + (h - mx) @ W.T

    rep = dict(ast_layers=A_L, qwen_layers=Q_L, grid={}, pairs={}, ignition={})
    tid = lambda w: vid.get(w)  # noqa: E731

    # ---- A. grid
    print("\n== A. grid: corrected median rank of the class's word (absolute rank in brackets), of", len(vocab))
    print("   AST \\ Qwen " + "".join(f"{f'L{li}':>16s}" for li in Q_L))
    for al in A_L:
        row = []
        for li in Q_L:
            vecs = [None] * len(keep)
            for c in classes:
                f = bridge(al, li, [c])
                for j, i in enumerate(keep):
                    if cls[i] == c:
                        vecs[j] = f(HS[al][i])
            Lg, _ = run(li, vecs)
            spec = Lg - Lg.mean(0)
            cor = summarise([rank_best(spec[j], vid, targets[cls[i]]) for j, i in enumerate(keep)])
            ab = summarise([rank_best(Lg[j], vid, targets[cls[i]]) for j, i in enumerate(keep)])
            rep["grid"][f"AST{al}-Q{li}"] = dict(corrected=cor, absolute=ab)
            row.append(f"{cor['median_rank']:7.0f} ({ab['median_rank']:5.0f})")
        print(f"   AST L{al:<3d}    " + "".join(f"{r:>16s}" for r in row))
    best = min(rep["grid"], key=lambda k: rep["grid"][k]["corrected"]["median_rank"])
    print(f"   best cell: {best}  ({time.time() - t0:.0f}s)")

    # ---- B. pairs, one shared bridge
    print("\n== B. pairs: AUC of logit(A) - logit(B), A clips vs B clips, one bridge without both (0.5 = none)")
    print(f"   {'pair':28s} {'best cell':>9s} {'shuffled':>10s}   every cell, in order: {', '.join(rep['grid'])}")
    for A_, B_ in PAIRS:
        if A_ not in classes or B_ not in classes or tid(name[A_]) is None or tid(name[B_]) is None:
            continue
        res = {}
        for cell in rep["grid"]:
            al, li = int(cell.split("-")[0][3:]), int(cell.split("-")[1][1:])
            for tag, sh in (("real", None), ("shuffled", np.random.default_rng(3))):
                if tag == "shuffled" and cell != best:
                    continue
                f = bridge(al, li, [A_, B_], sh)
                idx = [i for i in keep if cls[i] in (A_, B_)]
                Lg, _ = run(li, [f(HS[al][i]) for i in idx])
                m = Lg[:, tid(name[A_])] - Lg[:, tid(name[B_])]
                res[cell if tag == "real" else "shuffled"] = auc([m[k] for k, i in enumerate(idx) if cls[i] == A_],
                                                                 [m[k] for k, i in enumerate(idx) if cls[i] == B_])
        rep["pairs"][f"{A_}/{B_}"] = res
        cells = " ".join(f"{res[c]:.2f}" for c in rep["grid"])
        print(f"   {A_ + ' / ' + B_:28s} {res[best]:9.2f} {res['shuffled']:10.2f}   {cells}")

    # ---- C. ignition
    al, li = int(best.split("-")[0][3:]), int(best.split("-")[1][1:])
    li = min(Q_L)                                    # patch early, follow it through the rest
    print(f"\n== C. ignition: hearing L{al} states mixed, patched at Qwen L{li}; transition width per layer "
          "(0.80 = follows the mixture exactly, smaller = snaps)")
    embed = lm.get_input_embeddings()
    W_sound, W_text_act, W_text_emb = [], [], []
    for A_, B_ in PAIRS:
        if A_ not in classes or B_ not in classes:
            continue
        f = bridge(al, li, [A_, B_])
        ia = [i for i in keep if cls[i] == A_]
        ib = [i for i in keep if cls[i] == B_]
        for k in range(min(len(ia), len(ib))):
            vecs = [f((1 - x) * HS[al][ia[k]] + x * HS[al][ib[k]]) for x in ALPHAS]
            _, Hm = run(li, vecs, hidden=True)                           # [alpha, layers, d]
            W_sound.append([width(ALPHAS, share(Hm[:, j], Hm[0, j], Hm[-1, j])) for j in range(Hm.shape[1])])
        # text, activation mix at the same layer
        vecs = [(1 - x) * acts[li][A_] + x * acts[li][B_] for x in ALPHAS]
        _, Hm = run(li, vecs, hidden=True)
        W_text_act.append([width(ALPHAS, share(Hm[:, j], Hm[0, j], Hm[-1, j])) for j in range(Hm.shape[1])])
        # text, the paper's input-embedding mix, read from the same layer on
        with torch.no_grad():
            eA, eB = embed.weight[one_token(name[A_])].float(), embed.weight[one_token(name[B_])].float()
            E = embed(ids.repeat(len(ALPHAS), 1)).clone()
            for r, x in enumerate(ALPHAS):
                E[r, pos] = ((1 - x) * eA + x * eB).to(E.dtype)
            rec.on, rec.store = True, {}
            lm(inputs_embeds=E)
            rec.on = False
            Hm = rec.stacked()[:, li - min(Q_L):]
        W_text_emb.append([width(ALPHAS, share(Hm[:, j], Hm[0, j], Hm[-1, j])) for j in range(Hm.shape[1])])
    med = lambda W: np.nanmedian(np.array(W, dtype=float), 0)  # noqa: E731
    ws, wa, we = med(W_sound), med(W_text_act), med(W_text_emb)
    layers_after = list(range(li, n_layers))
    print(f"   {'Qwen layer':>10s} {'sound':>7s} {'text, act mix':>14s} {'text, embedding mix':>20s}")
    for j, l in enumerate(layers_after):
        print(f"   {l:10d} {ws[j]:7.2f} {wa[j]:14.2f} {we[j]:20.2f}")
    rep["ignition"] = dict(ast_layer=al, patch_layer=li, layers=layers_after, sound=ws.tolist(),
                           text_activation_mix=wa.tolist(), text_embedding_mix=we.tolist(), n_sound=len(W_sound))
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
