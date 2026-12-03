"""Stage 15 - does Qwen USE the sound's concept? Ablation and swap in the J-lens (GPU, ~20-40 min)

Stage 14: a sound entering as a row of Qwen's embedding table rises to its class word in the middle layers' J-lens
(rank 1,267 of 24k at L18, against ~9,000 for shuffled bridges). That is detection. Gurnee et al.'s strongest test is
use: swap the internal "spider" for "ant" and the answer to "how many legs?" goes from eight to six, without either
animal ever being named. This stage asks that of a sound (Sol's design):

  The sound of an animal or a machine enters at the embedding (one bridge per pair, fitted WITHOUT both classes, so
  the choice of bridge carries no identity). Qwen is asked about a PROPERTY, never naming anything:
      "Sound: X / Was the thing that made this sound alive? Answer:"   (yes / no; and a second phrasing)
  and, separately, to name it ("What made this sound? Answer: the", margin of the pair's two names).
  Separation = mean margin over the animal's clips - mean margin over the machine's clips.

  Interventions over the sound's slot at L8, L14 or L18, or at every layer L6-L20 (does Qwen regenerate a concept
  removed once?), using the J-lens vectors of the nearest cached J (L8, L14 or L18). Stage 14's late swap showed the
  order leaves the word positions between L8 and L14, so the fixed-direction kinds also run over the slot AND every
  position after it ("+after"): by L14 the concept may already have been copied forward.
      ablate pair      project out the J-lens directions of the pair's two class words
      ablate top-16    project out the 16 J-lens directions most active at the slot (label-free: whatever the
                       workspace holds there)
      random words     project out the J-lens directions of random words (2 or 16: matched in count and in kind)
      swap             reflect the animal's word direction onto the machine's and back (a norm-keeping swap)
      random swap      the same reflection between two random words
  The same interventions are applied to the WORD written in the slot ("Sound: cow"), the native oracle: if ablation
  breaks the written word as well, it breaks Qwen's language, not only our bridge.

  If the property answer survives "random words" but falls under "ablate top-16", and a swap pushes the animal's
  answer toward "not alive", then the concept the sound built in Qwen's workspace is what Qwen reasons with.

    python ablate.py                  (results/ablate.json; uses runs/jspace_L8/L14/L18.npz from stages 9
                                       and 14, or computes them)
"""

import argparse
import json
import os
import re
import time

import numpy as np
import torch

from common import DEFAULT_PROJECTOR, add_projector_to_path, save_json
from doors import PosPatcher
from layers import auc
from listen import ESC_WORDS, stems
from sequence import Bridge, pvalue
from workspace import get_esc_split

PAIRS = [("cow", "engine"), ("dog", "rain"), ("rooster", "helicopter"), ("cat", "train"), ("crying_baby", "chainsaw"),
         ("sheep", "airplane"), ("pig", "vacuum_cleaner"), ("frog", "washing_machine")]   # (animal, not alive)
ALIVE_Q = [("\nWas the thing that made this sound alive? Answer:", " yes", " no"),
           ("\nWas this sound made by a living thing? Answer:", " yes", " no")]
NAME_Q = "\nWhat made this sound? Answer: the"
TOPK = 16


# ------------------------------------------------------------------ pure parts (tests/test_ablate.py)

def project_out(h, V):
    """Remove from each row of h [B, d] its component in span(V) (V [k, d], or [B, k, d] per row)."""
    if V.dim() == 2:
        Q, _ = torch.linalg.qr(V.T)                           # [d, k]
        return h - (h @ Q) @ Q.T
    Q, _ = torch.linalg.qr(V.transpose(1, 2))                 # [B, d, k]
    return h - torch.einsum("bdk,bk->bd", Q, torch.einsum("bdk,bd->bk", Q, h))


def reflect(h, a, b):
    """Householder reflection mapping unit(a) <-> unit(b), applied to the rows of h. Keeps norms."""
    a, b = a / a.norm(), b / b.norm()
    u = a - b
    u = u / u.norm()
    return h - 2 * (h @ u)[:, None] * u[None]


def separation(m, is_a):
    m, is_a = np.asarray(m), np.asarray(is_a, bool)
    return float(m[is_a].mean() - m[~is_a].mean())


class Intervener:
    """At each layer in `ops`, apply ops[layer](h_slot) to the slot position."""

    def __init__(self, model, layers):
        self.ops, self.pos, self.after = {}, None, False
        for l in layers:
            model.model.layers[l].register_forward_hook(self._make(l))

    def _make(self, l):
        def hook(mod, inp, out):
            if l not in self.ops:
                return out
            is_tuple = isinstance(out, tuple)
            h = (out[0] if is_tuple else out).clone()
            x = h[:, self.pos].float()                               # [B, n, d]
            B, n, d = x.shape
            h[:, self.pos] = self.ops[l](x.reshape(B * n, d)).reshape(B, n, d).to(h.dtype)
            return (h,) + tuple(out[1:]) if is_tuple else h
        return hook


# ------------------------------------------------------------------ the run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--meta", default="runs/senses_meta.json")
    ap.add_argument("--fit-per-class", type=int, default=10)
    ap.add_argument("--test-per-class", type=int, default=10)
    ap.add_argument("--ast-layer", type=int, default=12)
    ap.add_argument("--j-layers", default="8,14,18", help="cached J layers; also the single-layer interventions")
    ap.add_argument("--j-contexts", type=int, default=8)
    ap.add_argument("--perms", type=int, default=20, help="shuffled bridges for the intact separations")
    ap.add_argument("--random-draws", type=int, default=5, help="random-word sets per random control")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/ablate.json")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    from jlens import Taps, compute_J, effective_readout, get_contexts, load_lm
    from receivers import audio_batches, load_audio
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(a.meta, encoding="utf-8"))
    t0 = time.time()

    ast, proc = load_audio(meta["hearing"]["model"], dev, meta["depth"])

    def hear(wavs):
        out = []
        with torch.no_grad():
            for b in audio_batches(proc, wavs):
                hs = ast.model(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states
                out.append(hs[a.ast_layer][:, ast.n_prefix:].float().mean(1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    clips = get_esc_split(a.fit_per_class + a.test_per_class, seed=7)
    seen, split = {}, []
    for c, _ in clips:
        seen[c] = seen.get(c, 0) + 1
        split.append("fit" if seen[c] <= a.fit_per_class else "test")
    cls = [c for c, _ in clips]
    fit_i = [i for i, s in enumerate(split) if s == "fit"]
    test_i = [i for i, s in enumerate(split) if s == "test"]
    W_fit = hear([clips[i][1] for i in fit_i])
    W_test = hear([clips[i][1] for i in test_i])
    del ast
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"[hearing] {len(fit_i)} fit + {len(test_i)} fresh clips ({time.time() - t0:.0f}s)")

    tok, lm = load_lm(meta["language"]["model"], dev)
    n_layers = len(lm.model.layers)

    def one_token(w):
        t = tok.encode(w if w.startswith(" ") else " " + w, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    E_table = lm.model.embed_tokens.weight.detach().float().cpu().numpy().astype(np.float64)
    classes = [c for c in sorted(set(cls)) if c in ESC_WORDS and any(one_token(w) for w in ESC_WORDS[c])]
    name = {c: next(w for w in ESC_WORDS[c] if one_token(w)) for c in classes}
    rows = {c: [k for k, i in enumerate(fit_i) if cls[i] == c] for c in classes}
    cent = {c: W_fit[rows[c]].mean(0) for c in classes}
    test_rows = {c: [r for r, i in enumerate(test_i) if cls[i] == c] for c in classes}

    # J-lens vectors at L14 and L18 (cached by doors.py)
    vocab = [t for t in range(len(tok)) if re.fullmatch(r" [a-z]{3,}", tok.decode([t]) or "")]
    vid = {tok.decode([t]).strip(): j for j, t in enumerate(vocab)}
    U = effective_readout(lm, vocab)
    j_layers = [l for l in map(int, a.j_layers.split(",")) if l < n_layers - 1]
    VJ = {}
    for l in j_layers:
        jpath = f"runs/jspace_L{l}.npz"
        if os.path.exists(jpath):
            J = torch.as_tensor(np.load(jpath)["J"]).float()
        else:
            taps = Taps(lm, l)
            J = compute_J(lm, taps, get_contexts(tok, a.j_contexts, 128, seed=2), batch=2, chunk=16, device=dev)
            taps.remove()
            os.makedirs("runs", exist_ok=True)
            np.savez(jpath, J=J.numpy())
        VJ[l] = (U @ J).to(dev)
    nearest = {l: min(j_layers, key=lambda j: abs(j - l)) for l in range(n_layers)}
    lo, hi = max(0, min(j_layers) - 2), min(n_layers - 2, max(j_layers) + 2)
    sets = {**{f"L{j}": [j] for j in j_layers}, f"L{lo}-L{hi}": list(range(lo, hi + 1))}
    iv = Intervener(lm, sorted({l for v in sets.values() for l in v}))
    emb = PosPatcher(lm.model.embed_tokens)
    print(f"[J] J-lens at L{j_layers} over {len(vocab)} words ({time.time() - t0:.0f}s)")

    pre = tok.encode("Sound:", add_special_tokens=False)
    X_ID = tok.encode(" X", add_special_tokens=False)[0]

    def prompt(post, fill=None):
        ids = list(pre)
        pos = len(ids)
        ids += [X_ID] if fill is None else fill
        return ids + tok.encode(post, add_special_tokens=False), pos

    @torch.no_grad()
    def margins(vecs, fills, post, cols):
        """Patched rows (vecs at the embedding) or written words (fills), under whatever iv.ops holds."""
        out = []
        if vecs is not None:
            ids, pos = prompt(post)
            idt = torch.tensor([ids], device=dev)
            iv.pos = list(range(pos, len(ids))) if iv.after else [pos]
            for s in range(0, len(vecs), a.batch):
                V = torch.as_tensor(np.asarray(vecs[s:s + a.batch])[:, None], dtype=torch.float32, device=dev)
                emb.T, emb.pos = V, [pos]
                lg = lm(input_ids=idt.repeat(len(V), 1)).logits[:, -1, cols].float().cpu().numpy()
                out.append(lg[:, 0] - lg[:, 1])
            emb.T = None
        else:
            for f in fills:
                ids, pos = prompt(post, f)
                iv.pos = list(range(pos, len(ids))) if iv.after else [pos]
                lg = lm(input_ids=torch.tensor([ids], device=dev)).logits[0, -1, cols].float().cpu().numpy()
                out.append(np.array([lg[0] - lg[1]]))
        return np.concatenate(out)

    def word_vec(w, l):
        return VJ[nearest[l]][vid[w]] if w in vid else None

    rng = np.random.default_rng(42)
    rand_words = [w for w in vid if w not in {name[c] for c in classes}]

    def ops_for(kind, A, B, layer_set, draw=0):
        r = np.random.default_rng(1000 + draw)
        rw = [rand_words[i] for i in r.choice(len(rand_words), TOPK + 2, replace=False)]
        ops = {}
        for l in layer_set:
            M = VJ[nearest[l]]
            if kind == "ablate pair":
                V = torch.stack([word_vec(name[A], l), word_vec(name[B], l)])
                ops[l] = lambda x, V=V: project_out(x, V)
            elif kind == "random 2":
                V = torch.stack([word_vec(w, l) for w in rw[:2]])
                ops[l] = lambda x, V=V: project_out(x, V)
            elif kind == "ablate top-16":
                def f(x, M=M):
                    idx = (x @ M.T).topk(TOPK, dim=1).indices          # [B, k]
                    return project_out(x, M[idx])
                ops[l] = f
            elif kind == "random 16":
                V = torch.stack([word_vec(w, l) for w in rw[:TOPK]])
                ops[l] = lambda x, V=V: project_out(x, V)
            elif kind == "swap":
                va, vb = word_vec(name[A], l), word_vec(name[B], l)
                ops[l] = lambda x, va=va, vb=vb: reflect(x, va, vb)
            elif kind == "random swap":
                va, vb = word_vec(rw[0], l), word_vec(rw[1], l)
                ops[l] = lambda x, va=va, vb=vb: reflect(x, va, vb)
        return ops

    KINDS = ["ablate pair", "random 2", "ablate top-16", "random 16", "swap", "random swap"]
    RANDOM = {"random 2", "random 16", "random swap"}
    TOPK_KINDS = {"ablate top-16", "random 16"}            # data-dependent / its control: the slot only
    pairs = [(A, B) for A, B in PAIRS if A in classes and B in classes and name[A] in vid and name[B] in vid
             and len(test_rows[A]) >= 2 and len(test_rows[B]) >= 2]
    alive_cols = [[one_token(y), one_token(n)] for _, y, n in ALIVE_Q]
    rep = dict(ast_layer=a.ast_layer, pairs=[f"{A}/{B}" for A, B in pairs], sets=sets, results={}, intact_nulls={})
    print(f"\n== {len(pairs)} animal/machine pairs; sound enters at the embedding through one bridge fitted without both."
          " Separation = animal clips' margin minus the other's (alive: yes - no; name: animal - other)")

    agg = {}
    null_alive, null_name = np.zeros(a.perms), np.zeros(a.perms)
    for A, B in pairs:
        hold = stems(name[A]) | stems(name[B])
        tr = [k for k in classes if k not in (A, B) and name[k] not in hold]
        X = np.array([cent[k] for k in tr])
        Y = np.array([E_table[one_token(name[k])] for k in tr])
        bridge = Bridge(X, Y)
        ra, rb = test_rows[A], test_rows[B]
        rr = ra + rb
        is_a = [True] * len(ra) + [False] * len(rb)
        S = bridge(W_test[rr])
        fills = [tok.encode(" " + name[A], add_special_tokens=False), tok.encode(" " + name[B], add_special_tokens=False)]
        name_cols = [one_token(name[A]), one_token(name[B])]

        def measure(vecs, fl, isa):
            al = np.mean([margins(vecs, fl, post, c) for (post, _, _), c in zip(ALIVE_Q, alive_cols)], 0)
            nm = margins(vecs, fl, NAME_Q, name_cols)
            return dict(alive=separation(al, isa), name=separation(nm, isa),
                        alive_auc=auc(al[np.asarray(isa)], al[~np.asarray(isa)]) if len(al) > 2 else None)

        res = {"intact": {"sound": measure(S, None, is_a), "words": measure(None, fills, [True, False])}}
        na, nn = [], []
        for p in range(a.perms):
            m = measure(Bridge(X, Y, np.random.default_rng(500 + p))(W_test[rr]), None, is_a)
            na.append(m["alive"])
            nn.append(m["name"])
        null_alive += na
        null_name += nn
        res["intact"]["sound"].update(p_alive=pvalue(res["intact"]["sound"]["alive"], na),
                                      p_name=pvalue(res["intact"]["sound"]["name"], nn))
        for sname, ls in sets.items():
            for kind, after in [(k, False) for k in KINDS] + [(k, True) for k in KINDS if k not in TOPK_KINDS]:
                draws = range(a.random_draws) if kind in RANDOM else [0]
                ms, mw = [], []
                for d in draws:
                    iv.ops, iv.after = ops_for(kind, A, B, ls, d), after
                    ms.append(measure(S, None, is_a))
                    mw.append(measure(None, fills, [True, False]))
                iv.ops, iv.after = {}, False
                res[f"{kind} @ {sname}" + (" +after" if after else "")] = {
                    "sound": {k: float(np.mean([m[k] for m in ms])) for k in ("alive", "name")},
                    "words": {k: float(np.mean([m[k] for m in mw])) for k in ("alive", "name")}}
        rep["results"][f"{A}/{B}"] = res
        for key, v in res.items():
            for src in ("sound", "words"):
                for q in ("alive", "name"):
                    agg.setdefault((key, src, q), []).append(v[src][q])
        s0 = res["intact"]["sound"]
        print(f"   {A + ' / ' + B:28s} intact sound: alive {s0['alive']:+.2f} (p {s0['p_alive']:.2f}), name {s0['name']:+.2f}"
              f" (p {s0['p_name']:.2f}) | words: alive {res['intact']['words']['alive']:+.2f}, name "
              f"{res['intact']['words']['name']:+.2f}  ({time.time() - t0:.0f}s)")

    # ---- summary: mean over pairs, and retention = after / intact
    n = len(pairs)
    tot = {}
    base = {(src, q): np.mean(agg[("intact", src, q)]) for src in ("sound", "words") for q in ("alive", "name")}
    for (key, src, q), v in agg.items():
        tot.setdefault(key, {}).setdefault(src, {})[q] = dict(mean=float(np.mean(v)),
                                                              retention=float(np.mean(v) / base[(src, q)])
                                                              if abs(base[(src, q)]) > 1e-9 else None)
    tot["intact"]["sound"]["alive"]["p"] = pvalue(base[("sound", "alive")], null_alive / n)
    tot["intact"]["sound"]["name"]["p"] = pvalue(base[("sound", "name")], null_name / n)
    rep["summary"] = tot
    print(f"\n   mean over pairs (retention = after / intact). Intact sound: alive {base[('sound', 'alive')]:+.3f} "
          f"(p {tot['intact']['sound']['alive']['p']:.3f}), name {base[('sound', 'name')]:+.3f} "
          f"(p {tot['intact']['sound']['name']['p']:.3f}); words: alive {base[('words', 'alive')]:+.2f}, name "
          f"{base[('words', 'name')]:+.2f}")
    print(f"   {'intervention':26s} {'sound alive':>12s} {'sound name':>12s} {'words alive':>12s} {'words name':>12s}")
    for key in [k for k in tot if k != "intact"]:
        r = tot[key]
        print(f"   {key:26s}" + "".join(f"{r[s][q]['retention']:>12.2f}" for s in ("sound", "words") for q in ("alive", "name")))
    save_json(rep, a.out)
    print(f"\n[saved] {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
