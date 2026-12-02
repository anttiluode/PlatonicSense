"""The sense models as J-lens sources and steering receivers.

SenseModel wraps a Hugging Face patch classifier (ImageNet ViT or AudioSet AST):
  * layer(depth)     -> the encoder block whose output is read / steered
  * jlens(inputs)    -> v_c = E_x [ sum_p d logit_c / d h_{l,p} ]  for chosen classes c
                        (the steepest expected first-order direction for raising class c when
                         one vector is added to every patch, paper Eqs. 1-2 and Sec. K)
  * logits(inputs, add=delta) -> logits with delta added to every patch token at layer l

QwenReceiver steers Qwen3 at the projector's lens layer (all positions >= 16 of
WikiText windows, as in the paper's Eq. 5) and reads word logits.

Blocks are found generically (the ModuleList with num_hidden_layers entries), so
the code works across transformers versions (encoder.layer / layers).
"""

import io
import os

import numpy as np
import torch


def find_blocks(model):
    n = model.config.num_hidden_layers
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == n:
            if best is None or name.endswith(("layer", "layers")):
                best = mod
    if best is None:
        raise RuntimeError("could not find the encoder blocks")
    return best


def layer_for_depth(n_layers, depth):
    """Projector/paper convention: 0% = first block, 100% = penultimate block."""
    return int(round(depth * (n_layers - 2)))


class SenseModel:
    def __init__(self, model, n_prefix, labels, device, depth=0.73):
        self.model = model.to(device).eval().requires_grad_(False)
        self.n_prefix = n_prefix                  # CLS (ViT) or CLS + distillation (AST)
        self.labels = labels                      # {class id: label string}
        self.device = device
        self.blocks = find_blocks(model)
        self.li = layer_for_depth(len(self.blocks), depth)
        self._add = None
        self._leaf = False
        self.h = None
        self.blocks[self.li].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        if self._add is not None:
            h = h.clone()
            h[:, self.n_prefix:, :] += self._add.to(h.dtype)
        if self._leaf:
            h = h.detach().requires_grad_(True)
        self.h = h
        return (h,) + tuple(out[1:]) if is_tuple else h

    def _forward(self, batch):
        batch = {k: v.to(self.device) for k, v in batch.items()}
        return self.model(**batch).logits.float()

    def jlens(self, batches, class_ids):
        """v_c summed over patches, averaged over inputs. Returns [len(class_ids), d]."""
        V = None
        n = 0
        self._leaf = True
        try:
            for batch in batches:
                with torch.enable_grad():
                    z = self._forward(batch)
                    h = self.h
                    rows = []
                    for k, c in enumerate(class_ids):
                        g, = torch.autograd.grad(z[:, c].sum(), h, retain_graph=k < len(class_ids) - 1)
                        rows.append(g[:, self.n_prefix:, :].float().sum(dim=(0, 1)).cpu())
                G = torch.stack(rows)
                V = G if V is None else V + G
                n += z.shape[0]
        finally:
            self._leaf = False
            self.h = None
        return (V / n).numpy().astype(np.float64)

    @torch.no_grad()
    def patch_norm(self, batches):
        norms = []
        for batch in batches:
            self._forward(batch)
            norms.append(self.h[:, self.n_prefix:, :].float().norm(dim=-1).flatten().cpu())
        self.h = None
        return float(torch.cat(norms).median())

    @torch.no_grad()
    def logits(self, batches, add=None):
        self._add = None if add is None else torch.as_tensor(add, dtype=torch.float32, device=self.device)
        try:
            out = [self._forward(b).cpu() for b in batches]
        finally:
            self._add = None
        return torch.cat(out).numpy()


# ------------------------------------------------------------------ loaders
def load_vision(name, device, depth):
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    proc = AutoImageProcessor.from_pretrained(name)
    model = _from_pretrained(AutoModelForImageClassification, name)
    labels = {int(k): v for k, v in model.config.id2label.items()}
    return SenseModel(model, 1, labels, device, depth), proc


def load_audio(name, device, depth):
    from transformers import ASTFeatureExtractor, AutoModelForAudioClassification
    proc = ASTFeatureExtractor.from_pretrained(name)
    model = _from_pretrained(AutoModelForAudioClassification, name)
    labels = {int(k): v for k, v in model.config.id2label.items()}
    return SenseModel(model, 2, labels, device, depth), proc


def _from_pretrained(cls, name):
    try:
        return cls.from_pretrained(name, attn_implementation="eager")
    except (TypeError, ValueError):
        return cls.from_pretrained(name)


def image_batches(proc, images, batch=16):
    out = []
    for i in range(0, len(images), batch):
        out.append(dict(proc(images=images[i:i + batch], return_tensors="pt")))
    return out


def audio_batches(proc, waves, sr=16000, batch=8):
    out = []
    for i in range(0, len(waves), batch):
        out.append(dict(proc(waves[i:i + batch], sampling_rate=sr, return_tensors="pt")))
    return out


# Script-free (parquet) image sources, tried in order. Hugging Face `datasets` no longer
# runs loading scripts, so frgfm/imagenette is read from its auto-converted parquet branch.
IMAGE_SOURCES = [
    dict(path="frgfm/imagenette", name="320px", revision="refs/convert/parquet"),
    dict(path="johnowhitaker/imagenette2-320"),
    dict(path="uoft-cs/cifar10"),
]


def _load_image_dataset():
    from datasets import load_dataset
    errors = []
    for src in IMAGE_SOURCES:
        for split in ("validation", "test", "train"):
            try:
                ds = load_dataset(split=split, **src)
                print(f"[images] {src['path']} ({split}), {len(ds)} images")
                return ds
            except Exception as e:  # noqa: BLE001
                errors.append(f"{src['path']}/{split}: {type(e).__name__}: {str(e)[:120]}")
    raise RuntimeError("no image dataset could be loaded; pass --images <folder>\n  " + "\n  ".join(errors))


def get_images(n, folder=None, seed=0):
    """Natural photos for averaging the vision Jacobian: a folder of jpg/png, or Imagenette."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    if folder:
        files = [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        files = [files[i] for i in rng.permutation(len(files))[:n]]
        return [Image.open(f).convert("RGB") for f in files]
    ds = _load_image_dataset()
    col = next(c for c, f in ds.features.items() if type(f).__name__ == "Image")
    idx = rng.permutation(len(ds))[:n]
    return [ds[int(i)][col].convert("RGB") for i in idx]


def get_audio(n, folder=None, hf="ashraq/esc50", sr=16000, seed=0):  # ashraq/esc50 is parquet
    """Real sound clips for averaging the audio Jacobian: a folder of wav/flac/ogg, or ESC-50."""
    import soundfile as sf
    from scipy.signal import resample_poly
    rng = np.random.default_rng(seed)
    raw = []
    if folder:
        files = [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs
                 if f.lower().endswith((".wav", ".flac", ".ogg"))]
        for i in rng.permutation(len(files))[:n]:
            raw.append(sf.read(files[i], dtype="float32"))
    else:
        from datasets import Audio, load_dataset
        ds = load_dataset(hf, split="train").cast_column("audio", Audio(decode=False))
        for i in rng.permutation(len(ds))[:n]:
            a = ds[int(i)]["audio"]
            src = io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"]
            raw.append(sf.read(src, dtype="float32"))
    waves = []
    for x, r in raw:
        if x.ndim > 1:
            x = x.mean(axis=1)
        if r != sr:
            g = np.gcd(int(r), sr)
            x = resample_poly(x, sr // g, int(r) // g).astype(np.float32)
        waves.append(x)
    return waves


# ------------------------------------------------------------------ Qwen
class QwenReceiver:
    """Steer Qwen at layer li (all positions >= add_from) and read word logits."""

    def __init__(self, model, li, device, add_from=16):
        self.model, self.li, self.device, self.add_from = model, li, device, add_from
        self._add = None
        self._prompt_only = False
        self.h = None
        model.model.layers[li].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        if self._add is not None and not (self._prompt_only and h.shape[1] == 1):
            h = h.clone()
            start = self.add_from if h.shape[1] > 1 else 0     # cached generation: one new position
            h[:, start:, :] += self._add.to(h.dtype)
        self.h = h
        return (h,) + tuple(out[1:]) if is_tuple else h

    @torch.no_grad()
    def mean_logits(self, ctx, add=None):
        """Next-token logits over the whole vocabulary, averaged over positions >= add_from."""
        self._add = None if add is None else torch.as_tensor(add, dtype=torch.float32, device=self.device)
        try:
            tot = None
            for i in range(len(ctx)):
                lg = self.model(input_ids=ctx[i:i + 1].to(self.device), use_cache=False).logits
                s = lg[0, self.add_from:, :].float().mean(0)
                tot = s if tot is None else tot + s
        finally:
            self._add = None
        return (tot / len(ctx)).cpu().numpy()

    @torch.no_grad()
    def generate(self, tok, prompt, add=None, max_new_tokens=40, seed=0, prompt_only=True):
        """Sampled continuation. The push is added at every prompt position after the first and,
        if prompt_only is False, also at every generated token (that version collapses into one
        repeated word at large pushes: 'grunt grunt grunt')."""
        enc = tok(prompt, return_tensors="pt").to(self.device)
        n = enc.input_ids.shape[1]
        self._add = None if add is None else torch.as_tensor(add, dtype=torch.float32, device=self.device)
        old, self.add_from = self.add_from, 1
        self._prompt_only = prompt_only
        torch.manual_seed(seed)
        try:
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7,
                                      top_p=0.9, repetition_penalty=1.3, pad_token_id=tok.eos_token_id)
        finally:
            self._add, self.add_from, self._prompt_only = None, old, False
        return tok.decode(out[0, n:], skip_special_tokens=True)

    @torch.no_grad()
    def state_norm(self, ctx):
        self.model(input_ids=ctx.to(self.device), use_cache=False)
        r = float(self.h[:, self.add_from:, :].float().norm(dim=-1).median())
        self.h = None
        return r

    @torch.no_grad()
    def word_logits(self, ctx, token_ids, add=None):
        self._add = None if add is None else torch.as_tensor(add, dtype=torch.float32, device=self.device)
        try:
            lg = self.model(input_ids=ctx.to(self.device), use_cache=False).logits
        finally:
            self._add = None
        return lg[:, self.add_from:, :][..., token_ids].float().mean(dim=(0, 1)).cpu().numpy()


# ------------------------------------------------------------------ contrastive speech
class PromptAdder:
    """Adds A[t] at prompt position t (t < len(A)) at one Qwen layer, for any sequence length >= len(A)
    (no KV cache: the whole sequence is re-run every step)."""

    def __init__(self, model, li):
        self.A = None
        model.model.layers[li].register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        if self.A is not None and h.shape[1] >= self.A.shape[0]:
            h = h.clone()
            h[:, :self.A.shape[0]] += self.A.to(h.dtype)[None]
        return (h,) + tuple(out[1:]) if is_tuple else h


@torch.no_grad()
def contrastive_generate(model, adder, tok, ids, A, A_ref, gamma=1.0, max_new_tokens=40, seed=0,
                         temperature=0.7, top_p=0.9, repetition_penalty=1.3):
    """Sample with  logits = l(no push) + gamma * (l(push A) - l(push A_ref)).

    The plain pushed text is dominated by what EVERY push does ("something odd is in the prompt"),
    so different sounds give near-identical text with the same seed. Subtracting the response to a
    reference push (the average sound) keeps only what is specific to this one; if nothing is
    specific, Qwen falls back to its unpushed continuation. A or A_ref None = that term unpushed."""
    dev = ids.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    seq = ids
    for _ in range(max_new_tokens):
        out = []
        for M in (None, A, A_ref):
            adder.A = M
            out.append(model(input_ids=seq, use_cache=False).logits[0, -1].float())
        adder.A = None
        l0, lp, lr = out
        lg = l0 + gamma * (lp - lr) if A is not None else l0
        for t in set(seq[0].tolist()):
            lg[t] = lg[t] / repetition_penalty if lg[t] > 0 else lg[t] * repetition_penalty
        p = torch.softmax(lg / temperature, -1).cpu()
        sp, si = torch.sort(p, descending=True)
        keep = torch.cumsum(sp, 0) - sp < top_p
        sp = sp * keep
        nxt = si[torch.multinomial(sp / sp.sum(), 1, generator=g)]
        if int(nxt) == tok.eos_token_id:
            break
        seq = torch.cat([seq, nxt.view(1, 1).to(dev)], 1)
    return tok.decode(seq[0, ids.shape[1]:], skip_special_tokens=True).strip().replace("\n", " ")
