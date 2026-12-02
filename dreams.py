"""Make a direction in a sense model's J-space visible and audible.

A dream is an input optimised so that the model's own state at the lens block moves
along a direction d:   maximise cos( mean_p h_p(x) - mu , d )
where mu is the mean patch state over ordinary inputs. No text model and no generator
is involved: the picture is painted by the ImageNet ViT alone, the sound by the AudioSet
AST alone. Dreams of this kind are textures, not photographs or recordings; what matters
is whether the receiver itself then recognises its dream (checked after every dream).

  dream_image(sense, d, mu)  -> PIL image (Fourier-parameterised pixels, jitter and scale)
  dream_sound(sense, d, mu)  -> AST input features [1024, 128] (normalised fbank)
  fbank_to_wave(feats)       -> 16 kHz waveform (mel -> linear power by non-negative least
                                squares, Griffin-Lim phase, de-emphasis), so the dream can
                                be played and fed back through the real feature extractor
"""

import numpy as np
import torch
import torch.nn.functional as F

AST_MEAN, AST_STD = -4.2677393, 4.5689974   # ASTFeatureExtractor normalisation: (fbank - mean) / (2 std)


def _state_cos(sense, batch, d, mu):
    with torch.enable_grad():
        z = sense._forward(batch)
        m = sense.h[:, sense.n_prefix:, :].float().mean(1) - mu
        return F.cosine_similarity(m, d[None], dim=-1).mean(), z


def mean_patch_state(sense, batches):
    ms = []
    with torch.no_grad():
        for b in batches:
            sense._forward(b)
            ms.append(sense.h[:, sense.n_prefix:, :].float().mean(1).cpu())
    sense.h = None
    return torch.cat(ms).mean(0)


# ------------------------------------------------------------------ vision
def _fourier_image(size, device, seed, decay=1.0):
    g = torch.Generator().manual_seed(seed)
    fy = torch.fft.fftfreq(size)[:, None]
    fx = torch.fft.rfftfreq(size)[None, :]
    scale = 1.0 / torch.clamp((fx ** 2 + fy ** 2).sqrt(), min=1.0 / size) ** decay
    spec = (torch.randn(3, size, size // 2 + 1, 2, generator=g) * 0.01).to(device).requires_grad_(True)
    return spec, (scale / scale.max()).to(device)


def _render(spec, scale, size):
    img = torch.fft.irfft2(torch.view_as_complex(spec) * scale, s=(size, size), norm="ortho") * size / 8
    return torch.sigmoid(img)[None]                       # [1, 3, H, W] in (0, 1)


def dream_image(sense, d, mu, steps=256, size=224, lr=0.05, seed=0, jitter=8):
    dev = sense.device
    d = torch.as_tensor(d, dtype=torch.float32, device=dev)
    d = d / d.norm()
    mu = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    spec, scale = _fourier_image(size, dev, seed)
    opt = torch.optim.Adam([spec], lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        x = _render(spec, scale, size)
        dx, dy = rng.integers(-jitter, jitter + 1, 2)
        x = torch.roll(x, (int(dx), int(dy)), dims=(2, 3))
        s = float(rng.uniform(0.9, 1.1))
        x = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        c, _ = _state_cos(sense, {"pixel_values": x * 2 - 1}, d, mu)
        opt.zero_grad()
        (-c).backward()
        opt.step()
    with torch.no_grad():
        x = _render(spec, scale, size)
        c, z = _state_cos(sense, {"pixel_values": x * 2 - 1}, d, mu)
    from PIL import Image
    arr = (x[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr), float(c), z[0].detach().cpu().numpy()


# ------------------------------------------------------------------ hearing
def dream_sound(sense, d, mu, steps=256, frames=1024, bins=128, lr=0.1, seed=0, start=None):
    """Optimise AST input features. Parameterised at half time resolution (smooth in time),
    squashed into the range real clips occupy. A small random time shift each step; a full
    roll is not used, because the AST's position embeddings make it fight the objective."""
    dev = sense.device
    d = torch.as_tensor(d, dtype=torch.float32, device=dev)
    d = d / d.norm()
    mu = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    lo, hi = -1.35, 1.1
    g = torch.Generator().manual_seed(seed)
    if start is None:
        base = torch.full((1, 1, frames // 2, bins), -0.75) + 0.05 * torch.randn(1, 1, frames // 2, bins, generator=g)
    else:
        base = F.interpolate(torch.as_tensor(start, dtype=torch.float32)[None, None], size=(frames // 2, bins),
                             mode="bilinear", align_corners=False)
    u = (base.clamp(lo + 1e-3, hi - 1e-3) - lo) / (hi - lo)
    p = torch.logit(u).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([p], lr=lr)
    rng = np.random.default_rng(seed)

    def feats(p):
        x = lo + (hi - lo) * torch.sigmoid(p)
        return F.interpolate(x, size=(frames, bins), mode="bilinear", align_corners=False)[:, 0]

    for _ in range(steps):
        x = torch.roll(feats(p), int(rng.integers(-4, 5)), dims=1)
        c, _ = _state_cos(sense, {"input_values": x}, d, mu)
        tv = (x[:, 1:] - x[:, :-1]).abs().mean() + (x[:, :, 1:] - x[:, :, :-1]).abs().mean()
        opt.zero_grad()
        (-c + 0.05 * tv).backward()
        opt.step()
    with torch.no_grad():
        x = feats(p)
        c, z = _state_cos(sense, {"input_values": x}, d, mu)
    return x[0].cpu().numpy(), float(c), z[0].detach().cpu().numpy()


def _mel_filters():
    from transformers.audio_utils import mel_filter_bank
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mel_filter_bank(257, 128, 20, 8000, 16000, None, "kaldi", triangularize_in_mel_space=True)  # [257, 128]


def fbank_to_wave(feats, sr=16000, n_iter=96, seed=0):
    """Normalised AST features [T, 128] -> waveform. Approximate, but the result is checked by
    running it back through the real feature extractor and the AST."""
    fb = _mel_filters()                                            # [257, 128]
    mel = np.exp(feats * (2 * AST_STD) + AST_MEAN)                 # mel power [T, 128]
    lin = np.maximum(mel @ np.linalg.pinv(fb), 1e-10)              # [T, 257]
    for _ in range(60):                                            # non-negative least squares
        lin *= (mel @ fb.T) / (lin @ fb @ fb.T + 1e-12)
    mag = torch.as_tensor(np.sqrt(lin).T, dtype=torch.float32)    # [257, T]
    win = torch.hann_window(400, periodic=False)
    g = torch.Generator().manual_seed(seed)
    phase = torch.exp(2j * np.pi * torch.rand(mag.shape, generator=g))
    kw = dict(n_fft=512, hop_length=160, win_length=400, window=win, center=True)
    for _ in range(n_iter):
        y = torch.istft(mag * phase, **kw)
        S = torch.stft(y, return_complex=True, **kw)[:, :mag.shape[1]]
        phase = torch.exp(1j * torch.angle(S))
    y = torch.istft(mag * phase, **kw).numpy()
    from scipy.signal import lfilter
    y = lfilter([1.0], [1.0, -0.97], y)                           # undo the extractor's pre-emphasis
    y = y - y.mean()
    return (0.9 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)
