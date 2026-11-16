"""fp32 PyTorch reference of Qwen-Image-2.1-Turbo T2I (text encoder, DiT, VAE decoder), straight from the GGUFs.

Weights are dequantised lazily per layer so it runs in 16 GB. Used to validate the ANE engine.
  python ref.py te "prompt"            -> out/te_<hash>.npy (prompt embeds)
  python ref.py gen "prompt" --size 256 -> out/ref_<size>.png
"""
import argparse
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GGUF, DIT_GGUF, TE_GGUF, VAE_ST, SIGMAS, ROOT, encode_prompt_ids, vae_stats  # noqa: E402

OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(os.cpu_count())


def T(a):
    return torch.from_numpy(a)


def rms(x, w=None, eps=1e-6):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


# ----------------------------------------------------------------------------------------------- text encoder
def rope_neox(x, pos, theta, dim):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    f = pos[:, None].double() * inv[None]
    cos, sin = torch.cos(f).float(), torch.sin(f).float()
    cos = torch.cat([cos, cos], -1)[:, None]
    sin = torch.cat([sin, sin], -1)[:, None]
    x1, x2 = x[..., : dim // 2], x[..., dim // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def text_encoder(ids, n_layers=36, return_all=False):
    g = GGUF(TE_GGUF)
    L = len(ids)
    emb = g.get("token_embd.weight")
    h = T(emb[np.array(ids)]).float()
    del emb
    pos = torch.arange(L)
    mask = torch.full((L, L), float("-inf")).triu(1)
    outs = []
    for i in range(n_layers):
        p = f"blk.{i}."
        x = rms(h, T(g.get(p + "attn_norm.weight")))
        q = (x @ T(g.get(p + "attn_q.weight")).T).view(L, 32, 128)
        k = (x @ T(g.get(p + "attn_k.weight")).T).view(L, 8, 128)
        v = (x @ T(g.get(p + "attn_v.weight")).T).view(L, 8, 128)
        q = rms(q, T(g.get(p + "attn_q_norm.weight")))
        k = rms(k, T(g.get(p + "attn_k_norm.weight")))
        q = rope_neox(q, pos, 5e6, 128)
        k = rope_neox(k, pos, 5e6, 128)
        k = k.repeat_interleave(4, dim=1)
        v = v.repeat_interleave(4, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(128) + mask
        o = torch.einsum("hqk,khd->qhd", s.softmax(-1), v).reshape(L, 4096)
        h = h + o @ T(g.get(p + "attn_output.weight")).T
        x = rms(h, T(g.get(p + "ffn_norm.weight")))
        a = F.silu(x @ T(g.get(p + "ffn_gate.weight")).T) * (x @ T(g.get(p + "ffn_up.weight")).T)
        h = h + a @ T(g.get(p + "ffn_down.weight")).T
        if return_all:
            outs.append(h.clone())
    return (h, outs) if return_all else h


def prompt_embeds(prompt):
    ids, drop = encode_prompt_ids(prompt)
    key = hashlib.sha1(prompt.encode()).hexdigest()[:10]
    path = os.path.join(OUT, f"te_{key}.npy")
    if os.path.exists(path):
        return np.load(path)
    t0 = time.time()
    h = text_encoder(ids)
    e = h[drop:].numpy().astype(np.float32)
    np.save(path, e)
    print(f"text encoder: {len(ids)} tokens ({len(ids) - drop} kept) in {time.time() - t0:.1f}s", file=sys.stderr)
    return e


# ----------------------------------------------------------------------------------------------- DiT
H, NH, HD, NL = 4096, 32, 128, 32
AXES = [16, 56, 56]


def rope_axis_freqs(dim, theta=10000):
    pos = torch.arange(8192)
    neg = torch.arange(1024).flip(0) * -1 - 1
    idx = torch.cat([pos, neg])
    return torch.outer(idx.double(), 1.0 / torch.pow(theta, torch.arange(0, dim, 2).double() / dim))  # angles


AXIS_ANG = [rope_axis_freqs(d) for d in AXES]


def dit_rope_angles(L_txt, h, w):
    """Angles [L_txt + h*w, 64] (complex pairs) for text then the target image (T2I layout)."""
    frame = list(range(L_txt)) + [L_txt] * (h * w)
    hi = list(range(L_txt)) + [y for y in range(-(h - h // 2), h // 2) for _ in range(w)]
    wi = list(range(L_txt)) + [x for _ in range(h) for x in range(-(w - w // 2), w // 2)]
    f = torch.tensor(frame); hh = torch.tensor(hi); ww = torch.tensor(wi)
    # negative indices address the tail of the table exactly like python indexing in the reference
    return torch.cat([AXIS_ANG[0][f], AXIS_ANG[1][hh], AXIS_ANG[2][ww]], -1).float()


def rope_interleaved(x, ang):
    """x [S, nh, 128] with complex pairs (2i, 2i+1); ang [S, 64]."""
    cos, sin = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
    xr, xi = x[..., 0::2], x[..., 1::2]
    out = torch.stack([xr * cos - xi * sin, xr * sin + xi * cos], -1)
    return out.flatten(-2)


def timestep_embedding(t, dim=256):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = 1000.0 * t * freqs
    return torch.cat([torch.cos(args), torch.sin(args)])


class DiT:
    def __init__(self, path=DIT_GGUF, weight_hook=None):
        self.g = GGUF(path)
        self.p = "model.diffusion_model."
        self.hook = weight_hook  # optional fn(name, array) -> array (e.g. LUT round-trip)
        self.small = {k: self.w(k) for k in ["img_in.weight", "proj_out.weight", "norm_out.linear.weight",
                                               "time_text_embed.timestep_embedder.linear_1.weight",
                                               "time_text_embed.timestep_embedder.linear_2.weight",
                                               "modulation.1.weight", "txt_in.in_layer.weight",
                                               "txt_in.out_layer.weight", "txt_in.text_norm.weight"]}

    def w(self, name):
        a = self.g.get(self.p + name)
        if self.hook is not None:
            a = self.hook(name, a)
        return T(a)

    def temb(self, t):
        s = self.small
        e = timestep_embedding(torch.tensor(float(t)))
        e = F.silu(e @ s["time_text_embed.timestep_embedder.linear_1.weight"].T)
        return e @ s["time_text_embed.timestep_embedder.linear_2.weight"].T

    def modulation(self, temb):
        return F.silu(temb) @ self.small["modulation.1.weight"].T  # [4H]: scale1, gate1, scale2, gate2

    def txt_in(self, e):
        s = self.small
        x = rms(e, s["txt_in.text_norm.weight"] + 1)
        return F.gelu(x @ s["txt_in.in_layer.weight"].T, approximate="tanh") @ s["txt_in.out_layer.weight"].T

    def block(self, i, x, mod, ang, kv_prefix=None, causal=False):
        """x [S, H]; mod [4H]; returns new x and (k, v) of this call."""
        p = f"transformer_blocks.{i}."
        sc1, g1, sc2, g2 = mod.split(H)
        S = x.shape[0]
        xm = F.layer_norm(x, (H,), eps=1e-6) * (1 + sc1)
        q = (xm @ self.w(p + "attn.to_q.weight").T).view(S, NH, HD)
        k = (xm @ self.w(p + "attn.to_k.weight").T).view(S, NH, HD)
        v = (xm @ self.w(p + "attn.to_v.weight").T).view(S, NH, HD)
        q = rms(q, self.w(p + "attn.norm_q.weight"))
        k = rms(k, self.w(p + "attn.norm_k.weight"))
        q = rope_interleaved(q, ang)
        k = rope_interleaved(k, ang)
        kk, vv = k, v
        if kv_prefix is not None:
            kk = torch.cat([kv_prefix[0], k]); vv = torch.cat([kv_prefix[1], v])
        o = torch.empty(S, NH, HD)
        for q0 in range(0, S, 512):
            qc = q[q0:q0 + 512]
            s = torch.einsum("qhd,khd->hqk", qc, kk) / math.sqrt(HD)
            if causal:
                s = s + torch.full((S, S), float("-inf")).triu(1)[q0:q0 + 512]
            o[q0:q0 + 512] = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv)
        o = o.reshape(S, H)
        x = x + torch.tanh(g1) * (o @ self.w(p + "attn.to_out.0.weight").T)
        xm = F.layer_norm(x, (H,), eps=1e-6) * (1 + sc2)
        gu = self.w(p + "img_mlp.gate_up.weight")
        gate, up = gu[: 3 * H], gu[3 * H:]
        a = F.silu(xm @ gate.T) * (xm @ up.T)
        x = x + torch.tanh(g2) * (a @ self.w(p + "img_mlp.out.weight").T)
        return x, (k, v)

    def prefill_text(self, e, ang_txt, layers=NL):
        """Run text tokens (t = 0 modulation, causal) through all blocks, returning per-layer (k, v)."""
        x = self.txt_in(T(e))
        mod0 = self.modulation(self.temb(0.0))
        kvs = []
        for i in range(layers):
            x, kv = self.block(i, x, mod0, ang_txt, causal=True)
            kvs.append(kv)
        return kvs

    def step(self, lat, t, kvs, ang_img, layers=NL):
        x = lat @ self.small["img_in.weight"].T
        temb = self.temb(t)
        mod = self.modulation(temb)
        for i in range(layers):
            x, _ = self.block(i, x, mod, ang_img, kv_prefix=kvs[i])
        scale = F.silu(temb) @ self.small["norm_out.linear.weight"].T
        x = F.layer_norm(x, (H,), eps=1e-6) * (1 + scale)
        return x @ self.small["proj_out.weight"].T


# ----------------------------------------------------------------------------------------------- VAE decoder
class VAEDecoder:
    def __init__(self):
        from safetensors.torch import load_file
        sd = load_file(VAE_ST)
        self.w = {k: v.float() for k, v in sd.items() if k.startswith("decoder.") or k.startswith("post_quant")}

    def rmsn(self, x, name):
        return F.normalize(x, dim=1) * (x.shape[1] ** 0.5) * self.w[name].view(1, -1, 1, 1)

    def conv(self, x, name, pad=1):
        return F.conv2d(x, self.w[name + ".weight"], self.w[name + ".bias"], padding=pad)

    def res(self, x, p):
        h = self.conv(x, p + ".conv_shortcut", 0) if (p + ".conv_shortcut.weight") in self.w else x
        x = self.conv(F.silu(self.rmsn(x, p + ".norm1.gamma")), p + ".conv1")
        x = self.conv(F.silu(self.rmsn(x, p + ".norm2.gamma")), p + ".conv2")
        return x + h

    def attn(self, x, p):
        idn = x
        B, C, Hh, W = x.shape
        x = self.rmsn(x, p + ".norm.gamma")
        qkv = F.conv2d(x, self.w[p + ".to_qkv.weight"], self.w[p + ".to_qkv.bias"])
        qkv = qkv.reshape(B, 1, 3 * C, -1).permute(0, 1, 3, 2)
        q, k, v = qkv.chunk(3, -1)
        o = F.scaled_dot_product_attention(q, k, v)
        o = o.squeeze(1).permute(0, 2, 1).reshape(B, C, Hh, W)
        return F.conv2d(o, self.w[p + ".proj.weight"], self.w[p + ".proj.bias"]) + idn

    @staticmethod
    def dup_up(x, cin, cout, ft):
        factor = ft * 4
        rep = cout * factor // cin
        B, C, Hh, W = x.shape
        x = x.repeat_interleave(rep, dim=1)
        x = x.view(B, cout, ft, 2, 2, 1, Hh, W).permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(B, cout, ft, Hh * 2, W * 2)
        return x[:, :, ft - 1]

    def __call__(self, z):
        """z [1, 64, h, w] (already de-normalised) -> image [1, 4, 16h, 16w] in [-1, 1]."""
        x = F.conv2d(z, self.w["post_quant_conv.weight"], self.w["post_quant_conv.bias"])
        x = self.conv(x, "decoder.conv_in")
        x = self.res(x, "decoder.mid_block.resnets.0")
        x = self.attn(x, "decoder.mid_block.attentions.0")
        x = self.res(x, "decoder.mid_block.resnets.1")
        dims = [1152, 1152, 1152, 576, 288, 144]
        tup = [True, True, True, False]
        for i in range(5):
            p = f"decoder.up_blocks.{i}"
            xc = x
            for r in range(3):
                x = self.res(x, f"{p}.resnets.{r}")
            if i < 4:
                x = F.interpolate(x, scale_factor=2.0, mode="nearest-exact")
                x = self.conv(x, f"{p}.upsampler.resample.1")
                x = x + self.dup_up(xc, dims[i], dims[i + 1], 2 if tup[i] else 1)
        x = F.silu(self.rmsn(x, "decoder.norm_out.gamma"))
        x = self.conv(x, "decoder.conv_out")
        return x.clamp(-1, 1)


class VAEEncoder:
    """Qwen-Image-2.1 VAE encoder (Wan-2.2-style, image specialisation: the checkpoint already stores 2-D kernels).

    Single frame == chunk 0 of the causal-3D encoder: causal convs see 2 zero frames before the frame (the 2-D kernels
    are that last time slice), downsample3d's time_conv is skipped on the first chunk (it only caches), and AvgDown3D
    with factor_t=2 pads ONE zero frame in front, so half of each averaging group is zero (exactly reproduced below).
    Input [1, 4, H, W] RGBA in [-1, 1] (alpha = +1 for RGB images), H, W multiples of 16.
    Output: posterior mean mu [1, 64, H/16, W/16] (un-normalised; DiT latents = (mu - latents_mean) / latents_std).
    """
    DIMS = [96, 96, 192, 384, 768, 768]
    TDOWN = [False, True, True, True, False]

    def __init__(self):
        from safetensors.torch import load_file
        sd = load_file(VAE_ST)
        self.w = {k: v.float() for k, v in sd.items() if k.startswith("encoder.") or k.startswith("quant_conv")}
        self.stats = {}

    rmsn = VAEDecoder.rmsn
    conv = VAEDecoder.conv
    res = VAEDecoder.res
    attn = VAEDecoder.attn

    @staticmethod
    def avg_down(x, cin, cout, ft, fs):
        """AvgDown3D on a single frame (T=1): zero frame prepended when ft=2."""
        B, C, H, W = x.shape
        x = x.view(B, C, 1, H, W)
        if ft == 2:
            x = torch.cat([torch.zeros_like(x), x], 2)
        T = x.shape[2]
        x = x.view(B, C, T // ft, ft, H // fs, fs, W // fs, fs).permute(0, 1, 3, 5, 7, 2, 4, 6)
        x = x.reshape(B, C * ft * fs * fs, T // ft, H // fs, W // fs)
        x = x.view(B, cout, C * ft * fs * fs // cout, T // ft, H // fs, W // fs).mean(2)
        return x[:, :, 0]

    def down(self, x, i):
        p = f"encoder.down_blocks.{i}"
        xc = x
        for r in range(2):
            x = self.res(x, f"{p}.resnets.{r}")
        fs = 2 if i < 4 else 1
        if i < 4:
            x = F.pad(x, (0, 1, 0, 1))
            w = self.w[f"{p}.downsampler.resample.1.weight"]
            x = F.conv2d(x, w, self.w[f"{p}.downsampler.resample.1.bias"], stride=2)
        return x + self.avg_down(xc, self.DIMS[i], self.DIMS[i + 1], 2 if self.TDOWN[i] else 1, fs)

    def features(self, x):
        """conv_in + the 5 down blocks: [1, 4, H, W] -> [1, 768, H/16, W/16]."""
        x = self.conv(x, "encoder.conv_in")
        for i in range(5):
            x = self.down(x, i)
            self.stats[f"d{i}"] = float(x.abs().max())
        return x

    def head(self, x):
        """mid block + norm_out/SiLU/conv_out + quant_conv -> mu [1, 64, h, w]."""
        x = self.res(x, "encoder.mid_block.resnets.0")
        x = self.attn(x, "encoder.mid_block.attentions.0")
        x = self.res(x, "encoder.mid_block.resnets.1")
        self.stats["mid"] = float(x.abs().max())
        x = F.silu(self.rmsn(x, "encoder.norm_out.gamma"))
        x = self.conv(x, "encoder.conv_out")
        x = F.conv2d(x, self.w["quant_conv.weight"], self.w["quant_conv.bias"])
        return x[:, :64]

    def __call__(self, img):
        return self.head(self.features(img))


def load_image(path, width=None, height=None):
    """PNG/JPEG -> [1, 4, H, W] in [-1, 1] (RGB + alpha; alpha = 1 when the file has none). Optional resize."""
    from PIL import Image
    im = Image.open(path)
    im = im.convert("RGBA")
    if width and height and im.size != (width, height):
        im = im.resize((width, height), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1)[None].contiguous()


def save_png(img, path):
    """img [1, 4, H, W] in [-1, 1] -> RGBA png (alpha kept, also an RGB-on-white copy)."""
    from PIL import Image
    a = ((img[0].permute(1, 2, 0).numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(a, "RGBA").save(path)
    return path


def generate(prompt, size=256, seed=42, layers=NL, steps=None, save=True, width=None, height=None, tag=None):
    e = prompt_embeds(prompt)
    L = e.shape[0]
    width, height = width or size, height or size
    hh, ww = height // 16, width // 16
    tag = tag or (f"{size}" if width == height else f"{width}x{height}")
    dit = DiT()
    ang = dit_rope_angles(L, hh, ww)
    t0 = time.time()
    with torch.no_grad():
        kvs = dit.prefill_text(e, ang[:L], layers)
        print(f"text prefill {time.time() - t0:.1f}s", file=sys.stderr)
        g = torch.Generator().manual_seed(seed)
        lat = torch.randn(1, 1, 64, hh, ww, generator=g).view(64, hh * ww).T.contiguous()
        sig = SIGMAS if steps is None else SIGMAS[:steps] + [0.0]
        for i in range(len(sig) - 1):
            v = dit.step(lat, sig[i], kvs, ang[L:], layers)
            lat = lat + (sig[i + 1] - sig[i]) * v
            print(f"step {i} sigma {sig[i]:.4f} |v| {v.abs().mean():.4f} t={time.time() - t0:.1f}s", file=sys.stderr)
        np.save(os.path.join(OUT, f"ref_lat_{tag}.npy"), lat.numpy())
        mean, std = vae_stats()
        z = lat.T.reshape(1, 64, hh, ww) * T(std).view(1, 64, 1, 1) + T(mean).view(1, 64, 1, 1)
        img = VAEDecoder()(z)
    if save:
        return save_png(img, os.path.join(OUT, f"ref_{tag}.png"))
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("prompt")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.cmd == "te":
        e = prompt_embeds(a.prompt)
        print(e.shape, e.mean(), e.std())
    elif a.cmd == "gen":
        print(generate(a.prompt, a.size, a.seed, width=a.width, height=a.height, tag=a.tag))
