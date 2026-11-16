"""fp32 PyTorch reference of Qwen-Image-2.1(-Turbo) EDITING, straight from the GGUFs (spec: Tools/bench/EDIT_SPEC.md).

Mirrors stable-diffusion.cpp (src/conditioning/conditioner.hpp VERSION_QWEN_IMAGE_2_1, model/te/llm.hpp Qwen3-VL,
model/diffusion/qwen_image_2_1.hpp, model/vae/wan_vae.hpp, pipeline/image.cpp):
  1. reference image -> resized to the target pixel count (multiple of 32, nearest) -> RGBA in [0, 1]
  2. Qwen3-VL vision encoder (mmproj GGUF): 16-px patches, 2x2 merge, + 3 DeepStack features
  3. Qwen3-VL-8B LLM over  system / user "<image1><|vision_start|>[vision]<|vision_end|>{instruction}" / assistant,
     interleaved M-RoPE, DeepStack adds after layers 0-2; hidden state after layer 36 (no final norm), 14 system
     tokens dropped
  4. VAE encoder (64-ch, 16x) of the same resized reference -> (mu - mean) / std
  5. DiT: prefix = text tokens with the vision slots REPLACED by the reference-latent tokens (4 per vision token),
     t = 0 modulation, causal over text / bidirectional inside the image; prefix K/V cached; target tokens attend to
     prefix + themselves with the step's t.
Weights are dequantised lazily per layer (16 GB Mac). Stages cache their outputs under out/ so they can run separately:
  python ref_edit.py cond   img.png "instruction" -W 768 -H 512    # vision + LLM + VAE encode
  python ref_edit.py gen    img.png "instruction" -W 768 -H 512 --rng philox   # + DiT 8 steps + VAE decode
  python ref_edit.py vaerec img.png -W 768 -H 512                  # VAE encode->decode round trip (PSNR)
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
import ref  # noqa: E402
from ref import T, rms, DiT, VAEDecoder, save_png, H as DH  # noqa: E402
from common import GGUF, TE_GGUF, MODELS, ROOT, SIGMAS, SYS_ONLY, tokenizer, vae_stats, VAE_ST  # noqa: E402

MMPROJ = os.path.join(MODELS, "mmproj-Qwen3VL-8B-F16.gguf")
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(os.cpu_count())

VISION_START, IMAGE_PAD, VISION_END = 151652, 151655, 151653
ABLATE = os.environ.get("QIMG_EDIT_ABLATE", "")  # sensitivity tests only: "nodeep" | "1drope"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------------------------- image prep
def ref_size(rw, rh, W, H, factor=32):
    """sd.cpp pipeline/image.cpp ('qwen' preset, Qwen-Image-2.1): reference resized to the TARGET pixel count."""
    target = W * H
    vw = math.sqrt((target * rw) // rh)          # integer division as in C++ (int * int64 / int64)
    vh = vw * rh / rw
    # C++ round(): half away from zero
    rnd = lambda v: math.floor(v + 0.5)
    return int(rnd(vw / factor) * factor), int(rnd(vh / factor) * factor)


def load_ref(path, W, H):
    """RGBA float [h, w, 4] in [0, 1] at the sd.cpp VAE/VLM size (nearest resize like sd::ops::interpolate)."""
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    a = np.asarray(im).astype(np.float32) / 255.0
    rh, rw = a.shape[:2]
    vw, vh = ref_size(rw, rh, W, H)
    if (vw, vh) != (rw, rh):
        yi = (np.arange(vh) * rh) // vh
        xi = (np.arange(vw) * rw) // vw
        a = a[yi][:, xi]
    return np.ascontiguousarray(a)


# ----------------------------------------------------------------------------------------------- vision encoder
class Vision:
    """Qwen3-VL vision tower (27 blocks, 1152 wide, 16 heads x 72) + merger + DeepStack mergers (llama.cpp mmproj names)."""
    NL, D, NH, HD = 27, 1152, 16, 72
    DEEP = [8, 16, 24]

    def __init__(self, path=MMPROJ):
        self.g = GGUF(path)

    def w(self, n):
        return T(self.g.get(n)).float()

    def __call__(self, rgba):
        """rgba [h, w, 4] in [0,1] -> (main [N/4, 4096], [deepstack x3 [N/4, 4096]], (gh, gw) merged grid)."""
        a = rgba[..., 3:4]
        rgb = rgba[..., :3] * a + 1.0 - a                       # composite on white
        x = T(np.ascontiguousarray((2.0 * rgb - 1.0).transpose(2, 0, 1))).float()  # [3, H, W] in [-1, 1]
        Hh, Ww = x.shape[1:]
        gh, gw = Hh // 16, Ww // 16
        assert gh % 2 == 0 and gw % 2 == 0
        # temporal patch 2 of a duplicated frame == conv with (w_t0 + w_t1)
        wpe = self.w("v.patch_embd.weight") + self.w("v.patch_embd.weight.1")
        p = F.conv2d(x[None], wpe, self.w("v.patch_embd.bias"), stride=16)[0]   # [1152, gh, gw]
        # token order: 2x2 merge blocks in raster order, raster inside each block
        rows = torch.tensor([bh * 2 + ih for bh in range(gh // 2) for bw in range(gw // 2) for ih in range(2) for iw in range(2)])
        cols = torch.tensor([bw * 2 + iw for bh in range(gh // 2) for bw in range(gw // 2) for ih in range(2) for iw in range(2)])
        h = p[:, rows, cols].T.contiguous()                      # [N, 1152]
        # learned 48x48 position table, bilinear (align-corners) resampled to the grid
        tab = self.w("v.position_embd.weight").view(48, 48, self.D)
        def lin(n):
            pos = torch.zeros(n, dtype=torch.float64) if n == 1 else torch.arange(n, dtype=torch.float64) * 47 / (n - 1)
            f = pos.floor().long(); c = (f + 1).clamp(max=47); d = (pos - f).float()
            return f, c, d
        hf, hc, dh = lin(gh); wf, wc, dw = lin(gw)
        hf, hc, dh = hf[rows], hc[rows], dh[rows][:, None]
        wf, wc, dw = wf[cols], wc[cols], dw[cols][:, None]
        h = h + (tab[hf, wf] * (1 - dh) * (1 - dw) + tab[hf, wc] * (1 - dh) * dw
                 + tab[hc, wf] * dh * (1 - dw) + tab[hc, wc] * dh * dw)
        # 2D RoPE: 36 dims per axis (18 freqs h, 18 freqs w), rotate-half over 72
        inv = 1.0 / (10000 ** (torch.arange(0, 36, 2, dtype=torch.float64) / 36))
        ang = torch.cat([rows[:, None].double() * inv, cols[:, None].double() * inv], -1)  # [N, 36]
        cos = torch.cos(ang).float().repeat(1, 2)[:, None]; sin = torch.sin(ang).float().repeat(1, 2)[:, None]
        def rope(t):
            t1, t2 = t[..., :36], t[..., 36:]
            return t * cos + torch.cat([-t2, t1], -1) * sin
        N = h.shape[0]
        deep = []
        for i in range(self.NL):
            p_ = f"v.blk.{i}."
            y = F.layer_norm(h, (self.D,), self.w(p_ + "ln1.weight"), self.w(p_ + "ln1.bias"), 1e-6)
            qkv = y @ self.w(p_ + "attn_qkv.weight").T + self.w(p_ + "attn_qkv.bias")
            q, k, v = [t.view(N, self.NH, self.HD) for t in qkv.split(self.D, -1)]
            q, k = rope(q), rope(k)
            o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
            o = o.transpose(0, 1).reshape(N, self.D)
            h = h + o @ self.w(p_ + "attn_out.weight").T + self.w(p_ + "attn_out.bias")
            y = F.layer_norm(h, (self.D,), self.w(p_ + "ln2.weight"), self.w(p_ + "ln2.bias"), 1e-6)
            y = F.gelu(y @ self.w(p_ + "ffn_up.weight").T + self.w(p_ + "ffn_up.bias"), approximate="tanh")
            h = h + y @ self.w(p_ + "ffn_down.weight").T + self.w(p_ + "ffn_down.bias")
            if i in self.DEEP:
                d = f"v.deepstack.{i}."
                z = h.reshape(N // 4, 4 * self.D)
                z = F.layer_norm(z, (4 * self.D,), self.w(d + "norm.weight"), self.w(d + "norm.bias"), 1e-6)
                z = F.gelu(z @ self.w(d + "fc1.weight").T + self.w(d + "fc1.bias"))
                deep.append(z @ self.w(d + "fc2.weight").T + self.w(d + "fc2.bias"))
        z = F.layer_norm(h, (self.D,), self.w("v.post_ln.weight"), self.w("v.post_ln.bias"), 1e-6).reshape(N // 4, 4 * self.D)
        z = F.gelu(z @ self.w("mm.0.weight").T + self.w("mm.0.bias"))
        main = z @ self.w("mm.2.weight").T + self.w("mm.2.bias")
        return main, deep, (gh // 2, gw // 2)


# ----------------------------------------------------------------------------------------------- LLM with vision
def edit_prompt_ids(instruction, n_vis):
    """Token ids of the edit template with n_vis <|image_pad|> slots, index of the first slot, #dropped system tokens."""
    tok = tokenizer()
    pre = SYS_ONLY + "<|im_start|>user\n<image1><|vision_start|>"
    post = "<|vision_end|>" + (instruction if instruction else " ") + "<|im_end|>\n<|im_start|>assistant\n"
    a = tok.encode(pre, add_special_tokens=False).ids
    b = tok.encode(post, add_special_tokens=False).ids
    drop = len(tok.encode(SYS_ONLY, add_special_tokens=False).ids)
    return a + [IMAGE_PAD] * n_vis + b, len(a), drop


def mrope_positions(L, idx, gh, gw):
    """sd.cpp LLMRunner::build_position_ids for one image grid (merged units) starting at token idx -> [3, L] (t, h, w)."""
    pos = np.tile(np.arange(L), (3, 1))
    n = gh * gw
    end = idx + n
    nxt = idx + max(gh, gw)
    pos[:, end:] = nxt + np.arange(L - end)
    r = np.arange(n)
    pos[0, idx:end] = idx
    pos[1, idx:end] = idx + r // gw
    pos[2, idx:end] = idx + r % gw
    return pos


def rope_imrope(x, pos3, theta=5e6, dim=128, sections=(24, 20, 20)):
    """Interleaved M-RoPE (ggml GGML_ROPE_TYPE_IMROPE): freq j uses h if j%3==1 and j<3*s_h, w if j%3==2 and j<3*s_w,
    else t; rotate-half (neox) pairs (j, j+64)."""
    j = np.arange(dim // 2)
    axis = np.zeros(dim // 2, np.int64)
    axis[(j % 3 == 1) & (j < 3 * sections[1])] = 1
    axis[(j % 3 == 2) & (j < 3 * sections[2])] = 2
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    p = torch.from_numpy(pos3[axis].T.copy()).double()        # [L, 64] position per freq
    f = p * inv[None]
    cos = torch.cat([torch.cos(f), torch.cos(f)], -1).float()[:, None]
    sin = torch.cat([torch.sin(f), torch.sin(f)], -1).float()[:, None]
    x1, x2 = x[..., : dim // 2], x[..., dim // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def llm_edit(ids, vis_idx, vis_main, deep, pos3, n_layers=36):
    g = GGUF(TE_GGUF)
    L = len(ids)
    emb = g.get("token_embd.weight")
    h = T(emb[np.array(ids)]).float()
    del emb
    n = vis_main.shape[0]
    sl = slice(vis_idx, vis_idx + n)
    h[sl] = vis_main
    mask = torch.full((L, L), float("-inf")).triu(1)
    for i in range(n_layers):
        p = f"blk.{i}."
        x = rms(h, T(g.get(p + "attn_norm.weight")))
        q = (x @ T(g.get(p + "attn_q.weight")).T).view(L, 32, 128)
        k = (x @ T(g.get(p + "attn_k.weight")).T).view(L, 8, 128)
        v = (x @ T(g.get(p + "attn_v.weight")).T).view(L, 8, 128)
        q = rms(q, T(g.get(p + "attn_q_norm.weight")))
        k = rms(k, T(g.get(p + "attn_k_norm.weight")))
        q = rope_imrope(q, pos3)
        k = rope_imrope(k, pos3)
        k = k.repeat_interleave(4, dim=1)
        v = v.repeat_interleave(4, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(128) + mask
        o = torch.einsum("hqk,khd->qhd", s.softmax(-1), v).reshape(L, 4096)
        h = h + o @ T(g.get(p + "attn_output.weight")).T
        x = rms(h, T(g.get(p + "ffn_norm.weight")))
        a = F.silu(x @ T(g.get(p + "ffn_gate.weight")).T) * (x @ T(g.get(p + "ffn_up.weight")).T)
        h = h + a @ T(g.get(p + "ffn_down.weight")).T
        if i < len(deep):
            h[sl] = h[sl] + deep[i]
    return h


# ----------------------------------------------------------------------------------------------- VAE encoder
class VAEEncoder:
    """Qwen-Image-2.1 VAE encoder (2D convs, RMS norms, residual AvgDown shortcuts), single frame."""
    TDOWN = [False, True, True, True, False]   # temporal factor of each down block's avg shortcut
    SDOWN = [True, True, True, True, False]

    def __init__(self):
        from safetensors.torch import load_file
        sd = load_file(VAE_ST)
        self.w = {k: v.float() for k, v in sd.items() if k.startswith("encoder.") or k.startswith("quant_conv")}

    rmsn = VAEDecoder.rmsn
    conv = VAEDecoder.conv
    res = VAEDecoder.res
    attn = VAEDecoder.attn

    @staticmethod
    def avg_down(x, cout, ft, fs):
        """diffusers AvgDown3D on a single frame: the frame is front-padded with ft-1 zero frames before grouping."""
        B, C, Hh, W = x.shape
        x = x[:, :, None]
        if ft > 1:
            x = torch.cat([torch.zeros_like(x).repeat(1, 1, ft - 1, 1, 1), x], 2)
        x = x.view(B, C, 1, ft, Hh // fs, fs, W // fs, fs).permute(0, 1, 3, 5, 7, 2, 4, 6)
        x = x.reshape(B, C * ft * fs * fs, Hh // fs, W // fs)
        g = C * ft * fs * fs // cout
        return x.view(B, cout, g, Hh // fs, W // fs).mean(2)

    def __call__(self, img):
        """img [1, 4, H, W] in [-1, 1] -> posterior mean [1, 64, H/16, W/16] (raw VAE latent space)."""
        x = self.conv(img, "encoder.conv_in")
        for i in range(5):
            p = f"encoder.down_blocks.{i}"
            xc = x
            for r in range(2):
                x = self.res(x, f"{p}.resnets.{r}")
            if self.SDOWN[i]:
                x = F.conv2d(F.pad(x, (0, 1, 0, 1)), self.w[f"{p}.downsampler.resample.1.weight"],
                             self.w[f"{p}.downsampler.resample.1.bias"], stride=2)
            x = x + self.avg_down(xc, x.shape[1], 2 if self.TDOWN[i] else 1, 2 if self.SDOWN[i] else 1)
        x = self.res(x, "encoder.mid_block.resnets.0")
        x = self.attn(x, "encoder.mid_block.attentions.0")
        x = self.res(x, "encoder.mid_block.resnets.1")
        x = F.silu(self.rmsn(x, "encoder.norm_out.gamma"))
        x = self.conv(x, "encoder.conv_out")
        x = F.conv2d(x, self.w["quant_conv.weight"], self.w["quant_conv.bias"])
        return x[:, :64]


def vae_encode_norm(rgba):
    """RGBA [h, w, 4] in [0, 1] -> normalised DiT latent tokens [h/16 * w/16, 64] and the grid (hl, wl)."""
    img = T(np.ascontiguousarray((2.0 * rgba - 1.0).transpose(2, 0, 1)))[None].float()
    mu = VAEEncoder()(img)
    mean, std = vae_stats()
    z = (mu - T(mean).view(1, 64, 1, 1)) / T(std).view(1, 64, 1, 1)
    hl, wl = z.shape[2:]
    return z[0].reshape(64, hl * wl).T.contiguous(), (hl, wl)


# ----------------------------------------------------------------------------------------------- DiT layout
def axis_freqs(dim, theta=10000):
    return 1.0 / torch.pow(theta, torch.arange(0, dim, 2).double() / dim)


AXF = [axis_freqs(d) for d in ref.AXES]


def angles(pos):
    """pos [S, 3] (frame, h, w) -> [S, 64] interleaved-pair angles (8 frame + 28 h + 28 w)."""
    p = torch.as_tensor(pos, dtype=torch.float64)
    return torch.cat([p[:, a:a + 1] * AXF[a][None] for a in range(3)], -1).float()


def build_layout(n_ctx, slot_begin, n_slots, ref_hw, tgt_hw):
    """sd.cpp QwenImage21Layout::build for one reference. Returns segments [(kind, start, end, ctx_start)], positions
    [S, 3] and the prefix length. kind 'txt' rows come from txt_in(context)[ctx_start:...], 'ref' from img_in(ref)."""
    segs, pos = [], []
    position = 0

    def img(hw):
        nonlocal position
        h, w = hw
        for y in range(h):
            for x in range(w):
                pos.append((position, y - (h - h // 2), x - (w - w // 2)))
        position += max(h, w)

    def txt(a, b):
        nonlocal position
        segs.append(("txt", len(pos), len(pos) + b - a, a))
        for _ in range(a, b):
            pos.append((position, position, position)); position += 1

    if slot_begin > 0:
        txt(0, slot_begin)
    assert n_slots * 4 == ref_hw[0] * ref_hw[1], "vision slots x4 must equal the reference latent token count"
    s0 = len(pos); img(ref_hw); segs.append(("ref", s0, len(pos), slot_begin))
    if slot_begin + n_slots < n_ctx:
        txt(slot_begin + n_slots, n_ctx)
    prefix = len(pos)
    s0 = len(pos); img(tgt_hw); segs.append(("tgt", s0, len(pos), n_ctx))
    return segs, np.array(pos, np.float64), prefix


def prefix_mask(segs, prefix):
    """Additive mask [P, P]: text queries causal; reference-image queries see the whole image + everything before."""
    m = torch.full((prefix, prefix), float("-inf"))
    for kind, s, e, _ in segs:
        if kind == "tgt":
            continue
        for q in range(s, e):
            m[q, : (q + 1 if kind == "txt" else e)] = 0
    return m


class EditDiT(DiT):
    def block_mask(self, i, x, mod, ang, mask):
        """Same as DiT.block but with an explicit additive mask (prefix pass)."""
        p = f"transformer_blocks.{i}."
        sc1, g1, sc2, g2 = mod.split(DH)
        S = x.shape[0]
        xm = F.layer_norm(x, (DH,), eps=1e-6) * (1 + sc1)
        q = (xm @ self.w(p + "attn.to_q.weight").T).view(S, 32, 128)
        k = (xm @ self.w(p + "attn.to_k.weight").T).view(S, 32, 128)
        v = (xm @ self.w(p + "attn.to_v.weight").T).view(S, 32, 128)
        q = ref.rope_interleaved(rms(q, self.w(p + "attn.norm_q.weight")), ang)
        k = ref.rope_interleaved(rms(k, self.w(p + "attn.norm_k.weight")), ang)
        o = torch.empty(S, 32, 128)
        for q0 in range(0, S, 512):
            s = torch.einsum("qhd,khd->hqk", q[q0:q0 + 512], k) / math.sqrt(128) + mask[q0:q0 + 512]
            o[q0:q0 + 512] = torch.einsum("hqk,khd->qhd", s.softmax(-1), v)
        x = x + torch.tanh(g1) * (o.reshape(S, DH) @ self.w(p + "attn.to_out.0.weight").T)
        xm = F.layer_norm(x, (DH,), eps=1e-6) * (1 + sc2)
        gu = self.w(p + "img_mlp.gate_up.weight")
        a = F.silu(xm @ gu[: 3 * DH].T) * (xm @ gu[3 * DH:].T)
        x = x + torch.tanh(g2) * (a @ self.w(p + "img_mlp.out.weight").T)
        return x, (k, v)

    def prefill(self, ctx, ref_tok, segs, prefix, ang, layers=32):
        txt = self.txt_in(T(ctx))
        rows = []
        for kind, s, e, c in segs:
            if kind == "txt":
                rows.append(txt[c:c + e - s])
            elif kind == "ref":
                rows.append(ref_tok @ self.small["img_in.weight"].T)
        x = torch.cat(rows)
        assert x.shape[0] == prefix
        mod0 = self.modulation(self.temb(0.0))
        m = prefix_mask(segs, prefix)
        kvs = []
        for i in range(layers):
            x, kv = self.block_mask(i, x, mod0, ang, m)
            kvs.append(kv)
        return kvs


# ----------------------------------------------------------------------------------------------- RNG (sd.cpp --rng cuda)
def philox_randn(seed, n, offset=0):
    """stable-diffusion.cpp PhiloxRNG::randn (torch-cuda-compatible), float32."""
    M0, M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
    W0, W1 = 0x9E3779B9, 0xBB67AE85
    c = [np.full(n, offset, np.uint64), np.zeros(n, np.uint64), np.arange(n, dtype=np.uint64), np.zeros(n, np.uint64)]
    k0, k1 = seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF
    mask = np.uint64(0xFFFFFFFF)
    for r in range(10):
        v1 = c[0] * M0
        v2 = c[2] * M1
        c = [((v2 >> np.uint64(32)) ^ c[1] ^ np.uint64(k0)) & mask, v2 & mask,
             ((v1 >> np.uint64(32)) ^ c[3] ^ np.uint64(k1)) & mask, v1 & mask]
        k0 = (k0 + W0) & 0xFFFFFFFF; k1 = (k1 + W1) & 0xFFFFFFFF
    inv = np.float32(2.3283064e-10); inv2pi = np.float32(2.3283064e-10) * np.float32(6.2831855)
    u = c[0].astype(np.float32) * inv + inv / np.float32(2)
    v = c[1].astype(np.float32) * inv2pi + inv2pi / np.float32(2)
    return (np.sqrt(np.float32(-2.0) * np.log(u)) * np.sin(v)).astype(np.float32)


# ----------------------------------------------------------------------------------------------- pipeline
def key_of(*parts):
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10]


def conditioning(img_path, instruction, W, H):
    """Vision + LLM + VAE encode (cached). Returns dict of numpy arrays."""
    with open(img_path, "rb") as f:
        k = key_of(hashlib.sha1(f.read()).hexdigest(), instruction, W, H, ABLATE)
    path = os.path.join(OUT, f"edit_cond_{k}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    rgba = load_ref(img_path, W, H)
    log(f"reference resized to {rgba.shape[1]}x{rgba.shape[0]}")
    t0 = time.time()
    with torch.no_grad():
        main, deep, (gh, gw) = Vision()(rgba)
        log(f"vision: {main.shape[0]} tokens ({gh}x{gw}) in {time.time() - t0:.1f}s")
        ids, vis_idx, drop = edit_prompt_ids(instruction, main.shape[0])
        pos3 = mrope_positions(len(ids), vis_idx, gh, gw)
        t0 = time.time()
        hs = llm_edit(ids, vis_idx, main, [] if ABLATE == "nodeep" else deep,
                      mrope_positions(len(ids), len(ids), 1, 1) if ABLATE == "1drope" else pos3)
        log(f"LLM: {len(ids)} tokens in {time.time() - t0:.1f}s")
        ctx = hs[drop:].numpy()
        t0 = time.time()
        ref_tok, (hl, wl) = vae_encode_norm(rgba)
        log(f"VAE encode: {hl}x{wl} latent in {time.time() - t0:.1f}s")
    d = dict(ctx=ctx, slot_begin=np.int64(vis_idx - drop), n_slots=np.int64(main.shape[0]), ids=np.array(ids),
             pos3=pos3, vis_main=main.numpy(), deep=torch.stack(deep).numpy(), ref_tok=ref_tok.numpy(),
             ref_hw=np.array([hl, wl]), rgba=rgba, drop=np.int64(drop))
    np.savez(path, **d)
    return d


def generate(img_path, instruction, W, H, seed=42, rng="philox", tag=None, layers=32):
    c = conditioning(img_path, instruction, W, H)
    hh, ww = H // 16, W // 16
    segs, pos, prefix = build_layout(c["ctx"].shape[0], int(c["slot_begin"]), int(c["n_slots"]),
                                     tuple(c["ref_hw"]), (hh, ww))
    log(f"DiT layout: ctx {c['ctx'].shape[0]} -> prefix {prefix} (" +
        ", ".join(f"{k}:{e - s}" for k, s, e, _ in segs) + f"), total {len(pos)}")
    ang = angles(pos)
    dit = EditDiT()
    t0 = time.time()
    with torch.no_grad():
        kvs = dit.prefill(c["ctx"], T(c["ref_tok"]), segs, prefix, ang[:prefix], layers)
        log(f"prefix prefill {time.time() - t0:.1f}s")
        if rng == "philox":
            noise = philox_randn(seed, 64 * hh * ww).reshape(64, hh * ww)   # sd.cpp latent [W, H, 64]
        else:
            noise = torch.randn(64, hh * ww, generator=torch.Generator().manual_seed(seed)).numpy()
        lat = T(np.ascontiguousarray(noise.T)).float()
        for i in range(len(SIGMAS) - 1):
            v = dit.step(lat, SIGMAS[i], kvs, ang[prefix:], layers)
            lat = lat + (SIGMAS[i + 1] - SIGMAS[i]) * v
            log(f"step {i} sigma {SIGMAS[i]:.4f} |v| {v.abs().mean():.4f} t={time.time() - t0:.1f}s")
        tag = tag or f"edit_{W}x{H}_s{seed}_{rng}"
        np.save(os.path.join(OUT, f"{tag}_lat.npy"), lat.numpy())
        del kvs, dit
        mean, std = vae_stats()
        z = lat.T.reshape(1, 64, hh, ww) * T(std).view(1, 64, 1, 1) + T(mean).view(1, 64, 1, 1)
        img = VAEDecoder()(z)
    return save_png(img, os.path.join(OUT, f"{tag}.png"))


def vae_roundtrip(img_path, W, H):
    rgba = load_ref(img_path, W, H)
    with torch.no_grad():
        tok, (hl, wl) = vae_encode_norm(rgba)
        mean, std = vae_stats()
        z = tok.T.reshape(1, 64, hl, wl) * T(std).view(1, 64, 1, 1) + T(mean).view(1, 64, 1, 1)
        img = VAEDecoder()(z)
    out = ((img[0].permute(1, 2, 0).numpy() + 1) * 0.5)
    mse = float(((out[..., :3] - rgba[..., :3]) ** 2).mean())
    log(f"VAE round trip {rgba.shape[1]}x{rgba.shape[0]}: PSNR {10 * math.log10(1 / mse):.2f} dB, latent std {tok.std():.3f}")
    return save_png(img, os.path.join(OUT, "vae_roundtrip.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cond", "gen", "vaerec"])
    ap.add_argument("image")
    ap.add_argument("instruction", nargs="?", default="")
    ap.add_argument("-W", "--width", type=int, default=768)
    ap.add_argument("-H", "--height", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rng", choices=["philox", "torch"], default="philox")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.cmd == "cond":
        c = conditioning(a.image, a.instruction, a.width, a.height)
        print({k: v.shape for k, v in c.items()})
    elif a.cmd == "gen":
        print(generate(a.image, a.instruction, a.width, a.height, a.seed, a.rng, a.tag))
    else:
        print(vae_roundtrip(a.image, a.width, a.height))
