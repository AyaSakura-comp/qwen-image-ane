"""fp32 PyTorch reference of the Qwen3-VL-8B vision encoder (mmproj GGUF) -> LLM image embeddings + DeepStack features.

Architecture (models/mmproj-Qwen3VL-8B-F16.gguf, clip.projector_type = qwen3vl_merger):
  patch embed : two Conv2d(3 -> 1152, 16x16, stride 16) (temporal patch 2 = the image twice) + bias -> one linear
                768 -> 1152 on (c, y, x)-flattened 16x16 patches with W = W0 + W1
  pos embed   : learned 48x48 grid (2304 x 1152), bilinearly interpolated (align-corners linspace) to the patch grid
  27 blocks   : pre-LN (eps 1e-6) ViT, full attention, 16 heads x 72, fused qkv (+bias), 2-D rotary embedding
                (rotate-half, theta 10000, 18 freqs for the row index + 18 for the column index), MLP 1152 -> 4304
                -> 1152 with GELU(tanh)
  token order : 2x2 merge blocks; row r of the sequence = block (bh, bw) row-major, then (ih, iw) inside the block
  merger      : LN(1152) [v.post_ln] -> view 4 tokens as 4608 -> fc1 4608 -> GELU(erf) -> fc2 4096   (mm.0 / mm.2)
  DeepStack   : after blocks 8, 16, 24: view 4608 -> LN(4608) -> fc1 4608 -> GELU(erf) -> fc2 4096 (v.deepstack.N)
Output: tokens = (H/32) * (W/32) rows of 4096 (main) + 3 DeepStack tensors of the same shape (added by the LLM to its
hidden state after decoder layers 0, 1, 2 at the image-token positions).

Preprocessing: RGB in [0, 1] -> (x - 0.5) / 0.5. Width and height must be multiples of 32. Qwen-Image-2.1 editing
(stable-diffusion.cpp) feeds the VLM the same image as the VAE (resized to the target area, rounded to multiples of
32); smart_resize() implements the generic Qwen3-VL processor rule (factor 32, min/max pixels).

  python ref_vision.py <image> [--size WxH] [--out file.npz]
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GGUF, MODELS  # noqa: E402

VISION_GGUF = os.path.join(MODELS, "mmproj-Qwen3VL-8B-F16.gguf")
if not os.path.exists(VISION_GGUF):
    VISION_GGUF = "/Volumes/Transcend/Developer/qwen-image-ane/models/mmproj-Qwen3VL-8B-F16.gguf"

D, NH, HD, FF, NL, OUT = 1152, 16, 72, 4304, 27, 4096
PATCH, MERGE, GRID = 16, 2, 48
DEEPSTACK = (8, 16, 24)
EPS = 1e-6
THETA = 10000.0


def smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=16777216):
    """Qwen2/3-VL image processor rule: round to multiples of factor, keep the area inside [min, max]."""
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def load_image(path, size=None):
    """-> float32 [H, W, 3] in [0, 1]; size (W, H) resizes (bicubic), else smart_resize."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if size is None:
        hb, wb = smart_resize(im.height, im.width)
        size = (wb, hb)
    if im.size != tuple(size):
        im = im.resize(tuple(size), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255.0


def patchify(img):
    """[H, W, 3] in [0,1] -> normalized patches [N, 768] in merge-block order (c, y, x flattening)."""
    H, W, _ = img.shape
    assert H % 32 == 0 and W % 32 == 0, (H, W)
    gh, gw = H // PATCH, W // PATCH
    x = (img.astype(np.float32) - 0.5) / 0.5
    x = x.reshape(gh // 2, 2, PATCH, gw // 2, 2, PATCH, 3)        # bh ih y bw iw x c
    x = x.transpose(0, 3, 1, 4, 6, 2, 5)                           # bh bw ih iw c y x
    return np.ascontiguousarray(x.reshape(gh * gw, 3 * PATCH * PATCH)), gh, gw


def merge_order_hw(gh, gw):
    """(row, col) of every sequence position."""
    bh, bw, ih, iw = np.meshgrid(np.arange(gh // 2), np.arange(gw // 2), np.arange(2), np.arange(2), indexing="ij")
    return (bh * 2 + ih).reshape(-1), (bw * 2 + iw).reshape(-1)


def pos_interp_weights(gh, gw):
    """Bilinear interpolation of the 48x48 table: 4 (index, weight) pairs per sequence position."""
    hs = np.linspace(0, GRID - 1, gh)
    ws = np.linspace(0, GRID - 1, gw)
    r, c = merge_order_hw(gh, gw)
    hp, wp = hs[r], ws[c]
    hf, wf = np.floor(hp).astype(np.int64), np.floor(wp).astype(np.int64)
    hc, wc = np.minimum(hf + 1, GRID - 1), np.minimum(wf + 1, GRID - 1)
    dh, dw = hp - hf, wp - wf
    idx = np.stack([hf * GRID + wf, hf * GRID + wc, hc * GRID + wf, hc * GRID + wc], 1)
    wts = np.stack([(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw], 1)
    return idx, wts


def pos_embed(table, gh, gw):
    idx, wts = pos_interp_weights(gh, gw)
    return (table[idx] * wts[..., None].astype(np.float32)).sum(1)


def rope_tables(gh, gw):
    """cos/sin [N, 72] for rotate-half RoPE: angle k (k < 18) = row * f_k, angle 18 + k = col * f_k, repeated twice."""
    r, c = merge_order_hw(gh, gw)
    inv = 1.0 / (THETA ** (np.arange(0, HD // 2, 2, dtype=np.float64) / (HD // 2)))   # 18
    ang = np.concatenate([r[:, None] * inv[None], c[:, None] * inv[None]], 1)        # [N, 36]
    ang = np.concatenate([ang, ang], 1)                                               # [N, 72]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


class VisionWeights:
    def __init__(self, path=VISION_GGUF):
        self.g = GGUF(path)

    def get(self, n):
        return torch.from_numpy(np.array(self.g.get(n)))

    def patch_w(self):
        w = self.g.get("v.patch_embd.weight") + self.g.get("v.patch_embd.weight.1")    # [1152, 3, 16, 16]
        return torch.from_numpy(w.reshape(D, -1))


def rope_apply(x, cos, sin):
    x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def block(W, i, x, cos, sin):
    p = f"v.blk.{i}."
    N = x.shape[0]
    h = F.layer_norm(x, (D,), W.get(p + "ln1.weight"), W.get(p + "ln1.bias"), EPS)
    qkv = h @ W.get(p + "attn_qkv.weight").T + W.get(p + "attn_qkv.bias")
    q, k, v = qkv.view(N, 3, NH, HD).unbind(1)
    c, s = cos[:, None], sin[:, None]
    q, k = rope_apply(q, c, s), rope_apply(k, c, s)
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
    o = o[0].transpose(0, 1).reshape(N, D)
    x = x + o @ W.get(p + "attn_out.weight").T + W.get(p + "attn_out.bias")
    h = F.layer_norm(x, (D,), W.get(p + "ln2.weight"), W.get(p + "ln2.bias"), EPS)
    h = F.gelu(h @ W.get(p + "ffn_up.weight").T + W.get(p + "ffn_up.bias"), approximate="tanh")
    return x + h @ W.get(p + "ffn_down.weight").T + W.get(p + "ffn_down.bias")


def deepstack(W, li, x):
    p = f"v.deepstack.{li}."
    h = x.reshape(-1, 4 * D)
    h = F.layer_norm(h, (4 * D,), W.get(p + "norm.weight"), W.get(p + "norm.bias"), EPS)
    h = F.gelu(h @ W.get(p + "fc1.weight").T + W.get(p + "fc1.bias"))
    return h @ W.get(p + "fc2.weight").T + W.get(p + "fc2.bias")


def merger(W, x):
    h = F.layer_norm(x, (D,), W.get("v.post_ln.weight"), W.get("v.post_ln.bias"), EPS).reshape(-1, 4 * D)
    h = F.gelu(h @ W.get("mm.0.weight").T + W.get("mm.0.bias"))
    return h @ W.get("mm.2.weight").T + W.get("mm.2.bias")


@torch.no_grad()
def encode(img, W=None, keep_hidden=False):
    """img [H, W, 3] in [0, 1] -> dict(embeds [N/4, 4096], deepstack [3, N/4, 4096], hidden {layer: [N, 1152]})."""
    W = W or VisionWeights()
    patches, gh, gw = patchify(img)
    x = torch.from_numpy(patches) @ W.patch_w().T + W.get("v.patch_embd.bias")
    x = x + torch.from_numpy(pos_embed(W.g.get("v.position_embd.weight"), gh, gw))
    cos, sin = (torch.from_numpy(t) for t in rope_tables(gh, gw))
    ds, hidden = [], {}
    if keep_hidden:
        hidden[-1] = x.clone()
    for i in range(NL):
        x = block(W, i, x, cos, sin)
        if keep_hidden:
            hidden[i] = x.clone()
        if i in DEEPSTACK:
            ds.append(deepstack(W, i, x))
    out = merger(W, x)
    return {"embeds": out.numpy(), "deepstack": torch.stack(ds).numpy(), "grid": (gh, gw),
            "hidden": {k: v.numpy() for k, v in hidden.items()}}


def cos_sim(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--size", default=None, help="WxH (multiples of 32); default smart_resize")
    ap.add_argument("--out", default=None)
    ap.add_argument("--hidden", action="store_true", help="also store every block's output")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    size = tuple(int(v) for v in a.size.split("x")) if a.size else None
    img = load_image(a.image, size)
    t0 = time.time()
    r = encode(img, keep_hidden=a.hidden)
    print(f"{img.shape[1]}x{img.shape[0]} grid {r['grid']} -> {r['embeds'].shape[0]} tokens in {time.time() - t0:.1f}s; "
          f"|embeds| max {np.abs(r['embeds']).max():.2f}")
    out = a.out or os.path.splitext(os.path.basename(a.image))[0] + "_vision.npz"
    np.savez(out, embeds=r["embeds"], deepstack=r["deepstack"], img=img,
             **{f"h{k}": v for k, v in r["hidden"].items()})
    print("wrote", out)
