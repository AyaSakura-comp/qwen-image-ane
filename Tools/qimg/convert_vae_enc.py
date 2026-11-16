"""Convert the Qwen-Image-2.1 VAE ENCODER (image specialisation, 2-D kernels) into direct-ANE programs.

The encoder's receptive field is huge (4 downsamples + global attention), so plain tiling is inexact (cos ~0.97 with
512-px tiles). Split instead:
  venc_a     conv_in + down blocks 0, 1 on pixel tiles -> [192, th/4, tw/4]. Receptive field < 16 px, so tiles
             overlapping by 2*MARGIN px (MARGIN=16, inner borders discarded) reproduce the untiled result exactly.
             One procedure per image size (p{i}_s{W}x{H}) with a tile shape fitted to it (<= --tile px per side,
             e.g. 1088x720 -> 2x2 tiles of 560x384).
  venc_b     down blocks 2, 3, 4 + mid block (res, global single-head attention, res) + norm_out/SiLU/conv_out +
             quant_conv (mean half) with the DiT normalisation folded in: o_z = (mu - latents_mean) / latents_std.
             One procedure per image size (p{i}_s{W}x{H}); all procedures share one weight blob.
  python convert_vae_enc.py --sizes 1088x720,720x1088,1024x1024 [--bits 16] --out <pack>/vae_enc
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import VAE_ST, MODELS, vae_stats  # noqa: E402
from mil import Weights, Fn, program_text  # noqa: E402
from convert_vae import emit_conv, rmsn, res_block  # noqa: E402

DIMS = [96, 96, 192, 384, 768, 768]
TDOWN = [False, True, True, True, False]
MARGIN = 16  # px discarded at inner tile borders (receptive field of conv_in + down0 + down1 is < 16 px)


class EncFn(Fn):
    """Fn whose silu is the accurate tanh form (see Fn.silu_tanh; --fast-silu keeps the native op) and whose
    channel RMSNorm uses reduce_sum_square (--rms concat keeps the layer_norm([x, -x]) trick of convert_vae.py)."""
    accurate = True
    rsq = True

    def silu(self, x, shape, name=None):
        return self.silu_tanh(x, shape, name) if self.accurate else super().silu(x, shape, name)

    def rms_norm(self, x, shape, axis=-1, weight=None, eps=1e-6, name=None, prescale=1 / 16):
        if not self.rsq or axis != 1:
            return super().rms_norm(x, shape, axis, weight, eps, name)
        C = shape[1]
        r_shape = [shape[0], 1] + list(shape[2:])
        xs = self.mul(x, self.scalar(prescale), shape)
        ax = self.ints([1])
        kd = self.boolc(True)
        ss = self.op(r_shape, f"reduce_sum_square(axes = {ax}, keep_dims = {kd}, x = {xs})")
        e = self.scalar(max(eps * C * prescale * prescale, 1e-7))
        r = self.op(r_shape, f"rsqrt(epsilon = {e}, x = {ss})")
        r = self.mul(r, self.scalar(np.sqrt(C) * prescale), r_shape)
        y = self.mul(x, r, shape, None if weight is not None else name)
        return self.mul(y, weight, shape, name) if weight is not None else y


class EncWeights:
    def __init__(self):
        from safetensors.torch import load_file
        sd = load_file(VAE_ST)
        self.w = {k: v.float().numpy() for k, v in sd.items() if k.startswith("encoder.") or k.startswith("quant_conv")}


def avg_down_weight(cin, cout):
    """AvgDown3D of one frame as a grouped 2x2/stride-2 conv (groups = cin). factor_t=2 prepends a zero frame, so
    output 2c is 0 and 2c+1 is the 2x2 mean of channel c; factor_t=1 (cout == cin) is a plain 2x2 mean."""
    m = cout // cin
    w = np.zeros((cout, 1, 2, 2), np.float32)
    w[m - 1::m] = 0.25
    return w


def down_block(fn, W, vw, i, x, Hh, Ww, bits):
    """Down block i at input resolution Hh x Ww -> (x, Hh', Ww')."""
    cin, cout = DIMS[i], DIMS[i + 1]
    p = f"encoder.down_blocks.{i}"
    xc = x
    c = cin
    for r in range(2):
        x = res_block(fn, W, vw, f"{p}.resnets.{r}", x, c, cout, Hh, Ww, bits, f"d{i}r{r}")
        c = cout
    if i == 4:
        return fn.add(x, xc, [1, cout, Hh, Ww]), Hh, Ww
    h2, w2 = Hh // 2, Ww // 2
    emit_conv(W, vw, f"{p}.downsampler.resample.1", f"d{i}ds", bits)
    y = fn.conv_ex(x, f"d{i}ds_w", f"d{i}ds_b", [1, cout, h2, w2], pad=(0, 1, 0, 1), strides=(2, 2))
    W.fp16(f"d{i}av_w", avg_down_weight(cin, cout))
    sc = fn.conv_ex(xc, f"d{i}av_w", None, [1, cout, h2, w2], pad=(0, 0, 0, 0), strides=(2, 2), groups=cin)
    return fn.add(y, sc, [1, cout, h2, w2]), h2, w2


class Once(Weights):
    """Weights that ignore repeated declarations (stage B procedures re-run the same builders); bits >= 16 stores
    every weight as fp16."""

    def __init__(self, bits, group):
        super().__init__(bits, group)
        self.seen = set()

    def fp16(self, name, arr):
        if name in self.seen:
            return name
        self.seen.add(name)
        return super().fp16(name, arr)

    def lut(self, name, w, bits=None, group=None, conv_k=None):
        if (bits or self.bits) >= 16:
            return self.fp16(name, w)
        if name in self.seen:
            return None
        self.seen.add(name)
        return super().lut(name, w, bits, group, conv_k)


def tile_len(n, tmax):
    """Smallest tile length (multiple of 16) <= tmax that covers n with k tiles overlapping by 2*MARGIN."""
    k = 1
    while True:
        t = -(-(n + (k - 1) * 2 * MARGIN) // (16 * k)) * 16
        if t <= tmax or t <= 2 * MARGIN + 16:
            return min(t, n)
        k += 1


def build_a(vw, sizes, tmax):
    """Stage A, one procedure per image size with a tile shape chosen for that size (all procs share the weights)."""
    W = Once(16, 8)
    fns, procs = [], []
    for k, (sw, sh) in enumerate(sizes):
        tw, th = tile_len(sw, tmax), tile_len(sh, tmax)
        name = f"p{k:02d}_s{sw}x{sh}"  # zero-padded: the ANE orders procedures by name
        fn = EncFn(name, [("a_x", [1, 4, th, tw])], W)
        emit_conv(W, vw, "encoder.conv_in", "ci", 16)
        x = fn.conv("a_x", "ci_w", "ci_b", [1, 96, th, tw])
        x, h, w = down_block(fn, W, vw, 0, x, th, tw, 16)
        x, h, w = down_block(fn, W, vw, 1, x, h, w, 16)
        fn.op([1, 192, h, w], f"identity(x = {x})", name="o_x")
        fn.output("o_x")
        fns.append(fn)
        procs.append({"name": name, "size": [sw, sh], "tile": [tw, th],
                      "inputs": [("a_x", [1, 4, th, tw])], "outputs": [("o_x", [1, 192, h, w])]})
    return W, procs, fns


def emit_b_weights(W, vw, bits):
    """Declare all weights of stage B once (shared by every size procedure)."""
    mean, std = vae_stats()
    # quant_conv mean half with the DiT normalisation folded in
    qw = vw.w["quant_conv.weight"][:64, :, 0, 0] / std[:, None]
    qb = (vw.w["quant_conv.bias"][:64] - mean) / std
    W.fp16("qc_w", qw.reshape(64, 128, 1, 1)); W.fp16("qc_b", qb)


def build_b_fn(fn, W, vw, h4, w4, bits):
    """[1, 192, h4, w4] (/4 features) -> o_z [1, 64, h4/4, w4/4] normalised latents."""
    x, h, w = "a_x", h4, w4
    for i in (2, 3, 4):
        x, h, w = down_block(fn, W, vw, i, x, h, w, bits)
    C = 768
    x = res_block(fn, W, vw, "encoder.mid_block.resnets.0", x, C, C, h, w, bits, "m0")
    p = "encoder.mid_block.attentions.0"
    W.fp16("at_g", vw.w[p + ".norm.gamma"].reshape(1, C, 1, 1))
    W.lut("at_qkv_w", vw.w[p + ".to_qkv.weight"], bits=bits, conv_k=(C, 1, 1)); W.fp16("at_qkv_b", vw.w[p + ".to_qkv.bias"])
    W.lut("at_p_w", vw.w[p + ".proj.weight"], bits=bits, conv_k=(C, 1, 1)); W.fp16("at_p_b", vw.w[p + ".proj.bias"])
    n = h * w
    y = rmsn(fn, x, C, h, w, "at_g")
    qkv = fn.reshape(fn.conv(y, "at_qkv_w", "at_qkv_b", [1, 3 * C, h, w], pad=0), [1, 3 * C, n])
    q, kv = fn.split2(qkv, 1, C, 2 * C, [1, C, n], [1, 2 * C, n])
    k, v = fn.split2(kv, 1, C, C, [1, C, n], [1, C, n])
    q = fn.mul(q, fn.scalar(1.0 / np.sqrt(C)), [1, C, n])
    s = fn.matmul(q, k, [1, n, n], tx=True)
    a = fn.softmax(s, [1, n, n])
    o = fn.reshape(fn.matmul(v, a, [1, C, n], ty_=True), [1, C, h, w])
    x = fn.add(fn.conv(o, "at_p_w", "at_p_b", [1, C, h, w], pad=0), x, [1, C, h, w])
    x = res_block(fn, W, vw, "encoder.mid_block.resnets.1", x, C, C, h, w, bits, "m1")
    W.fp16("no_g", vw.w["encoder.norm_out.gamma"].reshape(1, C, 1, 1))
    emit_conv(W, vw, "encoder.conv_out", "co", bits)
    y = fn.silu(rmsn(fn, x, C, h, w, "no_g"), [1, C, h, w])
    y = fn.conv(y, "co_w", "co_b", [1, 128, h, w])
    fn.conv(y, "qc_w", "qc_b", [1, 64, h, w], pad=0, name="o_z")
    fn.output("o_z")
    return h, w


def build_b(vw, sizes, bits):
    W = Once(bits, 8)
    emit_b_weights(W, vw, bits)
    fns, procs = [], []
    for k, (sw, sh) in enumerate(sizes):
        name = f"p{k:02d}_s{sw}x{sh}"  # zero-padded: the ANE orders procedures by name
        h4, w4 = sh // 4, sw // 4
        fn = EncFn(name, [("a_x", [1, 192, h4, w4])], W)
        h, w = build_b_fn(fn, W, vw, h4, w4, bits)
        fns.append(fn)
        procs.append({"name": name, "size": [sw, sh], "inputs": [("a_x", [1, 192, h4, w4])], "outputs": [("o_z", [1, 64, h, w])]})
    return W, procs, fns


def write(outdir, pname, fns, W, procs):
    open(os.path.join(outdir, pname + ".mil"), "w").write(program_text(fns))
    open(os.path.join(outdir, pname + ".bin"), "wb").write(W.blob.finish())
    return {"name": pname, "mil": pname + ".mil", "bin": pname + ".bin", "weight_bytes": W.stats["bytes"], "procs": procs}


def parse_sizes(s):
    out = []
    for t in s.split(","):
        w, h = (int(v) for v in t.lower().split("x"))
        assert w % 16 == 0 and h % 16 == 0, t
        out.append((w, h))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=16, help="stage B weights: 16 = fp16 (cos 0.99998), 8 = LUT8 (cos 0.9992, "
                    "half the size); stage A (4 MB) is always fp16")
    ap.add_argument("--tile", type=int, default=576, help="max stage-A tile side in px")
    ap.add_argument("--sizes", default="1088x720,720x1088,1024x1024")
    ap.add_argument("--which", default="a,b")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rms", default="rsq", choices=["rsq", "concat"])
    ap.add_argument("--fast-silu", action="store_true", help="native ANE silu (faster, cos ~0.997 instead of ~0.9999)")
    a = ap.parse_args()
    EncFn.accurate = not a.fast_silu
    EncFn.rsq = a.rms == "rsq"
    out = a.out or os.path.join(MODELS, "ane", "vae_enc")
    os.makedirs(out, exist_ok=True)
    bits = a.bits
    vw = EncWeights()
    mpath = os.path.join(out, "manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {"programs": {}}
    mean, std = vae_stats()
    man.update({"kind": "vae_enc", "bits": a.bits, "silu": "native" if a.fast_silu else "tanh", "rms": a.rms, "tile_max": a.tile, "margin": MARGIN, "in_channels": 4,
                "latents_mean": [float(v) for v in mean], "latents_std": [float(v) for v in std],
                "output": "normalised latents (mu - latents_mean) / latents_std, [64, H/16, W/16]"})
    which = a.which.split(",")
    sizes = parse_sizes(a.sizes)
    if "a" in which:
        t0 = time.time()
        W, procs, fns = build_a(vw, sizes, a.tile)
        e = write(out, "venc_a", fns, W, procs)
        man["programs"][e["name"]] = e
        print(f"venc_a: {W.stats['bytes'] / 1e6:.1f} MB, tiles {[p['tile'] for p in procs]} in {time.time() - t0:.1f}s", flush=True)
    if "b" in which:
        t0 = time.time()
        W, procs, fns = build_b(vw, sizes, bits)
        e = write(out, "venc_b", fns, W, procs)
        man["programs"][e["name"]] = e
        man["sizes"] = [list(s) for s in sizes]
        print(f"venc_b: {W.stats['bytes'] / 1e6:.1f} MB, sizes {sizes} in {time.time() - t0:.1f}s", flush=True)
    json.dump(man, open(mpath, "w"), indent=1)
