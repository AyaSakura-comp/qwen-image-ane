"""Convert the Qwen-Image-2.1 VAE decoder (image specialisation: plain 2-D convs) into direct-ANE programs.

Programs (per output size, latent h x w = size/16):
  vae_mid : post_quant_conv + conv_in + mid block (res, single-head attention, res)          @ h x w, 1152 ch
  vae_up{i}: 3 residual blocks + nearest 2x + conv (+ DupUp shortcut)  i = 0..3
  vae_out : up block 4 (288 -> 144) + norm_out + SiLU + conv_out + clamp                        @ 16h x 16w
  python convert_vae.py --sizes 256,512 --bits 8
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import VAE_ST, MODELS  # noqa: E402
from mil import Weights, Fn as _Fn, program_text  # noqa: E402

FAST_RMS = os.environ.get("QIMG_VAE_RMS", "rsq") == "rsq"


class Fn(_Fn):
    """Channel RMSNorm as x * rsqrt(reduce_sum_square(x/16)) (1.7x faster on the ANE than the concat trick, same
    accuracy; from the VAE-encoder port). QIMG_VAE_RMS=concat restores the old programs."""

    def rms_norm(self, x, shape, axis=-1, weight=None, eps=1e-6, name=None, prescale=1 / 16):
        if not FAST_RMS or axis != 1:
            return super().rms_norm(x, shape, axis, weight, eps, name)
        C = shape[1]
        r_shape = [shape[0], 1] + list(shape[2:])
        xs = self.mul(x, self.scalar(prescale), shape)
        ss = self.op(r_shape, f"reduce_sum_square(axes = {self.ints([1])}, keep_dims = {self.boolc(True)}, x = {xs})")
        r = self.op(r_shape, f"rsqrt(epsilon = {self.scalar(max(eps * C * prescale * prescale, 1e-7))}, x = {ss})")
        r = self.mul(r, self.scalar(np.sqrt(C) * prescale), r_shape)
        y = self.mul(x, r, shape, None if weight is not None else name)
        return self.mul(y, weight, shape, name) if weight is not None else y

DIMS = [1152, 1152, 1152, 576, 288, 144]
TUP = [True, True, True, False]


class VAEWeights:
    def __init__(self):
        from safetensors.numpy import load_file
        import torch
        from safetensors.torch import load_file as tload
        sd = tload(VAE_ST)
        self.w = {k: v.float().numpy() for k, v in sd.items() if k.startswith("decoder.") or k.startswith("post_quant")}


def emit_conv(W, vw, name, mil_name, bits):
    w = vw.w[name + ".weight"]
    N, K, kh, kw = w.shape
    if N % 8 or w.size <= 65536:
        W.fp16(mil_name + "_w", w)
    else:
        W.lut(mil_name + "_w", w, bits=bits, conv_k=(K, kh, kw))
    W.fp16(mil_name + "_b", vw.w[name + ".bias"])


def rmsn(fn, x, C, Hh, Ww, gamma):
    return fn.rms_norm(x, [1, C, Hh, Ww], axis=1, weight=gamma, eps=1e-12)


def res_block(fn, W, vw, p, x, cin, cout, Hh, Ww, bits, tag):
    for n in ("conv1", "conv2"):
        emit_conv(W, vw, f"{p}.{n}", f"{tag}_{n}", bits)
    W.fp16(f"{tag}_g1", vw.w[f"{p}.norm1.gamma"].reshape(1, cin, 1, 1))
    W.fp16(f"{tag}_g2", vw.w[f"{p}.norm2.gamma"].reshape(1, cout, 1, 1))
    if cin != cout:
        emit_conv(W, vw, f"{p}.conv_shortcut", f"{tag}_sc", bits)
        h = fn.conv(x, f"{tag}_sc_w", f"{tag}_sc_b", [1, cout, Hh, Ww], pad=0)
    else:
        h = x
    y = fn.silu(rmsn(fn, x, cin, Hh, Ww, f"{tag}_g1"), [1, cin, Hh, Ww])
    y = fn.conv(y, f"{tag}_conv1_w", f"{tag}_conv1_b", [1, cout, Hh, Ww])
    y = fn.silu(rmsn(fn, y, cout, Hh, Ww, f"{tag}_g2"), [1, cout, Hh, Ww])
    y = fn.conv(y, f"{tag}_conv2_w", f"{tag}_conv2_b", [1, cout, Hh, Ww])
    return fn.add(y, h, [1, cout, Hh, Ww])


def dup_up_matrix(cin, cout, ft):
    factor = ft * 4
    rep = cout * factor // cin
    m = np.zeros((4 * cout, cin, 1, 1), np.float32)
    for o in range(cout):
        for a in range(2):
            for b in range(2):
                m[o * 4 + a * 2 + b, (o * factor + (ft - 1) * 4 + a * 2 + b) // rep] = 1
    return m


def build_mid(vw, h, w, bits):
    W = Weights(bits, 8)
    C = 1152
    fn = Fn("p0_main", [("a_z", [1, 64, h, w])], W)
    W.fp16("pq_w", vw.w["post_quant_conv.weight"]); W.fp16("pq_b", vw.w["post_quant_conv.bias"])
    emit_conv(W, vw, "decoder.conv_in", "ci", bits)
    x = fn.conv("a_z", "pq_w", "pq_b", [1, 64, h, w], pad=0)
    x = fn.conv(x, "ci_w", "ci_b", [1, C, h, w])
    x = res_block(fn, W, vw, "decoder.mid_block.resnets.0", x, C, C, h, w, bits, "r0")
    # single-head attention over h*w positions
    p = "decoder.mid_block.attentions.0"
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
    x = res_block(fn, W, vw, "decoder.mid_block.resnets.1", x, C, C, h, w, bits, "r1")
    fn.op([1, C, h, w], f"identity(x = {x})", name="o_x")
    fn.output("o_x")
    return [fn], W, [("a_z", [1, 64, h, w])], [("o_x", [1, C, h, w])]


def build_up(vw, i, h, w, bits):
    """Up block i at input resolution h x w."""
    W = Weights(bits, 8)
    cin, cout = DIMS[i], DIMS[i + 1]
    p = f"decoder.up_blocks.{i}"
    fn = Fn("p0_main", [("a_x", [1, cin, h, w])], W)
    x = "a_x"
    c = cin
    for r in range(3):
        x = res_block(fn, W, vw, f"{p}.resnets.{r}", x, c, cout, h, w, bits, f"r{r}")
        c = cout
    if i < 4:
        emit_conv(W, vw, f"{p}.upsampler.resample.1", "us", bits)
        u = fn.upsample2x(x, [1, cout, 2 * h, 2 * w])
        u = fn.conv(u, "us_w", "us_b", [1, cout, 2 * h, 2 * w])
        W.fp16("du_w", dup_up_matrix(cin, cout, 2 if TUP[i] else 1))
        sh = fn.conv("a_x", "du_w", None, [1, 4 * cout, h, w], pad=0)
        sh = fn.pixel_shuffle2(sh, [1, cout, 2 * h, 2 * w])
        fn.add(u, sh, [1, cout, 2 * h, 2 * w], name="o_x")
        outs = [("o_x", [1, cout, 2 * h, 2 * w])]
    else:
        W.fp16("no_g", vw.w["decoder.norm_out.gamma"].reshape(1, cout, 1, 1))
        emit_conv(W, vw, "decoder.conv_out", "co", bits)
        y = fn.silu(rmsn(fn, x, cout, h, w, "no_g"), [1, cout, h, w])
        y = fn.conv(y, "co_w", "co_b", [1, 4, h, w])
        fn.clip(y, -1.0, 1.0, [1, 4, h, w], name="o_x")
        outs = [("o_x", [1, 4, h, w])]
    fn.output("o_x")
    return [fn], W, [("a_x", [1, cin, h, w])], outs


def build_all(size, bits, outdir, which=None):
    vw = VAEWeights()
    h = w = size // 16
    entries = []
    plan = [("mid", None, h)] + [(f"up{i}", i, h * (2 ** i)) for i in range(5)]
    for name, i, r in plan:
        if which and name not in which:
            continue
        t0 = time.time()
        fns, W, ins, outs = build_mid(vw, h, w, bits) if i is None else build_up(vw, i, r, r, bits)
        pname = f"vae{size}_{name}"
        open(os.path.join(outdir, pname + ".mil"), "w").write(program_text(fns))
        open(os.path.join(outdir, pname + ".bin"), "wb").write(W.blob.finish())
        entries.append({"name": pname, "mil": pname + ".mil", "bin": pname + ".bin", "weight_bytes": W.stats["bytes"],
                        "procs": [{"name": "p0_main", "inputs": ins, "outputs": outs}]})
        print(f"{pname}: {W.stats['bytes'] / 1e6:.0f} MB in {time.time() - t0:.1f}s", flush=True)
    return entries


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--sizes", default="256,512")
    ap.add_argument("--which", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(MODELS, "ane", f"vae_lut{a.bits}")
    os.makedirs(out, exist_ok=True)
    mpath = os.path.join(out, "manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {"programs": {}}
    man.update({"kind": "vae", "bits": a.bits})
    for s in [int(x) for x in a.sizes.split(",")]:
        for e in build_all(s, a.bits, out, a.which.split(",") if a.which else None):
            man["programs"][e["name"]] = e
        man.setdefault("sizes", [])
        if s not in man["sizes"]:
            man["sizes"].append(s)
    json.dump(man, open(mpath, "w"), indent=1)
