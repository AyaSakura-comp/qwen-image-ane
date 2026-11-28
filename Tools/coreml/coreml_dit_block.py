"""CoreML vs direct ANE: one Qwen-Image-2.1 DiT block at 720p (1088x720 -> 3060 image tokens, 80 text keys).

The CoreML model is built with the coremltools MIL builder from the SAME GPTQ-LUT4 weights (constexpr_lut_to_dense,
one palette per 8 rows) and the same math as the direct-ANE block (p0_qkv + attention + p1_post, FAST variant), so
outputs can be compared bit-for-bit-ish and timings are like for like. Unlike the direct engine (128-token chunks,
2x64 sub-chunks, shared attention program), the CoreML model is what you would naturally write: one model per block
over the whole sequence; CoreML's compiler decides tiling and device placement.

  python Tools/coreml/coreml_dit_block.py build  [--block 0] [--attn matmul|sdpa]
  python Tools/coreml/coreml_dit_block.py bench  [--block 0] [--attn matmul] [--units ne|all|gpu|cpu] [--reps 5]
  python Tools/coreml/coreml_dit_block.py check  [--block 0] [--attn matmul]   # CoreML vs direct-ANE output
  python Tools/coreml/coreml_dit_block.py plan   [--block 0] [--attn matmul]   # per-op device placement
Run timing commands under Tools/bench/ane_lock.sh.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = "/Volumes/Transcend/Developer/qwen-image-ane"
sys.path.insert(0, os.path.join(ROOT, "Tools/qimg"))

H, NH, HD, F = 4096, 32, 128, 12288
S, LT = 3060, 80                      # 720p image tokens, text keys (T = 3140 as in bench_block.py)
OUT = os.path.join(ROOT, "out/coreml")
QUANT = os.path.join(ROOT, "models/quant/dit_gptq4")
PACK = os.path.join(ROOT, "models/ane_phone/dit_lut4f")
PRESCALE = 1 / 16
UNITS = {"ne": "CPU_AND_NE", "all": "ALL", "gpu": "CPU_AND_GPU", "cpu": "CPU_ONLY"}


def pkg_path(b, attn):
    return os.path.join(OUT, f"blk{b:02d}_{attn}.mlpackage")


def norm_weights(b):
    from common import GGUF, DIT_GGUF
    import convert_dit as cd
    cache = os.path.join(OUT, f"norms{b:02d}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["nq"], z["nk"]
    g = GGUF(DIT_GGUF)
    p = f"{cd.PX}transformer_blocks.{b}."
    nq = g.get(p + "attn.norm_q.weight")[cd.HEAD_PERM]
    nk = g.get(p + "attn.norm_k.weight")[cd.HEAD_PERM]
    np.savez(cache, nq=nq, nk=nk)
    return nq, nk


def lut_weights(b):
    """name -> (uint4 indices [N, K], lut [N/8, 1, 16, 1]) in the direct engine's fused layout."""
    from coremltools.converters.mil.mil import types
    z = np.load(os.path.join(QUANT, f"blk{b:02d}.npz"))
    out = {}
    for nm, parts in (("wkvq", ("wk", "wv", "wq")), ("wo", ("wo",)), ("wg", ("wg",)), ("wu", ("wu",)), ("wd", ("wd",))):
        idx, luts, N = [], [], 0
        for q in parts:
            n, k = (int(v) for v in z[q + "_shape"])
            p = z[q + "_idx"]
            u = np.empty(p.size * 2, np.uint8)
            u[0::2], u[1::2] = p & 15, p >> 4          # low nibble first (lut.pack_bits)
            idx.append(u.reshape(n, k)); luts.append(z[q + "_lut"]); N += n
        lut = np.concatenate(luts).astype(np.float16).reshape(N // 8, 1, 16, 1)
        out[nm] = (np.concatenate(idx).astype(types.np_uint4_dtype), lut)
    return out


def build(b, attn):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    os.makedirs(OUT, exist_ok=True)
    W = lut_weights(b)
    nq, nk = norm_weights(b)
    # direct FAST engine: q carries the 1/sqrt(HD) attention scale; SDPA applies it itself
    wq_norm = (nq * PRESCALE * (math.sqrt(HD) if attn in ("sdpa", "tiled") else 1.0)).astype(np.float16)
    wk_norm = (nk * math.sqrt(HD) * PRESCALE).astype(np.float16)
    fp16 = types.fp16
    specs = [mb.TensorSpec(shape=(1, S, H), dtype=fp16), mb.TensorSpec(shape=(1, S, 1, HD), dtype=fp16),
             mb.TensorSpec(shape=(1, S, 1, HD), dtype=fp16), mb.TensorSpec(shape=(1, NH, LT, HD), dtype=fp16),
             mb.TensorSpec(shape=(1, NH, LT, HD), dtype=fp16)] + [mb.TensorSpec(shape=(1, 1, H), dtype=fp16) for _ in range(4)]

    @mb.program(input_specs=specs, opset_version=ct.target.iOS18)
    def prog(x, cos, sin, txt_k, txt_v, s1, g1, s2, g2):
        def lut(nm):
            i, l = W[nm]
            return mb.constexpr_lut_to_dense(indices=i, lut=l, name=nm)

        def rms_rsq(t, w):
            ss = mb.reduce_sum_square(x=mb.mul(x=t, y=np.float16(PRESCALE)), axes=[-1], keep_dims=True)
            r = mb.rsqrt(x=ss, epsilon=np.float16(1e-6 * HD * PRESCALE * PRESCALE))
            return mb.mul(x=mb.mul(x=t, y=r), y=w)

        def rope(t):
            x1, x2 = mb.split(x=t, num_splits=2, axis=-1)
            rot = mb.concat(values=[mb.mul(x=x2, y=np.float16(-1.0)), x1], axis=-1)
            return mb.add(x=mb.mul(x=t, y=cos), y=mb.mul(x=rot, y=sin))

        ws = {nm: lut(nm) for nm in ("wkvq", "wo", "wg", "wu", "wd")}

        def qkv(xp, cp, sp, r):
            s4 = [1, r, NH, HD]
            xm = mb.mul(x=mb.layer_norm(x=xp, axes=[-1], epsilon=np.float16(1e-6)), y=s1)
            k, v, q = mb.split(x=mb.linear(x=xm, weight=ws["wkvq"]), num_splits=3, axis=-1)

            def rope_p(t):
                x1, x2 = mb.split(x=t, num_splits=2, axis=-1)
                rot = mb.concat(values=[mb.mul(x=x2, y=np.float16(-1.0)), x1], axis=-1)
                return mb.add(x=mb.mul(x=t, y=cp), y=mb.mul(x=rot, y=sp))
            k = mb.transpose(x=rope_p(rms_rsq(mb.reshape(x=k, shape=s4), wk_norm)), perm=[0, 2, 1, 3])
            q = mb.transpose(x=rope_p(rms_rsq(mb.reshape(x=q, shape=s4), wq_norm)), perm=[0, 2, 1, 3])
            v = mb.transpose(x=mb.reshape(x=v, shape=s4), perm=[0, 2, 1, 3])
            return k, v, q

        def post(xp, op):
            x1 = mb.add(x=xp, y=mb.mul(x=mb.linear(x=op, weight=ws["wo"]), y=g1))
            xm2 = mb.mul(x=mb.layer_norm(x=x1, axes=[-1], epsilon=np.float16(1e-6)), y=s2)
            gt = mb.linear(x=xm2, weight=ws["wg"])
            up = mb.linear(x=xm2, weight=ws["wu"])
            m = mb.linear(x=mb.mul(x=mb.silu(x=gt), y=up), weight=ws["wd"])
            return mb.add(x=x1, y=mb.mul(x=m, y=g2))

        def att(q, K, V, r):
            if attn in ("sdpa", "tiled"):
                o = mb.scaled_dot_product_attention(query=q, key=K, value=V)
            else:
                o = mb.matmul(x=mb.softmax(x=mb.matmul(x=q, y=K, transpose_y=True), axis=-1), y=V)
            return mb.reshape(x=mb.transpose(x=o, perm=[0, 2, 1, 3]), shape=[1, r, H])

        if attn != "tiled":
            k, v, q = qkv(x, cos, sin, S)
            K, V = mb.concat(values=[txt_k, k], axis=2), mb.concat(values=[txt_v, v], axis=2)
            return mb.add(x=post(x, att(q, K, V, S)), y=np.float16(0), name="out")
        # "tiled": the direct engine's structure inside one CoreML graph: 64-row pieces for the linears,
        # 384-row query blocks for attention (SDPA) against all keys
        P, QB = 64, 384
        rows = [P] * (S // P) + ([S % P] if S % P else [])
        qrows = [QB] * (S // QB) + ([S % QB] if S % QB else [])
        xs = mb.split(x=x, split_sizes=rows, axis=1)
        cs = mb.split(x=cos, split_sizes=rows, axis=1)
        ss = mb.split(x=sin, split_sizes=rows, axis=1)
        parts = [qkv(xp, cp, sp, r) for xp, cp, sp, r in zip(xs, cs, ss, rows)]
        K = mb.concat(values=[txt_k] + [p[0] for p in parts], axis=2)
        V = mb.concat(values=[txt_v] + [p[1] for p in parts], axis=2)
        Q = mb.concat(values=[p[2] for p in parts], axis=2)
        O = mb.concat(values=[att(qp, K, V, r) for qp, r in zip(mb.split(x=Q, split_sizes=qrows, axis=2), qrows)],
                      axis=1)
        outs = [post(xp, op, ) for xp, op in zip(xs, mb.split(x=O, split_sizes=rows, axis=1))]
        return mb.concat(values=outs, axis=1, name="out")

    t0 = time.time()
    model = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       compute_precision=ct.precision.FLOAT16)
    model.save(pkg_path(b, attn))
    print(f"built {pkg_path(b, attn)} in {time.time() - t0:.1f}s")


def inputs(seed=0):
    rng = np.random.default_rng(seed)
    pos = np.arange(S)[:, None] * (10000.0 ** (-np.arange(HD // 2) / (HD // 2)))[None]
    ang = np.concatenate([pos, pos], -1)
    f = lambda a: np.ascontiguousarray(a, np.float16)  # noqa: E731
    return {"x": f(rng.standard_normal((1, S, H)) * 4), "cos": f(np.cos(ang)[None, :, None]),
            "sin": f(np.sin(ang)[None, :, None]),
            "txt_k": f(rng.standard_normal((1, NH, LT, HD)) * 3), "txt_v": f(rng.standard_normal((1, NH, LT, HD))),
            "s1": f(1 + 0.1 * rng.standard_normal((1, 1, H))), "g1": f(0.3 * rng.standard_normal((1, 1, H))),
            "s2": f(1 + 0.1 * rng.standard_normal((1, 1, H))), "g2": f(0.3 * rng.standard_normal((1, 1, H)))}


def load(b, attn, units):
    import coremltools as ct
    t0 = time.time()
    m = ct.models.MLModel(pkg_path(b, attn), compute_units=getattr(ct.ComputeUnit, UNITS[units]))
    return m, time.time() - t0


def bench(b, attn, units, reps):
    m, tl = load(b, attn, units)
    inp = inputs()
    t0 = time.time(); m.predict(inp); tf = time.time() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); m.predict(inp); ts.append(time.perf_counter() - t0)
    best, med = min(ts), float(np.median(ts))
    print(json.dumps({"block": b, "attn": attn, "units": units, "load_s": round(tl, 2), "first_predict_s": round(tf, 3),
                      "best_ms": round(best * 1e3, 1), "median_ms": round(med * 1e3, 1),
                      "step_s_x32": round(best * 32, 2)}))


def direct_reference(b, inp):
    """Run the direct-ANE block (pack dit_lut4f, 24 chunks of 128 rows, padded) on the same inputs."""
    from ane import Program
    import tempfile
    man = json.load(open(os.path.join(PACK, "manifest.json")))
    blk = Program(man["programs"][f"dit_b{b:02d}"], PACK)
    C, n = 128, (S + 127) // 128
    T = LT + S
    d = tempfile.mkdtemp(dir=OUT)
    src = open(os.path.join(ROOT, "Tools/bench/bench_block.py")).read()
    hdr = src.split("hdr = '")[1].split("'\n")[0].encode().decode("unicode_escape")
    body = src.split("body = f'''")[1].split("'''")[0].replace("{C}", str(C)).replace("{T}", str(T)) \
        .replace("{{", "{").replace("}}", "}")
    open(os.path.join(d, "a.mil"), "w").write(hdr + body)
    attn = Program({"name": "a", "mil": "a.mil", "bin": None, "procs": [{"name": "p0_attn",
                    "inputs": [["a_q", [1, NH, C, HD]], ["b_k", [1, NH, T, HD]], ["c_v", [1, NH, T, HD]]],
                    "outputs": [["o_o", [1, C, H]]]}]}, d)
    pad = lambda a, ax=1: np.concatenate([a, np.zeros(a.shape[:ax] + (n * C - S,) + a.shape[ax + 1:], a.dtype)], ax)  # noqa
    x, cs, sn = pad(inp["x"]), pad(inp["cos"]), pad(inp["sin"])
    K = np.zeros((1, NH, T, HD), np.float16); V = np.zeros_like(K); Q = np.zeros((1, NH, n * C, HD), np.float16)
    K[:, :, :LT], V[:, :, :LT] = inp["txt_k"], inp["txt_v"]
    blk.set("p0_qkv", "f_s1", inp["s1"])
    for c in range(n):
        r = slice(c * C, (c + 1) * C)
        blk.set("p0_qkv", "a_x", x[:, r]); blk.set("p0_qkv", "d_cos", cs[:, r]); blk.set("p0_qkv", "e_sin", sn[:, r])
        blk.eval("p0_qkv")
        k, v, q = (np.array(blk[("p0_qkv", o)]) for o in ("o0_k", "o1_v", "o2_q"))
        m = min(C, S - c * C)
        K[:, :, LT + c * C: LT + c * C + m] = k[:, :, :m]; V[:, :, LT + c * C: LT + c * C + m] = v[:, :, :m]
        Q[:, :, r] = q
    attn.set("p0_attn", "b_k", K); attn.set("p0_attn", "c_v", V)
    for nm in ("g1", "s2", "g2"):
        blk.set("p1_post", {"g1": "g_g1", "s2": "h_s2", "g2": "i_g2"}[nm], inp[nm])
    out = np.zeros((1, n * C, H), np.float16)
    for c in range(n):
        r = slice(c * C, (c + 1) * C)
        attn.set("p0_attn", "a_q", Q[:, :, r]); attn.eval("p0_attn")
        blk.set("p1_post", "a_x", x[:, r]); blk.set("p1_post", "b_o", np.array(attn[("p0_attn", "o_o")]))
        blk.eval("p1_post")
        out[:, r] = blk[("p1_post", "o_x")]
    return out[:, :S]


def check(b, attn, units):
    m, _ = load(b, attn, units)
    inp = inputs()
    y = m.predict(inp)["out"].astype(np.float32)
    ref = direct_reference(b, inp).astype(np.float32)
    cos = float((y * ref).sum() / np.linalg.norm(y) / np.linalg.norm(ref))
    print(json.dumps({"block": b, "attn": attn, "units": units, "cos_vs_direct": round(cos, 6),
                      "max_abs": round(float(np.abs(y - ref).max()), 3), "ref_absmax": round(float(np.abs(ref).max()), 1),
                      "nan": bool(np.isnan(y).any())}))


def plan(b, attn, units):
    import coremltools as ct
    from collections import Counter
    from coremltools.models.compute_plan import MLComputePlan
    from coremltools.models.compute_device import MLCPUComputeDevice, MLGPUComputeDevice, MLNeuralEngineComputeDevice
    comp = ct.models.utils.compile_model(pkg_path(b, attn))
    p = MLComputePlan.load_from_path(path=comp, compute_units=getattr(ct.ComputeUnit, UNITS[units]))
    ops = p.model_structure.program.functions["main"].block.operations
    cnt, cost = Counter(), Counter()
    for op in ops:
        u = p.get_compute_device_usage_for_mlprogram_operation(op)
        if u is None:
            continue
        dev = u.preferred_compute_device
        name = ("ANE" if isinstance(dev, MLNeuralEngineComputeDevice) else "GPU" if isinstance(dev, MLGPUComputeDevice)
                else "CPU" if isinstance(dev, MLCPUComputeDevice) else type(dev).__name__)
        cnt[(name, op.operator_name)] += 1
        c = p.get_estimated_cost_for_mlprogram_operation(op)
        if c is not None:
            cost[name] += c.weight
    print(json.dumps({"block": b, "attn": attn, "units": units,
                      "ops": {f"{d}:{o}": n for (d, o), n in sorted(cnt.items())},
                      "est_cost_share": {k: round(v, 3) for k, v in cost.items()}}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "bench", "check", "plan"])
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--attn", default="matmul", choices=["matmul", "sdpa", "tiled"])
    ap.add_argument("--units", default="ne", choices=list(UNITS))
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    {"build": lambda: build(a.block, a.attn), "bench": lambda: bench(a.block, a.attn, a.units, a.reps),
     "check": lambda: check(a.block, a.attn, a.units), "plan": lambda: plan(a.block, a.attn, a.units)}[a.cmd]()
