"""Weight-format experiment: the same DiT block-0 procedures (p0_qkv, p1_post) built with different constant-weight
encodings, timed on identical inputs at C = 128 and C = 512 tokens per call, compared with an fp32 CPU reference.

  python Tools/bench/wfmt.py dump                       # block-0 fp32 weights -> out/w/*.npy (from the GGUF)
  python Tools/bench/wfmt.py build FMT [FMT ...]        # MIL + weight blob -> out/prog/FMT/
  python Tools/bench/wfmt.py prep FMT [FMT ...]         # compile (aned cache), run once, quality vs fp32 -> out/res/FMT.json
  Tools/bench/ane_lock.sh python Tools/bench/wfmt.py time FMT [FMT ...]   # timing (cached programs only)
  python Tools/bench/wfmt.py table                      # summary table

FMT examples: fp16, lut4gptq_g8, lut4_g8, lut4_g16, lut4_g32, lut4_pt, lut2_g8, lut6_g8, lut8_g8, i8aff, i8bss, i4bss,
i4bss_b32, sp50 (50 % magnitude-pruned fp16 via constexpr_sparse_to_dense), lut4_k512 (per-K-block LUT).
Each program holds procs p0_qkv/p1_post at C=128 and p2_qkv/p3_post at C=512 (same weights, one blob).
"""
import json
import math
import os
import sys
import time

import numpy as np

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = "/Volumes/Transcend/Developer/qwen-image-ane"
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
OUT = os.path.join(WT, "out")
H, NH, HD, F = 4096, 32, 128, 12288
SIZES = (128, 512)


def split_fmt(fmt):
    """'lut4_g8@32-64-256' -> ('lut4_g8', (32, 64, 256)); default token counts per call: 128 and 512."""
    if "@" in fmt:
        b, s = fmt.split("@")
        return b, tuple(int(v) for v in s.split("-"))
    return fmt, SIZES
NAMES = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")
DT = {"fp16": 1, "uint8": 3, "int8": 4, "int4": 8, "uint1": 9, "uint2": 10, "uint4": 11, "uint3": 12, "uint6": 13}
TOK = 3072  # 720p image tokens (24 chunks of 128)
FLOPS = {"qkv": 2 * TOK * H * 3 * H, "post": 2 * TOK * (H * H + 3 * H * F)}
PARAMS = {"qkv": 3 * H * H, "post": H * H + 3 * H * F}


# ------------------------------------------------------------------------------------------------ weights
def dump():
    from common import GGUF
    from convert_dit import PX, ROW_PERM, HEAD_PERM
    g = GGUF(os.path.join(MAIN, "models/qwen-image-2.1-turbo-Q4_K_M.gguf"))
    p = f"{PX}transformer_blocks.0."
    d = os.path.join(OUT, "w"); os.makedirs(d, exist_ok=True)
    np.save(f"{d}/wq.npy", g.get(p + "attn.to_q.weight")[ROW_PERM])
    np.save(f"{d}/wk.npy", g.get(p + "attn.to_k.weight")[ROW_PERM])
    np.save(f"{d}/wv.npy", g.get(p + "attn.to_v.weight"))
    np.save(f"{d}/wo.npy", g.get(p + "attn.to_out.0.weight"))
    gu = g.get(p + "img_mlp.gate_up.weight")
    np.save(f"{d}/wg.npy", gu[:F]); np.save(f"{d}/wu.npy", gu[F:]); del gu
    np.save(f"{d}/wd.npy", g.get(p + "img_mlp.out.weight"))
    np.save(f"{d}/nq.npy", g.get(p + "attn.norm_q.weight")[HEAD_PERM] / math.sqrt(HD))
    np.save(f"{d}/nk.npy", g.get(p + "attn.norm_k.weight")[HEAD_PERM])


def W(nm):
    return np.load(os.path.join(OUT, "w", nm + ".npy"), mmap_mode="r")


def pack_signed4(q):
    u = (q.astype(np.int16) & 0xF).astype(np.uint8).reshape(-1)
    return (u[0::2] | (u[1::2] << 4)).tobytes()


class Enc:
    """Collects weight declarations in one of the formats; returns the dequantised weight for the quality stats."""

    def __init__(self, fmt):
        from mil import Blob
        self.fmt, self.blob, self.decl, self.bytes, self.werr = fmt, Blob(), [], 0, {}

    def add(self, dtype, data):
        from mil import blobref
        self.bytes += len(data)
        return blobref(self.blob.append(data, DT[dtype]))

    def fp16(self, nm, a):
        from mil import ty
        a = np.ascontiguousarray(a, np.float16)
        self.decl.append(f'{ty(a.shape)} {nm} = const()[name = string("{nm}"), val = {ty(a.shape)}({self.add("fp16", a.tobytes())})];')

    def weight(self, nm, w):
        from mil import ty
        from lut import kmeans_lut, pack_bits
        f = self.fmt
        N, K = w.shape
        o = ty([N, K])
        if f == "fp16":
            self.fp16(nm, w); deq = w.astype(np.float16).astype(np.float32)
        elif f.startswith("lut4gptq") or f == "u4gptq":
            if f == "u4gptq":
                z = np.load(os.path.join(OUT, "quant/u4/blk00.npz")); G = 1
            else:
                G = int(f.split("_g")[1])
                z = np.load(os.path.join(MAIN, "models/quant/dit_gptq4/blk00.npz") if G == 8 else
                            os.path.join(OUT, f"quant/lut_g{G}/blk00.npz"))
            idx, pal = z[nm + "_idx"], z[nm + "_lut"]
            u = np.empty(idx.size * 2, np.uint8); u[0::2] = idx & 15; u[1::2] = idx >> 4
            deq = pal.astype(np.float32)[np.repeat(np.arange(N // G), G)[:, None], u.reshape(N, K)]
            bi = self.add("uint4", idx.tobytes())
            if f == "u4gptq":  # out = s * (q - z), per row
                zz = z[nm + "_z"]
                bs = self.add("fp16", z[nm + "_s"].astype(np.float16).tobytes())
                bo = self.add("uint4", (zz[0::2] | (zz[1::2] << 4)).astype(np.uint8).tobytes())
                self.decl.append(f'{o} {nm} = constexpr_blockwise_shift_scale(data = {ty([N, K], "uint4")}({bi}), '
                                 f'offset = {ty([N, 1], "uint4")}({bo}), scale = {ty([N, 1])}({bs}))[name = string("{nm}")];')
            else:
                bl = self.add("fp16", pal.astype(np.float16).tobytes())
                self.decl.append(f'{o} {nm} = constexpr_lut_to_dense(indices = {ty([N, K], "uint4")}({bi}), '
                                 f'lut = {ty([N // G, 1, 16, 1])}({bl}))[name = string("{nm}")];')
        elif f.startswith("lut"):
            bits = int(f[3]); grp = f.split("_")[1]
            if grp.startswith("k"):  # per-K-block palettes: [N/8, K/kb, E, 1]
                kb = int(grp[1:]); E = 1 << bits
                idxs, pals, deq = [], [], np.empty((N, K), np.float32)
                for k0 in range(0, K, kb):
                    pk, pl, dq = kmeans_lut(np.ascontiguousarray(w[:, k0:k0 + kb]), bits, 8)
                    idxs.append(np.frombuffer(pk, np.uint8)); pals.append(pl); deq[:, k0:k0 + kb] = dq
                # re-pack row-major over the full [N, K] index matrix
                full = np.empty((N, K), np.uint8)
                for j, k0 in enumerate(range(0, K, kb)):
                    pk = idxs[j]; u = np.empty(pk.size * 2, np.uint8); u[0::2] = pk & 15; u[1::2] = pk >> 4
                    full[:, k0:k0 + kb] = u.reshape(N, kb)
                pal = np.stack(pals, 1)  # [N/8, K/kb, E]
                bi = self.add(f"uint{bits}", pack_bits(full.reshape(-1), bits)); bl = self.add("fp16", pal.astype(np.float16).tobytes())
                self.decl.append(f'{o} {nm} = constexpr_lut_to_dense(indices = {ty([N, K], f"uint{bits}")}({bi}), '
                                 f'lut = {ty([N // 8, K // kb, E, 1])}({bl}))[name = string("{nm}")];')
            else:
                G = N if grp == "pt" else int(grp[1:])
                pk, pal, deq = kmeans_lut(np.ascontiguousarray(w), bits, G)
                bi = self.add(f"uint{bits}", pk); bl = self.add("fp16", pal.tobytes())
                self.decl.append(f'{o} {nm} = constexpr_lut_to_dense(indices = {ty([N, K], f"uint{bits}")}({bi}), '
                                 f'lut = {ty([N // G, 1, 1 << bits, 1])}({bl}))[name = string("{nm}")];')
        elif f in ("i8aff", "i8bss") or f.startswith("i4bss"):
            int4 = f.startswith("i4")
            qmax = 7 if int4 else 127
            blk = int(f.split("_b")[1]) if "_b" in f else K
            wb = np.asarray(w, np.float32).reshape(N, K // blk, blk)
            s = np.maximum(np.abs(wb).max(-1), 1e-8) / qmax  # [N, K/blk]
            s = s.astype(np.float16).astype(np.float32)
            q = np.clip(np.round(wb / s[..., None]), -qmax - (1 if int4 else 0), qmax).astype(np.int8)
            deq = (q * s[..., None]).reshape(N, K)
            q = q.reshape(N, K)
            if f == "i8aff":
                bq = self.add("int8", q.tobytes()); bs = self.add("fp16", s[:, 0].astype(np.float16).tobytes())
                bz = self.add("int8", np.zeros(N, np.int8).tobytes())
                self.decl.append(f'{o} {nm} = constexpr_affine_dequantize(axis = int32(0), quantized_data = {ty([N, K], "int8")}({bq}), '
                                 f'scale = {ty([N], "fp16")}({bs}), zero_point = {ty([N], "int8")}({bz}))[name = string("{nm}")];')
            else:
                dt = "int4" if int4 else "int8"
                bq = self.add(dt, pack_signed4(q) if int4 else q.tobytes())
                bs = self.add("fp16", s.astype(np.float16).tobytes())
                self.decl.append(f'{o} {nm} = constexpr_blockwise_shift_scale(data = {ty([N, K], dt)}({bq}), '
                                 f'scale = {ty([N, K // blk])}({bs}))[name = string("{nm}")];')
        elif f.startswith("u4bss") or f.startswith("u8bss"):
            # asymmetric: out = scale * (data - offset); offset uint (u?bss) or fp16 (u?bssf); optional _bNNN K-blocks
            bits = int(f[1]); qmax = (1 << bits) - 1
            blk = int(f.split("_b")[1]) if "_b" in f else K
            wb = np.asarray(w, np.float32).reshape(N, K // blk, blk)
            lo, hi = wb.min(-1), wb.max(-1)
            sc = (np.maximum(hi - lo, 1e-8) / qmax).astype(np.float16).astype(np.float32)
            fo = f.split("_")[0].endswith("f")
            z = -lo / sc
            z = z.astype(np.float16).astype(np.float32) if fo else np.clip(np.round(z), 0, qmax)
            q = np.clip(np.round(wb / sc[..., None] + z[..., None]), 0, qmax)
            deq = ((q - z[..., None]) * sc[..., None]).reshape(N, K)
            q = q.astype(np.uint8).reshape(N, K)
            dt = f"uint{bits}"
            pk = (lambda a: pack_bits(a.reshape(-1), 4)) if bits == 4 else (lambda a: a.tobytes())
            bq = self.add(dt, pk(q)); bs = self.add("fp16", sc.astype(np.float16).tobytes())
            if fo:
                bo = self.add("fp16", z.astype(np.float16).tobytes()); ot = ty([N, K // blk])
            else:
                zz = z.astype(np.uint8)
                bo = self.add(dt, pk(zz) if bits == 4 else zz.tobytes()); ot = ty([N, K // blk], dt)
            self.decl.append(f'{o} {nm} = constexpr_blockwise_shift_scale(data = {ty([N, K], dt)}({bq}), '
                             f'offset = {ot}({bo}), scale = {ty([N, K // blk])}({bs}))[name = string("{nm}")];')
        elif f.startswith("sp"):
            keep = 1 - int(f[2:]) / 100
            wa = np.asarray(w, np.float32)
            thr = np.quantile(np.abs(wa), 1 - keep, axis=1, keepdims=True)
            mask = np.abs(wa) > thr
            nz = wa[mask].astype(np.float16)
            deq = np.where(mask, wa, 0).astype(np.float16).astype(np.float32)
            bm = self.add("uint1", np.packbits(mask.reshape(-1), bitorder="little").tobytes())
            bn = self.add("fp16", nz.tobytes())
            self.decl.append(f'{o} {nm} = constexpr_sparse_to_dense(mask = {ty([N, K], "uint1")}({bm}), '
                             f'nonzero_data = {ty([nz.size])}({bn}))[name = string("{nm}")];')
        else:
            raise ValueError(f)
        wf = np.asarray(w, np.float32)
        self.werr[nm] = float(np.sqrt(((deq - wf) ** 2).mean() / (wf ** 2).mean()))
        return deq


def build(fmt):
    from mil import Fn, program_text
    from convert_dit import qkv_fn, post_fn, QKV_IN, QKV_OUT, POST_IN, POST_OUT
    d = os.path.join(OUT, "prog", fmt); os.makedirs(d, exist_ok=True)
    base, sizes = split_fmt(fmt)
    e = Enc(base)
    t0 = time.time()
    for nm in NAMES:
        e.weight(nm, W(nm))
    e.fp16("nq", W("nq")); e.fp16("nk", W("nk"))

    class Wd:  # Fn only needs .decl
        decl = e.decl
    fns, procs = [], []
    for i, C in enumerate(sizes):
        f0 = Fn(f"p{2 * i}_qkv", QKV_IN(C), Wd); qkv_fn(f0, C)
        f1 = Fn(f"p{2 * i + 1}_post", POST_IN(C), Wd); post_fn(f1, C)
        fns += [f0, f1]
        procs += [{"name": f0.name, "inputs": QKV_IN(C), "outputs": QKV_OUT(C)},
                  {"name": f1.name, "inputs": POST_IN(C), "outputs": POST_OUT(C)}]
    open(os.path.join(d, "blk.mil"), "w").write(program_text(fns))
    open(os.path.join(d, "blk.bin"), "wb").write(e.blob.finish())
    entry = {"name": "blk_" + fmt, "mil": "blk.mil", "bin": "blk.bin", "procs": procs, "weight_bytes": e.bytes, "werr": e.werr,
             "sizes": list(sizes)}
    json.dump(entry, open(os.path.join(d, "entry.json"), "w"), indent=1)
    print(f"{fmt}: {e.bytes / 1e6:.1f} MB, werr " + " ".join(f"{k} {v:.4f}" for k, v in e.werr.items()) +
          f"  ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ inputs / reference
def realin():
    """Real block-0 activations: image tokens (step 3 -> modulation row 4) of two 256x256 calibration prompts, their
    attention output (fp32 CPU forward incl. the prompt's text K/V) -> out/realin.npz (x, o, cos, sin, mod)."""
    import glob
    os.environ["QDEV"] = "cpu"
    import torch
    import ref
    import dit_gptq as DG
    from common import GGUF
    gg = os.path.join(MAIN, "models/qwen-image-2.1-turbo-Q4_K_M.gguf")
    dit = ref.DiT(gg)
    tab = __import__("convert_dit").timestep_tables(GGUF(gg))
    mod = torch.from_numpy(tab["mod"]).float()
    Wt = {nm: torch.from_numpy(np.array(W(nm))) for nm in NAMES}
    norms = {"nq": torch.from_numpy(np.array(W("nq"))), "nk": torch.from_numpy(np.array(W("nk")))}
    xs, os_, cs_, ss_ = [], [], [], []
    for f in sorted(glob.glob(os.path.join(MAIN, "out/calib_dit/*.npz"))):
        z = np.load(f)
        e, lats, (w, h) = z["emb"], z["lats"], [int(v) for v in z["size"]]
        if (w, h) != (256, 256):
            continue
        L = e.shape[0]
        ang = ref.dit_rope_angles(L, h // 16, w // 16).numpy()
        tc, ts = DG.cs(ang[:L]); ic, isn = DG.cs(ang[L:])
        kv = {}
        with torch.no_grad():
            DG.block_forward(Wt, norms, DG.Sample("txt", 0, dit.txt_in(torch.from_numpy(e)).float(), 0, tc, ts), mod, kv, store_kv=kv)
            x = torch.from_numpy(lats[3].astype(np.float32)) @ dit.small["img_in.weight"].T
            got = {}
            DG.block_forward(Wt, norms, DG.Sample("img", 0, x, 4, ic, isn), mod, kv, collect=lambda k, v: got.setdefault(k, v))
        xs.append(x.numpy()); os_.append(got["x_o"].numpy()); cs_.append(ic[:, 0].numpy()); ss_.append(isn[:, 0].numpy())
        if sum(a.shape[0] for a in xs) >= 512:
            break
    cat = lambda l: np.concatenate(l)[:512]  # noqa: E731
    np.savez(os.path.join(OUT, "realin.npz"), x=cat(xs), o=cat(os_), cos=cat(cs_)[:, None], sin=cat(ss_)[:, None],
             mod=tab["mod"][4])
    x = cat(xs); o = cat(os_)
    print("realin: x", x.shape, "|x| max", np.abs(x).max(), "std", x.std(), " o std", o.std(), "max", np.abs(o).max())


def inputs():
    I = _inputs()
    for k in ("x", "o", "cos", "sin"):
        I[k] = np.concatenate([I[k], I[k]])  # 1024 rows (quality uses the first 512)
    return I


def _inputs():
    rp = os.path.join(OUT, "realin.npz")
    if os.path.exists(rp):
        z = np.load(rp)
        mod = z["mod"]
        return {"x": z["x"].astype(np.float16), "o": z["o"].astype(np.float16), "cos": z["cos"].astype(np.float16),
                "sin": z["sin"].astype(np.float16), "s1": (1 + mod[:H]).astype(np.float16),
                "g1": np.tanh(mod[H:2 * H]).astype(np.float16), "s2": (1 + mod[2 * H:3 * H]).astype(np.float16),
                "g2": np.tanh(mod[3 * H:]).astype(np.float16)}
    rng = np.random.default_rng(1)
    mod = np.load(os.path.join(MAIN, "models/ane_phone/dit_lut4/mod_table.npy"))[4]
    ang = rng.uniform(0, 2 * np.pi, (512, 1, HD // 2))
    ang = np.concatenate([ang, ang], -1)
    return {"x": rng.standard_normal((512, H)).astype(np.float16) * np.float16(2),
            "o": rng.standard_normal((512, H)).astype(np.float16) * np.float16(0.5),
            "cos": np.cos(ang).astype(np.float16), "sin": np.sin(ang).astype(np.float16),
            "s1": (1 + mod[:H]).astype(np.float16), "g1": np.tanh(mod[H:2 * H]).astype(np.float16),
            "s2": (1 + mod[2 * H:3 * H]).astype(np.float16), "g2": np.tanh(mod[3 * H:]).astype(np.float16)}


def reference(I):
    import torch
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32))  # noqa: E731
    w = {nm: t(W(nm)) for nm in NAMES + ("nq", "nk")}
    x, o = t(I["x"][:512]), t(I["o"][:512])
    ln = lambda v: torch.nn.functional.layer_norm(v, (H,), eps=1e-6)  # noqa: E731
    xm = ln(x) * t(I["s1"])
    cos, sin = t(I["cos"][:512]), t(I["sin"][:512])
    res = {}
    for nm, nw, out, rope in (("wk", "nk", "k", True), ("wq", "nq", "q", True), ("wv", None, "v", False)):
        y = (xm @ w[nm].T).view(512, NH, HD)
        if nw:
            y = y * torch.rsqrt((y * y).mean(-1, keepdim=True) + 1e-6) * w[nw]
        if rope:
            rot = torch.cat([-y[..., HD // 2:], y[..., :HD // 2]], -1)
            y = y * cos + rot * sin
        res[out] = y.permute(1, 0, 2).numpy()  # [NH, 512, HD]
    x1 = x + (o @ w["wo"].T) * t(I["g1"])
    xm2 = ln(x1) * t(I["s2"])
    m = (torch.nn.functional.silu(xm2 @ w["wg"].T) * (xm2 @ w["wu"].T)) @ w["wd"].T
    res["dx"] = (x1 + m * t(I["g2"]) - x).numpy()
    return res


def stats(a, b, axis):
    """cos / rel / maxabs on the raw outputs plus rel_c: relative error after removing the per-channel mean over tokens
    (the block delta dx is dominated by a token-independent component)."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    bc = b - b.mean(axis, keepdims=True); ac = a - a.mean(axis, keepdims=True)
    rel_c = float(np.linalg.norm(ac - bc) / (np.linalg.norm(bc) + 1e-30))
    cos_c = float((ac * bc).sum() / (np.linalg.norm(ac) * np.linalg.norm(bc) + 1e-30))
    a = a.ravel(); b = b.ravel()
    return {"rel_c": rel_c, "cos_c": cos_c, "cos": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)),
            "rel": float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)), "maxabs": float(np.abs(a - b).max()),
            "finite": bool(np.isfinite(a).all())}


# ------------------------------------------------------------------------------------------------ ANE
def load(fmt):
    from ane import Program
    d = os.path.join(OUT, "prog", fmt)
    return Program(json.load(open(os.path.join(d, "entry.json"))), d)


def set_inputs(p, I, C, c0):
    i = p.entry.get("sizes", SIZES).index(C)
    q, po = f"p{2 * i}_qkv", f"p{2 * i + 1}_post"
    sl = slice(c0, c0 + C)
    p.set(q, "a_x", I["x"][sl][None]); p.set(q, "d_cos", I["cos"][sl][None]); p.set(q, "e_sin", I["sin"][sl][None])
    p.set(q, "f_s1", I["s1"].reshape(1, 1, H))
    p.set(po, "a_x", I["x"][sl][None]); p.set(po, "b_o", I["o"][sl][None])
    p.set(po, "g_g1", I["g1"].reshape(1, 1, H)); p.set(po, "h_s2", I["s2"].reshape(1, 1, H)); p.set(po, "i_g2", I["g2"].reshape(1, 1, H))
    return q, po


def run_outputs(p, I, C):
    out = {k: np.zeros((NH, 512, HD), np.float32) for k in "qkv"}
    out["dx"] = np.zeros((512, H), np.float32)
    for c0 in range(0, 512, C):
        q, po = set_inputs(p, I, C, c0)
        p.eval(q); p.eval(po)
        out["k"][:, c0:c0 + C] = p[(q, "o0_k")][0]; out["v"][:, c0:c0 + C] = p[(q, "o1_v")][0]
        out["q"][:, c0:c0 + C] = p[(q, "o2_q")][0]
        out["dx"][c0:c0 + C] = p[(po, "o_x")][0].astype(np.float32) - I["x"][c0:c0 + C].astype(np.float32)
    return out


def prep(fmt):
    os.makedirs(os.path.join(OUT, "res"), exist_ok=True)
    rp = os.path.join(OUT, "res", fmt + ".json")
    r = json.load(open(rp)) if os.path.exists(rp) else {}
    e = json.load(open(os.path.join(OUT, "prog", fmt, "entry.json")))
    r.update({"fmt": fmt, "weight_bytes": e["weight_bytes"], "werr": e["werr"]})
    t0 = time.time()
    try:
        p = load(fmt)
    except Exception as ex:  # noqa: BLE001
        r.update({"accepted": False, "error": str(ex)[:600]})
        json.dump(r, open(rp, "w"), indent=1); print(fmt, "REJECTED:", str(ex)[:300]); return
    r.update({"accepted": True, "compile_s": time.time() - t0, "cached": p.cached})
    I = inputs()
    refp = os.path.join(OUT, "ref.npz")
    if not os.path.exists(refp):
        np.savez(refp, **reference(I))
    ref = np.load(refp)
    q = {}
    sizes = [C for C in e.get("sizes", SIZES) if 512 % C == 0]
    if not sizes:  # e.g. C = 96: timing only
        p.close(); json.dump(r, open(rp, "w"), indent=1); print(fmt, "compiled (no quality run)"); return
    for C in sizes:
        o = run_outputs(p, I, C)
        q[C] = {k: stats(o[k], ref[k], 0 if k == "dx" else 1) for k in ("q", "k", "v", "dx")}
        if C == sizes[0]:
            o128 = o
        else:
            q[f"c{C}_vs_c{sizes[0]}"] = {k: stats(o[k], o128[k], 0 if k == "dx" else 1) for k in ("q", "k", "v", "dx")}
    r["quality"] = {str(k): v for k, v in q.items()}
    r["quality"].setdefault("128", q[sizes[0]])
    p.close()
    json.dump(r, open(rp, "w"), indent=1)
    s = q[sizes[0]]
    print(f"{fmt}: compile {r['compile_s']:.0f}s cached={r['cached']}  cos q {s['q']['cos']:.5f} k {s['k']['cos']:.5f} "
          f"v {s['v']['cos']:.5f} dx {s['dx']['cos']:.5f}  rel_c q {s['q']['rel_c']:.4f} dx {s['dx']['rel_c']:.4f}", flush=True)


def time_fmt(fmt, reps):
    rp = os.path.join(OUT, "res", fmt + ".json")
    r = json.load(open(rp))
    if not r.get("accepted"):
        return
    p = load(fmt)
    if not p.cached:
        print(f"WARNING {fmt}: not cached, compiled inside the timing run")
    I = inputs()
    tm = {}
    for i, C in enumerate(p.entry.get("sizes", SIZES)):
        q, po = set_inputs(p, I, C, 0)
        n = TOK // C
        for proc in (q, po):
            p.eval(proc)  # warm
            best = 1e9
            for _ in range(reps):
                t0 = time.perf_counter()
                for _ in range(n):
                    p.eval(proc)
                best = min(best, time.perf_counter() - t0)
            tm[f"{proc.split('_')[1]}_{C}"] = best * 1e3
    p.close()
    r["time_ms"] = tm  # per 3072 tokens (= one block at 720p)
    json.dump(r, open(rp, "w"), indent=1)
    print(fmt, " ".join(f"{k} {v:.1f}" for k, v in tm.items()), flush=True)


def blockbench(fmts, reps, post_c=(128,), T=3140):
    """bench_block.py pattern (qkv x24, then attention + post interleaved) with this experiment's block programs;
    the post procedure may run at another chunk size (e.g. 64 -> two calls per attention chunk)."""
    import tempfile
    from ane import Program
    sys.argv = ["x"]
    C = int(os.environ.get("WFMT_ATTN_C", "128"))  # attention query chunk
    d = tempfile.mkdtemp(dir=OUT)
    from mil import HEADER
    body = f"""    func p0_attn<ios18>(tensor<fp16, [1, 32, {C}, 128]> a_q, tensor<fp16, [1, 32, {T}, 128]> b_k, tensor<fp16, [1, 32, {T}, 128]> c_v) {{
        bool bF = const()[name = string("bF"), val = bool(false)];
        bool bT = const()[name = string("bT"), val = bool(true)];
        int32 ax = const()[name = string("ax"), val = int32(-1)];
        tensor<int32, [4]> pm = const()[name = string("pm"), val = tensor<int32, [4]>([0, 2, 1, 3])];
        tensor<int32, [3]> sh = const()[name = string("sh"), val = tensor<int32, [3]>([1, {C}, 4096])];
        tensor<fp16, [1, 32, {C}, {T}]> s = matmul(transpose_x = bF, transpose_y = bT, x = a_q, y = b_k)[name = string("s")];
        tensor<fp16, [1, 32, {C}, {T}]> a = softmax(axis = ax, x = s)[name = string("a")];
        tensor<fp16, [1, 32, {C}, 128]> o = matmul(transpose_x = bF, transpose_y = bF, x = a, y = c_v)[name = string("o")];
        tensor<fp16, [1, {C}, 32, 128]> ot = transpose(perm = pm, x = o)[name = string("ot")];
        tensor<fp16, [1, {C}, 4096]> o_o = reshape(shape = sh, x = ot)[name = string("o_o")];
    }} -> (o_o);
}}
"""
    open(os.path.join(d, "a.mil"), "w").write(HEADER + body)
    attn = Program({"name": "a", "mil": "a.mil", "bin": None, "procs": [{"name": "p0_attn",
                   "inputs": [["a_q", [1, NH, C, HD]], ["b_k", [1, NH, T, HD]], ["c_v", [1, NH, T, HD]]],
                   "outputs": [["o_o", [1, C, H]]]}]}, d)
    print("attention program cached:", attn.cached, flush=True)
    if os.environ.get("WFMT_COMPILE_ONLY"):
        return
    I = inputs()
    for fmt in fmts:
        p = load(fmt)
        sizes = p.entry.get("sizes", SIZES)
        qc = 128 if 128 in sizes else sizes[0]
        q, _ = set_inputs(p, I, qc, 0)
        for pc in (post_c if 128 in sizes else sizes):
            _, po = set_inputs(p, I, pc, 0)
            best = None
            for _ in range(reps):
                t = [0.0, 0.0, 0.0]
                for c in range(TOK // qc):
                    t0 = time.perf_counter(); p.eval(q); t[0] += time.perf_counter() - t0
                for c in range(TOK // max(C, pc)):
                    for _ in range(max(1, pc // C)):
                        t0 = time.perf_counter(); attn.eval("p0_attn"); t[1] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    for _ in range(max(1, C // pc)):
                        p.eval(po)
                    t[2] += time.perf_counter() - t0
                best = t if best is None or sum(t) < sum(best) else best
            tot = sum(best)
            print(f"{fmt:28s} qkv C={qc:4d} post C={pc:4d}: qkv {best[0]*1e3:.1f}  attn {best[1]*1e3:.1f}  post {best[2]*1e3:.1f}  "
                  f"= {tot*1e3:.1f} ms/block -> x32 = {tot*32:.2f} s/step", flush=True)
        p.close()
    attn.close()


def table():
    rows = []
    for fn in sorted(os.listdir(os.path.join(OUT, "res"))):
        if not fn.endswith(".json") or fn.startswith("._") or "@" in fn:
            continue
        r = json.load(open(os.path.join(OUT, "res", fn)))
        rows.append(r)
    wb = lambda r, ph: r["weight_bytes"] * (PARAMS[ph] / sum(PARAMS.values()))  # noqa: E731  (approx split)
    print(f"{'fmt':12s} {'MB':>6s} {'bpw':>5s} | {'qkv128':>7s} {'qkv512':>7s} {'post128':>7s} {'post512':>7s} ms/3072tok | "
          f"{'TF q128':>7s} {'TF p128':>7s} {'TF p512':>7s} {'GB/s p128':>9s} | {'werr':>6s} {'relc q':>8s} {'relc dx':>8s}")
    for r in rows:
        if not r.get("accepted"):
            print(f"{r['fmt']:12s} {r['weight_bytes'] / 1e6:6.0f}  REJECTED: {r.get('error', '')[:120]}")
            continue
        t = r.get("time_ms", {})
        g = lambda k: t.get(k, float("nan"))  # noqa: E731
        bpw = r["weight_bytes"] * 8 / sum(PARAMS.values())
        qq = r["quality"]["128"]; dxr = qq["dx"]["rel_c"]; qr = qq["q"]["rel_c"]
        werr = np.mean(list(r["werr"].values()))
        print(f"{r['fmt']:12s} {r['weight_bytes'] / 1e6:6.0f} {bpw:5.2f} | {g('qkv_128'):7.1f} {g('qkv_512'):7.1f} {g('post_128'):7.1f} "
              f"{g('post_512'):7.1f}            | {FLOPS['qkv'] / g('qkv_128') / 1e9:7.2f} {FLOPS['post'] / g('post_128') / 1e9:7.2f} "
              f"{FLOPS['post'] / g('post_512') / 1e9:7.2f} {wb(r, 'post') * (TOK / 128) / g('post_128') / 1e6:9.1f} | "
              f"{werr:6.4f} {qr:8.4f} {dxr:8.4f}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    reps = 5
    if "--reps" in args:
        i = args.index("--reps"); reps = int(args[i + 1]); args = args[:i] + args[i + 2:]
    if cmd == "dump":
        dump()
    elif cmd == "realin":
        realin()
    elif cmd == "build":
        for f in args:
            build(f)
    elif cmd == "prep":
        for f in args:
            prep(f)
    elif cmd == "time":
        for f in args:
            time_fmt(f, reps)
    elif cmd == "block":
        pcs = (128,)
        if "--post" in args:
            i = args.index("--post"); pcs = tuple(int(v) for v in args[i + 1].split(",")); args = args[:i] + args[i + 2:]
        blockbench(args, reps, pcs)
    elif cmd == "table":
        table()
