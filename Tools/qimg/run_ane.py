"""Qwen-Image-2.1-Turbo text-to-image entirely on the Apple Neural Engine (Python glue over direct-ANE programs).

  python run_ane.py "prompt" --size 512 --seed 42 [--out out/ane.png] [--check]
CPU work per image: tokenisation, embedding-row lookup, RoPE tables, masks, Euler update (64 x S floats).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GGUF, TE_GGUF, MODELS, ROOT, encode_prompt_ids, vae_stats  # noqa: E402
from ane import Program, SurfacePool  # noqa: E402

H, NH, HD = 4096, 32, 128
NEG = -1e4


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class Stage:
    def __init__(self, sub):
        self.dir = os.path.join(MODELS, "ane", sub)
        self.man = json.load(open(os.path.join(self.dir, "manifest.json")))

    def load(self, names):
        t0 = time.time()
        progs = [Program(self.man["programs"][n], self.dir) for n in names]
        cached = sum(p.cached for p in progs)
        log(f"  loaded {len(progs)} programs from {os.path.basename(self.dir)} in {time.time() - t0:.1f}s ({cached} cached)")
        return progs


def embed_rows(ids):
    import gguf
    g = GGUF(TE_GGUF)
    t = g.t["token_embd.weight"]
    rows = np.asarray(t.data)[np.array(ids)]
    return gguf.quants.dequantize(rows, t.tensor_type).astype(np.float32).reshape(len(ids), H)


def rope_neox(n, theta, S, p0=0):
    inv = 1.0 / (theta ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
    f = (p0 + np.arange(n))[:, None] * inv[None]
    c = np.zeros((S, HD), np.float32); s = np.zeros((S, HD), np.float32)
    c[:n] = np.concatenate([np.cos(f), np.cos(f)], 1); s[:n] = np.concatenate([np.sin(f), np.sin(f)], 1)
    return c.reshape(1, S, 1, HD), s.reshape(1, S, 1, HD)


def text_encode(prompt, te_sub="te_lut8"):
    """Qwen3-VL text decoder on the ANE. The fixed system prompt's K/V are baked into the programs, so only the
    user part of the template runs; its last-layer hidden states (pre-norm) are the prompt embeddings."""
    st = Stage(te_sub)
    S = st.man["lp"]
    ids, drop = encode_prompt_ids(prompt)
    P = len(st.man["prefix_ids"])
    assert ids[:P] == st.man["prefix_ids"] and drop == P, "system prompt tokens differ from the converted prefix"
    u = ids[P:]
    if len(u) > S:
        log(f"  prompt truncated from {len(u)} to {S} tokens")
        u = u[: S - 5] + u[-5:]
    L = len(u)
    t0 = time.time()
    h = np.zeros((1, S, H), np.float32)
    h[0, :L] = embed_rows(u)
    progs = st.load(sorted(st.man["programs"].keys()))
    pool = SurfacePool()
    for p in progs:
        for n, _ in p.entry["procs"][0]["inputs"] + p.entry["procs"][0]["outputs"]:
            if n != "a_h" and n != "o_h":
                p.bind(pool, "p0_prefill", n)
    t1 = time.time()
    c, s = rope_neox(L, st.man["rope_theta"], S, P)
    m = np.zeros((S, P + S), np.float32)
    m[:, P:] = np.triu(np.full((S, S), NEG, np.float32), 1)
    m = np.tile(m, (4, 1)).reshape(1, 1, 4 * S, P + S)
    p0 = progs[0]
    p0.set("p0_prefill", "d_cos", c); p0.set("p0_prefill", "e_sin", s); p0.set("p0_prefill", "j_mask", m)
    cur = h
    for p in progs:
        p.set("p0_prefill", "a_h", cur)
        p.eval("p0_prefill")
        cur = p["p0_prefill", "o_h"]
    out = cur[0, :L].astype(np.float32).copy()
    log(f"  text encoder: {L} user tokens, {len(progs)} layers on ANE in {time.time() - t1:.2f}s")
    for p in progs:
        p.close()
    pool.close()
    return out, time.time() - t0


# ------------------------------------------------------------------------------------------------- DiT
AXES = [16, 56, 56]


def axis_angles(idx, dim, theta=10000):
    return np.outer(np.asarray(idx, np.float64), 1.0 / np.power(theta, np.arange(0, dim, 2, dtype=np.float64) / dim))


def dit_angles(L, h, w):
    frame = list(range(L)) + [L] * (h * w)
    hi = list(range(L)) + [y for y in range(-(h - h // 2), h // 2) for _ in range(w)]
    wi = list(range(L)) + [x for _ in range(h) for x in range(-(w - w // 2), w // 2)]
    return np.concatenate([axis_angles(frame, AXES[0]), axis_angles(hi, AXES[1]), axis_angles(wi, AXES[2])], 1)


def cs(ang, n):
    c = np.zeros((n, HD), np.float32); s = np.zeros((n, HD), np.float32)
    c[: len(ang)] = np.concatenate([np.cos(ang), np.cos(ang)], 1)
    s[: len(ang)] = np.concatenate([np.sin(ang), np.sin(ang)], 1)
    return c.reshape(1, n, 1, HD), s.reshape(1, n, 1, HD)


class DiTRunner:
    """Loads the DiT programs once (all bound to one shared surface pool) and denoises any supported size."""

    def __init__(self, sub="dit_lut4"):
        self.st = Stage(sub)
        m = self.st.man
        self.Lp, self.C, self.sig = m["lp"], m["chunk"], m["sigmas"]
        self.mod = np.load(os.path.join(self.st.dir, "mod_table.npy"))
        self.so = np.load(os.path.join(self.st.dir, "scale_out_table.npy"))
        t0 = time.time()
        names = [n for n in sorted(m["programs"]) if n.startswith("dit_b")]
        self.blocks = self.st.load(names)
        self.txt_in, self.img_in, self.final = self.st.load(["txt_in", "img_in", "final"])
        lp_attn = m["attn"][str(self.Lp)]
        self.attn = {self.Lp: self.st.load([lp_attn])[0]}
        self.attn_nm = {}
        self.pool = SurfacePool()
        for p in self.blocks + [self.txt_in, self.img_in, self.final] + list(self.attn.values()):
            for pe in p.entry["procs"]:
                for n, _ in pe["inputs"] + pe["outputs"]:
                    p.bind(self.pool, pe["name"], n)
        self.load_s = time.time() - t0

    def set_mod(self, row):
        m = self.mod[row]
        b = self.blocks[0]
        b.set("p0_qkv", "f_s1", (1 + m[:H]).reshape(1, 1, H))
        b.set("p1_post", "g_g1", np.tanh(m[H:2 * H]).reshape(1, 1, H))
        b.set("p1_post", "h_s2", (1 + m[2 * H:3 * H]).reshape(1, 1, H))
        b.set("p1_post", "i_g2", np.tanh(m[3 * H:]).reshape(1, 1, H))
        self.final.set("p0_main", "k_so", (1 + self.so[row]).reshape(1, 1, H))

    def layer(self, b, x, cos, sin, KT, VT, k0, attn, mask, kv_rows=None):
        """One block over all rows of x (chunked). K/V of the first kv_rows rows are written into KT/VT from row k0."""
        C, p, n = self.C, self.blocks[b], x.shape[0] // self.C
        kv_rows = x.shape[0] if kv_rows is None else kv_rows
        qs = []
        for c in range(n):
            r = slice(c * C, (c + 1) * C)
            p.set("p0_qkv", "a_x", x[None, r]); p.set("p0_qkv", "d_cos", cos[:, r]); p.set("p0_qkv", "e_sin", sin[:, r])
            p.eval("p0_qkv")
            nr = min(C, kv_rows - c * C)
            if nr > 0:
                KT[0, :, k0 + c * C: k0 + c * C + nr] = p["p0_qkv", "o0_k"][0, :, :nr]
                VT[0, :, k0 + c * C: k0 + c * C + nr] = p["p0_qkv", "o1_v"][0, :, :nr]
            qs.append(p["p0_qkv", "o2_q"].copy())
        out = np.empty_like(x)
        for c in range(n):
            r = slice(c * C, (c + 1) * C)
            attn.set("p0_attn", "a_q", qs[c])
            if mask is not None:
                attn.set("p0_attn", "j_mask", mask[:, :, r])
            attn.eval("p0_attn")
            p.set("p1_post", "a_x", x[None, r]); p.set("p1_post", "b_o", attn["p0_attn", "o_o"])
            p.eval("p1_post")
            out[r] = p["p1_post", "o_x"][0]
        return out

    def image_attention(self, T):
        """Mask-free attention program for exactly T keys (compiled on demand; aned caches it by hash)."""
        if T not in self.attn_nm:
            import convert_dit
            d = os.path.join(self.st.dir, "runtime")
            os.makedirs(d, exist_ok=True)
            e = convert_dit.attn_program(self.C, T, d, mask=False)
            p = Program(e, d)
            for pe in e["procs"]:
                for n, _ in pe["inputs"] + pe["outputs"]:
                    p.bind(self.pool, pe["name"], n)
            self.attn_nm[T] = p
        return self.attn_nm[T]

    def __call__(self, emb, width, height, seed, progress=None, on_step=None):
        Lp, C = self.Lp, self.C
        L = min(emb.shape[0], Lp)
        hh, ww = height // 16, width // 16
        S = hh * ww
        Sp = -(-S // C) * C          # image rows padded to whole chunks (padded rows are never used as keys)
        T = L + S
        ang = dit_angles(L, hh, ww)
        # ---- text prefix (t = 0, causal): per-block K/V kept for all steps
        t1 = time.time()
        at = self.attn[Lp]
        KTt, VTt = at["p0_attn", "b_k"], at["p0_attn", "c_v"]
        c, s = cs(ang[:L], Lp)
        tm = np.triu(np.full((Lp, Lp), NEG, np.float32), 1)
        tm[:, L:] = NEG
        tm = tm.reshape(1, 1, Lp, Lp).astype(np.float16)
        self.set_mod(0)
        self.txt_in.set("p0_main", "a_e", np.pad(emb[:L], ((0, Lp - L), (0, 0)))[None])
        self.txt_in.eval("p0_main")
        x = self.txt_in["p0_main", "o_x"][0].copy()
        txt_kv = []
        for b in range(len(self.blocks)):
            x = self.layer(b, x, c, s, KTt, VTt, 0, at, tm)
            txt_kv.append((KTt[0, :, :L].copy(), VTt[0, :, :L].copy()))
        ttxt = time.time() - t1
        log(f"  DiT text prefix ({L} tokens) in {ttxt:.2f}s")
        # ---- image steps: keys = L text + S image (exact), queries in padded chunks
        ai = self.image_attention(T)
        KT, VT = ai["p0_attn", "b_k"], ai["p0_attn", "c_v"]
        ci, si = cs(ang[L:], Sp)
        rng = np.random.default_rng(seed)
        lat = rng.standard_normal((S, 64)).astype(np.float32)
        t2 = time.time()
        nsteps = len(self.sig) - 1
        for i in range(nsteps):
            ts = time.time()
            if on_step:
                on_step(i, lat.copy())
            self.set_mod(i + 1)
            latp = np.zeros((Sp, 64), np.float16); latp[:S] = lat
            x = np.empty((Sp, H), np.float16)
            for ch in range(Sp // C):
                r = slice(ch * C, (ch + 1) * C)
                self.img_in.set("p0_main", "a_z", latp[None, r]); self.img_in.eval("p0_main")
                x[r] = self.img_in["p0_main", "o_x"][0]
            for b in range(len(self.blocks)):
                KT[0, :, :L] = txt_kv[b][0]; VT[0, :, :L] = txt_kv[b][1]
                x = self.layer(b, x, ci, si, KT, VT, L, ai, None, kv_rows=S)
            v = np.empty((Sp, 64), np.float32)
            for ch in range(Sp // C):
                r = slice(ch * C, (ch + 1) * C)
                self.final.set("p0_main", "a_x", x[None, r]); self.final.eval("p0_main")
                v[r] = self.final["p0_main", "o_v"][0]
            lat = lat + (self.sig[i + 1] - self.sig[i]) * v[:S]
            log(f"  step {i + 1}/{nsteps} sigma {self.sig[i]:.3f} in {time.time() - ts:.2f}s")
            if progress:
                progress(i + 1, nsteps)
        return lat, {"dit_load": self.load_s, "dit_text": ttxt, "denoise": time.time() - t2}

    def close(self):
        for p in self.blocks + [self.txt_in, self.img_in, self.final] + list(self.attn.values()) + list(self.attn_nm.values()):
            p.close()
        self.pool.close()


def denoise(emb, width, height, seed, dit_sub="dit_lut8", progress=None):
    r = DiTRunner(dit_sub)
    try:
        return r(emb, width, height, seed, progress)
    finally:
        r.close()


def tile_starts(n, t, stride):
    if n <= t:
        return [0]
    s = list(range(0, n - t, stride))
    return s + [n - t]


def vae_decode(lat, width, height, vae_sub="vae_lut8", tile=512, overlap=8):
    """Decode latents [S, 64] (row-major h x w) on the ANE. Sizes without their own programs are decoded in
    overlapping tiles of the `tile` programs and feather-blended (like diffusers' tiled_decode)."""
    st = Stage(vae_sub)
    hh, ww = height // 16, width // 16
    mean, std = vae_stats()
    z = (lat.T.reshape(1, 64, hh, ww) * std.reshape(1, 64, 1, 1) + mean.reshape(1, 64, 1, 1)).astype(np.float32)
    if hh == ww and f"vae{width}_mid" in st.man["programs"]:
        tile, tl = width, hh
    else:
        tl = tile // 16
    names = [f"vae{tile}_{n}" for n in ["mid", "up0", "up1", "up2", "up3", "up4"]]
    progs = st.load(names)
    t0 = time.time()
    ys, xs = tile_starts(hh, tl, tl - overlap), tile_starts(ww, tl, tl - overlap)
    out = np.zeros((4, height, width), np.float32)
    wsum = np.zeros((1, height, width), np.float32)
    ramp = np.ones(tl * 16, np.float32)
    f = overlap * 16
    ramp[:f] = (np.arange(f) + 0.5) / f
    ramp[-f:] = ramp[:f][::-1]
    for y0 in ys:
        for x0 in xs:
            x = z[:, :, y0:y0 + tl, x0:x0 + tl]
            if x.shape[2] < tl or x.shape[3] < tl:  # image smaller than a tile: edge-pad
                x = np.pad(x, ((0, 0), (0, 0), (0, tl - x.shape[2]), (0, tl - x.shape[3])), mode="edge")
            for p in progs:
                inn = p.entry["procs"][0]["inputs"][0][0]
                p.set("p0_main", inn, x)
                p.eval("p0_main")
                x = p["p0_main", "o_x"]
            img = x[0].astype(np.float32)
            wy = ramp.copy(); wx = ramp.copy()
            if y0 == 0: wy[:f] = 1
            if y0 == ys[-1]: wy[-f:] = 1
            if x0 == 0: wx[:f] = 1
            if x0 == xs[-1]: wx[-f:] = 1
            w = wy[:, None] * wx[None, :]
            py, px = y0 * 16, x0 * 16
            hh_, ww_ = min(tl * 16, height - py), min(tl * 16, width - px)
            out[:, py:py + hh_, px:px + ww_] += img[:, :hh_, :ww_] * w[None, :hh_, :ww_]
            wsum[:, py:py + hh_, px:px + ww_] += w[None, :hh_, :ww_]
    img = (out / wsum)[None]
    dt = time.time() - t0
    log(f"  VAE: {len(ys) * len(xs)} tile(s) of {tile}px in {dt:.2f}s")
    for p in progs:
        p.close()
    return img, dt


def to_png(img, path, crop=None):
    """img [1, 4, H, W] in [-1, 1] -> RGBA png. crop=(w, h): centre crop (e.g. 1632x1088 -> 1620x1080)."""
    from PIL import Image
    a = ((img[0].transpose(1, 2, 0) + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    im = Image.fromarray(a, "RGBA")
    if crop:
        W, H_ = im.size
        l, t = (W - crop[0]) // 2, (H_ - crop[1]) // 2
        im = im.crop((l, t, l + crop[0], t + crop[1]))
    im.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--width", type=int, default=1632)
    ap.add_argument("--height", type=int, default=1088)
    ap.add_argument("--crop", default="1620x1080", help="centre crop of the saved copy ('' to skip)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--te", default="te_lut8")
    ap.add_argument("--dit", default="dit_lut8")
    ap.add_argument("--emb", default=None, help="use these prompt embeddings (.npy) instead of running the text encoder")
    a = ap.parse_args()
    assert a.width % 16 == 0 and a.height % 16 == 0, "width/height must be multiples of 16"
    T0 = time.time()
    log("[1/3] text encoder (Qwen3-VL-8B, 36 layers)")
    if a.emb:
        emb, tte = np.load(a.emb), 0.0
    else:
        emb, tte = text_encode(a.prompt, a.te)
    log(f"[2/3] diffusion transformer (7B, 32 blocks, 8 steps) at {a.width}x{a.height}")
    lat, td = denoise(emb, a.width, a.height, a.seed, a.dit)
    tag = f"{a.width}x{a.height}_s{a.seed}"
    np.save(os.path.join(ROOT, "out", f"ane_lat_{tag}.npy"), lat)
    log("[3/3] VAE decoder")
    img, tv = vae_decode(lat, a.width, a.height)
    out = a.out or os.path.join(ROOT, "out", f"ane_{tag}.png")
    to_png(img, out)
    if a.crop:
        cw, ch = (int(v) for v in a.crop.split("x"))
        if (cw, ch) != (a.width, a.height):
            to_png(img, out.replace(".png", f"_{cw}x{ch}.png"), crop=(cw, ch))
    log(f"done in {time.time() - T0:.1f}s: text {tte:.1f}s, DiT load {td['dit_load']:.1f}s, text-prefix {td['dit_text']:.2f}s, "
        f"denoise {td['denoise']:.1f}s, VAE {tv:.2f}s")
    print(out)


if __name__ == "__main__":
    main()
