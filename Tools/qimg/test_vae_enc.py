"""Run the ANE VAE encoder (convert_vae_enc.py programs) on an image; compare with the fp32 reference and round-trip
through the ANE VAE decoder (512-px tiles, as VAE.swift).
  python test_vae_enc.py <image> --pack <dir with venc_*> [--size 1088x720] [--ref out/enc_ref_*.npy] [--decode <vae_lut8 dir>]
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ane import Program
from common import vae_stats
import ref


def starts(n, t, step):
    if n <= t:
        return [0]
    return list(range(0, n - t, step)) + [n - t]


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


class ANEEncoder:
    def __init__(self, pack):
        self.dir = pack
        self.man = json.load(open(os.path.join(pack, "manifest.json")))
        self.M = self.man["margin"]
        self.a = Program(self.man["programs"]["venc_a"], pack)
        self.b = Program(self.man["programs"]["venc_b"], pack)
        self.proc = {tuple(p["size"]): p["name"] for p in self.man["programs"]["venc_b"]["procs"]}
        self.tile = {tuple(p["size"]): (p["name"], p["tile"]) for p in self.man["programs"]["venc_a"]["procs"]}
        self.compile_s = self.a.seconds + self.b.seconds

    def encode(self, img, timing=None):
        """img [4, H, W] float in [-1, 1] -> normalised latents [64, H/16, W/16]."""
        _, H, W = img.shape
        M = self.M
        pa, (TW, TH) = self.tile[(W, H)]
        ys, xs = starts(H, TH, TH - 2 * M), starts(W, TW, TW - 2 * M)
        feat = np.zeros((192, H // 4, W // 4), np.float32)
        t0 = time.time()
        for y0 in ys:
            for x0 in xs:
                self.a.set(pa, "a_x", img[None, :, y0:y0 + TH, x0:x0 + TW])
                self.a.eval(pa)
                o = self.a[pa, "o_x"][0]
                ya = 0 if y0 == ys[0] else M // 4
                yb = TH // 4 if y0 == ys[-1] else (TH - M) // 4
                xa = 0 if x0 == xs[0] else M // 4
                xb = TW // 4 if x0 == xs[-1] else (TW - M) // 4
                feat[:, y0 // 4 + ya:y0 // 4 + yb, x0 // 4 + xa:x0 // 4 + xb] = o[:, ya:yb, xa:xb]
        t1 = time.time()
        pn = self.proc[(W, H)]
        self.b.set(pn, "a_x", feat[None])
        self.b.eval(pn)
        z = self.b[pn, "o_z"][0].astype(np.float32).copy()
        t2 = time.time()
        if timing is not None:
            timing.update({"tiles": len(ys) * len(xs), "a_ms": (t1 - t0) * 1e3, "b_ms": (t2 - t1) * 1e3})
        return z


def ane_decode(z, vdir, tile=512, overlap=8):
    """Normalised latents [64, h, w] -> image [4, 16h, 16w], same tiling/blending as VAEDecoder.decode in VAE.swift."""
    man = json.load(open(os.path.join(vdir, "manifest.json")))
    mean, std = vae_stats()
    _, hh, ww = z.shape
    H, W = hh * 16, ww * 16
    tl = tile // 16
    progs = [Program(man["programs"][f"vae{tile}_{n}"], vdir) for n in ["mid", "up0", "up1", "up2", "up3", "up4"]]
    ys, xs = starts(hh, tl, tl - overlap), starts(ww, tl, tl - overlap)
    out = np.zeros((4, H, W), np.float32); ws = np.zeros((H, W), np.float32)
    P, f = tl * 16, overlap * 16
    ramp = np.ones(P, np.float32); r = (np.arange(f) + 0.5) / f; ramp[:f] = r; ramp[P - f:] = r[::-1]
    zz = z * std[:, None, None] + mean[:, None, None]
    for y0 in ys:
        for x0 in xs:
            iy = np.minimum(np.arange(y0, y0 + tl), hh - 1); ix = np.minimum(np.arange(x0, x0 + tl), ww - 1)
            cur = zz[:, iy][:, :, ix][None]
            for p in progs:
                p.set("p0_main", p.entry["procs"][0]["inputs"][0][0], cur)
                p.eval("p0_main")
                cur = p["p0_main", "o_x"].astype(np.float32).copy()
            wy, wx = ramp.copy(), ramp.copy()
            if y0 == ys[0]: wy[:f] = 1
            if y0 == ys[-1]: wy[P - f:] = 1
            if x0 == xs[0]: wx[:f] = 1
            if x0 == xs[-1]: wx[P - f:] = 1
            py, px = y0 * 16, x0 * 16
            hy, hx = min(P, H - py), min(P, W - px)
            wgt = wy[:hy, None] * wx[None, :hx]
            out[:, py:py + hy, px:px + hx] += cur[0][:, :hy, :hx] * wgt
            ws[py:py + hy, px:px + hx] += wgt
    for p in progs:
        p.close()
    return out / ws


def psnr(a, b):
    mse = float(((a[:3] - b[:3]) ** 2).mean()) / 4
    return 10 * np.log10(1 / mse)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--size", default=None, help="WxH (resize the image)")
    ap.add_argument("--ref", default=None, help="fp32 reference mu .npy ([64,h,w], un-normalised); computed if missing")
    ap.add_argument("--decode", default=None, help="ANE VAE decoder pack dir (vae_lut8) for the round trip")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    w = h = None
    if a.size:
        w, h = (int(v) for v in a.size.split("x"))
    x = ref.load_image(a.image, w, h)
    img = x[0].numpy()
    enc = ANEEncoder(a.pack)
    print(f"compile/load {enc.compile_s:.1f}s")
    for i in range(a.reps):
        tm = {}
        z = enc.encode(img, tm)
        print(f"rep {i}: {tm['tiles']} tiles A {tm['a_ms']:.0f} ms + B {tm['b_ms']:.0f} ms = {tm['a_ms'] + tm['b_ms']:.0f} ms")
    mean, std = vae_stats()
    if a.ref and os.path.exists(a.ref):
        mu = np.load(a.ref)
    else:
        with torch.no_grad():
            mu = ref.VAEEncoder()(x)[0].numpy()
        if a.ref:
            np.save(a.ref, mu)
    zr = (mu - mean[:, None, None]) / std[:, None, None]
    print(f"vs fp32 reference: cos {cos(z, zr):.6f}  max-abs {np.abs(z - zr).max():.4f}  mean-abs {np.abs(z - zr).mean():.4f} "
          f"(|z_ref| mean {np.abs(zr).mean():.3f}); per-channel min cos {min(cos(z[c], zr[c]) for c in range(64)):.5f}")
    if a.out:
        np.save(a.out, z)
    if a.decode:
        t0 = time.time()
        rec = ane_decode(z, a.decode)
        rec_ref = ane_decode(zr.astype(np.float32), a.decode)
        print(f"ANE decode x2 {time.time() - t0:.1f}s; round-trip PSNR (ANE enc -> ANE dec) {psnr(rec, img):.2f} dB, "
              f"(fp32 enc -> ANE dec) {psnr(rec_ref, img):.2f} dB, ANE-vs-fp32-latents decoded PSNR {psnr(rec, rec_ref):.2f} dB")
        if a.out:
            ref.save_png(torch.from_numpy(rec[None]), a.out.replace(".npy", "_recon.png"))
