"""Realistic attention inputs for the attn-ops experiments: runs the real 720p DiT chain (text prefix + image pass, exactly
like DiTRunner.run/layer) block by block (one block program loaded at a time) for ONE denoise step and dumps the image
attention inputs q (all 24 chunks), K, V of selected blocks.  Image latent at step i = (1-sigma_i) * x0 + sigma_i * noise
with x0 = a finished 720p latent (out/m4_720_phone_latents.f32).  Run under Tools/bench/ane_lock.sh.
  python Tools/bench/attn_ops_data.py --step 6 --save 0,10,19,31
"""
import argparse, json, math, os, sys, tempfile
import numpy as np
MAIN = "/Volumes/Transcend/Developer/qwen-image-ane"
WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
sys.path.insert(0, os.path.join(WT, "Tools/bench"))
from ane import Program  # noqa
import attn_variants as av  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default=os.path.join(MAIN, "models/ane_phone/dit_lut4"))
ap.add_argument("--step", type=int, default=6)
ap.add_argument("--save", default="0,10,19,31")
ap.add_argument("--emb", default=os.path.join(MAIN, "out/te_ane_bunny.npy"))
ap.add_argument("--x0", default=os.path.join(MAIN, "out/m4_720_phone_latents.f32"))
ap.add_argument("--out", default=os.path.join(WT, "out"))
a = ap.parse_args()
save = [int(s) for s in a.save.split(",")]
H, NH, HD = 4096, 32, 128
man = json.load(open(os.path.join(a.pack, "manifest.json")))
C, Lp = man["chunk"], man["lp"]
sig = man["sigmas"]
mod = np.fromfile(os.path.join(a.pack, "mod_table.f32"), np.float32).reshape(-1, 4 * H)
emb = np.load(a.emb).astype(np.float32)
L = min(emb.shape[0], Lp)
hh, ww = 720 // 16, 1088 // 16
S = hh * ww; Sp = (S + C - 1) // C * C; T = L + S


def angles():
    f = [1.0 / 10000 ** (2 * np.arange(d // 2) / d) for d in (16, 56, 56)]
    rows = [np.concatenate([i * f[0], i * f[1], i * f[2]]) for i in range(L)]
    for y in range(-(hh - hh // 2), hh // 2):
        for x in range(-(ww - ww // 2), ww // 2):
            rows.append(np.concatenate([L * f[0], y * f[1], x * f[2]]))
    return np.array(rows)


def cossin(ang, n):
    c = np.zeros((n, 128), np.float16); s = np.zeros((n, 128), np.float16)
    c[:len(ang)] = np.cos(np.concatenate([ang, ang], 1)); s[:len(ang)] = np.sin(np.concatenate([ang, ang], 1))
    return c, s


ang = angles()
tc, ts = cossin(ang[:L], Lp)
ic, isn = cossin(ang[L:], Sp)
tm = np.zeros((Lp, Lp), np.float16)
for r in range(Lp):
    tm[r, (np.arange(Lp) > r) | (np.arange(Lp) >= L)] = -10000


def set_mod(p, row):
    r = mod[row]
    p.set("p0_qkv", "f_s1", (1 + r[:H]).reshape(1, 1, H))
    p.set("p1_post", "g_g1", np.tanh(r[H:2 * H]).reshape(1, 1, H))
    p.set("p1_post", "h_s2", (1 + r[2 * H:3 * H]).reshape(1, 1, H))
    p.set("p1_post", "i_g2", np.tanh(r[3 * H:]).reshape(1, 1, H))


def layer(p, x, cos, sin, attn, k0, kv_rows, mask, KT, VT):
    n = x.shape[0] // C
    qs = np.zeros((n, NH, C, HD), np.float16)
    for c in range(n):
        p.set("p0_qkv", "a_x", x[c * C:(c + 1) * C].reshape(1, C, H))
        p.set("p0_qkv", "d_cos", cos[c * C:(c + 1) * C].reshape(1, C, 1, HD))
        p.set("p0_qkv", "e_sin", sin[c * C:(c + 1) * C].reshape(1, C, 1, HD))
        p.eval("p0_qkv")
        nr = min(C, kv_rows - c * C)
        if nr > 0:
            KT[:, k0 + c * C:k0 + c * C + nr] = p["p0_qkv", "o0_k"][0, :, :nr]
            VT[:, k0 + c * C:k0 + c * C + nr] = p["p0_qkv", "o1_v"][0, :, :nr]
        qs[c] = p["p0_qkv", "o2_q"][0]
    attn.set("p0_attn", "b_k", KT[None]); attn.set("p0_attn", "c_v", VT[None])
    for c in range(n):
        attn.set("p0_attn", "a_q", qs[c][None])
        if mask is not None:
            attn.set("p0_attn", "j_mask", mask[c * C:(c + 1) * C].reshape(1, 1, C, -1))
        attn.eval("p0_attn")
        p.set("p1_post", "a_x", x[c * C:(c + 1) * C].reshape(1, C, H))
        p.set("p1_post", "b_o", attn["p0_attn", "o_o"])
        p.eval("p1_post")
        x[c * C:(c + 1) * C] = p["p1_post", "o_x"][0]
    return qs


d = tempfile.mkdtemp(dir=a.out)
attn_txt = Program(man["programs"][f"attn_c128_t{Lp}"], a.pack)
attn_img = av.build("base", C, T, d)
txt_in = Program(man["programs"]["txt_in"], a.pack)
img_in = Program(man["programs"]["img_in"], a.pack)
e16 = np.zeros((Lp, H), np.float16); e16[:L] = emb[:L]
txt_in.set("p0_main", "a_e", e16[None]); txt_in.eval("p0_main")
xt = np.array(txt_in["p0_main", "o_x"][0], np.float16)
x0 = np.fromfile(a.x0, np.float32).reshape(S, 64)
noise = np.random.default_rng(42).standard_normal((S, 64)).astype(np.float32)
s_i = sig[a.step]
lat = np.zeros((Sp, 64), np.float16); lat[:S] = (1 - s_i) * x0 + s_i * noise
xi = np.zeros((Sp, H), np.float16)
for ch in range(Sp // C):
    img_in.set("p0_main", "a_z", lat[ch * C:(ch + 1) * C][None]); img_in.eval("p0_main")
    xi[ch * C:(ch + 1) * C] = img_in["p0_main", "o_x"][0]
txt_in.close(); img_in.close()
KTt = np.zeros((NH, Lp, HD), np.float16); VTt = np.zeros_like(KTt)
KT = np.zeros((NH, T, HD), np.float16); VT = np.zeros_like(KT)
for b in range(max(save) + 1):
    p = Program(man["programs"][f"dit_b{b:02d}"], a.pack)
    set_mod(p, 0)
    layer(p, xt, tc, ts, attn_txt, 0, Lp, tm, KTt, VTt)
    KT[:, :L] = KTt[:, :L]; VT[:, :L] = VTt[:, :L]
    set_mod(p, a.step + 1)
    qs = layer(p, xi, ic, isn, attn_img, L, S, None, KT, VT)
    p.close()
    print(f"block {b}: |x| max {np.abs(xi.astype(np.float32)).max():.0f}", flush=True)
    if b in save:
        fn = os.path.join(a.out, f"qkv_s{a.step}_b{b:02d}.npz")
        np.savez(fn, q=qs, k=KT, v=VT)
        print("  saved", fn, flush=True)
if max(save) == 31:  # sanity: velocity of the chain vs flow-matching target (noise - x0)
    fin = Program(man["programs"]["final"], a.pack)
    so = np.fromfile(os.path.join(a.pack, "scale_out_table.f32"), np.float32).reshape(-1, H)
    fin.set("p0_main", "k_so", (1 + so[a.step + 1]).reshape(1, 1, H))
    vel = np.zeros((Sp, 64), np.float32)
    for ch in range(Sp // C):
        fin.set("p0_main", "a_x", xi[ch * C:(ch + 1) * C][None]); fin.eval("p0_main")
        vel[ch * C:(ch + 1) * C] = fin["p0_main", "o_v"][0]
    tgt = (noise - x0).ravel(); vv = vel[:S].ravel()
    print(f"velocity vs (noise - x0): cos {vv @ tgt / np.linalg.norm(vv) / np.linalg.norm(tgt):.4f}")
