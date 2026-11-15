import os, sys, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_ane, ref
from run_ane import DiTRunner, cs, dit_angles, NEG, H
e = np.load(sorted(glob.glob("../../out/te_*.npy"))[0]); L = e.shape[0]
R = DiTRunner()
Lp, C = R.Lp, R.C
ang = dit_angles(L, 16, 16)
at = R.attn[Lp]; KTt, VTt = at["p0_attn", "b_k"], at["p0_attn", "c_v"]
c, s = cs(ang[:L], Lp)
tm = np.triu(np.full((Lp, Lp), NEG, np.float32), 1); tm[:, L:] = NEG; tm = tm.reshape(1, 1, Lp, Lp).astype(np.float16)
R.set_mod(0)
R.txt_in.set("p0_main", "a_e", np.pad(e, ((0, Lp - L), (0, 0)))[None]); R.txt_in.eval("p0_main")
x0 = R.txt_in["p0_main", "o_x"][0].copy()
x1 = R.layer(0, x0, c, s, KTt, VTt, 0, at, tm)
dit = ref.DiT()
with torch.no_grad():
    rx0 = dit.txt_in(torch.from_numpy(e))
    mod0 = torch.from_numpy(R.mod[0])
    rx1, (rk, rv) = dit.block(0, rx0, mod0, ref.dit_rope_angles(L, 16, 16)[:L], causal=True)
def rel(a, b): a = a.astype(np.float32); b = np.asarray(b, np.float32); return float(np.abs(a - b).mean() / np.abs(b).mean())
print("txt_in rel", rel(x0[:L], rx0.numpy()))
print("block0 x rel", rel(x1[:L], rx1.numpy()), [round(rel(x1[i:i+1], rx1.numpy()[i:i+1]), 3) for i in range(L)])
import convert_dit as cd
print("k rel", rel(KTt[0, :, :L], rk.numpy()[:, :, cd.HEAD_PERM].transpose(1, 0, 2)))
print("v rel", rel(VTt[0, :, :L], rv.numpy().transpose(1, 0, 2)))
# ---- image path, block 0, per-chunk error
S = 256; T = Lp + S
R.set_mod(0)
R.txt_in.set("p0_main", "a_e", np.pad(e, ((0, Lp - L), (0, 0)))[None]); R.txt_in.eval("p0_main")
x0 = R.txt_in["p0_main", "o_x"][0].copy()
x1 = R.layer(0, x0, c, s, KTt, VTt, 0, at, tm)
tk, tv = KTt[0].copy(), VTt[0].copy()
ai = R.attn[T]; KT, VT = ai["p0_attn", "b_k"], ai["p0_attn", "c_v"]
ci, si = cs(ang[L:], S)
im = np.zeros((1, 1, 1, T), np.float16); im[..., L:Lp] = NEG
R.set_mod(1)
rng = np.random.default_rng(0)
lat = rng.standard_normal((S, 64)).astype(np.float32)
x = np.empty((S, H), np.float16)
for ch in range(S // C):
    r = slice(ch * C, (ch + 1) * C)
    R.img_in.set("p0_main", "a_z", lat[None, r]); R.img_in.eval("p0_main"); x[r] = R.img_in["p0_main", "o_x"][0]
KT[0, :, :Lp] = tk; VT[0, :, :Lp] = tv
xo = R.layer(0, x, ci, si, KT, VT, Lp, ai, im)
with torch.no_grad():
    xi = torch.from_numpy(lat) @ dit.small["img_in.weight"].T
    print("img_in rel", rel(x, xi.numpy()))
    ro, _ = dit.block(0, xi, torch.from_numpy(R.mod[1]), ref.dit_rope_angles(L, 16, 16)[L:], kv_prefix=(rk, rv))
print("img block0 per-chunk rel", [round(rel(xo[i*C:(i+1)*C], ro.numpy()[i*C:(i+1)*C]), 3) for i in range(S // C)])
print("img K per chunk rel", [round(rel(KT[0, :, Lp + i*C: Lp + (i+1)*C], 1e-9 + KT[0, :, Lp + i*C: Lp + (i+1)*C]), 3) for i in range(2)])
R.close()
