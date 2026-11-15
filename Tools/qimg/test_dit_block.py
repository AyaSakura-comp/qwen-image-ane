"""Compare one ANE DiT block (txt + img procedures) with the fp32 torch block using the same LUT weights."""
import glob
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_dit as cd  # noqa: E402
from common import GGUF, DIT_GGUF, ROOT  # noqa: E402
from ane import Program  # noqa: E402
import ref  # noqa: E402

b = int(sys.argv[1]) if len(sys.argv) > 1 else 0
size, Lp = 256, 64
S = (size // 16) ** 2
g = GGUF(DIT_GGUF)
out = tempfile.mkdtemp(prefix="dit_test_", dir=os.path.join(ROOT, "out"))
t0 = time.time()
entry, deq = cd.build_block(g, b, [size], Lp, 4, 8, out, keep_deq=True)
print(f"built block {b} in {time.time() - t0:.1f}s, {entry['weight_bytes'] / 1e6:.0f} MB")
t0 = time.time()
prog = Program(entry, out)
print(f"compiled in {prog.seconds:.1f}s cached={prog.cached}")

inv = np.argsort(cd.ROW_PERM)
names = {"attn.to_q.weight": deq["wq"][inv], "attn.to_k.weight": deq["wk"][inv], "attn.to_v.weight": deq["wv"],
         "attn.to_out.0.weight": deq["wo"], "img_mlp.out.weight": deq["wd"],
         "img_mlp.gate_up.weight": np.concatenate([deq["wg"], deq["wu"]])}


def hook(name, a):
    for k, v in names.items():
        if name.endswith(k) and f"blocks.{b}." in name:
            return v.astype(np.float32)
    if name == "txt_in.in_layer.weight" and b == 0:
        return deq["w_txt_in"].astype(np.float32)
    if name == "txt_in.out_layer.weight" and b == 0:
        return deq["w_txt_out"].astype(np.float32)
    return a


dit = ref.DiT(weight_hook=hook)
tab = cd.timestep_tables(g)
e = np.load(sorted(glob.glob(os.path.join(ROOT, "out", "te_*.npy")))[0])
L = e.shape[0]
ang = ref.dit_rope_angles(L, size // 16, size // 16)
H = cd.H


def cs(a, n):
    c = np.zeros((n, 128), np.float32); s = np.zeros((n, 128), np.float32)
    an = a.numpy()
    c[: len(an)] = np.concatenate([np.cos(an), np.cos(an)], 1)
    s[: len(an)] = np.concatenate([np.sin(an), np.sin(an)], 1)
    return c.reshape(1, n, 1, 128), s.reshape(1, n, 1, 128)


def set_mod(proc, row, last=False):
    m = tab["mod"][row]
    prog.set(proc, "f_s1", (1 + m[:H]).reshape(1, 1, H))
    prog.set(proc, "g_g1", np.tanh(m[H:2 * H]).reshape(1, 1, H))
    prog.set(proc, "h_s2", (1 + m[2 * H:3 * H]).reshape(1, 1, H))
    prog.set(proc, "i_g2", np.tanh(m[3 * H:]).reshape(1, 1, H))
    if last:
        prog.set(proc, "k_so", (1 + tab["scale_out"][row]).reshape(1, 1, H))


with torch.no_grad():
    # ---- text procedure
    if b == 0:
        xt = np.zeros((Lp, H), np.float32); xt[:L] = e
        xref = dit.txt_in(torch.from_numpy(e))
    else:
        rng = np.random.default_rng(b)
        xr = (rng.standard_normal((L, H)) * 2).astype(np.float32)
        xt = np.zeros((Lp, H), np.float32); xt[:L] = xr
        xref = torch.from_numpy(xr)
    prog.set("p0_txt", "a_x", xt.reshape(1, Lp, H))
    c, s = cs(ang[:L], Lp)
    prog.set("p0_txt", "d_cos", c); prog.set("p0_txt", "e_sin", s)
    set_mod("p0_txt", 0)
    mask = np.triu(np.full((Lp, Lp), -1e4, np.float32), 1)
    mask[:, L:] = -1e4
    prog.set("p0_txt", "j_mask", mask.reshape(1, 1, Lp, Lp))
    t0 = time.time(); prog.eval("p0_txt"); print(f"txt eval {1000 * (time.time() - t0):.1f} ms")
    mod0 = torch.from_numpy(tab["mod"][0])
    xo_ref, (k_ref, v_ref) = dit.block(b, xref, mod0, ang[:L], causal=True)
    xo = prog["p0_txt", "o2_x"][0, :L].astype(np.float32)
    ko = prog["p0_txt", "o0_k"][0, :, :L].astype(np.float32)  # [NH, L, 128] rotate-half layout
    k_ref_p = k_ref.numpy()[:, :, cd.HEAD_PERM].transpose(1, 0, 2)

    def rel(a, r):
        return float(np.abs(a - r).max() / (np.abs(r).max() + 1e-9)), float(np.abs(a - r).mean() / (np.abs(r).mean() + 1e-9))
    print("txt x   rel(max, mean):", rel(xo, xo_ref.numpy()), " |x|max", float(xo_ref.abs().max()))
    print("txt k   rel(max, mean):", rel(ko, k_ref_p))

    # ---- image procedure (step 1 sigma)
    row = 1
    rng = np.random.default_rng(0)
    proc = f"p1_img{size}"
    if b == 0:
        xi = rng.standard_normal((S, 64)).astype(np.float32)
    else:
        xi = (rng.standard_normal((S, H)) * 2).astype(np.float32)
    prog.set(proc, "a_x", xi.reshape(1, S, -1))
    kt = np.zeros((1, 32, Lp, 128), np.float16); vt = np.zeros((1, 32, Lp, 128), np.float16)
    kt[0, :, :L] = prog["p0_txt", "o0_k"][0, :, :L]; vt[0, :, :L] = prog["p0_txt", "o1_v"][0, :, :L]
    prog.set(proc, "b_kt", kt); prog.set(proc, "c_vt", vt)
    c, s = cs(ang[L:], S)
    prog.set(proc, "d_cos", c); prog.set(proc, "e_sin", s)
    set_mod(proc, row, last=(b == cd.NL - 1))
    m = np.zeros((1, 1, 1, Lp + S), np.float32); m[..., L:Lp] = -1e4
    prog.set(proc, "j_mask", m)
    prog.eval(proc)
    t0 = time.time()
    for _ in range(5):
        prog.eval(proc)
    print(f"img eval {(time.time() - t0) / 5 * 1000:.1f} ms (S={S})")
    mod = torch.from_numpy(tab["mod"][row])
    x_in = torch.from_numpy(xi)
    if b == 0:
        x_in = x_in @ dit.small["img_in.weight"].T
    xo_ref, _ = dit.block(b, x_in, mod, ang[L:], kv_prefix=(k_ref, v_ref))
    if b == cd.NL - 1:
        so = torch.from_numpy(tab["scale_out"][row])
        xo_ref = torch.nn.functional.layer_norm(xo_ref, (H,), eps=1e-6) * (1 + so) @ dit.small["proj_out.weight"].T
    xo = prog[proc, "o2_x"][0].astype(np.float32)
    print("img x   rel(max, mean):", rel(xo, xo_ref.numpy()))
prog.close()
