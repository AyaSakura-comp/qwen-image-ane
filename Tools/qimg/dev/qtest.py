import sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.')
import ref
from lut import kmeans_lut
from common import GGUF, TE_GGUF, encode_prompt_ids
ids, drop = encode_prompt_ids("a cute corgi wearing a red scarf sitting in a snowy park, photo")
g = GGUF(TE_GGUF)
i = int(sys.argv[1]) if len(sys.argv) > 1 else 6
with torch.no_grad():
    _, outs = ref.text_encoder(ids, n_layers=i, return_all=True)
h = outs[i - 1]
p = f"blk.{i}."
W = {n: g.get(p + n + ".weight") for n in ["ffn_gate", "ffn_up", "ffn_down"]}
x = ref.rms(h, torch.from_numpy(g.get(p + "ffn_norm.weight")))
def ffn(Wg, Wu, Wd):
    a = F.silu(x @ torch.from_numpy(Wg).T) * (x @ torch.from_numpy(Wu).T)
    return a @ torch.from_numpy(Wd).T
y0 = ffn(W["ffn_gate"], W["ffn_up"], W["ffn_down"]).numpy()
def q(w, bits, group, rowscale=None):
    if rowscale == "max":
        s = np.abs(w).max(1, keepdims=True) + 1e-12
    elif rowscale == "rms":
        s = np.sqrt((w ** 2).mean(1, keepdims=True)) + 1e-12
    else:
        s = 1.0
    _, _, d = kmeans_lut(w / s, bits, group)
    return d * s
for name, kw in [("lut4 g8", dict(bits=4, group=8)), ("lut4 g8 rms-row", dict(bits=4, group=8, rowscale="rms")),
                 ("lut4 g8 max-row", dict(bits=4, group=8, rowscale="max")), ("lut6 g8", dict(bits=6, group=8)),
                 ("lut4 g1", dict(bits=4, group=1)), ("lut6 g8 rms-row", dict(bits=6, group=8, rowscale="rms"))]:
    y = ffn(*(q(W[n], **kw) for n in ["ffn_gate", "ffn_up", "ffn_down"])).numpy()
    err = np.abs(y - y0)
    print(f"{name:18s} tok0 max {np.abs(y[0]).max():8.1f} (ref {np.abs(y0[0]).max():.1f})  rel err tok0 {err[0].mean()/np.abs(y0[0]).mean():.3f}  others {err[1:].mean()/np.abs(y0[1:]).mean():.3f}")
print("--- AWQ column scaling (s = rms(x_col)^alpha), calibrated on this prompt")
xa = x.numpy()
a_act = (F.silu(x @ torch.from_numpy(W["ffn_gate"]).T) * (x @ torch.from_numpy(W["ffn_up"]).T)).numpy()
sx = np.sqrt((xa ** 2).mean(0)) + 1e-6
sa = np.sqrt((a_act ** 2).mean(0)) + 1e-6
for bits in (4, 6):
    for alpha in (0.5, 0.75, 1.0):
        def qs(w, s):
            sc = s ** alpha
            _, _, d = kmeans_lut(w * sc[None], bits, 8)
            return d / sc[None]
        y = ffn(qs(W["ffn_gate"], sx), qs(W["ffn_up"], sx), qs(W["ffn_down"], sa)).numpy()
        err = np.abs(y - y0)
        print(f"lut{bits} awq a={alpha}: tok0 max {np.abs(y[0]).max():8.1f} rel err tok0 {err[0].mean()/np.abs(y0[0]).mean():.3f} others {err[1:].mean()/np.abs(y0[1:]).mean():.3f}")
