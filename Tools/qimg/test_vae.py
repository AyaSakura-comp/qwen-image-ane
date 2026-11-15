"""Run the ANE VAE decoder programs on the reference latent and compare with the fp32 torch decoder."""
import os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_vae as cv
from common import ROOT, vae_stats
from ane import Program
import ref
size = int(sys.argv[1]) if len(sys.argv) > 1 else 256
out = os.path.join(ROOT, "models", "ane", "vae_lut8")
man = json.load(open(os.path.join(out, "manifest.json")))
h = size // 16
lat = np.load(os.path.join(ROOT, "out", f"ref_lat_{size}.npy")) if os.path.exists(os.path.join(ROOT, "out", f"ref_lat_{size}.npy")) else np.random.default_rng(0).standard_normal((h*h, 64)).astype(np.float32)
mean, std = vae_stats()
z = (lat.T.reshape(1, 64, h, h) * std.reshape(1, 64, 1, 1) + mean.reshape(1, 64, 1, 1)).astype(np.float32)
x = z
tt = 0
for n in ["mid", "up0", "up1", "up2", "up3", "up4"]:
    e = man["programs"][f"vae{size}_{n}"]
    p = Program(e, out)
    inn = e["procs"][0]["inputs"][0][0]
    p.set("p0_main", inn, x)
    p.eval("p0_main")
    t0 = time.time(); p.eval("p0_main"); dt = time.time() - t0; tt += dt
    x = p["p0_main", "o_x"].astype(np.float32).copy()
    print(f"{n}: compile {p.seconds:.1f}s eval {dt*1000:.1f} ms  out {x.shape} |x|max {np.abs(x).max():.1f}")
    p.close()
print(f"total eval {tt*1000:.0f} ms")
with torch.no_grad():
    r = ref.VAEDecoder()(torch.from_numpy(z)).numpy()
print("img rel err max %.4f mean-abs %.4f" % (np.abs(x - r).max(), np.abs(x - r).mean()))
ref.save_png(torch.from_numpy(x), os.path.join(ROOT, "out", f"vae_ane_{size}.png"))
