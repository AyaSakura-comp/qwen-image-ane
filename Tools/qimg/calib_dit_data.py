"""Calibration data for the DiT GPTQ: prompt embeddings (ANE text encoder) and the latent fed to every step
(ANE LUT8 DiT trajectory) for a set of prompts.  -> out/calib_dit/{i}.npz (emb [L,4096], lats [8, S, 64], size)"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_ane
from te_gptq import CALIB
from common import ROOT
out = os.path.join(ROOT, "out", "calib_dit"); os.makedirs(out, exist_ok=True)
prompts = CALIB[::3][:14]
embs = []
for p in prompts:
    e, _ = run_ane.text_encode(p, "te_lut8")
    embs.append(e)
R = run_ane.DiTRunner("dit_lut8")
for i, (p, e) in enumerate(zip(prompts, embs)):
    w, h = (256, 256) if i % 3 else (384, 256)
    lats = []
    R(e, w, h, 100 + i, on_step=lambda k, l: lats.append(l))
    np.savez(os.path.join(out, f"{i:02d}.npz"), emb=e, lats=np.array(lats), size=np.array([w, h]), prompt=p)
    print(i, p[:40], e.shape, w, h, flush=True)
R.close()
