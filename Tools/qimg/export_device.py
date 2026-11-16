"""Add the files the Swift engine (iOS app / qimg CLI) needs next to the converted ANE programs.

  te_lut8/embed_q4k.bin   raw Q4_K rows of token_embd (151936 x 2304 bytes, dequantised on the CPU per token)
  te_lut8/tokenizer.json  Qwen2 byte-level BPE (vocab, merges, added tokens)
  dit_lut8/mod_table.f32, scale_out_table.f32   precomputed modulation rows (float32, row-major)
  qimage.json             bundle description (which stage directories to use)
The app expects  Documents/models/{qimage.json, te_lut8/, dit_lut8/, vae_lut8/}.
  python export_device.py [--te te_lut8 --dit dit_lut8 --vae vae_lut8]
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GGUF, TE_GGUF, MODELS, TOKENIZER_JSON, SYS_PROMPT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.join(MODELS, "ane"))
ap.add_argument("--te", default="te_lut8")
ap.add_argument("--dit", default="dit_lut8")
ap.add_argument("--vae", default="vae_lut8")
ap.add_argument("--vae-enc", default="vae_enc", help="VAE encoder stage (convert_vae_enc.py); listed when present")
a = ap.parse_args()
A = a.dir

g = GGUF(TE_GGUF)
t = g.t["token_embd.weight"]
assert t.tensor_type.name == "Q4_K", t.tensor_type.name
raw = np.asarray(t.data)
print("token_embd", raw.shape, raw.dtype)
raw.tofile(os.path.join(A, a.te, "embed_q4k.bin"))
shutil.copy(TOKENIZER_JSON, os.path.join(A, a.te, "tokenizer.json"))
man = json.load(open(os.path.join(A, a.te, "manifest.json")))
man["embed"] = {"file": "embed_q4k.bin", "type": "Q4_K", "rows": int(raw.shape[0]), "row_bytes": int(raw.shape[1]), "dim": 4096}
man["template"] = {"system": SYS_PROMPT, "user_prefix": "<|im_start|>user\n", "user_suffix": "<|im_end|>\n<|im_start|>assistant\n"}
json.dump(man, open(os.path.join(A, a.te, "manifest.json"), "w"), indent=1)

vm = json.load(open(os.path.join(A, a.vae, "manifest.json")))
cfg = json.load(open(os.path.join(MODELS, "vae", "config.json")))
vm["latents_mean"], vm["latents_std"] = cfg["latents_mean"], cfg["latents_std"]
json.dump(vm, open(os.path.join(A, a.vae, "manifest.json"), "w"), indent=1)

d = os.path.join(A, a.dit)
for n in ["mod_table", "scale_out_table"]:
    np.load(os.path.join(d, n + ".npy")).astype(np.float32).tofile(os.path.join(d, n + ".f32"))

bundle = {"te": a.te, "dit": a.dit, "vae": a.vae}
if os.path.exists(os.path.join(A, a.vae_enc, "manifest.json")):
    bundle["vae_enc"] = a.vae_enc
json.dump({**bundle, "model": "Qwen-Image-2.1-Turbo (unsloth Q4_K_M GGUF) + Qwen3-VL-8B text encoder",
           "default_size": [1632, 1088]}, open(os.path.join(A, "qimage.json"), "w"), indent=1)
print("done:", A)
