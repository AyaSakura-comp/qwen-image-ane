"""Build one DiT block program with chunk sizes Cq (p0_qkv) and Cp (p1_post) from the GPTQ-LUT4 weights.
  python Tools/bench/chunk_build.py --variants 128:128,256:256,128:512 [--block 0] [--out <wt>/out/chunk]
Each variant goes to <out>/q{Cq}_p{Cp}/ with a manifest.json holding the program entry "dit_bNN"."""
import argparse, json, math, os, sys, time
import numpy as np
WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = "/Volumes/Transcend/Developer/qwen-image-ane"
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
from common import GGUF  # noqa
from mil import Weights, Fn  # noqa
import convert_dit as cd  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--variants", default="128:128,192:192,256:256,384:384,512:512")
ap.add_argument("--block", type=int, default=0)
ap.add_argument("--quant", default=os.path.join(MAIN, "models/quant/dit_gptq4"))
ap.add_argument("--out", default=os.path.join(WT, "out/chunk"))
a = ap.parse_args()
g = GGUF(os.path.join(MAIN, "models/qwen-image-2.1-turbo-Q4_K_M.gguf"))
b = a.block
p = f"{cd.PX}transformer_blocks.{b}."
z = np.load(os.path.join(a.quant, f"blk{b:02d}.npz"))
for v in a.variants.split(","):
    Cq, Cp = [int(x) for x in v.split(":")]
    t0 = time.time()
    W = Weights(4, 8)
    for nm in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
        W.lut_pre(nm, z[nm + "_idx"].tobytes(), z[nm + "_lut"], z[nm + "_shape"], 4, 8)
    W.fp16("nq", g.get(p + "attn.norm_q.weight")[cd.HEAD_PERM] / math.sqrt(cd.HD))
    W.fp16("nk", g.get(p + "attn.norm_k.weight")[cd.HEAD_PERM])
    f0 = Fn("p0_qkv", cd.QKV_IN(Cq), W); cd.qkv_fn(f0, Cq)
    f1 = Fn("p1_post", cd.POST_IN(Cp), W); cd.post_fn(f1, Cp)
    d = os.path.join(a.out, f"q{Cq}_p{Cp}")
    os.makedirs(d, exist_ok=True)
    e = cd.save_program(d, f"dit_b{b:02d}", [f0, f1], W,
                        [cd.proc(f0, cd.QKV_IN(Cq), cd.QKV_OUT(Cq)), cd.proc(f1, cd.POST_IN(Cp), cd.POST_OUT(Cp))])
    json.dump({"cq": Cq, "cp": Cp, "programs": {e["name"]: e}}, open(os.path.join(d, "manifest.json"), "w"), indent=1)
    print(f"{v}: {e['weight_bytes']/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
