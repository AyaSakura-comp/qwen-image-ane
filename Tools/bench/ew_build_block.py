"""Build one DiT block with convert_dit.build_block (fast or QIMG_DIT_LEGACY=1) into <out>/manifest.json for bench_block.py.
  python Tools/bench/ew_build_block.py <outdir> [block]"""
import json, os, sys
WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
import convert_dit as cd  # noqa
from common import GGUF, DIT_GGUF  # noqa
out = sys.argv[1]; b = int(sys.argv[2]) if len(sys.argv) > 2 else 0
os.makedirs(out, exist_ok=True)
DIT = os.path.join("/Volumes/Transcend/Developer/qwen-image-ane/models", os.path.basename(DIT_GGUF))
g = GGUF(DIT)
e, _ = cd.build_block(g, b, 128, 4, 8, out, quant="/Volumes/Transcend/Developer/qwen-image-ane/models/quant/dit_gptq4")
json.dump({"programs": {e["name"]: e}}, open(os.path.join(out, "manifest.json"), "w"), indent=1)
print("FAST" if cd.FAST else "LEGACY", e["name"], e["weight_bytes"])
