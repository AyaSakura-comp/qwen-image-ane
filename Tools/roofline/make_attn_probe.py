"""Attention tiling variants for the iPhone probe (720p: 3072 queries x T=3140 keys x 32 heads x 128).
Program names end in __n<evals> = evals for one block's whole attention.  python make_attn_probe.py <out dir> cfg..."""
import json, os, sys
sys.path.insert(0, "/Volumes/Transcend/Developer/qwen-image-ane/Tools/bench"); sys.path.insert(0, "/Volumes/Transcend/Developer/qwen-image-ane/Tools/qimg")
import attn_tiling as A
from mil import Weights, Fn, program_text
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
man = {"kind": "probe", "programs": {}}
for cfg in sys.argv[2:]:
    kind, p = A.parse(cfg)
    C, H, T, KB = p["C"], p["H"], p["T"], p["KB"]
    ins = [("a_q", [1, H, C, A.HD]), ("b_k", [1, H, T, A.HD]), ("c_v", [1, H, T, A.HD])]
    fn = Fn("p0_attn", ins, Weights())
    o = A.attn_body(fn, "a_q", "b_k", "c_v", kind, C, H, T, KB)
    fn.reshape(fn.transpose(o, [0, 2, 1, 3], [1, C, H, A.HD]), [1, C, H * A.HD], name="o_o"); fn.output("o_o")
    n = (int(os.environ.get("NQ", "3072")) // C) * (32 // H)
    name = f"attn_{kind}_c{C}_h{H}_kb{KB}__n{n}"
    open(os.path.join(out, name + ".mil"), "w").write(program_text([fn]))
    man["programs"][name] = {"name": name, "mil": name + ".mil", "bin": None,
                             "procs": [{"name": "p0_attn", "inputs": [[a, b] for a, b in ins], "outputs": [["o_o", [1, C, H * A.HD]]]}]}
json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
print(sorted(man["programs"]))
