# Per-procedure timing of vis_l00 / vis_ds08 for several packs (chunk / sub-split / bits). COMPILE_ONLY=1 to precompile.
# Vision-encoder experiment probe (exp/vision-enc); run from <repo>/out with ref npz files from ref_vision.py.
import sys, os, json, time, numpy as np
sys.path.insert(0, "../Tools/qimg")
import warnings; warnings.filterwarnings("ignore")
import ane
N = 3128
rng = np.random.default_rng(0)
for pack in sys.argv[1:]:
    man = json.load(open(pack + "/manifest.json")); C = man["chunk"]
    chunks = (N + C - 1) // C
    res = []
    for name, procs in [("vis_l00", ["p0_qkv", "p1_post"]), ("vis_ds08", ["p0_ds"])]:
        p = ane.Program(man["programs"][name], pack)
        if os.environ.get("COMPILE_ONLY"): p.close(); continue
        for pr in procs:
            for (n, s) in next(x for x in man["programs"][name]["procs"] if x["name"] == pr)["inputs"]:
                p.set(pr, n, (rng.standard_normal(s) * 0.5).astype(np.float16))
            p.eval(pr)
            k = 30; t0 = time.time()
            for _ in range(k): p.eval(pr)
            dt = (time.time() - t0) / k
            res.append(f"{pr} {dt*1e3:.2f} ms x{chunks} = {dt*chunks*1e3:.1f} ms")
        p.close()
    print(f"{pack} (C={C}, sub={man.get('sub_rows')}, bits={man['bits']}): " + "; ".join(res))
