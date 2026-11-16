# ANE (test_vision.VisionANE) vs sd.cpp dump vs fp32 ref on sd.cpp's exact input image.
# Vision-encoder experiment probe (exp/vision-enc); run from <repo>/out with ref npz files from ref_vision.py.
import sys, numpy as np
sys.path.insert(0, "../Tools/qimg")
import warnings; warnings.filterwarnings("ignore")
import ref_vision as rv
from test_vision import VisionANE
def load(p):
    b = open(p, "rb").read()
    nd = np.frombuffer(b[:4], np.int32)[0]
    sh = np.frombuffer(b[4:4 + 8 * nd], np.int64)
    return np.frombuffer(b[4 + 8 * nd:], np.float32).reshape(sh[::-1])
d, pack = sys.argv[1], sys.argv[2]
rgb = load(f"{d}/img0_rgb.bin")[0]
img = (rgb.transpose(1, 2, 0) + 1) / 2
outs = [load(f"{d}/img0_out{i}.bin") for i in range(4)]
r = VisionANE(pack, 256, 4).run(img)
ref = rv.encode(img)
print("ANE vs sd.cpp(Metal): main cos %.6f, ds %s" % (rv.cos_sim(r["embeds"], outs[0]), " ".join("%.6f" % rv.cos_sim(r["deepstack"][i], outs[i + 1]) for i in range(3))))
print("ANE vs fp32 ref     : main cos %.6f, ds %s" % (rv.cos_sim(r["embeds"], ref["embeds"]), " ".join("%.6f" % rv.cos_sim(r["deepstack"][i], ref["deepstack"][i]) for i in range(3))))
print("sd.cpp vs fp32 ref  : main cos %.6f" % rv.cos_sim(outs[0], ref["embeds"]))
