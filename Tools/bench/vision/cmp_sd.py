# fp32 ref_vision.py vs stable-diffusion.cpp dump (sdcpp_vision_dump.patch, SD_DUMP_VISION=<dir>).
# Vision-encoder experiment probe (exp/vision-enc); run from <repo>/out with ref npz files from ref_vision.py.
import sys, os, numpy as np
sys.path.insert(0, "../Tools/qimg")
import warnings; warnings.filterwarnings("ignore")
import ref_vision as rv
def load(p):
    b = open(p, "rb").read()
    nd = np.frombuffer(b[:4], np.int32)[0]
    sh = np.frombuffer(b[4:4 + 8 * nd], np.int64)
    return np.frombuffer(b[4 + 8 * nd:], np.float32).reshape(sh[::-1])
if __name__ != "__main__": raise SystemExit
d = sys.argv[1]
rgb = load(f"{d}/img0_rgb.bin")[0]          # [3, H, W] in [-1, 1]
img = (rgb.transpose(1, 2, 0) + 1) / 2
outs = [load(f"{d}/img0_out{i}.bin") for i in range(4)]
print("rgb", rgb.shape, "outs", [o.shape for o in outs])
r = rv.encode(img)
print("ref", r["embeds"].shape, r["deepstack"].shape)
print("main cos %.6f  maxabs diff %.4f (|ref| max %.2f)" % (rv.cos_sim(r["embeds"], outs[0]), np.abs(r["embeds"] - outs[0]).max(), np.abs(r["embeds"]).max()))
for i in range(3):
    print("ds%d cos %.6f maxdiff %.4f" % (i, rv.cos_sim(r["deepstack"][i], outs[i + 1]), np.abs(r["deepstack"][i] - outs[i + 1]).max()))
