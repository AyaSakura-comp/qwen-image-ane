import os, sys, time, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mil import Weights, Fn, program_text
from ane import Program
from common import ROOT
NH, HD = 32, 128
def build(C, T, variant):
    ins = [("a_q", [1, NH, C, HD]), ("b_k", [1, NH, T, HD]), ("c_v", [1, NH, T, HD]), ("j_mask", [1, 1, C, T])]
    fn = Fn("p0_attn", ins, Weights())
    if variant.startswith("softT"):
        st = fn.matmul("b_k", "a_q", [1, NH, T, C], ty_=True)
        st = fn.softmax(st, [1, NH, T, C], axis=2)
        o = fn.matmul(st, "c_v", [1, NH, C, HD], tx=True)
        fn.reshape(fn.transpose(o, [0, 2, 1, 3], [1, C, NH, HD]), [1, C, NH * HD], name="o_o"); fn.output("o_o")
        d = tempfile.mkdtemp(dir=os.path.join(ROOT, "out"))
        open(os.path.join(d, "a.mil"), "w").write(program_text([fn]))
        return Program({"name": "a", "mil": "a.mil", "bin": None, "procs": [{"name": "p0_attn", "inputs": ins, "outputs": [("o_o", [1, C, NH * HD])]}]}, d)
    sc = fn.matmul("a_q", "b_k", [1, NH, C, T], ty_=True)
    if variant == "full":
        sc = fn.add(sc, "j_mask", [1, NH, C, T])
        sc = fn.softmax(sc, [1, NH, C, T])
    elif variant == "nomask":
        sc = fn.softmax(sc, [1, NH, C, T])
    elif variant == "exp":
        sc = fn.op([1, NH, C, T], f"exp(x = {sc})")
    if variant == "expdiv":
        e = fn.op([1, NH, C, T], f"exp(x = {sc})")
        o = fn.matmul(e, "c_v", [1, NH, C, HD])
        ax = fn.ints([-1]); kd = fn.boolc(True)
        den = fn.op([1, NH, C, 1], f"reduce_sum(axes = {ax}, keep_dims = {kd}, x = {e})")
        o = fn.op([1, NH, C, HD], f"real_div(x = {o}, y = {den})")
    else:
        o = fn.matmul(sc, "c_v", [1, NH, C, HD])
    fn.reshape(fn.transpose(o, [0, 2, 1, 3], [1, C, NH, HD]), [1, C, NH * HD], name="o_o"); fn.output("o_o")
    d = tempfile.mkdtemp(dir=os.path.join(ROOT, "out"))
    open(os.path.join(d, "a.mil"), "w").write(program_text([fn]))
    return Program({"name": "a", "mil": "a.mil", "bin": None, "procs": [{"name": "p0_attn", "inputs": ins, "outputs": [("o_o", [1, C, NH * HD])]}]}, d)
for T in [int(x) for x in sys.argv[1].split(",")]:
    for C in [int(x) for x in sys.argv[2].split(",")]:
        for v in sys.argv[3].split(","):
            try:
                p = build(C, T, v)
            except Exception as e:
                print(T, C, v, "FAIL", str(e)[:100]); continue
            p.eval("p0_attn"); p.eval("p0_attn")
            n = 5; t0 = time.time()
            for _ in range(n): p.eval("p0_attn")
            dt = (time.time() - t0) / n
            fl = 4 * NH * C * T * HD
            print(f"T={T} C={C} {v:4s}: {dt*1000:7.2f} ms  {fl/dt/1e12:5.2f} TFLOPS  per-1k-queries {dt*1000*1000/C:7.1f} ms", flush=True)
            p.close()
