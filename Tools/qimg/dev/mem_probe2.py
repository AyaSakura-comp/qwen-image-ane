import os, sys, time, subprocess, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_ane import Stage
from ane import Program
def wired():
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for l in vm.splitlines():
        if l.startswith("Pages wired down"): return int(l.split(":")[1].strip().rstrip(".")) * 16384 / 1e6
st = Stage("dit_lut4")
w0 = wired()
ps = []
for b in range(4):
    e = dict(st.man["programs"][f"dit_b{b+1:02d}"])
    p = Program(e, st.dir); ps.append(p)
    w1 = wired()
    p.eval("p1_img256"); w2 = wired()
    p.eval("p0_txt"); w3 = wired()
    p.eval("p2_img512"); w4 = wired()
    print(f"block {b+1}: load +{w1-w0:.0f} MB, img256 eval +{w2-w1:.0f}, txt +{w3-w2:.0f}, img512 +{w4-w3:.0f}  (weights {e['weight_bytes']/1e6:.0f} MB)")
    w0 = w4
for p in ps: p.close()
time.sleep(1)
print("after close: ", wired() - w0)
