import os, sys, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_ane import Stage
st = Stage("dit_lut4")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
names = sorted(st.man["programs"].keys())[:n]
progs = st.load(names)
pi = "p1_img256"
for rep in range(3):
    ts = []
    for p in progs:
        t0 = time.time(); p.eval(pi); ts.append((time.time() - t0) * 1000)
    print(f"rep {rep}: total {sum(ts):.0f} ms  per-prog min {min(ts):.1f} max {max(ts):.1f} median {sorted(ts)[len(ts)//2]:.1f}")
# same program repeatedly
t0 = time.time()
for _ in range(10): progs[0].eval(pi)
print("prog0 x10 avg", (time.time() - t0) * 100, "ms")
os.system("vm_stat | head -6; memory_pressure | tail -1")
