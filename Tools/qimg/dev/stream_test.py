"""Can a process load/unload cached ANE programs hundreds of times, and load while another program evaluates?"""
import os, sys, time, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_ane import Stage
from ane import Program
st = Stage("dit_lut8")
names = [n for n in sorted(st.man["programs"]) if n.startswith("dit_b")]
t0 = time.time(); n = 0; lt = []
for rep in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
    for nm in names[:8]:
        a = time.time(); p = Program(st.man["programs"][nm], st.dir); lt.append(time.time() - a)
        p.eval("p1_post"); p.close(); n += 1
print(f"{n} load/eval/unload cycles OK in {time.time()-t0:.1f}s, load avg {1000*sum(lt)/len(lt):.0f} ms max {1000*max(lt):.0f} ms", flush=True)
# concurrency: eval program A repeatedly while loading B on another thread
A = Program(st.man["programs"][names[0]], st.dir)
for _ in range(3): A.eval("p1_post")
t = time.time(); [A.eval("p1_post") for _ in range(20)]; base = (time.time() - t) / 20
res = {}
def loader():
    a = time.time(); res["p"] = Program(st.man["programs"][names[1]], st.dir); res["t"] = time.time() - a
th = threading.Thread(target=loader); t = time.time(); th.start(); k = 0
while th.is_alive(): A.eval("p1_post"); k += 1
dt = (time.time() - t) / max(k, 1)
print(f"eval alone {base*1000:.1f} ms; during concurrent load ({res['t']*1000:.0f} ms) {k} evals at {dt*1000:.1f} ms each")
