import os, sys, time, subprocess, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_dit as cd
from common import GGUF, DIT_GGUF, ROOT
from ane import Program
def wired():
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for l in vm.splitlines():
        if l.startswith("Pages wired down"): return int(l.split(":")[1].strip().rstrip(".")) * 16384 / 1e6
g = GGUF(DIT_GGUF)
sizes = [int(x) for x in sys.argv[1].split(",")]
Lp = int(sys.argv[2])
d = tempfile.mkdtemp(dir=os.path.join(ROOT, "out"))
e, _ = cd.build_block(g, 5, 128, 4, 8, d)
for _ in range(2):
    w0 = wired(); p = Program(e, d); w1 = wired(); [p.eval(pp["name"]) for pp in e["procs"]]; w2 = wired()
    print(f"sizes={sizes} Lp={Lp}: load +{w1-w0:.0f} MB first eval +{w2-w1:.0f} MB"); p.close(); time.sleep(1)
