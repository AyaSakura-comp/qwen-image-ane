import os, sys, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_ane import Stage
def snap(tag):
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    d = {l.split(":")[0]: int(l.split(":")[1].strip().rstrip(".")) for l in vm.splitlines()[1:] if ":" in l and l.split(":")[1].strip().rstrip(".").isdigit()}
    pg = 16384 / 1e9
    fp = subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout.splitlines()
    fpl = [l for l in fp if "Footprint" in l or "phys_footprint" in l][:1]
    aned = subprocess.run("ps -axo rss,comm | grep -i ane", shell=True, capture_output=True, text=True).stdout.strip().replace("\n", " | ")
    print(f"{tag}: wired {d['Pages wired down']*pg:.2f} GB  active {d['Pages active']*pg:.2f}  free {d['Pages free']*pg:.2f}  compressed {d.get('Pages occupied by compressor',0)*pg:.2f}  self {fpl}  aned_rss[{aned}]", flush=True)
snap("start")
st = Stage("dit_lut4")
names = sorted(st.man["programs"].keys())
progs = []
for k in range(0, 32, 8):
    progs += st.load(names[k:k+8])
    snap(f"{len(progs)} loaded")
for p in progs: p.eval("p1_img256")
snap("after eval")
