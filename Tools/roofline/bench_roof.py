"""Run the roofline probe programs on this Mac's ANE (same eval counts as the app's --probe) and print TFLOPS / GB/s.
  python bench_roof.py <probe dir>"""
import json, os, sys, time
sys.path.insert(0, "/Volumes/Transcend/Developer/qwen-image-ane/Tools/qimg")
from ane import Program
d = sys.argv[1]
man = json.load(open(os.path.join(d, "manifest.json")))
fl = json.load(open(os.path.join(d, "flops.json")))
for name, e in sorted(man["programs"].items()):
    p = Program(e, d)
    for pr in e["procs"]:
        C = pr["inputs"][0][1][1]; n = 3072 // C
        p.eval(pr["name"])
        best = 1e9
        for _ in range(3):
            t = time.perf_counter()
            for _ in range(n): p.eval(pr["name"])
            best = min(best, time.perf_counter() - t)
        print(report(name, pr, n, best) if False else "", end="")
        S = pr["name"].split("_s")[-1] if "_s" in pr["name"] else "1024"
        f = fl[name].get(S, 0)
        if name == "add":
            gb = 1024 * 4096 * 2 * (8 * 2 + 1) * n / best / 1e9   # 8 adds: read 2 + write 1, ~17 tensor passes
            print(f"{name:9s} {pr['name']:10s} {best/n*1e3:7.2f} ms/eval  ~{gb:6.1f} GB/s activation traffic")
        else:
            print(f"{name:9s} {pr['name']:10s} {best/n*1e3:7.2f} ms/eval  {f*n/best/1e12:6.2f} TFLOPS")
