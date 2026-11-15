import json, glob, os, sys
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "out")
tag = sys.argv[1] if len(sys.argv) > 1 else ""
rows = []
for f in glob.glob(f"{OUT}/r{tag}_q*_p*.json"):
    r = json.load(open(f)); m = {x["tag"]: x for x in r["mem"]}
    w = lambda a, b: m[b]["sys_wired"] - m[a]["sys_wired"]
    c = r["cmp"]
    rows.append((r["cq"], r["cp"], r.get("evals", ["", ""]), r["ms"]["qkv"], r["ms"]["post"], r["ms"].get("attn", 0),
                 w("start", "loaded"), w("before first p0 eval", "after first p0 eval"), w("before first p1 eval", "after first p1 eval"),
                 -w("after timing", "after close"), m["after first p1 eval"]["footprint"] - m["before first p0 eval"]["footprint"],
                 min(v["cos"] for v in c.values()) if c else 0, max(v["maxabs"] for v in c.values()) if c else 0,
                 min(v["exact_frac"] for v in c.values()) if c else 0))
rows.sort(key=lambda t: (t[0], t[1]))
print("Cq  Cp  evals   | qkv ms  post ms  attn ms   sum  | wired: load  +p0  +p1  freed@close | fp+eval | cos_min  maxabs exact")
for r in rows:
    r = list(r)
    print(f"{r[0]:4d} {r[1]:4d} {str(r.pop(2)):8s}| {r[2]:6.1f} {r[3]:7.1f} {r[4]:7.1f} {r[2]+r[3]+r[4]:7.1f} | {r[5]:10.0f} {r[6]:4.0f} {r[7]:4.0f} {r[8]:8.0f} | {r[9]:5.1f} | {r[10]:.6f} {r[11]:.4g} {r[12]:.3f}")
