"""Print median +/- sample stdev of per-epoch peak GFLOPS from bench/competitors.py output.

Usage: python bench/competitors_summary.py runs.jsonl
"""
import json
import statistics as st
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
agg = {}
for r in rows:
    for shape, vals in r["res"].items():
        agg.setdefault((r["dtype"], shape, r["lib"]), []).extend(vals)
shapes = list(rows[0]["res"].keys())
for dt in ["f64", "f32", "bf16", "f16"]:
    libs = [l for l in ["numpy", "mkl", "torch"] if any(k[0] == dt and k[2] == l for k in agg)]
    if not libs:
        continue
    print(f"{dt:10s}" + "".join(f"{l:>17s}" for l in libs))
    for s in shapes:
        cells = ""
        for l in libs:
            v = agg.get((dt, s, l))
            if not v:
                cells += f"{'-':>17s}"
            else:
                sd = st.stdev(v) if len(v) > 1 else 0.0
                cells += f"{st.median(v):10.0f} +/-{sd:4.0f}"
        print(f"  {s:8s}{cells}")
