"""Print median +/- stdev of per-epoch peak GFLOPS from bench/competitors.py output.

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
    libs = [l for l in ["numpy", "mkl", "torch"] if (dt, shapes[0], l) in agg]
    if not libs:
        continue
    print(f"{dt:8s}" + "".join(f"{l:>16s}" for l in libs))
    for s in shapes:
        cells = "".join(
            f"{st.median(agg[(dt, s, l)]):10.0f} +/-{st.pstdev(agg[(dt, s, l)]):4.0f}" for l in libs
        )
        print(f"  {s:8s}{cells}")
