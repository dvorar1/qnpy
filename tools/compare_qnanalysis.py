"""Compare correlations of qnpy with the output of QnAnalysis (QnTools), bin by bin.

    # 1) dump the QnAnalysis output to CSV (needs ROOT + QnTools):
    root -l -b -q 'tools/dump_qnanalysis.C+("correloutput.root", "old_correlations.csv")'
    # 2) compare with the qnpy correlations of the same events and config:
    python tools/compare_qnanalysis.py old_correlations.csv out/run/correlations.parquet

For an exact match use the same event selection and correction binning, and in qnpy
`weights: sumw` if the QnAnalysis task arguments have `weight: sumw` (see README).
Axis names of QnAnalysis (e.g. "SimEventHeader_b", "Hits_SimParticles_pT") are matched to qnpy
axes by their last "_"-separated part ("b", "pT"); override with --axis OLD=NEW.
"""
import argparse
import re

import numpy as np
import pandas as pd

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("old_csv")
p.add_argument("new_parquet")
p.add_argument("--axis", action="append", default=[], help="axis name mapping OLD=NEW")
p.add_argument("-o", "--output", default="comparison.csv")
a = p.parse_args()
AXES = dict(m.split("=") for m in a.axis)
STEP = {("PLAIN", "PLAIN"): "plain", ("RESCALED", "RESCALED"): "default"}
LETTER = {"x": "x", "y": "y", "cos": "c", "sin": "s"}
key_re = re.compile(r"^(.*)_(PLAIN|RECENTERED|TWIST|RESCALED)\.(.*)_(PLAIN|RECENTERED|TWIST|RESCALED)\."
                    r"(x|y|cos|sin)(\d)(x|y|cos|sin)(\d)$")

# --- QnAnalysis output -> same layout as qnpy -------------------------------------------------
rows = []
for r in pd.read_csv(a.old_csv).itertuples():
    m = key_re.match(r.key)
    if not m or (m[2], m[4]) not in STEP:
        continue
    comp = f"{LETTER[m[5]]}{m[6]}{LETTER[m[7]]}{m[8]}"
    if m[6] == m[8] == "1":
        comp = LETTER[m[5]] + LETTER[m[7]]
    d = {"q1": m[1], "q2": m[3], "comp": comp, "step": STEP[(m[2], m[4])],
         "old": r.mean, "old_err": r.err_boot, "old_sumw": r.sumw}
    for part in str(r.bins).split(";"):
        ax, lo, _ = part.split(":")
        d[f"{AXES.get(ax, ax.split('_')[-1])}_lo"] = round(float(lo), 6)
    rows.append(d)
old = pd.DataFrame(rows).drop_duplicates()

new = pd.read_parquet(a.new_parquet).drop(columns=["samples", "sumw_s"])
for c in [c for c in new.columns if c.endswith("_lo")]:
    new[c] = new[c].round(6)
new = new.rename(columns={"value": "new", "error": "new_err", "sumw": "new_sumw"})
swap = new.rename(columns={"q1": "q2", "q2": "q1"}).assign(comp=lambda d: d.comp.str[::-1])  # pairs stored reversed
new = pd.concat([new, swap], ignore_index=True)

keys = ["q1", "q2", "comp", "step"] + [c for c in old.columns if c.endswith("_lo")]
m = old.merge(new, on=[k for k in keys if k in new.columns], how="inner")
m = m[(m.old_sumw > 0) | (m.new_sumw > 0)]
print(f"QnAnalysis: {len(old)} bins, matched with qnpy: {len(m)}")

m["diff"] = m.new - m.old
m["rel"] = (m["diff"].abs() / m.old.abs()).replace(np.inf, np.nan)
m["method"] = np.where(m.comp.str.contains("[cs]"), "EP", "SP")
diff_axes = [c for c in m.columns if c.endswith("_lo") and m[c].nunique() > 1 and c != "b_lo"]
m["kind"] = np.where(m[diff_axes].notna().any(axis=1), "differential", "integrated") if diff_axes else "integrated"
for (kind, method, step), g in m.groupby(["kind", "method", "step"]):
    print(f"\n== {method} {kind}, {'PLAIN' if step == 'plain' else 'RESCALED'}: {len(g)} bins, "
          f"{g[['q1', 'q2']].drop_duplicates().shape[0]} correlations")
    print(f"   same sum of weights in the bin: {100 * np.isclose(g.old_sumw, g.new_sumw, rtol=1e-5).mean():.2f} %")
    print(f"   |new - old| : median {g['diff'].abs().median():.2e}, max {g['diff'].abs().max():.2e}")
    print(f"   relative    : median {g.rel.median():.2e}, 99% {g.rel.quantile(0.99):.2e}")
    print(f"   error ratio new/old (bootstrap): median {(g.new_err / g.old_err).median():.3f}")
m.to_csv(a.output, index=False)
print(f"\n-> {a.output}")
