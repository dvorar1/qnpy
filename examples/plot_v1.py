"""Working with the results as DataFrames.   python examples/plot_v1.py out/toy"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

import qnpy

out = sys.argv[1] if len(sys.argv) > 1 else "out/toy"

# 1) results of `qnpy analyze` -- a plain DataFrame
v1 = pd.read_parquet(f"{out}/v1.parquet")          # or pd.read_csv(f"{out}/v1.csv")
print(v1[v1.comp == "x"].pivot_table(index="b", columns="result", values="value").round(4))

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
qnpy.plot(v1.query("result in ['v1_true', 'v1_4sub'] and comp == 'x'"), x="b", ax=ax[0])
qnpy.plot(v1.query("result == 'ratio_4sub_true'"), x="b", ax=ax[1])
ax[1].axhline(1, color="gray", lw=0.8)

# 2) new results directly in Python, from the correlation DataFrame (no new config)
flow = qnpy.Flow(out)
extra = flow.evaluate({"R_in_4sub": "res_4sub(fsd_in, t_proton, fsd_mid, fsd_out)",
                       "v1_4sub": "v1(u_pion, fsd_in, R_in_4sub)",
                       "v1_true": "v1(u_pion, psi_rp)"},
                      comps=["xy"], keep=["pT"], select={"rapidity": (1.4, 2.4), "b": (2, 9)})
qnpy.plot(extra[extra.result.str.startswith("v1")], x="pT", ax=ax[2])

# 3) the raw correlations are a DataFrame too
corr = qnpy.read_correlations(out)
print(corr.query("q1 == 'fsd_in' and q2 == 'psi_rp' and comp == 'xx'")[["b", "value", "error"]])

fig.tight_layout()
fig.savefig(f"{out}/v1.png", dpi=120)
print(f"-> {out}/v1.png")
