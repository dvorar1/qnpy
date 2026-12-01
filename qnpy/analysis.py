"""Flow analysis on the correlation DataFrame -> DataFrame of results (R, v1, v2, ratios ...).

Analysis config (examples/analysis.yaml):

    correlations: out/fsd_mc/correlations.parquet
    output: out/fsd_mc/v1                 # -> v1.parquet + v1.csv
    method: sp                            # sp (scalar product, default) or ep (event plane)
    comps: [x, y, xy]                     # xy = (x + y) / 2
    keep: [b]                             # axes of the results, the others are integrated
    select: {pT: [0, 1.6], rapidity: [1.4, 2.4]}
    results:
      R_in_4sub: res_4sub(fsd_in, t_proton, fsd_mid, fsd_out)
      v1_true:   v1(u_pion, psi_rp)
      v1_4sub:   v1(u_pion, fsd_in, R_in_4sub)
      ratio:     v1_4sub / v1_true
      v2_true:   v2_rp(u_pion, psi_rp)
      v2_4sub:   v2(u_pion, fsd_in, fsd_out, R_in_4sub, R_out_4sub)
      v1_y:      {expr: "v1(u_pion, psi_rp)", keep: [rapidity], select: {pT: [0, 1.6]}, method: ep}

Functions (1st harmonic planes; component x or y given by `comps`):
    corr(a, b, ...)         <Q_a Q_b ...>   (optional comp="x2x1x1" for explicit components)
    res_mc(a, psi)          R_a = 2 <Q_a Q_psi>
    res_3sub(a, b, c)       R_a = sqrt(2 <ab><ac>/<bc>)          (only |R|, the sign is lost)
    res_4sub(a, t, b, c)    R_a = 2 <a t> / R_t{3sub(t, b, c)}
    v1(u, a, R)             2 <u Q_a> / R                        (R omitted: a is the reaction plane)
    v2(u, a, b, Ra, Rb)     v2 from two 1st-harmonic planes (mixed harmonic):
                              x:  ( 4<x2 Xa Xb>/(Ra^x Rb^x) - 4<x2 Ya Yb>/(Ra^y Rb^y) ) / 2
                              y:  ( 4<y2 Xa Yb>/(Ra^x Rb^y) + 4<y2 Ya Xb>/(Ra^y Rb^x) ) / 2
                            (Ra, Rb omitted: a, b are the reaction plane)
    v2_part(u, a, b, Ra, Rb, "xyy")   one of the four terms: xxx, xyy, yxy, yyx
    v2_rp(u, psi)           2 <u_2 Q_2,psi>   (2nd harmonic of the reaction plane)
plus + - * / **, sqrt(), abs() and names of earlier results.

Method ep: Q-vectors of reference planes are taken as Q/|Q| (cos, sin), u stays Q/sum w.
For ep the 3-sub formula is the usual approximation (no chi correction), as in QnAnalysis.
"""
from __future__ import annotations

import os
import re

import pandas as pd
import yaml

from .correlate import format_comp, parse_comp, read_correlations
from .stat import Stat


class Flow:
    """Access to correlations as Stat objects with bootstrap samples.

        f = Flow("out/fsd_mc/correlations.parquet")
        f.corr("u_pion", "psi_rp", comp="xx")                    # Stat: b x pT x rapidity
        ctx = f.context(comp="x", keep=["b"], select={"pT": (0, 1.6)})
        ctx.v1("u_pion", "fsd_in", ctx.res_4sub("fsd_in", "t_proton", "fsd_mid", "fsd_out"))
        f.evaluate({"v1_true": "v1(u_pion, psi_rp)"}, keep=["b"])     # -> DataFrame
    """

    def __init__(self, correlations, step="default"):
        self.df = correlations if isinstance(correlations, pd.DataFrame) else read_correlations(correlations)
        self.step = step
        self.qcols = sorted([c for c in self.df.columns if re.fullmatch(r"q\d+", c)], key=lambda c: int(c[1:]))
        self.df[self.qcols] = self.df[self.qcols].fillna("")
        self._groups = {(tuple(q for q in k[:-2] if q), k[-2], k[-1]): g
                        for k, g in self.df.groupby(self.qcols + ["comp", "step"], sort=False)}
        self.qvectors = sorted(set().union(*[set(self.df[c]) for c in self.qcols]) - {""})
        self._cache = {}

    def corr(self, *names, comp="xx", step=None) -> Stat:
        step = step or self.step
        comp = format_comp(parse_comp(comp))
        key = (tuple(names), comp, step)
        if key not in self._cache:
            g = self._groups.get(key)
            if g is None and len(names) == 2:  # stored the other way round
                g = self._groups.get((tuple(names[::-1]), format_comp(parse_comp(comp)[::-1]), step))
            if g is None:
                have = sorted({(" ".join(k[0]), k[1]) for k in self._groups if set(k[0]) == set(names)})
                raise KeyError(f"no correlation <{' '.join(names)}> comp {comp} step {step}. "
                               f"Stored for these Q-vectors: {have or 'none'}; steps: {sorted(set(self.df['step']))}")
            self._cache[key] = Stat.from_df(g, name=f"<{','.join(names)}>.{comp}")
        return self._cache[key]

    def context(self, comp="x", keep=None, select=None, step=None, method="sp") -> "Context":
        return Context(self, comp, keep, select, step, method)

    def evaluate(self, results: dict, comps=("x", "y", "xy"), keep=None, select=None, step=None, method="sp",
                 samples=True) -> pd.DataFrame:
        """Evaluate named result expressions -> long DataFrame (result, comp, axes..., value, error)."""
        stats = self.evaluate_stats(results, comps, keep, select, step, method)
        frames = [s.to_df(samples=samples, result=name, comp=c)
                  for name, per_comp in stats.items() for c, s in per_comp.items() if c in comps]
        df = pd.concat(frames, ignore_index=True)
        first = ["result", "comp"]
        tail = [c for c in ("value", "error", "samples") if c in df.columns]
        return df[first + [c for c in df.columns if c not in first + tail] + tail]

    def evaluate_stats(self, results: dict, comps=("x", "y", "xy"), keep=None, select=None, step=None,
                       method="sp"):
        base = [c for c in ("x", "y") if c in comps or "xy" in comps]
        out: dict[str, dict[str, Stat]] = {}
        for name, spec in results.items():
            if isinstance(spec, str):
                spec = {"expr": spec}
            spec = dict(spec)
            sel = spec.get("select", select)
            sel = {k: tuple(v) for k, v in sel.items()} if sel else None
            out[name] = {}
            for c in base:
                ctx = self.context(c, spec.get("keep", keep), sel, spec.get("step", step), spec.get("method", method))
                earlier = {}
                for n, r in out.items():
                    if c in r:
                        earlier[n] = r[c]
                        earlier[n].comps = r  # the other component, needed by v2
                try:
                    st = eval(str(spec["expr"]), {"__builtins__": {}}, ctx.namespace(earlier))  # noqa: S307
                except Exception as err:
                    raise RuntimeError(f"result '{name}' ({spec['expr']}), comp {c}: {err}") from err
                out[name][c] = st.rename(name)
            if "xy" in comps:
                out[name]["xy"] = ((out[name]["x"] + out[name]["y"]) * 0.5).rename(name)
        return out


class Context:
    """Fixed component, axes to keep, selection and method; used to evaluate result expressions."""

    def __init__(self, flow: Flow, comp, keep, select, step, method="sp"):
        if method not in ("sp", "ep"):
            raise ValueError("method must be 'sp' or 'ep'")
        self.flow, self.comp, self.keep, self.select, self.step, self.method = flow, comp, keep, select, step, method

    def _ref(self, c):  # component letter of a reference plane
        return {"x": "c", "y": "s"}[c] if self.method == "ep" else c

    def corr(self, *names, comp=None) -> Stat:
        """<Q_a Q_b ...>: by default all as reference planes in the current component."""
        comp = comp or self._ref(self.comp) * len(names)
        c = self.flow.corr(*names, comp=comp, step=self.step)
        if self.select:
            c = c.select(**self.select)
        if self.keep is not None:
            c = c.project(*[k for k in self.keep if k in c.axis_names])
        return c

    def res_mc(self, a, psi) -> Stat:
        return 2 * self.corr(a, psi)

    def res_3sub(self, a, b, c) -> Stat:
        return (2 * self.corr(a, b) * self.corr(a, c) / self.corr(b, c)).sqrt()

    def res_4sub(self, a, t, b, c) -> Stat:
        return 2 * self.corr(a, t) / self.res_3sub(t, b, c)

    def v1(self, u, a, R=None) -> Stat:
        out = 2 * self.corr(u, a, comp=self.comp + self._ref(self.comp))
        return out if R is None else out / R

    # -- v2 -----------------------------------------------------------------------------
    @staticmethod
    def _R(R, c):
        if R is None:
            return 1.0
        comps = getattr(R, "comps", None)
        return comps[c] if comps and c in comps else R

    def v2_part(self, u, a, b, Ra=None, Rb=None, part="xxx") -> Stat:
        """One term of the mixed-harmonic v2: part = u-comp + a-comp + b-comp, e.g. "xyy"."""
        sign = {"xxx": 4, "xyy": -4, "yxy": 4, "yyx": 4}[part]
        cu, ca, cb = part
        comp = f"{cu}2{self._ref(ca)}1{self._ref(cb)}1"
        return sign * self.corr(u, a, b, comp=comp) / (self._R(Ra, ca) * self._R(Rb, cb))

    def v2(self, u, a, b, Ra=None, Rb=None) -> Stat:
        parts = ("xxx", "xyy") if self.comp == "x" else ("yxy", "yyx")
        return (self.v2_part(u, a, b, Ra, Rb, parts[0]) + self.v2_part(u, a, b, Ra, Rb, parts[1])) * 0.5

    def v2_rp(self, u, psi) -> Stat:
        return 2 * self.corr(u, psi, comp=f"{self.comp}2{self.comp}2")

    def namespace(self, earlier: dict):
        ctx = self

        class NS(dict):
            def __missing__(self, key):
                if key in ctx.flow.qvectors:
                    return key
                raise NameError(f"unknown name '{key}' (Q-vectors: {ctx.flow.qvectors}, "
                                f"earlier results: {list(earlier)})")
        return NS({"corr": self.corr, "res_mc": self.res_mc, "res_3sub": self.res_3sub,
                   "res_4sub": self.res_4sub, "v1": self.v1, "v2": self.v2, "v2_part": self.v2_part,
                   "v2_rp": self.v2_rp, "sqrt": lambda s: s.sqrt(), "abs": lambda s: s.abs(), **earlier})


def analyze(cfg, correlations=None, output=None, log=print) -> pd.DataFrame:
    """Run an analysis config (path or dict). Writes <output>.parquet and <output>.csv.

    correlations / output override the values in the config (paths relative to the current directory).
    """
    if not isinstance(cfg, dict):
        with open(cfg) as fh:
            cfg = yaml.safe_load(fh)
    cfg = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    flow = Flow(correlations if correlations is not None else cfg["correlations"], step=cfg.get("step", "default"))
    comps = cfg.get("comps", ["x", "y", "xy"])
    df = flow.evaluate(cfg["results"], comps=comps, keep=cfg.get("keep"), select=cfg.get("select"),
                       method=cfg.get("method", "sp"))
    out = output or cfg.get("output")
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        df.to_parquet(out + ".parquet")
        df.drop(columns=["samples"]).to_csv(out + ".csv", index=False)
        log(f"{df['result'].nunique()} results x {len(comps)} comps -> {out}.parquet, {out}.csv")
    return df


def to_stat(df: pd.DataFrame, result: str, comp: str = "x") -> Stat:
    """Get one result back from the results DataFrame as a Stat (keeps bootstrap samples)."""
    sub = df[(df["result"] == result) & (df["comp"] == comp)]
    return Stat.from_df(sub, name=result)


def plot(df: pd.DataFrame, x: str, ax=None, **kw):
    """Plot every (result, comp) in the DataFrame against axis column x."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    for (res, comp), g in df.groupby(["result", "comp"], sort=False):
        g = g.sort_values(x)
        ax.errorbar(g[x], g["value"], yerr=g["error"], xerr=(g[f"{x}_hi"] - g[f"{x}_lo"]) / 2,
                    fmt="o", capsize=2, label=f"{res} ({comp})", **kw)
    ax.set_xlabel(x)
    ax.legend()
    return ax

