"""`Stat`: a binned result with bootstrap errors.

A Stat holds
    value    -- the result in every bin, computed from all events
    samples  -- the same result for each bootstrap sample (shape: n_samples x bins)
    error    -- standard deviation of the samples

Arithmetic (+ - * / ** sqrt) is done sample by sample, so errors of ratios such as
v1 = 2 <uQ> / R are propagated correctly, including correlations.

Axes are matched by name: dividing a Stat with axes (b, pT) by one with axes (b,)
broadcasts over pT.

Raw correlations additionally keep the sums (sum w, sum w*x), so they can be
projected, rebinned or restricted to a range before you combine them:

    c.select(pT=(0, 1.6)).project("b")
"""
from __future__ import annotations

import numpy as np

from .axis import Axis


class Stat:
    def __init__(self, axes, value, samples, sums=None, name=""):
        self.axes: list[Axis] = list(axes)
        self.value = np.asarray(value, dtype=float)
        self.samples = np.asarray(samples, dtype=float)
        self.sums = sums  # (sw, swx, sw_s, swx_s) for raw correlations, else None
        self.name = name

    # -- basic info -------------------------------------------------------------
    @property
    def error(self) -> np.ndarray:
        if self.samples.shape[0] < 2:
            return np.zeros_like(self.value)
        import warnings
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)  # empty bins -> NaN error
            return np.nanstd(self.samples, axis=0, ddof=1)

    @property
    def axis_names(self):
        return [a.name for a in self.axes]

    def axis(self, name) -> Axis:
        return self.axes[self.axis_names.index(name)]

    @property
    def x(self):
        """Bin centers of a 1D result."""
        self._need_1d()
        return self.axes[0].centers

    def __repr__(self):
        shape = " x ".join(f"{a.name}[{a.nbins}]" for a in self.axes) or "scalar"
        return f"Stat({self.name or '?'}: {shape}, {self.samples.shape[0]} samples)"

    def table(self, fmt="{:.5f}") -> str:
        """Readable table: bin ranges, value, error."""
        lines = ["  ".join(f"{a.name:>14s}" for a in self.axes) + f"  {'value':>12s}  {'error':>12s}"]
        for idx in np.ndindex(*self.value.shape):
            rng = "  ".join(f"[{a.edges[i]:5.3g},{a.edges[i + 1]:5.3g})".rjust(14) for a, i in zip(self.axes, idx))
            lines.append(f"{rng}  {fmt.format(self.value[idx]):>12s}  {fmt.format(self.error[idx]):>12s}")
        return "\n".join(lines)

    # -- sums based operations (raw correlations only) ----------------------------
    @classmethod
    def from_sums(cls, axes, sw, swx, sw_s, swx_s, name=""):
        with np.errstate(invalid="ignore", divide="ignore"):
            value = np.where(sw != 0, swx / sw, np.nan)
            samples = np.where(sw_s != 0, swx_s / sw_s, np.nan)
        return cls(axes, value, samples, (sw, swx, sw_s, swx_s), name)

    def _need_sums(self, what):
        if self.sums is None:
            raise ValueError(f"{what}() works only on raw correlations -- do it before dividing/multiplying, "
                             f"e.g. ana.corr(..., keep=[...], select={{...}})")

    def project(self, *keep) -> "Stat":
        """Sum over all axes not in `keep` (weighted average of the correlation)."""
        self._need_sums("project")
        for k in keep:
            if k not in self.axis_names:
                raise KeyError(f"no axis '{k}' in {self.axis_names}")
        drop = tuple(i for i, a in enumerate(self.axes) if a.name not in keep)
        sw, swx, sw_s, swx_s = self.sums
        sw, swx = sw.sum(axis=drop), swx.sum(axis=drop)
        sw_s, swx_s = sw_s.sum(axis=tuple(d + 1 for d in drop)), swx_s.sum(axis=tuple(d + 1 for d in drop))
        axes = [a for a in self.axes if a.name in keep]
        out = Stat.from_sums(axes, sw, swx, sw_s, swx_s, self.name)
        order = [out.axis_names.index(k) for k in keep]  # put axes in the order asked
        return out.transpose(order) if order != sorted(order) else out

    def transpose(self, order):
        axes = [self.axes[i] for i in order]
        sums = None
        if self.sums is not None:
            sw, swx, sw_s, swx_s = self.sums
            so = [0] + [i + 1 for i in order]
            sums = (sw.transpose(order), swx.transpose(order), sw_s.transpose(so), swx_s.transpose(so))
        return Stat(axes, self.value.transpose(order), self.samples.transpose([0] + [i + 1 for i in order]),
                    sums, self.name)

    def select(self, **ranges) -> "Stat":
        """Keep only bins inside the given range: c.select(pT=(0, 1.6), rapidity=(1.4, 2.4))."""
        out = self
        for name, (lo, hi) in ranges.items():
            if name not in out.axis_names:
                continue  # allow generic selections, ignore axes the result does not have
            i = out.axis_names.index(name)
            ax = out.axes[i]
            tol = 1e-9 * max(1.0, np.abs(ax.edges).max())
            keep = np.where((ax.edges[:-1] >= lo - tol) & (ax.edges[1:] <= hi + tol))[0]
            if len(keep) == 0:
                raise ValueError(f"no bins of axis {ax!r} inside [{lo}, {hi}]")
            new_ax = Axis(name, ax.edges[keep[0]:keep[-1] + 2])
            out = out._take(i, keep, new_ax)
        return out

    def rebin(self, name, edges) -> "Stat":
        """Merge bins of axis `name`; new edges must be a subset of the old ones."""
        self._need_sums("rebin")
        i = self.axis_names.index(name)
        old = self.axes[i].edges
        edges = np.asarray(edges, dtype=float)
        pos = [int(np.argmin(np.abs(old - e))) for e in edges]
        if not np.allclose(old[pos], edges):
            raise ValueError(f"new edges {edges} are not a subset of {old}")
        sw, swx, sw_s, swx_s = self.sums

        def merge(a, ax):
            return np.stack([a.take(range(pos[j], pos[j + 1]), axis=ax).sum(axis=ax) for j in range(len(pos) - 1)],
                            axis=ax)
        axes = list(self.axes)
        axes[i] = Axis(name, edges)
        return Stat.from_sums(axes, merge(sw, i), merge(swx, i), merge(sw_s, i + 1), merge(swx_s, i + 1), self.name)

    def _take(self, i, idx, new_axis):
        axes = list(self.axes)
        axes[i] = new_axis
        sums = None
        if self.sums is not None:
            sw, swx, sw_s, swx_s = self.sums
            sums = (sw.take(idx, i), swx.take(idx, i), sw_s.take(idx, i + 1), swx_s.take(idx, i + 1))
        return Stat(axes, self.value.take(idx, i), self.samples.take(idx, i + 1), sums, self.name)

    # -- arithmetic -------------------------------------------------------------
    def _binary(self, other, op, name):
        if isinstance(other, Stat):
            axes, a_v, a_s, b_v, b_s = _align(self, other)
        else:
            axes, a_v, a_s, b_v, b_s = self.axes, self.value, self.samples, other, other
        with np.errstate(invalid="ignore", divide="ignore"):
            return Stat(axes, op(a_v, b_v), op(a_s, b_s), None, name)

    def _rbinary(self, other, op, name):
        with np.errstate(invalid="ignore", divide="ignore"):
            return Stat(self.axes, op(other, self.value), op(other, self.samples), None, name)

    def __add__(self, o): return self._binary(o, np.add, f"({self.name}+{_nm(o)})")
    def __radd__(self, o): return self._rbinary(o, np.add, self.name)
    def __sub__(self, o): return self._binary(o, np.subtract, f"({self.name}-{_nm(o)})")
    def __rsub__(self, o): return self._rbinary(o, np.subtract, self.name)
    def __mul__(self, o): return self._binary(o, np.multiply, f"{self.name}*{_nm(o)}")
    def __rmul__(self, o): return self._rbinary(o, np.multiply, f"{_nm(o)}*{self.name}")
    def __truediv__(self, o): return self._binary(o, np.divide, f"{self.name}/{_nm(o)}")
    def __rtruediv__(self, o): return self._rbinary(o, np.divide, f"{_nm(o)}/{self.name}")
    def __pow__(self, p): return self._binary(p, np.power, f"{self.name}^{p}")
    def __neg__(self): return Stat(self.axes, -self.value, -self.samples, None, f"-{self.name}")

    def sqrt(self):
        """sqrt keeping the sign: sign(x)*sqrt(|x|) (resolution with a negative correlation stays visible)."""
        f = lambda a: np.sign(a) * np.sqrt(np.abs(a))  # noqa: E731
        return Stat(self.axes, f(self.value), f(self.samples), None, f"sqrt({self.name})")

    def abs(self):
        return Stat(self.axes, np.abs(self.value), np.abs(self.samples), None, f"|{self.name}|")

    def rename(self, name):
        self.name = name
        return self

    # -- output -------------------------------------------------------------------
    def _need_1d(self):
        if len(self.axes) != 1:
            raise ValueError(f"needs a 1D result, this one has axes {self.axis_names}; use project()/select() "
                             f"on the correlations or .slice(axis=bin)")

    def slice(self, **bins) -> "Stat":
        """Fix an axis to one bin index: s.slice(b=2) -> drops axis b."""
        out = self
        for name, ib in bins.items():
            i = out.axis_names.index(name)
            axes = [a for j, a in enumerate(out.axes) if j != i]
            out = Stat(axes, out.value.take(ib, i), out.samples.take(ib, i + 1), None, out.name)
        return out

    def plot(self, ax=None, label=None, **kw):
        import matplotlib.pyplot as plt
        self._need_1d()
        ax = ax or plt.gca()
        a = self.axes[0]
        kw.setdefault("fmt", "o")
        kw.setdefault("capsize", 2)
        ax.errorbar(a.centers, self.value, yerr=self.error, xerr=np.diff(a.edges) / 2,
                    label=label or self.name, **kw)
        ax.set_xlabel(a.name)
        return ax

    def to_root_hist(self, name=None, title=None):
        """uproot-writable TH1D (values with errors). Only 1D."""
        import uproot
        self._need_1d()
        a = self.axes[0]
        val = np.nan_to_num(self.value)
        err2 = np.nan_to_num(self.error) ** 2
        data = np.concatenate([[0], val, [0]])
        sumw2 = np.concatenate([[0], err2, [0]])
        xaxis = uproot.writing.identify.to_TAxis("xaxis", a.name, a.nbins, a.edges[0], a.edges[-1],
                                                 fXbins=a.edges.astype(np.float64))
        return uproot.writing.identify.to_TH1x(name or self.name, title or self.name, data, a.nbins,
                                              float(val.sum()), float(err2.sum()), 0.0, 0.0, sumw2, xaxis)

    def to_dict(self):
        return {"name": self.name, "axes": [a.to_dict() for a in self.axes],
                "value": self.value.tolist(), "error": self.error.tolist()}


    # -- DataFrame ----------------------------------------------------------------------
    def to_df(self, samples=True, **labels):
        """One row per bin: label columns, for every axis <ax>, <ax>_lo, <ax>_hi, then value, error.

        samples=True adds the bootstrap values (column "samples", an array per row) so the
        DataFrame can be turned back into a Stat with errors (Stat.from_df).
        Raw correlations also get "sumw" and "sumw_s" (needed to integrate over bins).
        """
        import pandas as pd
        rows = {k: [] for k in labels}
        cols = {}
        grids = np.meshgrid(*[np.arange(a.nbins) for a in self.axes], indexing="ij") if self.axes else []
        flat_idx = [g.ravel() for g in grids]
        n = int(np.prod(self.value.shape)) if self.axes else 1
        for k, v in labels.items():
            rows[k] = [v] * n
        for a, idx in zip(self.axes, flat_idx):
            cols[a.name] = a.centers[idx]
            cols[f"{a.name}_lo"] = a.edges[idx]
            cols[f"{a.name}_hi"] = a.edges[idx + 1]
        cols["value"] = self.value.ravel()
        cols["error"] = self.error.ravel()
        if self.sums is not None:
            cols["sumw"] = self.sums[0].ravel()
        df = pd.DataFrame({**rows, **cols})
        if samples:
            s = self.samples.reshape(self.samples.shape[0], -1).T
            df["samples"] = list(s)
            if self.sums is not None:
                df["sumw_s"] = list(self.sums[2].reshape(self.samples.shape[0], -1).T)
        return df

    @classmethod
    def from_df(cls, df, name=""):
        """Inverse of to_df (rows of one result). Axes = columns <ax>_lo / <ax>_hi that are filled."""
        axes, index = [], []
        for col in df.columns:
            if not col.endswith("_lo"):
                continue
            ax = col[:-3]
            if f"{ax}_hi" not in df.columns or df[col].isna().all():
                continue
            lo = np.unique(df[col].to_numpy(float))
            edges = np.append(lo, df[f"{ax}_hi"].to_numpy(float).max())
            axes.append(Axis(ax, edges))
            index.append(np.searchsorted(edges, df[col].to_numpy(float)))
        shape = tuple(a.nbins for a in axes)
        flat = np.ravel_multi_index(index, shape) if axes else np.zeros(len(df), dtype=int)
        size = int(np.prod(shape)) if axes else 1
        if len(df) != size or len(np.unique(flat)) != size:
            raise ValueError(f"rows do not form a full grid over {[a.name for a in axes]} "
                             f"({len(df)} rows, {size} bins) -- filter one result/comp/step first")
        value = np.full(size, np.nan)
        value[flat] = df["value"].to_numpy(float)
        ns = len(df["samples"].iloc[0])
        samples = np.full((ns, size), np.nan)
        samples[:, flat] = np.stack(df["samples"].to_numpy()).T
        sums = None
        if "sumw" in df.columns and "sumw_s" in df.columns:
            sw = np.zeros(size)
            sw[flat] = df["sumw"].to_numpy(float)
            sw_s = np.zeros((ns, size))
            sw_s[:, flat] = np.stack(df["sumw_s"].to_numpy()).T
            swx = np.nan_to_num(value * sw)
            swx_s = np.nan_to_num(samples * sw_s)
            sums = (sw.reshape(shape), swx.reshape(shape), sw_s.reshape((ns,) + shape), swx_s.reshape((ns,) + shape))
        return cls(axes, value.reshape(shape), samples.reshape((ns,) + shape), sums, name)


def _nm(o):
    return o.name if isinstance(o, Stat) else f"{o:g}" if isinstance(o, (int, float)) else "?"


def _align(a: Stat, b: Stat):
    """Bring two Stats to common axes (union, by name), inserting size-1 dims for broadcasting."""
    axes = list(a.axes)
    for ax in b.axes:
        if ax.name in [x.name for x in axes]:
            mine = axes[[x.name for x in axes].index(ax.name)]
            if not mine.same_as(ax):
                raise ValueError(f"axis '{ax.name}' has different binning: {mine!r} vs {ax!r}")
        else:
            axes.append(ax)
    names = [x.name for x in axes]

    def expand(s: Stat):
        order = [s.axis_names.index(n) for n in names if n in s.axis_names]
        v = s.value.transpose(order)
        sm = s.samples.transpose([0] + [o + 1 for o in order])
        shape = [axes[i].nbins if names[i] in s.axis_names else 1 for i in range(len(names))]
        return v.reshape(shape), sm.reshape([sm.shape[0]] + shape)

    av, as_ = expand(a)
    bv, bs = expand(b)
    return axes, av, as_, bv, bs
