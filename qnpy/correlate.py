"""Correlations <Q1 Q2 ...> of stored Q-vectors -> pandas DataFrame.

Config:

    correlations:
      bins: {b: [0, 2, 4, 6, 8, 10]}       # event classes
      samples: 50                           # bootstrap samples
      steps: [plain, default]               # optional, default [default] (= last correction step of each Q)
      weights: ones                         # optional, default multiplicity (see below)

      # pairs <A B>, components given by the method(s)
      pairs: [[u_*, [R_psi, "Q_*_MC"]], ["Q_*", "Q_*"]]   # optional, default: all pairs
      methods: [sp, ep]                     # optional, default [sp]
      # comps: [xx, yy]                     # optional: explicit components instead of methods

      # any number of Q-vectors with explicit components and harmonics (e.g. v2)
      combos:
        - q: [u_pion, fsd_in, fsd_out]
          comps: [x2x1x1, x2y1y1, y2x1y1, y2y1x1]
        - q: [u_pion, psi_rp]
          comps: [x2x2, y2y2]

Components: one token per Q-vector, letter + harmonic (default 1):
    x, y  -- Q / sum w            (scalar product, SP)
    c, s  -- Q / |Q| = cos, sin   (event plane, EP)
so "xx" = x1x1, "x2x1x1" = <u_x(2) Q_x(1) Q_x(1)>.
For a pair, method sp gives xx yy xy yx; method ep gives cc ss cs sc, or xc ys xs yc when the
first Q-vector is differential (u stays normalized by its multiplicity, Q -> cos/sin).

Errors: Poisson bootstrap -- each event gets a weight k ~ Poisson(1) in every sample, the same
for all correlations, so errors of ratios are correct.

Weights (weights:):
    multiplicity (default) -- correlations with an observable (u) are weighted by the sum of weights
                              of u in the bin; others by 1 per event. Observables = Q-vectors with
                              differential axes, or as listed in `observables: [u_*]`
    ones                   -- every event counts once
    sumw                   -- product of the sums of weights of all Q-vectors in the correlation
                              (= QnAnalysis with "weight: sumw" in the task arguments; note that
                              "weights-type: reference" there does NOT switch this off)

DataFrame columns:
    q1, q2[, q3 ...], comp, step, <axis>, <axis>_lo, <axis>_hi, value, error, sumw, samples, sumw_s
"""
from __future__ import annotations

import fnmatch
import itertools
import os
import re

import numpy as np
import pandas as pd

from .axis import make_axis
from .stat import Stat
from .store import QnData

METHOD_COMPS = {
    "sp": {"ref": ("xx", "yy", "xy", "yx"), "obs": ("xx", "yy", "xy", "yx")},
    "ep": {"ref": ("cc", "ss", "cs", "sc"), "obs": ("xc", "ys", "xs", "yc")},
}
_TOKEN = re.compile(r"([xycs])(\d*)")


def parse_comp(comp: str) -> list[tuple[str, int]]:
    """'x2x1x1' -> [('x', 2), ('x', 1), ('x', 1)];  'xy' -> [('x', 1), ('y', 1)]."""
    tokens = _TOKEN.findall(comp)
    if "".join(c + h for c, h in tokens) != comp or not tokens:
        raise ValueError(f"bad component '{comp}' (use letters x y c s with optional harmonic, e.g. x2x1x1)")
    return [(c, int(h) if h else 1) for c, h in tokens]


def format_comp(tokens) -> str:
    if all(h == 1 for _, h in tokens):
        return "".join(c for c, _ in tokens)
    return "".join(f"{c}{h}" for c, h in tokens)


class Correlator:
    def __init__(self, data: QnData, bins: dict | None = None, samples: int = 50, seed: int = 42,
                 weights: str = "multiplicity", observables=None):
        if weights not in ("multiplicity", "ones", "sumw"):
            raise ValueError("correlations.weights must be 'multiplicity', 'ones' or 'sumw'")
        self.weights = weights
        self.data = data
        # observables (u): weighted by their multiplicity; default = Q-vectors with differential axes
        if observables is None:
            self.observables = {n for n, q in data.qvectors.items() if q["axes"]}
        else:
            self.observables = set(self._match(list(observables)))
        self.axes = [make_axis(n, e) for n, e in (bins or {}).items()]
        self.n_samples = int(samples)
        rng = np.random.default_rng(seed)
        self.boot = rng.poisson(1.0, size=(data.n_events, self.n_samples)).astype(np.float32)
        n = data.n_events
        idx, ok = np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool)
        for ax in self.axes:
            i = ax.index(data.event(ax.name))
            ok &= i >= 0
            idx = idx * ax.nbins + np.maximum(i, 0)
        idx[~ok] = -1
        self.event_bin = idx

    def _component(self, name, letter, harmonic, step):
        # a requested step applies only to Q-vectors that are corrected at all (not to u or psi)
        if step == "default" or self.data.qvectors[name]["corrections"] == "plain":
            step = None if step == "default" else "plain"
        if harmonic not in self.data.qvectors[name]["harmonics"]:
            raise ValueError(f"'{name}': harmonic {harmonic} not stored (add harmonics: [..., {harmonic}])")
        q = self.data.q(name, step, harmonic)
        if letter in "xy":
            return q.comp(letter), q
        mag = np.hypot(q.x, q.y)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (q.x if letter == "c" else q.y) / mag, q

    def correlate(self, names, comp, step="default") -> Stat:
        tokens = parse_comp(comp)
        if len(tokens) != len(names):
            raise ValueError(f"component '{comp}' has {len(tokens)} parts for {len(names)} Q-vectors")
        parts = [self._component(n, c, h, step) for n, (c, h) in zip(names, tokens)]
        qs = [q for _, q in parts]
        diff = [q for q in qs if q.x.shape[1] > 1]
        if len(diff) > 1:
            raise ValueError(f"at most one differential Q-vector per correlation: {[q.name for q in diff]}")
        nd = max(q.x.shape[1] for q in qs)
        prod = np.ones((self.data.n_events, nd))
        for v, _ in parts:
            prod = prod * v
        valid = ~np.isnan(prod)
        w = np.ones((self.data.n_events, nd))
        if self.weights == "sumw":  # product of sum of weights of all Q-vectors (QnAnalysis "weight: sumw")
            for q in qs:
                w = w * q.W.astype(float)
        elif self.weights == "multiplicity":  # sum of weights of the observable(s), e.g. number of pions
            for q in qs:
                if q.name in self.observables:
                    w = w * q.W.astype(float)
        # "ones": every event (with a non-empty bin) counts once
        w = np.where(valid, w, 0.0)
        wx = np.where(valid, w * prod, 0.0)

        n_eb = int(np.prod([a.nbins for a in self.axes])) if self.axes else 1
        S = self.n_samples
        sw, swx = np.zeros((n_eb, nd)), np.zeros((n_eb, nd))
        sw_s, swx_s = np.zeros((S, n_eb, nd)), np.zeros((S, n_eb, nd))
        for k in range(n_eb):
            sel = self.event_bin == k
            if not sel.any():
                continue
            K = self.boot[sel].astype(float)
            sw[k], swx[k] = w[sel].sum(0), wx[sel].sum(0)
            sw_s[:, k], swx_s[:, k] = K.T @ w[sel], K.T @ wx[sel]
        axes = list(self.axes) + (list(diff[0].axes) if diff else [])
        shape = [a.nbins for a in axes]
        return Stat.from_sums(axes, sw.reshape(shape), swx.reshape(shape),
                              sw_s.reshape([S] + shape), swx_s.reshape([S] + shape),
                              name=f"<{'.'.join(names)}>.{comp}")

    # -- which correlations ---------------------------------------------------------------
    def _match(self, spec):
        specs = spec if isinstance(spec, list) else [spec]
        return [n for n in self.data.qvectors if any(fnmatch.fnmatchcase(n, s) for s in specs)]

    def _ndiff(self, n):
        return len(self.data.qvectors[n]["axes"])

    def pairs(self, rules=None):
        """Pairs of Q-vector names. rules: None = all pairs, or a list of [A, B] (name, glob or list)."""
        names = list(self.data.qvectors)
        if rules is None:
            cand = list(itertools.combinations(names, 2))
        else:
            cand = [(a, b) for ra, rb in rules for a in self._match(ra) for b in self._match(rb)]
        out, seen = [], set()
        for a, b in cand:
            if a == b or (self._ndiff(a) and self._ndiff(b)) or frozenset((a, b)) in seen:
                continue
            seen.add(frozenset((a, b)))
            out.append((b, a) if self._ndiff(b) and not self._ndiff(a) else (a, b))  # differential first: <u Q>
        return out

    def combos(self, spec):
        """Tuples of names for one `combos:` entry (each position: name, glob or list)."""
        out = []
        for names in itertools.product(*[self._match(p) for p in spec]):
            literal = [p for p in spec if isinstance(p, str) and not any(ch in p for ch in "*?[")]
            if len(set(names)) < len(names) and len(literal) < len(spec):
                continue  # repeated Q-vector only when written out explicitly
            if sum(bool(self._ndiff(n)) for n in names) > 1:
                continue
            out.append(names)
        return out

    def run(self, cfg: dict, log=print) -> pd.DataFrame:
        steps = tuple(cfg.get("steps", ["default"]))
        jobs = []  # (names, comps)
        if cfg.get("pairs", None) is not False:
            explicit = cfg.get("comps")
            methods = cfg.get("methods", ["sp"])
            for a, b in self.pairs(cfg.get("pairs")):
                if b in self.observables and a not in self.observables:
                    a, b = b, a  # observable first: <u Q>
                if explicit:
                    comps = list(explicit)
                else:
                    kind = "obs" if (self._ndiff(a) or a in self.observables) else "ref"
                    comps = [c for m in methods for c in METHOD_COMPS[m][kind]]
                jobs.append(((a, b), comps))
        for entry in cfg.get("combos") or []:
            for names in self.combos(entry["q"]):
                jobs.append((names, list(entry["comps"])))

        frames = []
        for names, comps in jobs:
            for step in steps:
                for comp in comps:
                    st = self.correlate(names, comp, step)
                    labels = {f"q{i + 1}": n for i, n in enumerate(names)}
                    frames.append(st.to_df(**labels, comp=format_comp(parse_comp(comp)), step=step))
            log(f"  <{' '.join(names)}>  {', '.join(comps)}")
        df = pd.concat(frames, ignore_index=True)
        qcols = sorted([c for c in df.columns if re.fullmatch(r"q\d+", c)], key=lambda c: int(c[1:]))
        df[qcols] = df[qcols].fillna("")
        for col in ("samples", "sumw_s"):  # bootstrap arrays as float32: half the size
            df[col] = [np.asarray(v, dtype=np.float32) for v in df[col]]
        first = qcols + ["comp", "step"]
        tail = ["value", "error", "sumw", "samples", "sumw_s"]
        return df[first + [c for c in df.columns if c not in first + tail] + tail]


def correlate(cfg: dict, qdirs, out_path: str, log=print) -> pd.DataFrame:
    """Compute the correlations defined by the `correlations:` block and save them (parquet)."""
    c = cfg.get("correlations") or {}
    data = QnData(qdirs, cfg.get("correction-bins"))
    log(f"correlating {data}")
    cor = Correlator(data, c.get("bins"), c.get("samples", 50), c.get("seed", 42), c.get("weights", "multiplicity"),
                     c.get("observables"))
    df = cor.run(c, log=log)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    df.to_parquet(out_path)
    log(f"{len(df)} rows -> {out_path}")
    return df


def read_correlations(path) -> pd.DataFrame:
    if os.path.isdir(path):
        path = os.path.join(path, "correlations.parquet")
    return pd.read_parquet(path)
