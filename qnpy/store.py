"""Storage of per-event Q-vectors and their corrections.

Output directory layout:
    meta.json              description of Q-vectors, axes, event variables, config used
    chunks/chunk_00000.npz arrays "ev/<var>", "q/<name>/W", "q/<name>/x1", "q/<name>/y1", ...

Q-vectors are stored as raw sums. Normalization and corrections (recentering,
twist and rescaling) are done when loading -- so you can change correction binning
without re-reading the AnalysisTree files.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import numpy as np

from .axis import Axis, make_axis
from .qvectors import STEPS


class Writer:
    """Collects Q-vectors of many input chunks and writes them in few large files
    (one per `flush_events` events) -- many small files are slow on parallel file systems."""

    def __init__(self, out_dir: str, meta: dict, flush_events: int = 2_000_000):
        self.dir = out_dir
        os.makedirs(os.path.join(out_dir, "chunks"), exist_ok=True)
        for old in glob.glob(os.path.join(out_dir, "chunks", "chunk_*.npz")):
            os.remove(old)
        self.meta = meta
        self.flush_events = flush_events
        self.n_chunks = 0
        self.n_events = 0
        self._buffer, self._buffered = [], 0

    def write(self, event_vars: dict, qvectors: dict):
        arrays = {f"ev/{k}": np.asarray(v, dtype=np.float64) for k, v in event_vars.items()}
        for name, q in qvectors.items():
            for k, v in q.items():
                arrays[f"q/{name}/{k}"] = v
        n = len(next(iter(event_vars.values()))) if event_vars else 0
        self._buffer.append(arrays)
        self._buffered += n
        self.n_events += n
        if self._buffered >= self.flush_events:
            self._flush()

    def _flush(self):
        if not self._buffer:
            return
        merged = {k: np.concatenate([b[k] for b in self._buffer]) for k in self._buffer[0]}
        np.savez(os.path.join(self.dir, "chunks", f"chunk_{self.n_chunks:05d}.npz"), **merged)
        self.n_chunks += 1
        self._buffer, self._buffered = [], 0

    def close(self):
        self._flush()
        self.meta["n_events"] = self.n_events
        with open(os.path.join(self.dir, "meta.json"), "w") as fh:
            json.dump(self.meta, fh, indent=2)


@dataclass
class QVec:
    """Normalized, corrected Q-vector: x, y have shape (n_events, n_bins); NaN where the bin is empty."""
    name: str
    x: np.ndarray
    y: np.ndarray
    W: np.ndarray          # sum of weights (multiplicity for unit weights)
    axes: list             # differential axes (e.g. pT, rapidity)
    step: str
    harmonic: int

    def comp(self, c: str) -> np.ndarray:
        return {"x": self.x, "y": self.y}[c]


class QnData:
    """Q-vectors of all events, loaded from one or several output directories.

        d = QnData("out/fsd")             # or QnData(["out/job1", "out/job2"])
        d.event("b")                      # event variable
        q = d.q("fsd_in")                 # corrected Q-vector (default step from config)
        q = d.q("fsd_in", step="plain")
    """

    def __init__(self, dirs, correction_axes: dict | None = None):
        if isinstance(dirs, (str, os.PathLike)):
            dirs = [dirs]
        self.dirs = [str(d) for d in dirs]
        metas = []
        self.files = []
        # accept both the run output directory and its qvectors/ subdirectory
        self.dirs = [os.path.join(d, "qvectors") if os.path.exists(os.path.join(d, "qvectors", "meta.json")) else d
                     for d in self.dirs]
        for d in self.dirs:
            with open(os.path.join(d, "meta.json")) as fh:
                metas.append(json.load(fh))
            self.files += sorted(glob.glob(os.path.join(d, "chunks", "chunk_*.npz")))
        self.meta = metas[0]
        for m in metas[1:]:
            if m["qvectors"] != self.meta["qvectors"]:
                raise ValueError("output directories have different Q-vector definitions")
        self.n_events = sum(m["n_events"] for m in metas)
        self.qvectors = {n: {**q, "axes": [Axis(a["name"], a["edges"]) for a in q["axes"]]}
                         for n, q in self.meta["qvectors"].items()}
        ca = correction_axes if correction_axes is not None else self.meta.get("correction_axes", {})
        self.correction_axes = [make_axis(n, e) for n, e in ca.items()]
        self._cache = {}
        self._qcache = {}

    def __repr__(self):
        return (f"QnData({self.n_events} events, Q-vectors: {list(self.qvectors)}, "
                f"event variables: {self.meta['event_vars']})")

    def _load(self, key: str) -> np.ndarray:
        if key not in self._cache:
            parts = []
            for f in self.files:
                with np.load(f) as z:
                    parts.append(z[key])
            self._cache[key] = np.concatenate(parts) if parts else np.zeros(0)
        return self._cache[key]

    def event(self, name: str) -> np.ndarray:
        if name not in self.meta["event_vars"]:
            raise KeyError(f"event variable '{name}' not stored; have {self.meta['event_vars']}")
        return self._load(f"ev/{name}")

    def raw(self, name: str, harmonic: int = 1):
        if name not in self.qvectors:
            raise KeyError(f"Q-vector '{name}' not stored; have {list(self.qvectors)}")
        W = self._load(f"q/{name}/W").astype(np.float64)
        x = self._load(f"q/{name}/x{harmonic}").astype(np.float64)
        y = self._load(f"q/{name}/y{harmonic}").astype(np.float64)
        return x, y, W

    # -- corrections -----------------------------------------------------------
    def correction_bin(self) -> np.ndarray:
        """Correction event-class index for every event (-1 = outside)."""
        idx = np.zeros(self.n_events, dtype=np.int64)
        ok = np.ones(self.n_events, dtype=bool)
        for ax in self.correction_axes:
            i = ax.index(self.event(ax.name))
            ok &= i >= 0
            idx = idx * ax.nbins + np.maximum(i, 0)
        idx[~ok] = -1
        return idx

    def q(self, name: str, step: str | None = None, harmonic: int = 1) -> QVec:
        info = self.qvectors[name]
        step = step or info["corrections"]
        if step not in STEPS:
            raise ValueError(f"step must be one of {STEPS}")
        key = (name, step, harmonic)
        if key in self._qcache:
            return self._qcache[key]
        x, y, W = self.raw(name, harmonic)
        with np.errstate(invalid="ignore", divide="ignore"):
            x = np.where(W > 0, x / W, np.nan)
            y = np.where(W > 0, y / W, np.nan)
        if STEPS.index(step) >= 1:
            x, y = recenter(x, y, self.correction_bin())
        if STEPS.index(step) >= 2:
            if 2 * harmonic not in info["harmonics"]:
                raise ValueError(f"'{name}': twist/rescale needs harmonic {2 * harmonic} stored")
            # acceptance moments <cos 2phi>, <sin 2phi> come from the uncorrected 2nd harmonic
            q2 = self.q(name, "plain", 2 * harmonic)
            x, y = twist_rescale(x, y, q2.x, q2.y, self.correction_bin(), rescale=(step == "rescaled"))
        out = QVec(name, x, y, W, info["axes"], step, harmonic)
        self._qcache[key] = out
        return out


def _bin_means(values, cbin, n_cbins):
    """Mean of `values` (n_ev, nb) per correction bin, ignoring NaN. Returns (n_cbins, nb)."""
    nb = values.shape[1]
    ok = ~np.isnan(values) & (cbin[:, None] >= 0)
    v = np.where(ok, values, 0.0)
    c = np.maximum(cbin, 0)
    s = np.zeros((n_cbins, nb))
    n = np.zeros((n_cbins, nb))
    np.add.at(s, c, v)
    np.add.at(n, c, ok.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / n


def recenter(x, y, cbin):
    n_c = int(cbin.max()) + 1 if len(cbin) and cbin.max() >= 0 else 1
    mx, my = _bin_means(x, cbin, n_c), _bin_means(y, cbin, n_c)
    c = np.maximum(cbin, 0)
    xr, yr = x - mx[c], y - my[c]
    xr[cbin < 0], yr[cbin < 0] = np.nan, np.nan
    return xr, yr


def twist_rescale(x, y, x2, y2, cbin, rescale=True):
    """Double-harmonic twist and rescaling (Selyuzhenkov & Voloshin, PRC 77 034904), as in QnTools."""
    n_c = int(cbin.max()) + 1 if len(cbin) and cbin.max() >= 0 else 1
    c = np.maximum(cbin, 0)
    a = _bin_means(x2, cbin, n_c)[c]
    b = _bin_means(y2, cbin, n_c)[c]
    lp, lm = b / (1 + a), b / (1 - a)
    xt = (x - lm * y) / (1 - lm * lp)
    yt = (y - lp * x) / (1 - lm * lp)
    if rescale:
        xt, yt = xt / (1 + a), yt / (1 - a)
    return xt, yt
