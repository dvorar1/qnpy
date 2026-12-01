"""Binning axes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Axis:
    name: str
    edges: np.ndarray

    def __post_init__(self):
        self.edges = np.asarray(self.edges, dtype=float)
        if self.edges.ndim != 1 or len(self.edges) < 2 or np.any(np.diff(self.edges) <= 0):
            raise ValueError(f"axis '{self.name}': edges must be increasing, got {self.edges}")

    @property
    def nbins(self) -> int:
        return len(self.edges) - 1

    @property
    def centers(self) -> np.ndarray:
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    def index(self, values) -> np.ndarray:
        """Bin index for each value, -1 when outside the axis (or NaN)."""
        v = np.asarray(values, dtype=float)
        i = np.searchsorted(self.edges, v, side="right") - 1
        i[(i < 0) | (i >= self.nbins) | np.isnan(v)] = -1
        return i

    def same_as(self, other: "Axis") -> bool:
        return self.name == other.name and len(self.edges) == len(other.edges) and np.allclose(self.edges, other.edges)

    def to_dict(self):
        return {"name": self.name, "edges": self.edges.tolist()}

    def __repr__(self):
        e = self.edges
        if len(e) <= 8:
            return f"Axis({self.name!r}, {e.tolist()})"
        return f"Axis({self.name!r}, {self.nbins} bins {e[0]:g}..{e[-1]:g})"


def make_axis(name: str, spec) -> Axis:
    """Build an Axis from config.

    Accepted forms:
        [0, 0.2, 0.4, 1.0]            explicit bin edges
        {lo: 0, hi: 2, nb: 10}        uniform bins
        {bin-edges: [...]}            explicit bin edges (QnAnalysis style)
    """
    if isinstance(spec, Axis):
        return Axis(name, spec.edges)
    if isinstance(spec, dict):
        if "bin-edges" in spec:
            return Axis(name, spec["bin-edges"])
        if "edges" in spec:
            return Axis(name, spec["edges"])
        return Axis(name, np.linspace(float(spec["lo"]), float(spec["hi"]), int(spec["nb"]) + 1))
    return Axis(name, spec)
