"""Q-vector definitions and filling them event by event."""
from __future__ import annotations

from dataclasses import dataclass, field

import awkward as ak
import numpy as np

from .axis import Axis, make_axis
from .expr import Cut, Expression

STEPS = ["plain", "recentered", "twisted", "rescaled"]
CORRECTION_NAMES = {"recentering": "recentered", "recentered": "recentered",
                    "twist": "twisted", "twisted": "twisted",
                    "twist-and-rescale": "rescaled", "rescale": "rescaled", "rescaled": "rescaled"}


@dataclass
class QVectorDef:
    """One Q-vector.

    channel Q-vector (particles / tracks / hits / modules of one branch):
        Q_n = sum_i w_i (cos n phi_i, sin n phi_i)   over channels passing the cuts,
        filled separately in every bin of `axes` (e.g. pT x rapidity);
    psi Q-vector (event plane angle, e.g. MC reaction plane):
        Q_n = (cos n psi, sin n psi).
    """
    name: str
    kind: str                     # "channel" or "psi"
    branch: str | None
    phi: Expression
    weight: Expression | None = None
    cut: Cut | None = None
    axes: list = field(default_factory=list)       # [(Axis, Expression)]
    harmonics: list = field(default_factory=lambda: [1])
    corrections: str = "plain"    # last correction step applied by default

    @property
    def needs(self):
        n = set(self.phi.needs)
        if self.weight is not None:
            n |= self.weight.needs
        if self.cut is not None:
            n |= self.cut.needs
        for _, e in self.axes:
            n |= e.needs
        return n

    @property
    def nbins(self) -> int:
        return int(np.prod([a.nbins for a, _ in self.axes])) if self.axes else 1

    def describe(self) -> str:
        if self.kind == "psi":
            return f"{self.name}: psi = {self.phi.text}"
        s = [f"{self.name}: branch {self.branch}, phi = {self.phi.text}, "
             f"weight = {self.weight.text if self.weight else 1}"]
        s.append(f"    cut: {self.cut}")
        if self.axes:
            s.append("    axes: " + ", ".join(f"{a.name} = {e.text} {a!r}" for a, e in self.axes))
        s.append(f"    harmonics {self.harmonics}, corrections up to '{self.corrections}'")
        return "\n".join(s)

    # -- filling ------------------------------------------------------------------
    def fill(self, chunk) -> dict[str, np.ndarray]:
        """Return {"W": (n_ev, nbins), "x1": ..., "y1": ..., "x2": ...} -- raw sums, not normalized."""
        n_ev = chunk.n_events
        out = {}
        if self.kind == "psi":
            psi = np.asarray(self.phi.evaluate(chunk), dtype=float)
            ok = ~np.isnan(psi)
            out["W"] = ok.astype(np.float32)[:, None]
            for n in self.harmonics:
                out[f"x{n}"] = np.where(ok, np.cos(n * psi), 0).astype(np.float32)[:, None]
                out[f"y{n}"] = np.where(ok, np.sin(n * psi), 0).astype(np.float32)[:, None]
            return out

        phi = self.phi.evaluate(chunk)
        mask = self.cut.mask(chunk) if self.cut else None
        w = self.weight.evaluate(chunk) if self.weight is not None else ak.ones_like(phi)
        if mask is not None:
            phi, w = phi[mask], w[mask]
        counts = np.asarray(ak.num(phi, axis=1))
        phi_f = np.asarray(ak.flatten(phi), dtype=float)
        w_f = np.asarray(ak.flatten(w), dtype=float)
        ev = np.repeat(np.arange(n_ev), counts)

        bin_idx = np.zeros(len(phi_f), dtype=np.int64)
        good = ~np.isnan(phi_f) & ~np.isnan(w_f)
        for axis, expr in self.axes:
            v = expr.evaluate(chunk)
            if mask is not None:
                v = v[mask]
            i = axis.index(np.asarray(ak.flatten(v), dtype=float))
            good &= i >= 0
            bin_idx = bin_idx * axis.nbins + np.maximum(i, 0)

        key = (ev * self.nbins + bin_idx)[good]
        size = n_ev * self.nbins
        w_g, phi_g = w_f[good], phi_f[good]
        out["W"] = np.bincount(key, weights=w_g, minlength=size).reshape(n_ev, self.nbins).astype(np.float32)
        for n in self.harmonics:
            out[f"x{n}"] = np.bincount(key, weights=w_g * np.cos(n * phi_g), minlength=size) \
                .reshape(n_ev, self.nbins).astype(np.float32)
            out[f"y{n}"] = np.bincount(key, weights=w_g * np.sin(n * phi_g), minlength=size) \
                .reshape(n_ev, self.nbins).astype(np.float32)
        return out


def build_qvector(name, spec, fields_of, default_corrections):
    """Create a QVectorDef from its YAML block.

        branch: FsdHits          channel branch
        phi: phi                 angle (expression), default "phi"
        weight: signal           weight (expression), default 1
        cut: "r < 20 and SimParticles/mother_id == -1"     (string or list of strings)
        axes: {pT: [0, 0.5, 1], rapidity: {lo: 0, hi: 3, nb: 15}}
        corrections: [recentering]                         override of the global list
    or
        psi: SimEventHeader/psi_RP
    """
    spec = dict(spec)
    known = {"branch", "phi", "weight", "cut", "axes", "corrections", "harmonics", "psi"}
    unknown = set(spec) - known
    if unknown:
        raise KeyError(f"Q-vector '{name}': unknown keys {sorted(unknown)} (allowed: {sorted(known)})")
    if "psi" in spec:
        phi = Expression(spec["psi"], None, fields_of)
        last = _last_step(spec.get("corrections", []))
        harmonics = list(spec.get("harmonics", [1]))
        if last in ("twisted", "rescaled"):
            harmonics = sorted(set(harmonics) | {2 * h for h in harmonics})
        return QVectorDef(name, "psi", None, phi, harmonics=harmonics, corrections=last)
    branch = spec.get("branch")
    if branch not in fields_of:
        raise KeyError(f"Q-vector '{name}': branch '{branch}' not in input ({sorted(fields_of)})")
    mk = lambda e: Expression(e, branch, fields_of)  # noqa: E731
    phi = mk(spec.get("phi", "phi"))
    w = spec.get("weight", 1)
    weight = None if str(w).strip() in ("1", "1.0", "Ones", "ones") else mk(w)
    cut = Cut(spec.get("cut"), branch, fields_of)
    axes = []
    for ax_name, ax_spec in (spec.get("axes") or {}).items():
        expr_text = ax_spec.get("var", ax_name) if isinstance(ax_spec, dict) else ax_name
        axes.append((make_axis(ax_name, ax_spec), mk(expr_text)))
    last = _last_step(spec.get("corrections", default_corrections))
    harmonics = list(spec.get("harmonics", [1]))
    if last in ("twisted", "rescaled"):
        harmonics = sorted(set(harmonics) | {2 * h for h in harmonics})
    return QVectorDef(name, "channel", branch, phi, weight, cut, axes, harmonics, last)


def _last_step(steps) -> str:
    last = "plain"
    for s in steps or []:
        if s not in CORRECTION_NAMES:
            raise ValueError(f"unknown correction '{s}', use: recentering, twist-and-rescale")
        step = CORRECTION_NAMES[s]
        if STEPS.index(step) > STEPS.index(last):
            last = step
    return last
