"""Toy Monte Carlo with the same structure as a CBM AnalysisTree file.

Branches:  SimEventHeader (b, psi_RP), SimParticles (px, py, pz, mass, pid, mother_id),
           FsdHits (x, y, z, signal), FsdHits2SimParticles (hit -> particle).

Physics put in (so the analysis can be checked):
  * pions, protons at mid-rapidity: v1(y) = 0.2 * (y - y_mid) * (b / 10),  v2 = -0.05 * (b / 10)
  * spectator protons near beam rapidity: v1 = -(0.1 + 0.3 b/10) (deflected), they hit the FSD
  * secondaries (mother_id >= 0) with no flow, also hitting the FSD
  * noise hits without a matched particle
  * the FSD has a dead sector (0.5 < phi < 1.2) -> needs recentering
"""
from __future__ import annotations

import awkward as ak
import numpy as np

from .reader import BranchData, Chunk

Y_MID = 1.62     # mid-rapidity, 11 AGeV
Y_BEAM = 3.24
Z_FSD = 1000.0   # cm
V2_MID = -0.05   # v2 of pions and protons = V2_MID * b/10


class ToyReader:
    kinds = {"SimEventHeader": "event", "SimParticles": "particle", "FsdHits": "hit",
             "FsdHits2SimParticles": "matching"}

    def __init__(self, n_events=20000, seed=1, step=5000):
        self.n_events = int(n_events)
        self.seed = seed
        self.step = int(step)
        self.files = ["<toy>"]

    def fields_of(self):
        from .reader import DERIVED
        base = {"SimEventHeader": {"b", "psi_RP"},
                "SimParticles": {"px", "py", "pz", "mass", "pid", "mother_id"},
                "FsdHits": {"x", "y", "z", "signal"}}
        return {b: f | set(DERIVED.get(self.kinds[b], {})) for b, f in base.items()} | {"FsdHits2SimParticles": set()}

    def describe(self):
        return "toy MC: " + ", ".join(f"{b} ({k})" for b, k in self.kinds.items())

    def iterate(self, need=None, step_size=None, max_events=None):
        n_total = self.n_events if max_events is None else min(self.n_events, max_events)
        rng = np.random.default_rng(self.seed)
        done = 0
        while done < n_total:
            n = min(self.step, n_total - done)
            yield _generate(n, rng)
            done += n


def _sample_phi(rng, psi, v1, v2=None):
    """phi with dN/dphi ~ 1 + 2 v1 cos(phi - psi) + 2 v2 cos 2(phi - psi) (accept-reject)."""
    v2 = np.zeros_like(v1) if v2 is None else v2
    top = 1 + 2 * np.abs(v1) + 2 * np.abs(v2)

    def pdf(phi, i):
        return 1 + 2 * v1[i] * np.cos(phi - psi[i]) + 2 * v2[i] * np.cos(2 * (phi - psi[i]))
    phi = rng.uniform(-np.pi, np.pi, len(v1))
    bad = rng.uniform(0, top) > pdf(phi, slice(None))
    while bad.any():
        idx = np.where(bad)[0]
        phi[idx] = rng.uniform(-np.pi, np.pi, len(idx))
        bad[idx] = rng.uniform(0, top[idx]) > pdf(phi[idx], idx)
    return phi


def _generate(n, rng) -> Chunk:
    b = rng.uniform(0, 14, n)
    psi = rng.uniform(-np.pi, np.pi, n)
    centr = np.clip(1 - b / 14, 0.05, 1)

    # --- particles --------------------------------------------------------------
    n_pi = rng.poisson(150 * centr)
    n_p = rng.poisson(150 * centr)
    n_spec = rng.poisson(120 * (1 - centr) + 30)
    n_sec = rng.poisson(30 * centr + 10)
    counts = n_pi + n_p + n_spec + n_sec
    ev = np.repeat(np.arange(n), counts)
    N = counts.sum()
    kind = np.repeat(np.tile(np.arange(4), n), np.stack([n_pi, n_p, n_spec, n_sec], axis=1).ravel())
    pid = np.where(kind == 0, rng.choice([211, -211], N), 2212)
    pid = np.where(kind == 3, rng.choice([211, 2212, 22], N), pid)
    mass = np.where(np.abs(pid) == 211, 0.1396, np.where(pid == 2212, 0.9383, 0.0))
    y = np.where(kind <= 1, rng.normal(Y_MID, 0.8, N), rng.normal(Y_BEAM - 0.15, 0.15, N))
    y = np.where(kind == 3, rng.uniform(1.5, 3.4, N), y)
    pT = np.where(kind <= 1, rng.exponential(0.3, N), rng.exponential(0.25, N))
    pT = np.where(kind == 3, rng.exponential(0.1, N), pT)
    bb = b[ev] / 10
    v1 = np.where(kind <= 1, 0.2 * (y - Y_MID) * bb, -(0.1 + 0.3 * bb))
    v1 = np.where(kind == 3, 0.0, np.clip(v1, -0.45, 0.45))
    v2 = np.where(kind <= 1, V2_MID * bb, 0.0)
    phi = _sample_phi(rng, psi[ev], v1, v2)
    mT = np.sqrt(pT ** 2 + mass ** 2)
    px, py, pz = pT * np.cos(phi), pT * np.sin(phi), mT * np.sinh(y)
    mother = np.where(kind == 3, rng.integers(0, 50, N), -1)

    unf = lambda a: ak.unflatten(a, counts)  # noqa: E731
    sim = BranchData("SimParticles", "particle", {
        "px": unf(px.astype(np.float32)), "py": unf(py.astype(np.float32)), "pz": unf(pz.astype(np.float32)),
        "mass": unf(mass.astype(np.float32)), "pid": unf(pid.astype(np.int32)),
        "mother_id": unf(mother.astype(np.int32)),
    })

    # --- FSD hits from forward particles --------------------------------------------
    theta = np.arctan2(pT, np.abs(pz))
    r = Z_FSD * np.tan(theta) * np.where(pz > 0, 1, -1)
    hx, hy = r * np.cos(phi) + rng.normal(0, 1, N), r * np.sin(phi) + rng.normal(0, 1, N)
    hphi = np.arctan2(hy, hx)
    hits = (pz > 0) & (r > 5) & (r < 80) & ~((hphi > 0.5) & (hphi < 1.2)) & (mass > 0.05)
    hits &= ((kind >= 2) | (y > 2.8)) & (rng.uniform(size=N) < 0.9)
    p_index = np.arange(N) - np.repeat(np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
    h_ev, h_x, h_y, h_sim = ev[hits], hx[hits], hy[hits], p_index[hits]

    # noise hits: uniform in the detector, no matched particle
    n_noise = rng.poisson(8, n)
    nr = np.sqrt(rng.uniform(25, 6400, n_noise.sum()))
    nphi = rng.uniform(-np.pi, np.pi, n_noise.sum())
    keep = ~((nphi > 0.5) & (nphi < 1.2))
    n_ev = np.repeat(np.arange(n), n_noise)[keep]
    all_ev = np.concatenate([h_ev, n_ev])
    order = np.argsort(all_ev, kind="stable")
    all_ev = all_ev[order]
    all_x = np.concatenate([h_x, (nr * np.cos(nphi))[keep]])[order]
    all_y = np.concatenate([h_y, (nr * np.sin(nphi))[keep]])[order]
    all_sim = np.concatenate([h_sim, np.full(keep.sum(), -1)])[order]
    h_counts = np.bincount(all_ev, minlength=n)
    signal = rng.gamma(4, 0.5, len(all_ev))
    hu = lambda a: ak.unflatten(a, h_counts)  # noqa: E731
    fsd = BranchData("FsdHits", "hit", {
        "x": hu(all_x.astype(np.float32)), "y": hu(all_y.astype(np.float32)),
        "z": hu(np.full(len(all_ev), Z_FSD, np.float32)), "signal": hu(signal.astype(np.float32)),
    })
    # matching stored like in AT: map hit index -> particle index (only matched hits)
    h_index = np.arange(len(all_ev)) - np.repeat(np.concatenate([[0], np.cumsum(h_counts)[:-1]]), h_counts)
    m = all_sim >= 0
    m_counts = np.bincount(all_ev[m], minlength=n)
    keys = ak.unflatten(h_index[m], m_counts)
    vals = ak.unflatten(all_sim[m], m_counts)
    header = BranchData("SimEventHeader", "event", {"b": b, "psi_RP": psi})
    return Chunk(n, {"SimEventHeader": header, "SimParticles": sim, "FsdHits": fsd},
                 {"FsdHits2SimParticles": {"direct": (keys, vals), "inverted": (vals, keys)}})
