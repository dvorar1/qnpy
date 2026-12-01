"""Q-vector config: read the AnalysisTree input, store Q-vectors, compute correlations.

Config keys (see examples/qn_fsd_mc.yaml):

    input:  files (path, glob, *.list or list) -- or "toy"
    tree:   rTree
    events: max. number of events (optional)
    output: output directory

    event:            {name: expression}        event variables (for bins and corrections)
    event-cut:        expression                 optional
    corrections:      [recentering, twist-and-rescale]
    correction-bins:  {b: [0, 2, 4, ...]}
    qvectors:         {name: {...}}             see qvectors.build_qvector
    correlations:     {bins: {b: [...]}, samples: 50, steps: [default]}
"""
from __future__ import annotations

import copy
import os
import time

import numpy as np
import yaml

from .axis import make_axis
from .expr import Cut, Expression
from .qvectors import build_qvector
from .reader import ATReader
from .store import Writer
from .toy import ToyReader

KNOWN_KEYS = {"input", "tree", "events", "seed", "output", "event", "event-cut", "corrections", "correction-bins",
              "qvectors", "correlations", "field-ids", "step-size"}


def load_config(path: str) -> dict:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    # keys starting with "_" only hold YAML anchors (&name / *name)
    return {k: v for k, v in cfg.items() if not str(k).startswith("_")}


def open_input(cfg: dict):
    inp = cfg.get("input")
    if inp == "toy":
        return ToyReader(n_events=cfg.get("events", 20000), seed=cfg.get("seed", 1))
    if inp is None:
        raise KeyError("config needs 'input:' (files or 'toy')")
    return ATReader(inp, tree=cfg.get("tree", "rTree"), field_ids=cfg.get("field-ids"))


class Setup:
    """Everything parsed from the config and checked against the input file."""

    def __init__(self, cfg: dict, reader):
        unknown = set(cfg) - KNOWN_KEYS
        if unknown:
            raise KeyError(f"unknown config keys {sorted(unknown)}; allowed: {sorted(KNOWN_KEYS)}")
        self.cfg = cfg
        self.reader = reader
        fields_of = reader.fields_of()
        self.event_vars = {n: Expression(e, None, fields_of) for n, e in (cfg.get("event") or {}).items()}
        self.event_cut = Cut(cfg.get("event-cut"), None, fields_of)
        self.correction_bins = {n: make_axis(n, e).edges.tolist() for n, e in (cfg.get("correction-bins") or {}).items()}
        for n in self.correction_bins:
            if n not in self.event_vars:
                raise KeyError(f"correction-bins '{n}' must be an event variable ({list(self.event_vars)})")
        steps = cfg.get("corrections", [])
        self.qvectors = {n: build_qvector(n, s, fields_of, steps) for n, s in (cfg.get("qvectors") or {}).items()}

    def needs(self) -> dict[str, set]:
        """branch -> fields to read (+ matching branches)."""
        need = {}
        for s in [e.needs for e in self.event_vars.values()] + [self.event_cut.needs] + \
                 [q.needs for q in self.qvectors.values()]:
            for b, f in s:
                need.setdefault(b, set()).add(f)
        kinds = self.reader.kinds
        for q in self.qvectors.values():
            for b, _ in q.needs:
                if q.branch and b != q.branch and kinds[b] != "event":
                    match = next((m for m in (f"{q.branch}2{b}", f"{b}2{q.branch}") if m in kinds), None)
                    if match is None:
                        raise KeyError(f"Q-vector '{q.name}' uses {b} for {q.branch}, but there is no matching "
                                       f"branch '{q.branch}2{b}' or '{b}2{q.branch}'")
                    need.setdefault(match, set())
        return need

    def describe(self) -> str:
        lines = ["event variables: " + ", ".join(f"{n} = {e.text}" for n, e in self.event_vars.items()),
                 f"event cut: {self.event_cut}",
                 f"correction bins: {self.correction_bins or '(none, one class)'}", "Q-vectors:"]
        lines += ["  " + q.describe() for q in self.qvectors.values()]
        return "\n".join(lines)

    def meta(self) -> dict:
        return {
            "event_vars": list(self.event_vars),
            "correction_axes": self.correction_bins,
            "qvectors": {n: {"kind": q.kind, "branch": q.branch, "harmonics": q.harmonics,
                             "corrections": q.corrections, "axes": [a.to_dict() for a, _ in q.axes]}
                         for n, q in self.qvectors.items()},
            "input_files": list(map(str, self.reader.files)),
            "config": copy.deepcopy(self.cfg),
        }


def fill(cfg: dict, out_dir: str, max_events=None, log=print) -> str:
    """Read the input and write per-event Q-vectors to out_dir/qvectors."""
    reader = open_input(cfg)
    setup = Setup(cfg, reader)
    max_events = max_events if max_events is not None else (None if cfg.get("input") == "toy" else cfg.get("events"))
    log(reader.describe())
    log("\n" + setup.describe())
    need = setup.needs()
    log("\nreading: " + "; ".join(f"{b}: {', '.join(sorted(f)) or '(matching)'}" for b, f in sorted(need.items())))

    qdir = os.path.join(out_dir, "qvectors")
    writer = Writer(qdir, setup.meta())
    t0, n_in = time.time(), 0
    for chunk in reader.iterate(need, step_size=cfg.get("step-size", "200 MB"), max_events=max_events):
        n_in += chunk.n_events
        if setup.event_cut:
            chunk = chunk.select_events(np.asarray(setup.event_cut.mask(chunk), dtype=bool))
        ev = {n: np.asarray(e.evaluate(chunk), dtype=np.float64) for n, e in setup.event_vars.items()}
        qv = {n: q.fill(chunk) for n, q in setup.qvectors.items()}
        writer.write(ev, qv)
        log(f"  {n_in:>9d} events read, {writer.n_events:>9d} accepted  ({time.time() - t0:.1f} s)")
    writer.close()
    log(f"Q-vectors of {writer.n_events} events -> {os.path.abspath(qdir)}")
    return qdir
