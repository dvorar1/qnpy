"""Command line:

    qnpy run       qn.yaml [-o OUT] [-n N] [--files F ...]   read AT -> Q-vectors -> correlations.parquet
    qnpy fill      qn.yaml [-o OUT] [-n N] [--files F ...]   only read AT -> Q-vectors
    qnpy correlate qn.yaml [-o OUT] [--data DIR ...]          Q-vectors (merged from DIRs) -> correlations.parquet
    qnpy analyze   analysis.yaml [-i CORR] [-o OUT]          correlations -> results DataFrame (parquet + csv)
    qnpy check     qn.yaml                                   check the config against the input, read nothing
    qnpy inspect   file.root [--tree rTree]                  branches and fields of an AT file
"""
from __future__ import annotations

import argparse
import os
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="qnpy", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "fill", "correlate", "check"):
        s = sub.add_parser(name)
        s.add_argument("config")
        s.add_argument("-o", "--output", help="output directory (overrides `output:`)")
        s.add_argument("-n", "--events", type=int, help="max. number of events")
        s.add_argument("--files", nargs="+", help="input files (override `input:`), e.g. for batch jobs")
        s.add_argument("--data", nargs="+", help="correlate: output directories of fill jobs to merge")
    s = sub.add_parser("analyze")
    s.add_argument("config")
    s.add_argument("-i", "--correlations", help="correlations file or run directory (overrides `correlations:`)")
    s.add_argument("-o", "--output", help="output path without suffix (overrides `output:`)")
    s = sub.add_parser("inspect")
    s.add_argument("file")
    s.add_argument("--tree", default="rTree")
    a = p.parse_args(argv)

    if a.cmd == "inspect":
        from .reader import ATReader
        print(ATReader(a.file, tree=a.tree).describe())
        return 0
    if a.cmd == "analyze":
        from .analysis import analyze
        analyze(a.config, a.correlations, a.output)
        return 0

    from .correlate import correlate
    from .run import Setup, fill, load_config, open_input
    cfg = load_config(a.config)
    if a.files:
        cfg["input"] = a.files
    out = a.output or cfg.get("output", "qn_out")
    if a.cmd == "check":
        reader = open_input(cfg)
        print(reader.describe())
        setup = Setup(cfg, reader)
        print("\n" + setup.describe())
        print("\nwill read:", {b: sorted(f) for b, f in setup.needs().items()})
        return 0
    if a.cmd in ("run", "fill"):
        fill(cfg, out, a.events)
    if a.cmd in ("run", "correlate"):
        correlate(cfg, a.data or [out], os.path.join(out, "correlations.parquet"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
