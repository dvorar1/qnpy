"""qnpy -- Q-vector flow analysis of AnalysisTree files in Python.

    import qnpy
    corr = qnpy.read_correlations("out/fsd_mc")            # pandas DataFrame
    res  = qnpy.analyze("examples/analysis.yaml")           # pandas DataFrame (R, v1, ...)
    f    = qnpy.Flow("out/fsd_mc/correlations.parquet")     # interactive
"""
from .analysis import Flow, analyze, plot, to_stat
from .axis import Axis
from .correlate import read_correlations
from .stat import Stat
from .store import QnData

__all__ = ["Axis", "Flow", "QnData", "Stat", "analyze", "plot", "read_correlations", "to_stat"]
