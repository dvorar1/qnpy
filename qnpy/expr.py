"""Expressions over AnalysisTree branches: variables, angles, weights and cuts.

A variable is  Branch/field  or just  field  (= field of the Q-vector's branch).
Any Python expression works, evaluated element-wise on all channels at once:

    phi                                    atan2(y, x)            sqrt(x**2 + y**2)
    abs(SimParticles/pid) == 211           SimEventHeader/b < 10
    0 < r < 20 and SimParticles/mother_id == -1
    pid in [211, -211]                     not (SimParticles/pid in [2212, 2112])

`and`, `or`, `not`, `in`, `not in` and chained comparisons are translated to
element-wise numpy operations.

Variables of another channel branch (SimParticles used for FsdHits) are taken from the
matched channel (matching branch FsdHits2SimParticles). Event variables are broadcast to
every channel. In a cut, a channel without a match never passes.
"""
from __future__ import annotations

import ast
import re

import awkward as ak
import numpy as np

from .reader import Chunk

_QUAL = re.compile(r"\b([A-Za-z_]\w*)/([A-Za-z_]\w*)\b")
_SEP = "__"


def _num(x):
    return ak.num(x, axis=-1) if getattr(x, "ndim", 1) > 1 else x


def _sum(x):
    return ak.sum(x, axis=-1) if getattr(x, "ndim", 1) > 1 else x


def _mean(x):
    return ak.mean(x, axis=-1) if getattr(x, "ndim", 1) > 1 else x


FUNCTIONS = {
    "sqrt": np.sqrt, "abs": np.abs, "exp": np.exp, "log": np.log, "log10": np.log10,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "atan2": np.arctan2, "arctan2": np.arctan2,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "hypot": np.hypot,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "atanh": np.arctanh,
    "where": lambda c, a, b: ak.where(c, a, b), "isnan": np.isnan, "floor": np.floor,
    "min": np.minimum, "max": np.maximum, "pi": np.pi,
    "num": _num, "count": _num, "sum": _sum, "mean": _mean,   # per-event aggregates of channel arrays
}


class _Elementwise(ast.NodeTransformer):
    """and/or/not/in/chained comparisons -> &, |, ~, ==, pairwise &."""

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        op = ast.BitAnd() if isinstance(node.op, ast.And) else ast.BitOr()
        out = node.values[0]
        for v in node.values[1:]:
            out = ast.BinOp(left=out, op=op, right=v)
        return out

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return ast.UnaryOp(op=ast.Invert(), operand=node.operand)
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        parts = []
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            parts.append(self._one(left, op, right))
            left = right
        out = parts[0]
        for p in parts[1:]:
            out = ast.BinOp(left=out, op=ast.BitAnd(), right=p)
        return out

    @staticmethod
    def _one(left, op, right):
        if isinstance(op, (ast.In, ast.NotIn)):
            if not isinstance(right, (ast.List, ast.Tuple, ast.Set)) or not right.elts:
                raise SyntaxError("'in' needs a literal list, e.g.  pid in [211, -211]")
            out = None
            for e in right.elts:
                eq = ast.Compare(left=left, ops=[ast.Eq()], comparators=[e])
                out = eq if out is None else ast.BinOp(left=out, op=ast.BitOr(), right=eq)
            return ast.UnaryOp(op=ast.Invert(), operand=out) if isinstance(op, ast.NotIn) else out
        return ast.Compare(left=left, ops=[op], comparators=[right])


class Expression:
    """Parsed expression; `needs` = set of (branch, field) it reads."""

    def __init__(self, text, base: str | None, fields_of: dict[str, set]):
        self.text = str(text).strip()
        self.base = base
        branches = set(fields_of)
        code = _QUAL.sub(lambda m: f"{m[1]}{_SEP}{m[2]}" if m[1] in branches else m[0], self.text)
        try:
            tree = ast.parse(code, mode="eval")
        except SyntaxError as err:
            raise SyntaxError(f"cannot parse expression '{self.text}': {err.msg}") from None
        tree = ast.fix_missing_locations(_Elementwise().visit(tree))
        self.code = compile(tree, "<expr>", "eval")
        self.needs: set[tuple[str, str]] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Name):
                continue
            name = node.id
            if _SEP in name and name.split(_SEP)[0] in branches:
                b, f = name.split(_SEP, 1)
                if f not in fields_of[b]:
                    raise NameError(f"'{b}/{f}' in '{self.text}': branch {b} has no field '{f}'. "
                                    f"Available: {sorted(fields_of[b])}")
                self.needs.add((b, f))
            elif base is not None and name in fields_of.get(base, set()):
                self.needs.add((base, name))
            elif name not in FUNCTIONS:
                where = f"branch {base}" if base else "event (write Branch/field)"
                avail = f" Fields of {base}: {sorted(fields_of[base])}" if base else ""
                raise NameError(f"unknown variable '{name}' in '{self.text}' ({where}).{avail}")

    @property
    def linked_branches(self) -> set:
        """Channel branches reached through matching (not the base, not event headers)."""
        return {b for b, _ in self.needs if b != self.base}

    def evaluate(self, chunk: Chunk):
        ns = dict(FUNCTIONS)
        for b, f in self.needs:
            value = resolve(chunk, b, f, self.base)
            ns[f"{b}{_SEP}{f}"] = value
            if b == self.base:
                ns[f] = value
        return eval(self.code, {"__builtins__": {}}, ns)  # noqa: S307 -- config written by the user

    def __repr__(self):
        return f"Expression({self.text!r})"


def resolve(chunk: Chunk, branch: str, name: str, base: str | None):
    """Value of branch/name in the 'shape' of the base branch."""
    value = chunk.get(branch, name)
    if base is None or branch == base:
        return value
    if chunk.kind(branch) == "event":  # event variable -> one value per channel of base
        if chunk.kind(base) == "event":
            return value
        return ak.broadcast_arrays(value, chunk.get(base, next(iter(chunk.branches[base].fields))))[0]
    if chunk.kind(base) == "event":
        return value  # jagged in event context (use num()/sum() ...)
    idx = chunk.link(base, branch)
    picked = value[ak.mask(idx, idx >= 0)]
    return ak.fill_none(ak.values_astype(picked, np.float64), np.nan)


class Cut:
    """One or more boolean expressions, all must pass.

    A channel whose cut uses another channel branch (e.g. SimParticles for FsdHits)
    passes only if it has a matched channel there.
    """

    def __init__(self, spec, base, fields_of):
        if spec is None or spec == "":
            spec = []
        if isinstance(spec, str):
            spec = [spec]
        self.exprs = [Expression(s, base, fields_of) for s in spec]
        self.base = base

    @property
    def needs(self):
        return set().union(*(e.needs for e in self.exprs)) if self.exprs else set()

    def __bool__(self):
        return bool(self.exprs)

    def mask(self, chunk):
        m = None
        for e in self.exprs:
            r = e.evaluate(chunk)
            m = r if m is None else (m & r)
        if self.base is not None and chunk.kind(self.base) != "event":
            for b in set().union(*(e.linked_branches for e in self.exprs)):
                if chunk.kind(b) != "event":
                    m = m & (chunk.link(self.base, b) >= 0)
        return m

    def __str__(self):
        return " and ".join(f"({e.text})" if len(self.exprs) > 1 else e.text for e in self.exprs) or "(none)"
