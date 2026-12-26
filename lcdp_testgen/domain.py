"""Value domains: the set of values a process variable may take along a path."""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Optional

INF = float("inf")
INVERT = {"==": "!=", "!=": "==", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass(frozen=True)
class Domain:
    kind: str                      # "num" | "str" | "bool"
    lo: float = -INF
    lo_inc: bool = False
    hi: float = INF
    hi_inc: bool = False
    excl: frozenset = frozenset()
    allowed: Optional[frozenset] = None
    integer: bool = False

    def contains(self, v) -> bool:
        if self.kind == "num":
            if not _is_num(v) or v in self.excl:
                return False
            if v < self.lo or (v == self.lo and not self.lo_inc):
                return False
            if v > self.hi or (v == self.hi and not self.hi_inc):
                return False
            return True
        if self.allowed is not None and v not in self.allowed:
            return False
        return v not in self.excl

    def is_empty(self) -> bool:
        if self.kind == "num":
            if self.lo > self.hi:
                return True
            if self.lo == self.hi:
                return not (self.lo_inc and self.hi_inc and self.lo not in self.excl)
            return False
        return self.allowed is not None and len(self.allowed - self.excl) == 0

    def apply(self, op: str, val) -> Optional["Domain"]:
        """Return the refined domain, or None if the result is empty (contradiction)."""
        if self.kind == "num":
            if not _is_num(val):
                return None
            d = self._apply_num(op, val)
        else:
            if self.kind == "bool" and op != "in" and not isinstance(val, bool):
                return None
            if self.kind == "str" and op != "in" and not isinstance(val, str):
                return None
            d = self._apply_set(op, val)
        return None if d is None or d.is_empty() else d

    def _apply_num(self, op, v):
        if op == "==":
            return replace(self, lo=v, lo_inc=True, hi=v, hi_inc=True) if self.contains(v) else None
        if op == "!=":
            return replace(self, excl=self.excl | {v})
        if op in ("<", "<="):
            inc = op == "<="
            if v < self.hi or (v == self.hi and self.hi_inc and not inc):
                return replace(self, hi=v, hi_inc=inc)
            return self
        if op in (">", ">="):
            inc = op == ">="
            if v > self.lo or (v == self.lo and self.lo_inc and not inc):
                return replace(self, lo=v, lo_inc=inc)
            return self
        raise ValueError(f"unsupported numeric operator {op}")

    def _apply_set(self, op, v):
        if op == "in":
            vals = frozenset(v)
            return replace(self, allowed=vals if self.allowed is None else self.allowed & vals)
        if op == "==":
            if (self.allowed is not None and v not in self.allowed) or v in self.excl:
                return None
            return replace(self, allowed=frozenset([v]))
        if op == "!=":
            if self.allowed is not None:
                return replace(self, allowed=self.allowed - {v})
            return replace(self, excl=self.excl | {v})
        raise ValueError(f"unsupported operator {op} for {self.kind}")

    def _step(self, bound):
        return 1 if (self.integer or float(bound).is_integer()) else 0.01

    def suggestions(self):
        """(inside_values, boundary_values): hints for the later LLM / wizard stage."""
        if self.kind != "num":
            vals = sorted(self.allowed - self.excl, key=str) if self.allowed is not None else []
            return list(vals), []
        inside, boundary = [], []

        def add(lst, v):
            v = round(v, 10)
            if v == int(v):
                v = int(v)
            if v not in lst:
                lst.append(v)

        if self.lo != -INF:
            first = self.lo if self.lo_inc else self.lo + self._step(self.lo)
            add(inside, first)
            add(boundary, first)
            add(boundary, self.lo - self._step(self.lo) if self.lo_inc else self.lo)
        if self.hi != INF:
            last = self.hi if self.hi_inc else self.hi - self._step(self.hi)
            add(inside, last)
            add(boundary, last)
            add(boundary, self.hi + self._step(self.hi) if self.hi_inc else self.hi)
        if self.lo != -INF and self.hi != INF and self.hi - self.lo > 2:
            add(inside, (self.lo + self.hi) / 2)
        if self.lo == -INF and self.hi == INF:
            add(inside, 0)
        inside = [v for v in inside if self.contains(v)]
        return inside, [{"value": v, "inside": self.contains(v)} for v in boundary]

    def to_dict(self):
        if self.kind == "num":
            return {"kind": "number",
                    "min": None if self.lo == -INF else self.lo, "minInclusive": self.lo_inc,
                    "max": None if self.hi == INF else self.hi, "maxInclusive": self.hi_inc,
                    "excluded": sorted(self.excl)}
        return {"kind": "boolean" if self.kind == "bool" else "string",
                "allowed": None if self.allowed is None else sorted(self.allowed, key=str),
                "excluded": sorted(self.excl, key=str)}


NUM_TYPES = {"long", "integer", "int", "double", "float", "decimal", "number"}


def make_domain(type_name: str, values=None) -> Domain:
    t = (type_name or "string").lower()
    if t in NUM_TYPES:
        return Domain("num", integer=t in {"long", "integer", "int"})
    if t == "boolean":
        return Domain("bool", allowed=frozenset([True, False]))
    if t == "enum" and values:
        return Domain("str", allowed=frozenset(values))
    return Domain("str")


def domain_from_literal(val) -> Domain:
    if isinstance(val, bool):
        return Domain("bool", allowed=frozenset([True, False]))
    if _is_num(val):
        return Domain("num", integer=isinstance(val, int))
    return Domain("str")
