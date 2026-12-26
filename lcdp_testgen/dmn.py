"""Minimal DMN decision-table reader (namespace-agnostic; Camunda-style DMN 1.x)."""
from __future__ import annotations
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def kids(el, name):
    return [c for c in el if local(c.tag) == name]


def text_of(el) -> str:
    t = next((x for x in el.iter() if local(x.tag) == "text"), None)
    return (t.text or "").strip() if t is not None else ""


@dataclass
class Decision:
    id: str
    name: str
    hit_policy: str
    inputs: List[dict] = field(default_factory=list)    # {label, var, type}
    outputs: List[dict] = field(default_factory=list)   # {name, type}
    rules: List[dict] = field(default_factory=list)     # {inputs:[str], outputs:[str]}


def parse_dmn(path) -> Dict[str, Decision]:
    root = ET.parse(path).getroot()
    result = {}
    for dec in root.iter():
        if local(dec.tag) != "decision":
            continue
        table = next((c for c in dec if local(c.tag) == "decisionTable"), None)
        if table is None:
            continue
        d = Decision(dec.get("id"), dec.get("name") or dec.get("id"),
                     (table.get("hitPolicy") or "UNIQUE").upper())
        for inp in kids(table, "input"):
            expr = kids(inp, "inputExpression")[0]
            d.inputs.append({"label": inp.get("label") or "", "var": text_of(expr),
                             "type": expr.get("typeRef") or "string"})
        for o in kids(table, "output"):
            d.outputs.append({"name": o.get("name") or o.get("label"), "type": o.get("typeRef") or "string"})
        for r in kids(table, "rule"):
            d.rules.append({"inputs": [text_of(e) for e in kids(r, "inputEntry")],
                            "outputs": [text_of(e) for e in kids(r, "outputEntry")]})
        result[d.id] = d
    return result


_NUM = r"-?\d+(?:\.\d+)?"


def literal(text: str):
    t = text.strip()
    if t in ("true", "false"):
        return t == "true"
    if re.fullmatch(_NUM, t):
        return float(t) if "." in t else int(t)
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        return t[1:-1]
    return t


def _split_top(text):
    parts, cur, quote, depth = [], "", None, 0
    for ch in text:
        if quote:
            cur += ch
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            cur += ch
        elif ch in "[(":
            depth += 1
            cur += ch
        elif ch in "])":
            depth -= 1
            cur += ch
        elif ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return [p.strip() for p in parts]


def parse_unary(text: str):
    """Unary-test cell -> list of alternatives; an alternative is a list of (op, value).
    '-' or empty means any value -> [[]]."""
    t = (text or "").strip()
    if t in ("", "-"):
        return [[]]
    alts, literals = [], []
    for p in _split_top(t):
        m = re.fullmatch(r"(<=|>=|<|>|!=|=)\s*(.+)", p)
        if m:
            alts.append([("==" if m.group(1) == "=" else m.group(1), literal(m.group(2)))])
            continue
        m = re.fullmatch(rf"([\[\(\]]?)\s*({_NUM})\s*\.\.\s*({_NUM})\s*([\]\)\[]?)", p)
        if m:
            lo_inc, hi_inc = m.group(1) in ("[", ""), m.group(4) in ("]", "")
            alts.append([(">=" if lo_inc else ">", literal(m.group(2))),
                         ("<=" if hi_inc else "<", literal(m.group(3)))])
            continue
        if p.startswith("not("):
            raise ValueError("not(...) unary tests are not supported yet")
        literals.append(literal(p))
    if literals:
        alts.insert(0, [("==", literals[0])] if len(literals) == 1 else [("in", frozenset(literals))])
    return alts
