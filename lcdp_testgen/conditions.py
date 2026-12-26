"""Parser for BPMN condition expressions (JUEL-like subset) -> DNF of atomic comparisons.

Supported: ||, &&, !, parentheses, comparisons of ONE variable with ONE literal,
bare boolean variables, true/false. Anything else raises Unsupported; the caller
then treats the condition as unconstrained and records a warning.
"""
from __future__ import annotations
import re
from itertools import product
from .domain import INVERT


class Unsupported(Exception):
    pass


_TOKEN = re.compile(
    r"\s*(?:(?P<num>-?\d+(?:\.\d+)?)|(?P<str>'[^']*'|\"[^\"]*\")"
    r"|(?P<op>&&|\|\||==|!=|<=|>=|<|>|!|\(|\))|(?P<id>[A-Za-z_][\w.]*))"
)
_WORD_OPS = {"and": "&&", "or": "||", "not": "!", "eq": "==", "ne": "!=",
             "lt": "<", "gt": ">", "le": "<=", "ge": ">="}
_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}


def strip_expr(text: str) -> str:
    t = text.strip()
    if (t.startswith("${") or t.startswith("#{")) and t.endswith("}"):
        t = t[2:-1]
    return t.strip()


def tokenize(src: str):
    pos, out = 0, []
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m or m.end() == pos:
            if src[pos:].strip() == "":
                break
            raise Unsupported(f"cannot tokenize near {src[pos:pos + 12]!r}")
        pos = m.end()
        if m.group("num") is not None:
            s = m.group("num")
            out.append(("lit", float(s) if "." in s else int(s)))
        elif m.group("str") is not None:
            out.append(("lit", m.group("str")[1:-1]))
        elif m.group("op") is not None:
            out.append(("op", m.group("op")))
        else:
            w = m.group("id")
            if w in _WORD_OPS:
                out.append(("op", _WORD_OPS[w]))
            elif w in ("true", "false"):
                out.append(("lit", w == "true"))
            elif w == "null":
                raise Unsupported("null literal")
            else:
                out.append(("id", w))
    return out


class _Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def eat(self):
        if self.i >= len(self.t):
            raise Unsupported("unexpected end")
        tok = self.t[self.i]
        self.i += 1
        return tok

    def parse(self):
        ast = self.or_()
        if self.i != len(self.t):
            raise Unsupported("trailing tokens")
        return ast

    def or_(self):
        a = self.and_()
        while self.peek() == ("op", "||"):
            self.eat()
            a = ("or", a, self.and_())
        return a

    def and_(self):
        a = self.not_()
        while self.peek() == ("op", "&&"):
            self.eat()
            a = ("and", a, self.not_())
        return a

    def not_(self):
        if self.peek() == ("op", "!"):
            self.eat()
            return ("not", self.not_())
        return self.cmp_()

    def cmp_(self):
        if self.peek() == ("op", "("):
            self.eat()
            a = self.or_()
            if self.eat() != ("op", ")"):
                raise Unsupported("missing )")
            return a
        left = self.eat()
        k, v = self.peek()
        if k == "op" and v in ("==", "!=", "<", "<=", ">", ">="):
            self.eat()
            right = self.eat()
            if left[0] == "id" and right[0] == "lit":
                return ("cmp", left[1], v, right[1])
            if left[0] == "lit" and right[0] == "id":
                return ("cmp", right[1], _FLIP[v], left[1])
            raise Unsupported("comparison must be variable vs literal")
        if left[0] == "id":
            return ("cmp", left[1], "==", True)
        if left[0] == "lit" and isinstance(left[1], bool):
            return ("const", left[1])
        raise Unsupported("bare literal")


def parse(expr: str):
    return _Parser(tokenize(strip_expr(expr))).parse()


def dnf_and(a, b):
    return [x + y for x, y in product(a, b)]


def to_dnf(ast, neg=False):
    """DNF: list of conjunctions; each conjunction is a list of (var, op, value)."""
    kind = ast[0]
    if kind == "const":
        return [[]] if ast[1] != neg else []
    if kind == "cmp":
        _, var, op, val = ast
        return [[(var, INVERT[op] if neg else op, val)]]
    if kind == "not":
        return to_dnf(ast[1], not neg)
    left, right = to_dnf(ast[1], neg), to_dnf(ast[2], neg)
    conj = (kind == "and") != neg          # De Morgan
    return dnf_and(left, right) if conj else left + right
