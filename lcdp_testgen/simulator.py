"""Concrete (non-symbolic) execution of a BPMN + DMN model.

Phase 1 reasons *symbolically* about paths. Phase 2 needs the opposite: given concrete
input values, which path does the process really take and what does it output?  That
answer is the deterministic oracle used to verify everything an LLM proposes.

Semantics mirror engine.Walker so path ids are directly comparable with template["path"]:
parallel branches are walked sequentially (document order) up to their join, exclusive
gateways take the first true flow (else the default), user-task inputs are versioned per
visit (`Name`, `Name@2`, ...). Service tasks are treated as no-ops (mocks are phase 3).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import conditions as C
from .bpmn import Model
from .dmn import Decision, literal, parse_unary
from .engine import Walker

COMPLETED = "completed"
REJECTED = "rejected_by_form"
NO_RULE = "no_matching_rule"
NO_FLOW = "no_outgoing_flow"
MISSING = "missing_input"
STEP_LIMIT = "step_limit"


class SimError(Exception):
    """Evaluation problem (undefined variable, type clash in an ordering comparison...)."""


class _Halt(Exception):
    def __init__(self, outcome, reason, field=None):
        super().__init__(reason)
        self.outcome, self.reason, self.field = outcome, reason, field


@dataclass
class SimResult:
    outcome: str
    path: List[str] = field(default_factory=list)          # node ids
    flows: List[str] = field(default_factory=list)
    variables: Dict[str, Any] = field(default_factory=dict)
    decisions: List[dict] = field(default_factory=list)    # [{decision, rule, outputs}]
    rejected_field: Optional[str] = None
    reason: str = ""


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def compare(a, op, b) -> bool:
    if op == "in":
        return a in b
    if op in ("==", "!="):
        same = (a == b) and (isinstance(a, bool) == isinstance(b, bool))
        return same if op == "==" else not same
    if not (_num(a) and _num(b)):
        raise SimError(f"ordering comparison {a!r} {op} {b!r} needs two numbers")
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]


def eval_ast(ast, env: Dict[str, Any]) -> bool:
    k = ast[0]
    if k == "const":
        return ast[1]
    if k == "cmp":
        _, var, op, val = ast
        if var not in env:
            raise SimError(f"undefined variable {var}")
        return compare(env[var], op, val)
    if k == "not":
        return not eval_ast(ast[1], env)
    if k == "and":
        return eval_ast(ast[1], env) and eval_ast(ast[2], env)
    if k == "or":
        return eval_ast(ast[1], env) or eval_ast(ast[2], env)
    raise SimError(f"unknown ast node {k}")


def cell_matches(cell: str, value) -> bool:
    try:
        alts = parse_unary(cell)
    except ValueError as e:
        raise SimError(str(e))
    return any(all(compare(value, op, v) for op, v in atoms) for atoms in alts)


def eval_decision(dec: Decision, env: Dict[str, Any]):
    """First matching rule (UNIQUE / FIRST / ANY) -> (rule_number, outputs) or (None, {})."""
    for idx, rule in enumerate(dec.rules, start=1):
        ok = True
        for inp, cell in zip(dec.inputs, rule["inputs"]):
            if (cell or "").strip() in ("", "-"):
                continue
            if inp["var"] not in env:
                raise SimError(f"decision {dec.id}: undefined input {inp['var']}")
            if not cell_matches(cell, env[inp["var"]]):
                ok = False
                break
        if ok:
            return idx, {o["name"]: literal(c) for o, c in zip(dec.outputs, rule["outputs"])}
    return None, {}


def check_form_value(f: dict, value) -> Optional[str]:
    """Return a rejection reason, or None when the Camunda-style form field accepts `value`."""
    t = (f.get("type") or "string").lower()
    val = f.get("validation") or {}
    if value is None:
        return "empty value"
    if t == "boolean":
        return None if isinstance(value, bool) else f"expected boolean, got {value!r}"
    if t in ("long", "int", "integer"):
        if isinstance(value, bool) or not isinstance(value, int):
            return f"expected integer, got {value!r}"
    elif t in ("double", "float", "decimal", "number"):
        if not _num(value):
            return f"expected number, got {value!r}"
    elif t == "enum":
        if value not in (f.get("values") or []):
            return f"{value!r} is not one of {f.get('values')}"
    else:
        if not isinstance(value, str):
            return f"expected text, got {value!r}"
    try:
        if "min" in val and _num(value) and value < float(val["min"]):
            return f"{value} < min {val['min']}"
        if "max" in val and _num(value) and value > float(val["max"]):
            return f"{value} > max {val['max']}"
        if isinstance(value, str):
            if "minlength" in val and len(value) < int(val["minlength"]):
                return f"shorter than minlength {val['minlength']}"
            if "maxlength" in val and len(value) > int(val["maxlength"]):
                return f"longer than maxlength {val['maxlength']}"
            if "required" in val and value == "":
                return "required"
    except ValueError:
        pass
    return None


class Simulator:
    def __init__(self, model: Model, decisions: Dict[str, Decision], max_steps: int = 300):
        self.m, self.decisions, self.max_steps = model, decisions, max_steps
        self._helper = Walker(model, decisions)           # reuse find_join
        self._start = next(n.id for n in model.nodes.values() if n.kind == "startEvent")

    # ------------------------------------------------------------------ api
    def run(self, inputs: Dict[str, Any]) -> SimResult:
        r = SimResult(COMPLETED)
        self._versions: Dict[str, int] = {}
        self._steps = 0
        self._inputs, self._r = inputs, r
        old = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old, 10000))
        try:
            self._walk(self._start, frozenset())
        except _Halt as h:
            r.outcome, r.reason, r.rejected_field = h.outcome, h.reason, h.field
        except SimError as e:
            r.outcome, r.reason = NO_FLOW, str(e)
        finally:
            sys.setrecursionlimit(old)
        return r

    # ------------------------------------------------------------- internals
    def _walk(self, nid, stop):
        if nid in stop:
            return
        self._steps += 1
        if self._steps > self.max_steps:
            raise _Halt(STEP_LIMIT, f"more than {self.max_steps} steps (endless loop?)")
        node, r = self.m.nodes[nid], self._r
        r.path.append(nid)
        if node.kind in ("startEvent", "userTask"):
            self._form(node)
        if node.kind == "endEvent" or not node.outgoing:
            return
        if node.kind == "businessRuleTask":
            self._decide(node)
        outs = node.outgoing
        if len(outs) == 1:
            return self._follow(outs[0], stop)
        if node.kind == "exclusiveGateway":
            return self._exclusive(node, stop)
        join = self._helper.find_join(node)
        inner = stop | {join} if join else stop
        for fid in outs:
            self._follow(fid, inner)
        if join:
            self._walk(join, stop)

    def _follow(self, fid, stop):
        self._r.flows.append(fid)
        self._walk(self.m.flows[fid].tgt, stop)

    def _exclusive(self, node, stop):
        default = node.default if node.default in node.outgoing else None
        for fid in [f for f in node.outgoing if f != default]:
            flow = self.m.flows[fid]
            if not flow.condition:
                return self._follow(fid, stop)
            try:
                ast = C.parse(flow.condition)
            except C.Unsupported as e:
                raise SimError(f"flow {fid}: unsupported condition ({e})")
            if eval_ast(ast, self._r.variables):
                return self._follow(fid, stop)
        if default:
            return self._follow(default, stop)
        raise _Halt(NO_FLOW, f"no outgoing flow of {node.id} is enabled")

    def _form(self, node):
        for f in node.fields:
            name = f["name"]
            v = self._versions.get(name, 0) + 1
            self._versions[name] = v
            inst = name if v == 1 else f"{name}@{v}"
            if inst not in self._inputs:
                raise _Halt(MISSING, f"no input value for {inst}", inst)
            value = self._inputs[inst]
            why = check_form_value(f, value)
            if why:
                raise _Halt(REJECTED, f"{inst}: {why}", inst)
            self._r.variables[name] = value

    def _decide(self, node):
        dec = self.decisions.get(node.decision_ref)
        if dec is None:
            return
        idx, outs = eval_decision(dec, self._r.variables)
        if idx is None:
            raise _Halt(NO_RULE, f"decision {dec.id}: no rule matches")
        self._r.variables.update(outs)
        self._r.decisions.append({"decision": dec.id, "rule": idx, "outputs": outs})
