"""Turn walker states into Test Template documents (schema v0.1) and report coverage."""
from __future__ import annotations
from typing import Dict, List

from .bpmn import Model
from .dmn import Decision
from .engine import State

SCHEMA_VERSION = "0.1"
INTENTS = ["valid", "invalid", "boundary"]


def build_template(idx: int, st: State, model: Model) -> dict:
    fields, declared = [], set()
    for inp in st.inputs:
        dom = st.domains[inp["instance"]]
        inside, boundary = dom.suggestions()
        declared.add(inp["instance"])
        fields.append({**inp, "source": f"form:{inp['task']}", "domain": dom.to_dict(),
                       "suggestedValues": inside, "boundaryValues": boundary})
    for inst, dom in st.domains.items():
        if inst not in declared:                                 # constrained but undeclared variable
            inside, boundary = dom.suggestions()
            fields.append({"instance": inst, "name": inst, "task": None, "taskName": None, "iteration": 1,
                           "type": dom.kind, "label": "", "declaredValues": [], "source": "process-variable",
                           "domain": dom.to_dict(), "suggestedValues": inside, "boundaryValues": boundary})
    names = [model.nodes[n].name for n in st.path]
    loops = {}
    for lp in st.loops:
        e = loops.setdefault(lp["backEdge"], {**lp, "iterations": 0})
        e["iterations"] += 1
    return {
        "schemaVersion": SCHEMA_VERSION,
        "templateId": f"TT-{idx:03d}",
        "process": {"id": model.process_id, "name": model.process_name},
        "path": [{"id": n, "name": model.nodes[n].name, "type": model.nodes[n].kind} for n in st.path],
        "flows": st.flows,
        "loops": list(loops.values()),
        "decisions": st.decisions,
        "fields": fields,
        "constraints": st.conds,
        "derivedOutputs": st.known,
        "mocks": [{**m, "mock": None} for m in st.mocks],
        "testIntents": INTENTS,
        "oracle": {"expectedPath": names, "expectedOutputs": st.known, "assertions": []},
        "cases": [],
    }


def coverage(templates: List[dict], model: Model, decisions: Dict[str, Decision]) -> dict:
    nodes = {p["id"] for t in templates for p in t["path"]}
    flows = {f for t in templates for f in t["flows"]}
    rules_total = {(d.id, i) for d in decisions.values() for i in range(1, len(d.rules) + 1)}
    rules_hit = {(x["decision"], x["rule"]) for t in templates for x in t["decisions"]}
    def pct(a, b):
        return round(100 * a / b, 1) if b else 100.0
    return {
        "templates": len(templates),
        "nodeCoverage": {"covered": len(nodes), "total": len(model.nodes), "percent": pct(len(nodes), len(model.nodes))},
        "flowCoverage": {"covered": len(flows), "total": len(model.flows), "percent": pct(len(flows), len(model.flows))},
        "dmnRuleCoverage": {"covered": len(rules_hit), "total": len(rules_total), "percent": pct(len(rules_hit), len(rules_total)),
                            "uncovered": sorted(f"{d}/rule{r}" for d, r in rules_total - rules_hit)},
        "uncoveredNodes": sorted(set(model.nodes) - nodes),
        "uncoveredFlows": sorted(set(model.flows) - flows),
    }


_REQUIRED = {"schemaVersion": str, "templateId": str, "process": dict, "path": list, "flows": list,
             "loops": list, "decisions": list, "fields": list, "constraints": list, "derivedOutputs": dict,
             "mocks": list, "testIntents": list, "oracle": dict, "cases": list}


def validate_template(t: dict) -> List[str]:
    """Lightweight structural validation (mirrors schema/test_template.schema.json)."""
    errs = []
    for k, typ in _REQUIRED.items():
        if k not in t:
            errs.append(f"missing key {k}")
        elif not isinstance(t[k], typ):
            errs.append(f"{k} must be {typ.__name__}")
    for f in t.get("fields", []):
        for k in ("instance", "name", "type", "domain", "suggestedValues", "boundaryValues"):
            if k not in f:
                errs.append(f"field {f.get('instance')} missing {k}")
    if t.get("path") and t["path"][0]["type"] != "startEvent":
        errs.append("path must begin with a startEvent")
    return errs
