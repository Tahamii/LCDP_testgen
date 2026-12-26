"""Verification of LLM-proposed test cases. Nothing an LLM says is trusted.

Layers (each failure gets a stable code used by the metrics):
  PARSE / SCHEMA        malformed JSON or case structure
  UNKNOWN_FIELD         input for an instance that does not exist in the template  (hallucination)
  MISSING_FIELD         a template instance has no value
  INTENT_OUTCOME        outcome incompatible with the declared intent
  OUTCOME_MISMATCH      declared outcome differs from what the simulator actually does
  PATH_MISMATCH         case claims to follow the template path but the process takes another one
  ORACLE_MISMATCH       expectedOutputs / rejectedField contradict the simulator (deterministic DMN oracle)
  DUPLICATE             same inputs as an earlier accepted case
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from .prompt import INTENTS, OUTCOMES
from .simulator import COMPLETED, REJECTED, SimResult, Simulator

TOL = 1e-9


@dataclass
class Issue:
    code: str
    message: str

    def __str__(self):
        return f"[{self.code}] {self.message}"


def parse_llm_json(text: str) -> Tuple[List[dict], List[Issue]]:
    """Tolerant extraction of {"cases": [...]} (strips fences / chatter around the object)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b < a:
        return [], [Issue("PARSE", "no JSON object found in the answer")]
    try:
        data = json.loads(t[a:b + 1])
    except json.JSONDecodeError as e:
        return [], [Issue("PARSE", f"invalid JSON: {e}")]
    cases = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(cases, list):
        return [], [Issue("PARSE", 'top-level "cases" must be a list')]
    return cases, []


def check_structure(c: Any) -> List[Issue]:
    if not isinstance(c, dict):
        return [Issue("SCHEMA", "case is not an object")]
    out = []
    for k, typ in (("id", str), ("intent", str), ("title", str), ("inputs", dict),
                   ("expectedOutcome", str), ("rationale", str)):
        if not isinstance(c.get(k), typ):
            out.append(Issue("SCHEMA", f"{k} missing or not {typ.__name__}"))
    if out:
        return out
    if c["intent"] not in INTENTS:
        out.append(Issue("SCHEMA", f"intent must be one of {INTENTS}"))
    if c["expectedOutcome"] not in OUTCOMES:
        out.append(Issue("SCHEMA", f"expectedOutcome must be one of {OUTCOMES}"))
    if c.get("expectedOutputs") is not None and not isinstance(c.get("expectedOutputs"), dict):
        out.append(Issue("SCHEMA", "expectedOutputs must be an object"))
    if c["expectedOutcome"] == "rejected_by_form" and not isinstance(c.get("rejectedField"), str):
        out.append(Issue("SCHEMA", "rejected_by_form needs rejectedField"))
    return out


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= TOL
    return a == b


def actual_outcome(res: SimResult, template: dict) -> str:
    if res.outcome == COMPLETED:
        # a template is identified by its node path AND the decision-table rules it fires
        same = (res.path == [p["id"] for p in template["path"]]
                and [(d["decision"], d["rule"]) for d in res.decisions]
                == [(d["decision"], d["rule"]) for d in template["decisions"]])
        return "completes_on_path" if same else "diverges_from_path"
    if res.outcome == REJECTED:
        return "rejected_by_form"
    return f"stuck:{res.outcome}"


def verify_case(case: Any, template: dict, sim: Simulator, seen: set) -> Tuple[List[Issue], SimResult]:
    issues = check_structure(case)
    if issues:
        return issues, None
    instances = {f["instance"] for f in template["fields"]}
    inputs = case["inputs"]
    unknown = sorted(set(inputs) - instances)
    missing = sorted(instances - set(inputs))
    if unknown:
        issues.append(Issue("UNKNOWN_FIELD", f"unknown input(s) {unknown}; valid instances: {sorted(instances)}"))
    if missing:
        issues.append(Issue("MISSING_FIELD", f"no value for {missing}"))
    if unknown or missing:
        return issues, None

    intent, declared = case["intent"], case["expectedOutcome"]
    if (intent == "valid" and declared != "completes_on_path") or \
            (intent == "invalid" and declared != "rejected_by_form"):
        issues.append(Issue("INTENT_OUTCOME", f"intent {intent!r} cannot have outcome {declared!r}"))

    res = sim.run(inputs)
    actual = actual_outcome(res, template)
    if declared != actual:
        if declared == "completes_on_path" and actual == "diverges_from_path":
            issues.append(Issue("PATH_MISMATCH", "these inputs do not stay on the template (path + DMN rules); actual "
                                f"rules {[(d['decision'], d['rule']) for d in res.decisions]}, "
                                f"path: {' > '.join(res.path)}"))
        else:
            issues.append(Issue("OUTCOME_MISMATCH", f"declared {declared}, but the process {actual}"
                                                    + (f" ({res.reason})" if res.reason else "")))
    elif declared == "rejected_by_form" and case.get("rejectedField") != res.rejected_field:
        issues.append(Issue("ORACLE_MISMATCH", f"rejectedField is {case.get('rejectedField')!r}; the form "
                                                f"actually refuses {res.rejected_field!r} first ({res.reason})"))
    elif declared == "completes_on_path":
        for k, v in (case.get("expectedOutputs") or {}).items():
            if k not in res.variables:
                issues.append(Issue("ORACLE_MISMATCH", f"expected output {k!r} does not exist on this path"))
            elif not _same(res.variables[k], v):
                issues.append(Issue("ORACLE_MISMATCH", f"expected {k} = {v!r}, process computes {res.variables[k]!r}"))

    key = json.dumps(inputs, sort_keys=True, default=str)
    if key in seen:
        issues.append(Issue("DUPLICATE", "same inputs as an earlier case"))
    return issues, res


def build_assertions(case: dict, template: dict, res: SimResult) -> List[dict]:
    """Deterministic, executable assertions for phase 3 (derived from the simulator, not the LLM)."""
    outcome = case["expectedOutcome"]
    a = [{"type": "outcome", "expected": outcome}]
    if outcome == "completes_on_path":
        a.append({"type": "pathEquals", "expected": [p["name"] for p in template["path"]]})
        for k, v in sorted(res.variables.items()):
            if k in template["derivedOutputs"] or k in (case.get("expectedOutputs") or {}):
                a.append({"type": "variableEquals", "variable": k, "expected": v})
        for d in res.decisions:
            a.append({"type": "decisionRule", "decision": d["decision"], "expected": d["rule"]})
    elif outcome == "rejected_by_form":
        a.append({"type": "formRejects", "field": res.rejected_field})
    else:
        a.append({"type": "pathDiffers", "from": [p["name"] for p in template["path"]],
                  "actualPathIds": res.path})
    return a
