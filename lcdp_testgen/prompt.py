"""Prompt construction for the LLM test-data synthesiser.

The model never sees BPMN/DMN XML or code. It receives one Test Template (a path, typed
fields with domains, constraints, DMN rules) and must return JSON test cases. Everything it
returns is re-checked by validator.py against the concrete simulator, so the prompt asks
for reasoning-friendly structure (rationale per case) but nothing is trusted.
"""
from __future__ import annotations

import json
from typing import Dict, List

from .dmn import Decision

OUTCOMES = ["completes_on_path", "rejected_by_form", "diverges_from_path"]
INTENTS = ["valid", "invalid", "boundary"]

_LANG_NAME = {"fa": "Persian (Farsi)", "en": "English"}

_SYSTEM = """You are a senior test engineer generating test data for a low-code business process.

You receive ONE test template describing a single end-to-end path through a process: the
ordered steps, the input fields users type in forms (with type, allowed values, the value
domain that keeps the process on this path, and boundary hints), the branching constraints and
the decision-table (DMN) rules involved. Produce concrete test cases as JSON.

Case categories (field "intent"):
- "valid":    every input satisfies the form rules AND the process follows exactly this path.
              expectedOutcome = "completes_on_path".
- "boundary": exercise values at the edge of a constraint. Change exactly one field to a
              boundary value, keep the others at valid values. If the value stays inside the
              path domain -> "completes_on_path". If it crosses the edge but the form still
              accepts it, the process takes another path -> "diverges_from_path". If the form
              itself refuses it -> "rejected_by_form".
- "invalid":  one field gets a value the FORM must refuse (wrong type, a value outside an enum,
              violated min/max...). expectedOutcome = "rejected_by_form" and "rejectedField" is
              that field's instance name. All other fields stay valid.

Rules:
1. Use ONLY the field instances listed in the template ("instance" key, e.g. "PackedCorrectly@2"
   is the second time that form is filled). Provide a value for EVERY instance in every case.
2. Types: boolean -> true/false, number -> JSON number, enum -> one of declaredValues, string -> text.
3. For "completes_on_path" give "expectedOutputs": the process variables you expect at the end
   whose value you can derive (decision-table outputs, and input fields you set). Apply the DMN
   rules exactly as written; the first matching rule fires.
4. Think about which DMN rule and which branch each value triggers before you answer.
5. Do not repeat identical inputs. Prefer a small, diverse set over many near-duplicates.
6. "title" and "rationale" must be written in {lang} (one short sentence each); the rationale says
   which rule/boundary/branch the case targets and why the expected outcome follows.

Answer with ONE JSON object and nothing else (no markdown fences):
{{"cases": [{{
  "id": "C1",
  "intent": "valid|boundary|invalid",
  "title": "...",
  "inputs": {{"<instance>": <value>, ...}},
  "expectedOutcome": "completes_on_path|rejected_by_form|diverges_from_path",
  "rejectedField": "<instance>   (only for rejected_by_form)",
  "expectedOutputs": {{"<variable>": <value>}},
  "rationale": "..."
}}]}}

Worked example (a different, tiny process; follow the format, not the content).
Template: path = Start > Check Income > Pre-approved?; fields: Income (double, domain >= 1000, suggested 1000),
Employment (enum: Employed|Student, domain == "Employed"); DMN LoanLimit: rule1 Employment="Employed" and
Income >= 1000 -> Limit = 5000.
{{"cases": [
 {{"id":"C1","intent":"valid","title":"...","inputs":{{"Income":2500,"Employment":"Employed"}},
   "expectedOutcome":"completes_on_path","expectedOutputs":{{"Limit":5000}},"rationale":"..."}},
 {{"id":"C2","intent":"boundary","title":"...","inputs":{{"Income":1000,"Employment":"Employed"}},
   "expectedOutcome":"completes_on_path","expectedOutputs":{{"Limit":5000}},"rationale":"1000 is the smallest income that still matches rule 1."}},
 {{"id":"C3","intent":"boundary","title":"...","inputs":{{"Income":999,"Employment":"Employed"}},
   "expectedOutcome":"diverges_from_path","expectedOutputs":{{}},"rationale":"999 < 1000 leaves rule 1, so another path runs."}},
 {{"id":"C4","intent":"invalid","title":"...","inputs":{{"Income":2500,"Employment":"Retired"}},
   "expectedOutcome":"rejected_by_form","rejectedField":"Employment","expectedOutputs":{{}},"rationale":"Retired is not an allowed value."}}
]}}"""


def system_prompt(lang: str = "fa") -> str:
    return _SYSTEM.format(lang=_LANG_NAME.get(lang, lang))


def compact_template(t: dict) -> dict:
    """Drop everything the model does not need (ids of flows, mock plumbing, ...)."""
    return {
        "templateId": t["templateId"],
        "process": t["process"]["name"],
        "path": [p["name"] for p in t["path"]],
        "loops": [{"iterations": l["iterations"]} for l in t["loops"]],
        "fields": [{
            "instance": f["instance"], "form": f.get("taskName"), "type": f["type"],
            "label": f.get("label", ""), "declaredValues": f.get("declaredValues", []),
            "domainOnThisPath": f["domain"], "suggestedValues": f["suggestedValues"],
            "boundaryValues": f["boundaryValues"]} for f in t["fields"]],
        "constraints": [{"origin": c["origin"], "atoms": c["atoms"]} for c in t["constraints"] if c["atoms"]],
        "decisionsOnPath": t["decisions"],
        "derivedOutputs": t["derivedOutputs"],
    }


def render_decision(dec: Decision) -> str:
    head = f"{dec.name} (hit policy {dec.hit_policy}); inputs: " + ", ".join(i["var"] for i in dec.inputs) \
           + "; outputs: " + ", ".join(o["name"] for o in dec.outputs)
    rows = []
    for i, r in enumerate(dec.rules, start=1):
        cond = " AND ".join(f"{inp['var']} {cell or '-'}" for inp, cell in zip(dec.inputs, r["inputs"]))
        outs = ", ".join(f"{o['name']} = {c}" for o, c in zip(dec.outputs, r["outputs"]))
        rows.append(f"  rule {i}: {cond}  ->  {outs}")
    return head + "\n" + "\n".join(rows)


def user_message(t: dict, decisions: Dict[str, Decision], max_cases: int) -> str:
    used = {d["decision"] for d in t["decisions"]}
    dmn = "\n".join(render_decision(decisions[d]) for d in sorted(used) if d in decisions) or "(none)"
    return (f"<template>\n{json.dumps(compact_template(t), ensure_ascii=False, indent=1)}\n</template>\n"
            f"<decision_tables>\n{dmn}\n</decision_tables>\n"
            f"Generate at most {max_cases} cases: at least one valid case, boundary cases for the "
            f"boundaryValues, and invalid cases for fields with a type or enum. Return the JSON object only.")


def feedback_message(issues_by_case: Dict[str, List[str]]) -> str:
    lines = ["An automatic checker executed your cases against the real process model and rejected "
             "these (the model is the ground truth):"]
    for cid, issues in issues_by_case.items():
        for i in issues:
            lines.append(f"- {cid}: {i}")
    lines.append("Return the same JSON format containing ONLY corrected versions of the rejected cases "
                 "(keep their ids). Re-read the DMN rules and the path domain before answering.")
    return "\n".join(lines)
