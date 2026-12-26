"""BPMN 2.0 XML reader (namespace-agnostic, Camunda extensions for forms / decisionRef)."""
from __future__ import annotations
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from .dmn import local, kids

ACTIVITY_KINDS = {"task", "userTask", "serviceTask", "businessRuleTask", "scriptTask",
                  "manualTask", "sendTask", "receiveTask", "callActivity"}
EVENT_KINDS = {"startEvent", "endEvent", "intermediateCatchEvent", "intermediateThrowEvent"}
GATEWAY_KINDS = {"exclusiveGateway", "parallelGateway", "inclusiveGateway", "eventBasedGateway"}


def attr(el, name):
    for k, v in el.attrib.items():
        if local(k) == name:
            return v
    return None


@dataclass
class Node:
    id: str
    kind: str
    name: str
    incoming: List[str] = field(default_factory=list)
    outgoing: List[str] = field(default_factory=list)
    default: Optional[str] = None
    decision_ref: Optional[str] = None
    implementation: Optional[str] = None
    fields: List[dict] = field(default_factory=list)     # form fields declared on this node


@dataclass
class Flow:
    id: str
    src: str
    tgt: str
    condition: Optional[str] = None
    name: str = ""


@dataclass
class Model:
    process_id: str
    process_name: str
    nodes: Dict[str, Node]
    flows: Dict[str, Flow]
    warnings: List[str] = field(default_factory=list)


def _form_fields(el):
    out = []
    for fd in el.iter():
        if local(fd.tag) != "formField":
            continue
        f = {"name": fd.get("id"), "type": fd.get("type") or "string",
             "label": fd.get("label") or "", "values": [], "validation": {}}
        for v in fd:
            if local(v.tag) == "value":
                f["values"].append(v.get("id"))
            elif local(v.tag) == "validation":
                for c in v:
                    if local(c.tag) == "constraint":
                        f["validation"][c.get("name")] = c.get("config")
        out.append(f)
    return out


def parse_bpmn(path) -> Model:
    root = ET.parse(path).getroot()
    proc = next(e for e in root.iter() if local(e.tag) == "process")
    nodes, flows, warnings = {}, {}, []
    for el in proc:
        kind = local(el.tag)
        if kind == "sequenceFlow":
            cond = next((c for c in el if local(c.tag) == "conditionExpression"), None)
            flows[el.get("id")] = Flow(el.get("id"), el.get("sourceRef"), el.get("targetRef"),
                                      (cond.text or "").strip() if cond is not None else None,
                                      el.get("name") or "")
        elif kind in ACTIVITY_KINDS | EVENT_KINDS | GATEWAY_KINDS:
            if kind in ("inclusiveGateway", "eventBasedGateway"):
                warnings.append(f"{kind} {el.get('id')} is not supported in phase 1")
            nodes[el.get("id")] = Node(
                el.get("id"), kind, el.get("name") or el.get("id"),
                default=el.get("default"),
                decision_ref=attr(el, "decisionRef"),
                implementation=attr(el, "class") or attr(el, "delegateExpression") or attr(el, "expression"),
                fields=_form_fields(el) if kind in ("startEvent", "userTask") else [])
    for f in flows.values():
        nodes[f.src].outgoing.append(f.id)
        nodes[f.tgt].incoming.append(f.id)
    return Model(proc.get("id"), proc.get("name") or proc.get("id"), nodes, flows, warnings)
