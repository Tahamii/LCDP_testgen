"""Phase 3: coverage tracking for test cases.

Measures three kinds of coverage at the Test Case level (not the template level):
  1. Branch coverage     — every outgoing flow of every exclusive gateway was taken at least once
  2. Condition coverage  — every atomic condition (atom) in every constraint was True and False
  3. Domain class coverage — every equivalence class of every field domain was exercised

The tracker also produces `coverage_gaps` dicts that are fed back into the LLM prompt
so that subsequent rounds of test generation are targeted, not random.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .domain import Domain
from .simulator import SimResult, Simulator


# --------------------------------------------------------------------- data
@dataclass
class BranchGap:
    gateway_id: str
    flow_id: str
    taken: bool = False

    def to_dict(self):
        return {"gateway": self.gateway_id, "flow": self.flow_id, "taken": self.taken}


@dataclass
class ConditionGap:
    constraint_origin: str
    atom: str
    true_seen: bool = False
    false_seen: bool = False

    def to_dict(self):
        return {"origin": self.constraint_origin, "atom": self.atom,
                "trueSeen": self.true_seen, "falseSeen": self.false_seen}


@dataclass
class DomainClassGap:
    instance: str
    # each tuple is (kind, value) where kind ∈ {"min", "max", "inside", "boundary_out"}
    classes: List[Tuple[str, Any]] = field(default_factory=list)
    covered: Set[Tuple[str, Any]] = field(default_factory=set)

    def to_dict(self):
        return {"instance": self.instance,
                "classes": [{"kind": k, "value": v, "covered": (k, v) in self.covered}
                            for k, v in self.classes]}


# ------------------------------------------------------------------- tracker
class CoverageTracker:
    """Accumulates coverage across all accepted test cases for a single template."""

    def __init__(self, template: dict):
        self.template = template
        self.branches: Dict[Tuple[str, str], BranchGap] = {}
        self.conditions: Dict[Tuple[str, str], ConditionGap] = {}
        self.domain_classes: Dict[str, DomainClassGap] = {}
        self._init_branches()
        self._init_conditions()
        self._init_domain_classes()

    # ----------------------------------------------------------- init
    def _init_branches(self):
        """Every outgoing flow of every gateway is a branch that must be taken."""
        for c in self.template.get("constraints", []):
            origin = c.get("origin", "")
            if not origin.startswith("flow:"):
                continue
            flow_id = origin.split(":", 1)[1]
            # find the source gateway from the path metadata if available
            gw = self._gateway_for_flow(flow_id)
            key = (gw or "?", flow_id)
            self.branches[key] = BranchGap(gateway_id=gw or "?", flow_id=flow_id)

    def _gateway_for_flow(self, flow_id: str) -> Optional[str]:
        # template["path"] carries node types; we look for the gateway whose
        # outgoing flow id matches. This is best-effort because the template
        # only stores flow ids in "flows".
        for p in self.template.get("path", []):
            if p.get("type") == "exclusiveGateway":
                # we cannot resolve exact flow→gateway here without the Model;
                # the caller may inject it via attach_model()
                pass
        return None

    def attach_model(self, model):
        """Resolve gateway ids for branches (optional; improves reporting)."""
        for (gw, flow_id) in list(self.branches.keys()):
            for nid, node in model.nodes.items():
                if flow_id in node.outgoing and node.kind in (
                        "exclusiveGateway", "parallelGateway", "inclusiveGateway"):
                    old = self.branches.pop((gw, flow_id))
                    self.branches[(nid, flow_id)] = BranchGap(gateway_id=nid, flow_id=flow_id)
                    break

    def _init_conditions(self):
        """Each atom in each constraint is a condition that must be seen True and False."""
        for c in self.template.get("constraints", []):
            origin = c.get("origin", "")
            for atom in c.get("atoms", []):
                key = (origin, atom)
                self.conditions[key] = ConditionGap(constraint_origin=origin, atom=atom)

    def _init_domain_classes(self):
        """For every numeric field, define the equivalence classes to be exercised."""
        for f in self.template.get("fields", []):
            dom = f.get("domain", {})
            if dom.get("kind") != "number":
                continue
            instance = f["instance"]
            classes: List[Tuple[str, Any]] = []
            lo, hi = dom.get("min"), dom.get("max")
            lo_inc, hi_inc = dom.get("minInclusive", False), dom.get("maxInclusive", False)
            # suggestedValues already encode "inside" representatives
            for v in f.get("suggestedValues", []):
                classes.append(("inside", v))
            # boundaryValues encode the edges
            for b in f.get("boundaryValues", []):
                kind = "inside" if b.get("inside") else "boundary_out"
                if (kind, b["value"]) not in classes:
                    classes.append((kind, b["value"]))
            if classes:
                self.domain_classes[instance] = DomainClassGap(instance=instance, classes=classes)

    # -------------------------------------------------------- record
    def record(self, case: dict, result: SimResult):
        """Record one accepted test case and its concrete simulator run."""
        # 1. branches: which flows did the simulator actually take?
        taken_flows = set(result.flows)
        for key, gap in self.branches.items():
            if gap.flow_id in taken_flows:
                gap.taken = True
        # 2. conditions: evaluate each atom against the case's inputs
        env = dict(case.get("inputs", {}))
        env.update(result.variables)
        for key, gap in self.conditions.items():
            val = self._eval_atom(gap.atom, env)
            if val is True:
                gap.true_seen = True
            elif val is False:
                gap.false_seen = True
        # 3. domain classes: exact-match the input value against each class
        for instance, dg in self.domain_classes.items():
            if instance not in case.get("inputs", {}):
                continue
            v = case["inputs"][instance]
            for kind, cv in dg.classes:
                if v == cv and not isinstance(v, bool):
                    dg.covered.add((kind, cv))

    @staticmethod
    def _eval_atom(atom: str, env: Dict[str, Any]) -> Optional[bool]:
        """Best-effort evaluation of a stored atom string like `Price > 100`."""
        import re
        m = re.fullmatch(r"\s*([A-Za-z_][\w@]*)\s*(==|!=|<=|>=|<|>)\s*(.+?)\s*", atom)
        if not m:
            return None
        var, op, raw = m.group(1), m.group(2), m.group(3)
        if var not in env:
            return None
        v = env[var]
        try:
            lit = json.loads(raw.replace("'", '"'))
        except Exception:
            return None
        try:
            if op == "==":
                return v == lit
            if op == "!=":
                return v != lit
            if op == "<":
                return v < lit
            if op == "<=":
                return v <= lit
            if op == ">":
                return v > lit
            if op == ">=":
                return v >= lit
        except TypeError:
            return None
        return None

    # ---------------------------------------------------------- report
    def gaps(self) -> dict:
        """Return uncovered items; empty lists mean 100% coverage."""
        return {
            "uncoveredBranches": [g.to_dict() for g in self.branches.values() if not g.taken],
            "uncoveredConditions": [g.to_dict() for g in self.conditions.values()
                                    if not (g.true_seen and g.false_seen)],
            "uncoveredDomainClasses": [
                {"instance": dg.instance,
                 "classes": [{"kind": k, "value": v} for (k, v) in dg.classes if (k, v) not in dg.covered]}
                for dg in self.domain_classes.values()
                if any((k, v) not in dg.covered for (k, v) in dg.classes)
            ],
        }

    def coverage_percent(self) -> dict:
        total_b = len(self.branches)
        hit_b = sum(1 for g in self.branches.values() if g.taken)
        total_c = len(self.conditions)
        hit_c = sum(1 for g in self.conditions.values() if g.true_seen and g.false_seen)
        total_d = sum(len(dg.classes) for dg in self.domain_classes.values())
        hit_d = sum(len(dg.covered) for dg in self.domain_classes.values())
        pct = lambda a, b: round(100 * a / b, 1) if b else 100.0
        return {
            "branchCoveragePct": pct(hit_b, total_b),
            "conditionCoveragePct": pct(hit_c, total_c),
            "domainClassCoveragePct": pct(hit_d, total_d),
            "branches": {"covered": hit_b, "total": total_b},
            "conditions": {"covered": hit_c, "total": total_c},
            "domainClasses": {"covered": hit_d, "total": total_d},
        }

    def has_gaps(self) -> bool:
        g = self.gaps()
        return bool(g["uncoveredBranches"] or g["uncoveredConditions"] or g["uncoveredDomainClasses"])