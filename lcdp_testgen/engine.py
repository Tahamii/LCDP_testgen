"""End-to-end path enumeration over a BPMN model with constraint accumulation.

* exclusive gateways  -> path replication per outgoing flow (earlier flows negated, default = all negated)
* parallel gateways   -> branches walked sequentially in document order (no interleavings)
* loops               -> every back edge may be taken at most `max_iterations` times
* DMN rules           -> every rule is a separate alternative; contradictions prune the path
* user-task variables -> versioned per visit, so a loop can ask for a different input each time
"""
from __future__ import annotations
import operator
from itertools import product
from typing import Dict, List

from numpy import var

from . import conditions as C
from .bpmn import Model
from .dmn import Decision, parse_unary, literal
from .domain import Domain, make_domain, domain_from_literal

_OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
        ">": operator.gt, ">=": operator.ge}


class State:
    def __init__(self):
        self.path: List[str] = []
        self.flows: List[str] = []
        self.domains: Dict[str, Domain] = {}
        self.cur: Dict[str, str] = {}         # variable -> current instance name
        self.versions: Dict[str, int] = {}
        self.known: Dict[str, object] = {}    # constants produced by DMN outputs
        self.conds: List[dict] = []
        self.decisions: List[dict] = []
        self.inputs: List[dict] = []
        self.mocks: List[dict] = []
        self.edge_counts: Dict[str, int] = {}
        self.loops: List[dict] = []

    def clone(self) -> "State":
        s = State.__new__(State)
        s.path, s.flows = list(self.path), list(self.flows)
        s.domains, s.cur, s.versions = dict(self.domains), dict(self.cur), dict(self.versions)
        s.known = dict(self.known)
        s.conds, s.decisions = list(self.conds), list(self.decisions)
        s.inputs, s.mocks = list(self.inputs), list(self.mocks)
        s.edge_counts, s.loops = dict(self.edge_counts), list(self.loops)
        return s

    def signature(self):
        return (tuple(self.path), tuple((d["task"], d["rule"]) for d in self.decisions),
                tuple(sorted((k, repr(v)) for k, v in self.domains.items())))


class Walker:
    def __init__(self, model: Model, decisions: Dict[str, Decision], max_iterations: int = 1):
        self.m, self.decisions, self.max_iter = model, decisions, max_iterations
        self.warnings: List[str] = list(model.warnings)
        self.back_edges = self._find_back_edges()

    def _find_back_edges(self):
        """Static DFS: an edge into a node that is still on the DFS stack closes a cycle."""
        start = next(n.id for n in self.m.nodes.values() if n.kind == "startEvent")
        color, back = {}, set()
        stack = [(start, iter(self.m.nodes[start].outgoing))]
        color[start] = 1
        while stack:
            nid, it = stack[-1]
            fid = next(it, None)
            if fid is None:
                color[nid] = 2
                stack.pop()
                continue
            tgt = self.m.flows[fid].tgt
            if color.get(tgt) == 1:
                back.add(fid)
            elif tgt not in color:
                color[tgt] = 1
                stack.append((tgt, iter(self.m.nodes[tgt].outgoing)))
        return back

    # ---------------------------------------------------------------- run
    def run(self) -> List[State]:
        starts = [n for n in self.m.nodes.values() if n.kind == "startEvent"]
        if len(starts) != 1:
            raise ValueError("exactly one start event is required")
        seen, out = set(), []
        for st in self.walk(starts[0].id, State(), frozenset()):
            sig = st.signature()
            if sig not in seen:
                seen.add(sig)
                out.append(st)
        return out

    # --------------------------------------------------------------- walk
    def walk(self, nid, st, stop):
        if nid in stop:
            return [st]
        node = self.m.nodes[nid]
        st = st.clone()
        st.path.append(nid)
        if node.kind in ("startEvent", "userTask"):
            if not self.enter_form(node, st):
                return []
        elif node.kind == "serviceTask":
            st.mocks.append({"taskId": node.id, "taskName": node.name, "implementation": node.implementation})
        if node.kind == "endEvent" or not node.outgoing:
            return [st]
        if node.kind == "businessRuleTask":
            res = []
            for s2 in self.apply_decision(node, st):
                res.extend(self.advance(node, s2, stop))
            return res
        return self.advance(node, st, stop)

    def advance(self, node, st, stop):
        outs = node.outgoing
        if len(outs) == 1:
            return self.follow(outs[0], st, stop)
        if node.kind == "exclusiveGateway":
            return self.split(node, st, stop)
        if node.kind in ("inclusiveGateway", "eventBasedGateway"):
            raise NotImplementedError(node.kind)
        return self.fork(node, st, stop)       # parallel gateway or implicit parallel split

    def follow(self, fid, st, stop):
        flow = self.m.flows[fid]
        st = st.clone()
        st.flows.append(fid)
        if fid in self.back_edges:                               # back edge -> loop
            n = st.edge_counts.get(fid, 0)
            if n >= self.max_iter:
                return []
            st.edge_counts[fid] = n + 1
            st.loops.append({"entry": flow.tgt, "backEdge": fid, "decisionNode": self._loop_decision(st)})
        return self.walk(flow.tgt, st, stop)

    def _loop_decision(self, st):
        for nid in reversed(st.path):
            n = self.m.nodes[nid]
            if n.kind == "exclusiveGateway" and len(n.outgoing) > 1:
                return nid
        return None

    # --------------------------------------------------- parallel gateway
    def fork(self, node, st, stop):
        join = self.find_join(node)
        inner_stop = stop | {join} if join else stop
        results = [st]
        for fid in node.outgoing:
            nxt = []
            for s in results:
                nxt.extend(self.follow(fid, s, inner_stop))
            results = nxt
        if not join:
            return results
        final = []
        for s in results:
            final.extend(self.walk(join, s, stop))
        return final

    def find_join(self, fork):
        dists = []
        for fid in fork.outgoing:
            d, frontier, seen = {}, [self.m.flows[fid].tgt], 0
            level = {self.m.flows[fid].tgt}
            while level:
                for n in level:
                    d.setdefault(n, seen)
                nxt = set()
                for n in level:
                    for of in self.m.nodes[n].outgoing:
                        t = self.m.flows[of].tgt
                        if t not in d and t != fork.id:
                            nxt.add(t)
                level, seen = nxt, seen + 1
            dists.append(d)
        cands = [n for n in dists[0] if all(n in d for d in dists)
                 and self.m.nodes[n].kind == "parallelGateway" and len(self.m.nodes[n].incoming) > 1]
        return min(cands, key=lambda n: sum(d[n] for d in dists)) if cands else None

    # -------------------------------------------------- exclusive gateway
    def _ast(self, flow):
        if not flow.condition:
            return None
        try:
            return C.parse(flow.condition)
        except C.Unsupported as e:
            self.warnings.append(f"flow {flow.id}: unsupported condition ({e}); treated as unconstrained")
            return None

    def split(self, node, st, stop):
        default = node.default if node.default in node.outgoing else None
        order = [f for f in node.outgoing if f != default] + ([default] if default else [])
        earlier, results = [], []
        for fid in order:
            flow = self.m.flows[fid]
            ast = self._ast(flow)
            alts = [[]] if (fid == default or ast is None) else C.to_dnf(ast)
            for prev in earlier:                              # earlier flows were not taken
                alts = C.dnf_and(alts, C.to_dnf(prev, neg=True))
            if ast is not None and fid != default:
                earlier.append(ast)
            elif fid == default:
                pass
            for atoms in alts:
                s = st.clone()
                if self.apply_atoms(s, atoms, f"flow:{fid}", flow.condition if fid != default else "default"):
                    results.extend(self.follow(fid, s, stop))
        return results

    # ----------------------------------------------------- constraints
    def compare_known(self, known, op, val):
        try:
            return _OPS[op](known, val) if op in ("==", "!=") or (
                isinstance(known, (int, float)) and isinstance(val, (int, float))) else False
        except TypeError:
            return False

    def apply_atoms(self, st, atoms, origin, expr):
        for var, op, val in atoms:
            if var in st.known:
                if not self.compare_known(st.known[var], op, val):
                    return False
                continue
            inst = st.cur.get(var, var)
            dom = st.domains.get(inst) or domain_from_literal(val)
            if op == "in":
                new = dom.apply("in", val)
            else:
                new = dom.apply(op, val)
            if new is None:
                return False
            st.domains[inst] = new
        if atoms or expr:
            st.conds.append({"origin": origin, "expr": expr,
                             "atoms": [f"{st.cur.get(v, v)} {o} {self._fmt(x)}" for v, o, x in atoms]})
        return True

    @staticmethod
    def _fmt(v):
        if isinstance(v, frozenset):
            return "{" + ", ".join(sorted(map(str, v))) + "}"
        return repr(v) if isinstance(v, str) else str(v).lower() if isinstance(v, bool) else str(v)

    # ------------------------------------------------------------- forms
    def enter_form(self, node, st):
        for f in node.fields:
            name = f["name"]
            v = st.versions.get(name, 0) + 1
            st.versions[name] = v
            inst = name if v == 1 else f"{name}@{v}"
            st.cur[name] = inst
            st.known.pop(name, None)
            dom = make_domain(f["type"], f["values"])
            for key, op in (("min", ">="), ("max", "<=")):
                cfg = f["validation"].get(key)
                if cfg is not None and dom.kind == "num":
                    dom = dom.apply(op, float(cfg) if "." in cfg else int(cfg))
            st.domains[inst] = dom
            st.inputs.append({"instance": inst, "name": name, "task": node.id, "taskName": node.name,
                              "iteration": v, "type": f["type"], "label": f["label"],
                              "declaredValues": f["values"]})
        return True

    # --------------------------------------------------------------- DMN
    def apply_decision(self, node, st):
        dec = self.decisions.get(node.decision_ref)
        print(f"DEBUG apply_decision: node={node.id}, dec={dec.id if dec else None}, inputs={[i['var'] for i in dec.inputs] if dec else None}")
        if dec is None:
            self.warnings.append(f"task {node.id}: decision {node.decision_ref!r} not found; skipped")
            return [st]
        out = []
        base_domains = dict(st.domains)
        for inp in dec.inputs:
            var = inp["var"]
            if var not in base_domains and var not in st.known:
                base_domains[var] = make_domain(inp["type"])
        for idx, rule in enumerate(dec.rules, start=1):
            per_input = [parse_unary(cell) for cell in rule["inputs"]]
            for combo in product(*per_input):
                s = st.clone()
                ok = True
                for inp, atoms in zip(dec.inputs, combo):
                    ok = self.apply_atoms(s, [(inp["var"], op, v) for op, v in atoms],
                                          f"dmn:{dec.id}/rule{idx}",
                                          None) and ok
                    if not ok:
                        break
                if not ok:
                    continue
                for o, cell in zip(dec.outputs, rule["outputs"]):
                    s.known[o["name"]] = literal(cell)
                s.decisions.append({"task": node.id, "decision": dec.id, "rule": idx,
                                    "outputs": {o["name"]: literal(c) for o, c in zip(dec.outputs, rule["outputs"])}})
                out.append(s)
        return out
