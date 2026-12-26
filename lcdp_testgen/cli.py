"""Phase 1:  python -m lcdp_testgen [analyze] --bpmn M.bpmn --dmn D.dmn --out out/ [--max-iterations N]
Phase 2:  python -m lcdp_testgen generate --bpmn M.bpmn --dmn D.dmn --templates out/templates --out out2/
          [--provider offline|anthropic] [--model M] [--cache-dir D] [--max-cases N] [--retries R] [--lang fa|en]
"""
from __future__ import annotations
import argparse
import json
import pathlib
import shutil

from .bpmn import parse_bpmn
from .dmn import parse_dmn
from .engine import Walker
from .template import build_template, coverage, validate_template



def _clean_outputs(out: str):
    p = pathlib.Path(out)
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def generate(bpmn_path, dmn_paths, max_iterations=1):
    model = parse_bpmn(bpmn_path)
    decisions = {}
    for p in dmn_paths:
        decisions.update(parse_dmn(p))
    walker = Walker(model, decisions, max_iterations)
    states = walker.run()
    templates = [build_template(i, s, model) for i, s in enumerate(states, start=1)]
    return model, decisions, templates, walker.warnings


def generate_cases(argv):
    from .llm import make_client
    from .pipeline import run_all
    ap = argparse.ArgumentParser(prog="lcdp_testgen generate")
    ap.add_argument("--bpmn", required=True)
    ap.add_argument("--dmn", action="append", default=[])
    ap.add_argument("--templates", required=True, help="directory with phase-1 TT-*.json files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--provider", choices=["offline", "anthropic", "gemini"], default="offline")
    ap.add_argument("--model", default=None)
    ap.add_argument("--cache-dir", default=None, help="reuse identical LLM calls (reproducibility, cost)")
    ap.add_argument("--max-cases", type=int, default=12)
    ap.add_argument("--retries", type=int, default=1, help="feedback rounds for rejected cases")
    ap.add_argument("--lang", choices=["fa", "en"], default="fa")
    ap.add_argument("--limit", type=int, default=None, help="only the first N templates")
    a = ap.parse_args(argv)
    _clean_outputs(a.out) 
    model = parse_bpmn(a.bpmn)
    decisions = {}
    for p in a.dmn:
        decisions.update(parse_dmn(p))
    client = make_client(a.provider, a.model, a.cache_dir, max_cases=a.max_cases)
    paths = sorted(pathlib.Path(a.templates).glob("TT-*.json"))
    if not paths:
        raise SystemExit(f"no TT-*.json files in {a.templates}")
    _, m = run_all(paths, model, decisions, client, a.out, a.max_cases, a.retries, a.lang, a.limit)
    f, g = m["firstAttempt"], m["final"]
    print(f"{g['casesAccepted']} cases accepted, {g['casesRejected']} rejected -> {a.out}")
    print(f"  first attempt: structural {f['structuralValidityPct']}%, oracle {f['oracleAccuracyPct']}%, "
          f"hallucination {f['hallucinationRatePct']}%")
    print(f"  DMN rule coverage {g['dmnRuleCoveragePct']}%, boundary coverage {g['boundaryCoveragePct']}%")


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "generate":
        return generate_cases(argv[1:])
    if argv and argv[0] == "analyze":
        argv = argv[1:]
    ap = argparse.ArgumentParser(prog="lcdp_testgen")
    ap.add_argument("--bpmn", required=True)
    ap.add_argument("--dmn", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-iterations", type=int, default=1,
                    help="how many times each loop back-edge may be taken (default 1)")
    a = ap.parse_args(argv)

    _clean_outputs(a.out)
    model, decisions, templates, warnings = generate(a.bpmn, a.dmn, a.max_iterations)
    out = pathlib.Path(a.out)
    (out / "templates").mkdir(parents=True, exist_ok=True)
    for t in templates:
        errs = validate_template(t)
        if errs:
            raise SystemExit(f"{t['templateId']} invalid: {errs}")
        (out / "templates" / f"{t['templateId']}.json").write_text(
            json.dumps(t, ensure_ascii=False, indent=2, default=list), encoding="utf-8")
    cov = coverage(templates, model, decisions)
    index = {"process": model.process_name, "maxIterations": a.max_iterations, "warnings": warnings,
             "coverage": cov,
             "templates": [{"id": t["templateId"], "path": " > ".join(p["name"] for p in t["path"]),
                            "rules": [f"{d['decision']}#{d['rule']}" for d in t["decisions"]],
                            "loopIterations": sum(l["iterations"] for l in t["loops"])} for t in templates]}
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(templates)} templates -> {out}/templates")
    for k in ("nodeCoverage", "flowCoverage", "dmnRuleCoverage"):
        c = cov[k]
        print(f"  {k}: {c['covered']}/{c['total']} ({c['percent']}%)")
    for w in warnings:
        print("  warning:", w)


if __name__ == "__main__":
    main()
