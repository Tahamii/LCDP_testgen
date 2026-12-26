"""Standalone coverage checker for already-generated phase-2 templates.

Usage:
    python scripts/check_coverage.py --bpmn sample/return_process.bpmn \
        --dmn sample/determine_product_value.dmn \
        --templates out2/templates --out out2/coverage_report

It reads every TT-*.json in --templates, replays each accepted case against the
deterministic simulator, feeds the result to CoverageTracker, and writes:
  - coverage_report/summary.json   (aggregate metrics)
  - coverage_report/summary.md     (human-readable)
  - coverage_report/per_template.json (per-template breakdown)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

# allow running from repo root without installation
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from lcdp_testgen.bpmn import parse_bpmn
from lcdp_testgen.dmn import parse_dmn
from lcdp_testgen.simulator import Simulator
from lcdp_testgen.coverage_tracker import CoverageTracker
from lcdp_testgen.validator import verify_case


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 1) if vals else None


def analyze_template(template: dict, sim: Simulator) -> dict:
    """Replay every accepted case and measure coverage."""
    tracker = CoverageTracker(template)
    tracker.attach_model(sim.m)

    seen = set()
    accepted = 0
    rejected = 0
    issues_by_code = {}
    for case in template.get("cases", []):
        issues, res = verify_case(case, template, sim, seen)
        if issues:
            rejected += 1
            for i in issues:
                issues_by_code[i.code] = issues_by_code.get(i.code, 0) + 1
            continue
        accepted += 1
        seen.add(json.dumps(case["inputs"], sort_keys=True, default=str))
        tracker.record(case, res)

    return {
        "templateId": template["templateId"],
        "process": template.get("process", {}).get("name"),
        "casesAccepted": accepted,
        "casesRejected": rejected,
        "issuesByCode": issues_by_code,
        "coverage": tracker.coverage_percent(),
        "gaps": tracker.gaps(),
    }


def render_md(summary: dict, per_template: list) -> str:
    L = ["# گزارش پوشش Test Caseها", ""]
    g = summary["aggregate"]
    L += ["## خلاصه", "",
          f"- تعداد قالب‌ها: **{summary['templates']}**",
          f"- Test Caseهای پذیرفته‌شده: **{summary['casesAccepted']}**",
          f"- Test Caseهای ردشده: **{summary['casesRejected']}**", "",
          "## پوشش میانگین", "",
          "| معیار | مقدار |", "|---|---|",
          f"| پوشش شاخه (Branch) | {g['branchCoveragePct']}٪ |",
          f"| پوشش شرط (Condition True/False) | {g['conditionCoveragePct']}٪ |",
          f"| پوشش کلاس‌های دامنه (Domain Class) | {g['domainClassCoveragePct']}٪ |", ""]

    if summary["templatesWithGaps"]:
        L += ["## قالب‌های دارای شکاف", "",
              f"تعداد: **{len(summary['templatesWithGaps'])}**", ""]
        for tid in summary["templatesWithGaps"][:20]:
            L.append(f"- `{tid}`")
        if len(summary["templatesWithGaps"]) > 20:
            L.append(f"- ... و {len(summary['templatesWithGaps']) - 20} قالب دیگر")
        L.append("")

    L += ["## جزئیات هر قالب", "",
          "| قالب | پذیرفته | ردشده | شاخه | شرط | دامنه |", "|---|---|---|---|---|---|"]
    for t in per_template:
        c = t["coverage"]
        L.append(f"| `{t['templateId']}` | {t['casesAccepted']} | {t['casesRejected']} | "
                 f"{c['branchCoveragePct']}٪ | {c['conditionCoveragePct']}٪ | "
                 f"{c['domainClassCoveragePct']}٪ |")
    L.append("")

    # show detailed gaps for up to 5 templates
    L += ["## نمونه شکاف‌ها (۵ قالب اول با شکاف)", ""]
    shown = 0
    for t in per_template:
        if shown >= 5:
            break
        gaps = t["gaps"]
        if not (gaps["uncoveredBranches"] or gaps["uncoveredConditions"] or gaps["uncoveredDomainClasses"]):
            continue
        shown += 1
        L.append(f"### `{t['templateId']}`")
        for b in gaps["uncoveredBranches"][:5]:
            L.append(f"- شاخه‌ی پوشش‌داده‌نشده: gateway `{b['gateway']}` → flow `{b['flow']}`")
        for c in gaps["uncoveredConditions"][:5]:
            missing = []
            if not c["trueSeen"]:
                missing.append("True")
            if not c["falseSeen"]:
                missing.append("False")
            L.append(f"- شرط پوشش‌داده‌نشده: `{c['atom']}` (مقدار {'/'.join(missing)} دیده نشده)")
        for d in gaps["uncoveredDomainClasses"][:5]:
            vals = ", ".join(f"{x['kind']}={x['value']}" for x in d["classes"][:5])
            L.append(f"- کلاس دامنه‌ی پوشش‌داده‌نشده برای `{d['instance']}`: {vals}")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="check_coverage")
    ap.add_argument("--bpmn", required=True)
    ap.add_argument("--dmn", action="append", default=[])
    ap.add_argument("--templates", required=True, help="directory with filled TT-*.json files")
    ap.add_argument("--out", required=True, help="output directory for reports")
    a = ap.parse_args(argv)

    model = parse_bpmn(a.bpmn)
    decisions = {}
    for p in a.dmn:
        decisions.update(parse_dmn(p))
    sim = Simulator(model, decisions)

    paths = sorted(pathlib.Path(a.templates).glob("TT-*.json"))
    if not paths:
        raise SystemExit(f"no TT-*.json files in {a.templates}")

    per_template = []
    for p in paths:
        t = json.loads(p.read_text(encoding="utf-8"))
        # only consider templates that have been filled by phase 2
        if not t.get("cases"):
            continue
        per_template.append(analyze_template(t, sim))

    if not per_template:
        raise SystemExit("no filled templates found (all have empty `cases`)")

    aggregate = {
        "branchCoveragePct": _mean([t["coverage"]["branchCoveragePct"] for t in per_template]),
        "conditionCoveragePct": _mean([t["coverage"]["conditionCoveragePct"] for t in per_template]),
        "domainClassCoveragePct": _mean([t["coverage"]["domainClassCoveragePct"] for t in per_template]),
    }
    templates_with_gaps = [
        t["templateId"] for t in per_template
        if t["gaps"]["uncoveredBranches"] or t["gaps"]["uncoveredConditions"] or t["gaps"]["uncoveredDomainClasses"]
    ]
    summary = {
        "templates": len(per_template),
        "casesAccepted": sum(t["casesAccepted"] for t in per_template),
        "casesRejected": sum(t["casesRejected"] for t in per_template),
        "aggregate": aggregate,
        "templatesWithGaps": templates_with_gaps,
    }

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "per_template.json").write_text(json.dumps(per_template, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(render_md(summary, per_template), encoding="utf-8")

    print(f"templates analysed: {summary['templates']}")
    print(f"cases accepted/rejected: {summary['casesAccepted']}/{summary['casesRejected']}")
    print(f"  branch coverage     : {aggregate['branchCoveragePct']}%")
    print(f"  condition coverage  : {aggregate['conditionCoveragePct']}%")
    print(f"  domain class coverage: {aggregate['domainClassCoveragePct']}%")
    print(f"templates with gaps : {len(templates_with_gaps)}")
    print(f"reports -> {out}/summary.json, summary.md, per_template.json")


if __name__ == "__main__":
    main()