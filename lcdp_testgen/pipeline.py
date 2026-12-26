"""Phase 2 pipeline:  template -> prompt -> LLM -> verify against simulator -> (feedback retry) -> cases.

Output per template: the same JSON with `cases` and `oracle.assertions` filled (schemaVersion 0.2)
plus a run report with the metrics defined in the project proposal (validity rate, oracle accuracy,
hallucination rate, DMN-rule coverage, boundary coverage).
"""
from __future__ import annotations

import copy
import json
import pathlib
from collections import Counter
from typing import Dict, List, Optional

from . import prompt as P
from .bpmn import Model
from .dmn import Decision
from .simulator import Simulator
from .validator import Issue, build_assertions, parse_llm_json, verify_case

SCHEMA_VERSION = "0.2"
HALLUCINATION_CODES = {"UNKNOWN_FIELD"}


def _issues_by_case(rejected):
    return {str(c.get("id", "?")) if isinstance(c, dict) else "?": [str(i) for i in iss] for c, iss in rejected}


class TemplateRun:
    def __init__(self, template):
        self.template = template
        self.attempts = 0
        self.usage = Counter()
        self.cached_calls = 0
        self.first_attempt: List[dict] = []     # [{id, intent, issues:[codes]}]  (before any feedback)
        self.accepted: List[dict] = []
        self.rejected: List[dict] = []           # final rejects: {case, issues}
        self.errors: List[str] = []


def process_template(template: dict, client, sim: Simulator, decisions: Dict[str, Decision],
                     max_cases: int = 12, retries: int = 1, lang: str = "fa") -> TemplateRun:
    run = TemplateRun(template)
    system = P.system_prompt(lang)
    messages = [{"role": "user", "content": P.user_message(template, decisions, max_cases)}]
    seen: set = set()
    final_rejected: Dict[str, dict] = {}

    for attempt in range(retries + 1):
        resp = client.complete(system, messages)
        run.attempts += 1
        run.usage.update(resp.usage)
        run.cached_calls += int(resp.cached)
        cases, perrs = parse_llm_json(resp.text)
        if perrs:
            run.errors += [str(e) for e in perrs]
        rejected = []
        for c in cases:
            issues, res = verify_case(c, template, sim, seen)
            cid = c.get("id", "?") if isinstance(c, dict) else "?"
            if attempt == 0:
                run.first_attempt.append({"id": cid, "intent": c.get("intent") if isinstance(c, dict) else None,
                                          "issues": sorted({i.code for i in issues})})
            if issues:
                rejected.append((c, issues))
                final_rejected[str(cid)] = {"case": c, "issues": [str(i) for i in issues], "attempt": attempt + 1}
            else:
                seen.add(json.dumps(c["inputs"], sort_keys=True, default=str))
                final_rejected.pop(str(cid), None)
                run.accepted.append({**c, "expectedOutputs": c.get("expectedOutputs") or {},
                                     "assertions": build_assertions(c, template, res),
                                     "provenance": {"provider": client.name, "model": client.model,
                                                    "attempt": attempt + 1}})
        if not rejected or attempt == retries:
            break
        messages += [{"role": "assistant", "content": resp.text},
                     {"role": "user", "content": P.feedback_message(_issues_by_case(rejected))}]
    run.rejected = list(final_rejected.values())
    return run


def finalize_template(run: TemplateRun) -> dict:
    t = copy.deepcopy(run.template)
    t["schemaVersion"] = SCHEMA_VERSION
    for n, c in enumerate(run.accepted, start=1):
        c["id"] = f"{t['templateId']}-C{n:02d}"
    t["cases"] = run.accepted
    t["oracle"]["assertions"] = (
        [{"type": "pathEquals", "expected": t["oracle"]["expectedPath"]}] +
        [{"type": "variableEquals", "variable": k, "expected": v, "source": "dmn"}
         for k, v in sorted(t["derivedOutputs"].items())])
    return t


# ----------------------------------------------------------------------- metrics
def _pct(a, b):
    return round(100 * a / b, 1) if b else None


def summarize(runs: List[TemplateRun], model: Model, decisions: Dict[str, Decision], client) -> dict:
    first = [c for r in runs for c in r.first_attempt]
    n1 = len(first)
    codes = Counter(code for c in first for code in c["issues"])
    structurally_ok = sum(1 for c in first if not ({"PARSE", "SCHEMA"} & set(c["issues"])))
    checked = [c for c in first if not ({"PARSE", "SCHEMA", "UNKNOWN_FIELD", "MISSING_FIELD"} & set(c["issues"]))]
    oracle_bad = sum(1 for c in checked if {"ORACLE_MISMATCH", "OUTCOME_MISMATCH", "PATH_MISMATCH"} & set(c["issues"]))
    halluc = sum(1 for c in first if HALLUCINATION_CODES & set(c["issues"]))
    final_cases = [c for r in runs for c in r.accepted]
    by_intent = Counter(c["intent"] for c in final_cases)
    by_outcome = Counter(c["expectedOutcome"] for c in final_cases)

    rules_total = {(d.id, i) for d in decisions.values() for i in range(1, len(d.rules) + 1)}
    rules_hit = set()
    for r in runs:
        if any(c["expectedOutcome"] == "completes_on_path" for c in r.accepted):
            rules_hit |= {(x["decision"], x["rule"]) for x in r.template["decisions"]}
    b_total = sum(len(f["boundaryValues"]) for r in runs for f in r.template["fields"])
    b_hit = 0
    for r in runs:
        for f in r.template["fields"]:
            for b in f["boundaryValues"]:
                # covered when any accepted case (valid or boundary) uses exactly that value for that field
                if any(c["intent"] in ("boundary", "valid") and c["inputs"].get(f["instance"]) == b["value"]
                       and not isinstance(c["inputs"].get(f["instance"]), bool) for c in r.accepted):
                    b_hit += 1
    return {
        "provider": client.name, "model": client.model,
        "templates": len(runs),
        "templatesWithoutValidCase": [r.template["templateId"] for r in runs
                                      if not any(c["intent"] == "valid" for c in r.accepted)],
        "llmCalls": sum(r.attempts for r in runs), "cachedCalls": sum(r.cached_calls for r in runs),
        "tokens": {k: sum(r.usage[k] for r in runs) for k in ("input_tokens", "output_tokens")},
        "firstAttempt": {
            "casesProposed": n1,
            "structuralValidityPct": _pct(structurally_ok, n1),
            "oracleAccuracyPct": _pct(len(checked) - oracle_bad, len(checked)),
            "hallucinationRatePct": _pct(halluc, n1),
            "fullyCorrectPct": _pct(sum(1 for c in first if not c["issues"]), n1),
            "issueCounts": dict(codes)},
        "final": {
            "casesAccepted": len(final_cases),
            "casesRejected": sum(len(r.rejected) for r in runs),
            "acceptedPct": _pct(len(final_cases), len(final_cases) + sum(len(r.rejected) for r in runs)),
            "byIntent": dict(by_intent), "byOutcome": dict(by_outcome),
            "dmnRuleCoveragePct": _pct(len(rules_hit), len(rules_total)),
            "dmnRulesUncovered": sorted(f"{d}/rule{i}" for d, i in rules_total - rules_hit),
            "boundaryCoveragePct": _pct(b_hit, b_total), "boundaryValuesTotal": b_total,
            "retryRecoveredCases": sum(1 for r in runs for c in r.accepted if c["provenance"]["attempt"] > 1)},
        "parseErrors": [f"{r.template['templateId']}: {e}" for r in runs for e in r.errors],
    }


def render_report_md(m: dict) -> str:
    f, g = m["firstAttempt"], m["final"]
    L = [f"# گزارش اجرای فاز ۲ — {m['provider']} / {m['model']}", "",
         f"قالب‌ها: {m['templates']} | فراخوانی LLM: {m['llmCalls']} (کش: {m['cachedCalls']}) | "
         f"توکن ورودی/خروجی: {m['tokens']['input_tokens']}/{m['tokens']['output_tokens']}", "",
         "## کیفیت خروجی در نوبت اول (پیش از بازخورد)", "",
         "| معیار | مقدار |", "|---|---|",
         f"| موارد پیشنهادی | {f['casesProposed']} |",
         f"| اعتبار ساختاری | {f['structuralValidityPct']}٪ |",
         f"| دقت Oracle (بین موارد قابل اجرا) | {f['oracleAccuracyPct']}٪ |",
         f"| نرخ توهم (فیلد ناموجود) | {f['hallucinationRatePct']}٪ |",
         f"| کاملاً درست | {f['fullyCorrectPct']}٪ |", "",
         f"کدهای خطا: `{json.dumps(f['issueCounts'], ensure_ascii=False)}`", "",
         "## نتیجهٔ نهایی (پس از بازخورد)", "", "| معیار | مقدار |", "|---|---|",
         f"| مورد پذیرفته‌شده / ردشده | {g['casesAccepted']} / {g['casesRejected']} |",
         f"| بازیابی‌شده با بازخورد | {g['retryRecoveredCases']} |",
         f"| پوشش قواعد DMN | {g['dmnRuleCoveragePct']}٪ |",
         f"| پوشش مقادیر مرزی | {g['boundaryCoveragePct']}٪ (از {g['boundaryValuesTotal']}) |",
         f"| بر اساس نوع | `{json.dumps(g['byIntent'], ensure_ascii=False)}` |",
         f"| بر اساس پیامد | `{json.dumps(g['byOutcome'], ensure_ascii=False)}` |", ""]
    if m["templatesWithoutValidCase"]:
        L.append(f"قالب‌های بدون مورد معتبر: {', '.join(m['templatesWithoutValidCase'])}")
    if m["provider"].startswith("offline"):
        L += ["", "> توجه: ارائه‌دهندهٔ offline یک مدل زبانی نیست؛ خط پایهٔ ابتکاری است و نباید به‌عنوان نتیجهٔ LLM گزارش شود."]
    return "\n".join(L) + "\n"


def run_all(template_paths, model: Model, decisions: Dict[str, Decision], client, out_dir,
            max_cases=12, retries=1, lang="fa", limit: Optional[int] = None, progress=print):
    out = pathlib.Path(out_dir)
    (out / "templates").mkdir(parents=True, exist_ok=True)
    (out / "rejected").mkdir(exist_ok=True)
    sim = Simulator(model, decisions)
    runs = []
    for p in sorted(template_paths)[:limit]:
        t = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
        run = process_template(t, client, sim, decisions, max_cases, retries, lang)
        runs.append(run)
        ft = finalize_template(run)
        (out / "templates" / f"{t['templateId']}.json").write_text(
            json.dumps(ft, ensure_ascii=False, indent=2), encoding="utf-8")
        if run.rejected:
            (out / "rejected" / f"{t['templateId']}.json").write_text(
                json.dumps(run.rejected, ensure_ascii=False, indent=2), encoding="utf-8")
        progress(f"{t['templateId']}: {len(run.accepted)} accepted, {len(run.rejected)} rejected "
                 f"(attempts={run.attempts})")
    metrics = summarize(runs, model, decisions, client)
    (out / "report.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_report_md(metrics), encoding="utf-8")
    return runs, metrics
