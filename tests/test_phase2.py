import json, sys, tempfile, threading, unittest, pathlib
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from lcdp_testgen.cli import generate, main
from lcdp_testgen.llm import AnthropicClient, CachedClient, LLMError, LLMResponse, OfflineClient
from lcdp_testgen.pipeline import finalize_template, process_template, summarize
from lcdp_testgen.prompt import feedback_message, system_prompt, user_message
from lcdp_testgen.simulator import COMPLETED, MISSING, REJECTED, Simulator, check_form_value
from lcdp_testgen.validator import parse_llm_json, verify_case

ROOT = pathlib.Path(__file__).resolve().parents[1]
BPMN, DMN = ROOT / "sample" / "return_process.bpmn", ROOT / "sample" / "determine_product_value.dmn"

MODEL, DECISIONS, TEMPLATES, _ = generate(BPMN, [DMN], 1)
SIM = Simulator(MODEL, DECISIONS)


def template_with(rule, warehouse=True, refund=True, loop=False):
    names = lambda t: [p["name"] for p in t["path"]]
    for t in TEMPLATES:
        n = names(t)
        if (t["decisions"][0]["rule"] == rule and ("Put Away in Warehouse" in n) == warehouse
                and ("Execute Refund" in n) == refund and bool(t["loops"]) == loop):
            return t
    raise LookupError


def base_inputs(t):
    return {f["instance"]: (f["suggestedValues"][0] if f["suggestedValues"] else "C-1") for f in t["fields"]}


def case(t, **over):
    c = {"id": "C1", "intent": "valid", "title": "t", "inputs": base_inputs(t),
         "expectedOutcome": "completes_on_path", "expectedOutputs": dict(t["derivedOutputs"]), "rationale": "r"}
    c.update(over)
    return c


class Scripted:
    """Fake LLM replaying canned answers; records what it was sent."""
    name, model = "scripted", "fake"

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def complete(self, system, messages):
        self.calls.append(messages)
        return LLMResponse(self.answers.pop(0), {"input_tokens": 10, "output_tokens": 5})


class SimulatorTests(unittest.TestCase):
    def test_boundary_of_dmn_rule(self):
        t2 = template_with(2)
        r = SIM.run(base_inputs(t2))
        self.assertEqual((r.outcome, r.decisions[0]["rule"], r.variables["ProductScore"]), (COMPLETED, 2, 0.9))
        t3 = template_with(3)
        self.assertEqual(SIM.run(base_inputs(t3)).decisions[0]["rule"], 3)
        ins = base_inputs(t2)
        ins["Price"] = 100                                   # exactly on the edge: rule 3, not rule 2
        self.assertEqual(SIM.run(ins).decisions[0]["rule"], 3)

    def test_form_rejection_and_missing_input(self):
        t = template_with(2)
        ins = base_inputs(t)
        ins["ProductCondition"] = "Mint"
        r = SIM.run(ins)
        self.assertEqual((r.outcome, r.rejected_field), (REJECTED, "ProductCondition"))
        del ins["Price"]
        self.assertEqual(SIM.run(ins).outcome, MISSING)

    def test_loop_uses_second_instance(self):
        t = template_with(2, refund=False, loop=True)
        ins = base_inputs(t)
        self.assertEqual(SIM.run(ins).path, [p["id"] for p in t["path"]])
        ins["PackedCorrectly@2"] = False                      # second pass fails too -> path differs
        self.assertNotEqual(SIM.run(ins).path, [p["id"] for p in t["path"]])

    def test_every_template_reproduced_by_its_suggestions(self):
        for t in TEMPLATES:
            r = SIM.run(base_inputs(t))
            self.assertEqual(r.path, [p["id"] for p in t["path"]], t["templateId"])
            self.assertEqual([(d["decision"], d["rule"]) for d in r.decisions],
                             [(d["decision"], d["rule"]) for d in t["decisions"]])

    def test_form_value_types(self):
        self.assertIsNone(check_form_value({"type": "double"}, 3.5))
        self.assertIsNotNone(check_form_value({"type": "double"}, "3.5"))
        self.assertIsNotNone(check_form_value({"type": "boolean"}, "true"))
        self.assertIsNotNone(check_form_value({"type": "long"}, True))
        self.assertIsNotNone(check_form_value({"type": "double", "validation": {"min": "0"}}, -1))


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.t = template_with(2)

    def codes(self, c, seen=None):
        issues, _ = verify_case(c, self.t, SIM, set() if seen is None else seen)
        return [i.code for i in issues]

    def test_good_case_passes(self):
        self.assertEqual(self.codes(case(self.t)), [])

    def test_hallucinated_and_missing_fields(self):
        c = case(self.t)
        c["inputs"]["Colour"] = "red"
        self.assertIn("UNKNOWN_FIELD", self.codes(c))
        c = case(self.t)
        del c["inputs"]["Price"]
        self.assertIn("MISSING_FIELD", self.codes(c))

    def test_wrong_dmn_output_is_caught(self):
        self.assertEqual(self.codes(case(self.t, expectedOutputs={"ProductScore": 0.75})), ["ORACLE_MISMATCH"])

    def test_boundary_crossing_rule_is_a_path_mismatch(self):
        c = case(self.t, intent="boundary")
        c["inputs"]["Price"] = 100
        self.assertEqual(self.codes(c), ["PATH_MISMATCH"])
        c["expectedOutcome"], c["expectedOutputs"] = "diverges_from_path", {}
        self.assertEqual(self.codes(c), [])

    def test_invalid_case_needs_right_field(self):
        c = case(self.t, intent="invalid", expectedOutcome="rejected_by_form", rejectedField="Price",
                 expectedOutputs={})
        c["inputs"]["ProductCondition"] = "Mint"
        self.assertEqual(self.codes(c), ["ORACLE_MISMATCH"])
        c["rejectedField"] = "ProductCondition"
        self.assertEqual(self.codes(c), [])

    def test_intent_and_duplicates_and_structure(self):
        self.assertIn("INTENT_OUTCOME", self.codes(case(self.t, expectedOutcome="rejected_by_form", rejectedField="Price")))
        seen = {json.dumps(base_inputs(self.t), sort_keys=True, default=str)}
        self.assertIn("DUPLICATE", self.codes(case(self.t), seen))
        self.assertEqual(self.codes({"id": "x"}), ["SCHEMA"] * 5)

    def test_parse_tolerates_fences_and_rejects_garbage(self):
        cases, errs = parse_llm_json('Sure!\n```json\n{"cases": [{"id": "a"}]}\n```')
        self.assertEqual((len(cases), errs), (1, []))
        self.assertEqual(parse_llm_json("no json here")[1][0].code, "PARSE")
        self.assertEqual(parse_llm_json("{bad json}")[1][0].code, "PARSE")


class PipelineTests(unittest.TestCase):
    def test_feedback_loop_recovers_wrong_case(self):
        t = template_with(2)
        bad = case(t, id="C2", expectedOutputs={"ProductScore": 0.75})
        bad["inputs"]["Price"] = 120
        good = case(t, id="C1")
        fixed = case(t, id="C2")
        fixed["inputs"]["Price"] = 150          # must differ from `good`, otherwise it is a DUPLICATE
        llm = Scripted(json.dumps({"cases": [good, bad]}), json.dumps({"cases": [fixed]}))
        run = process_template(t, llm, SIM, DECISIONS, retries=1)
        self.assertEqual((run.attempts, len(run.accepted), len(run.rejected)), (2, 2, 0))
        self.assertEqual([c["provenance"]["attempt"] for c in run.accepted], [1, 2])
        self.assertIn("ORACLE_MISMATCH", llm.calls[1][-1]["content"])      # feedback names the failure
        self.assertEqual(run.first_attempt[1]["issues"], ["ORACLE_MISMATCH"])

    def test_unrepaired_case_is_dropped_and_reported(self):
        t = template_with(2)
        bad = case(t, id="C9", expectedOutputs={"ProductScore": 0.1})
        llm = Scripted(json.dumps({"cases": [case(t), bad]}), json.dumps({"cases": [bad]}))
        run = process_template(t, llm, SIM, DECISIONS, retries=1)
        self.assertEqual((len(run.accepted), len(run.rejected)), (1, 1))
        self.assertEqual(run.rejected[0]["case"]["id"], "C9")

    def test_finalize_fills_cases_and_assertions(self):
        t = template_with(2)
        run = process_template(t, Scripted(json.dumps({"cases": [case(t)]})), SIM, DECISIONS, retries=0)
        ft = finalize_template(run)
        self.assertEqual(ft["schemaVersion"], "0.2")
        self.assertEqual(ft["cases"][0]["id"], f"{t['templateId']}-C01")
        kinds = {a["type"] for a in ft["cases"][0]["assertions"]}
        self.assertTrue({"outcome", "pathEquals", "variableEquals", "decisionRule"} <= kinds)
        self.assertEqual(ft["oracle"]["assertions"][1]["variable"], "ProductScore")
        self.assertEqual(t["cases"], [])                                    # input template untouched

    def test_offline_baseline_all_templates(self):
        client = OfflineClient(max_cases=12)
        runs = [process_template(t, client, SIM, DECISIONS, retries=1, lang="en") for t in TEMPLATES]
        m = summarize(runs, MODEL, DECISIONS, client)
        self.assertEqual(m["final"]["casesRejected"], 0)
        self.assertEqual(m["templatesWithoutValidCase"], [])
        self.assertEqual(m["final"]["dmnRuleCoveragePct"], 100.0)
        self.assertEqual(m["firstAttempt"]["hallucinationRatePct"], 0.0)
        self.assertTrue(all(len({json.dumps(c["inputs"], sort_keys=True) for c in r.accepted}) == len(r.accepted)
                            for r in runs))

    def test_prompt_contents(self):
        t = template_with(2)
        u = user_message(t, DECISIONS, 7)
        self.assertIn("at most 7", u)
        self.assertIn("rule 2", u)                      # DMN table is rendered for the model
        self.assertNotIn("F_start", u)                   # flow ids are noise and stay out
        self.assertIn("Persian", system_prompt("fa"))
        self.assertIn("C3", feedback_message({"C3": ["[X] boom"]}))


class ClientTests(unittest.TestCase):
    def _server(self, handler_cls):
        srv = HTTPServer(("127.0.0.1", 0), handler_cls)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return f"http://127.0.0.1:{srv.server_port}"

    def test_anthropic_request_shape_and_temperature_fallback(self):
        seen = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                seen.append((self.headers["x-api-key"], self.headers["anthropic-version"], body))
                if "temperature" in body:
                    msg, code = b'{"error":{"message":"temperature is deprecated for this model"}}', 400
                else:
                    msg, code = json.dumps({"content": [{"type": "text", "text": "{\"cases\": []}"}],
                                            "usage": {"input_tokens": 7, "output_tokens": 3}}).encode(), 200
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(msg)

        c = AnthropicClient(model="m1", api_key="k", base_url=self._server(H))
        r = c.complete("sys", [{"role": "user", "content": "hi"}])
        self.assertEqual((r.text, r.usage), ('{"cases": []}', {"input_tokens": 7, "output_tokens": 3}))
        self.assertEqual(len(seen), 2)                                   # retried without temperature
        self.assertEqual(seen[0][:2], ("k", "2023-06-01"))
        self.assertEqual((seen[1][2]["model"], seen[1][2]["system"]), ("m1", "sys"))
        self.assertNotIn("temperature", seen[1][2])

    def test_missing_key_and_http_error(self):
        import os
        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            with self.assertRaises(LLMError):
                AnthropicClient()
        finally:
            if old:
                os.environ["ANTHROPIC_API_KEY"] = old

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["content-length"]))
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b"nope")

        with self.assertRaises(LLMError):
            AnthropicClient(api_key="bad", base_url=self._server(H), retries=1).complete("s", [])

    def test_cache(self):
        inner = Scripted("A", "B")
        with tempfile.TemporaryDirectory() as d:
            c = CachedClient(inner, d)
            m = [{"role": "user", "content": "x"}]
            self.assertEqual((c.complete("s", m).text, c.complete("s", m).cached), ("A", True))
            self.assertEqual(len(inner.calls), 1)


class CliTests(unittest.TestCase):
    def test_generate_command_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            main(["--bpmn", str(BPMN), "--dmn", str(DMN), "--out", str(d / "p1")])
            main(["generate", "--bpmn", str(BPMN), "--dmn", str(DMN), "--templates", str(d / "p1" / "templates"),
                  "--out", str(d / "p2"), "--provider", "offline", "--limit", "3", "--lang", "en"])
            t = json.loads((d / "p2" / "templates" / "TT-001.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(t["cases"]), 3)
            rep = json.loads((d / "p2" / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["templates"], 3)
            self.assertTrue((d / "p2" / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
