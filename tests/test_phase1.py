import json, os, sys, tempfile, unittest, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from lcdp_testgen import conditions as C
from lcdp_testgen.cli import generate
from lcdp_testgen.dmn import parse_unary
from lcdp_testgen.domain import Domain, make_domain
from lcdp_testgen.template import validate_template, coverage

ROOT = pathlib.Path(__file__).resolve().parents[1]
BPMN = ROOT / "sample" / "return_process.bpmn"
DMN = ROOT / "sample" / "determine_product_value.dmn"


def names(t):
    return [p["name"] for p in t["path"]]


class ConditionTests(unittest.TestCase):
    def test_or_expression_becomes_two_alternatives(self):
        dnf = C.to_dnf(C.parse("${ProductScore < 50 || ProductBroken == true}"))
        self.assertEqual(dnf, [[("ProductScore", "<", 50)], [("ProductBroken", "==", True)]])

    def test_negation_uses_de_morgan_and_inverts_operators(self):
        # paper example: !((!(x > 10)) || (y <= 5))  ==  (x > 10) && (y > 5)
        dnf = C.to_dnf(C.parse("!((!(x > 10)) || (y <= 5))"))
        self.assertEqual(dnf, [[("x", ">", 10), ("y", ">", 5)]])

    def test_unsupported_expression(self):
        with self.assertRaises(C.Unsupported):
            C.parse("${a + b > 3}")


class DmnCellTests(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(parse_unary("-"), [[]])
        self.assertEqual(parse_unary('"Good"'), [[("==", "Good")]])
        self.assertEqual(parse_unary("> 100"), [[(">", 100)]])
        self.assertEqual(parse_unary("[1..12]"), [[(">=", 1), ("<=", 12)]])
        self.assertEqual(parse_unary("(1..12]"), [[(">", 1), ("<=", 12)]])


class DomainTests(unittest.TestCase):
    def test_contradiction_is_none(self):
        d = make_domain("double").apply(">", 100)
        self.assertIsNone(d.apply("<=", 100))
        self.assertIsNotNone(d.apply("<=", 101))

    def test_boundary_suggestions(self):
        inside, bnd = make_domain("double").apply(">", 100).suggestions()
        self.assertEqual(inside, [101])
        self.assertIn({"value": 100, "inside": False}, bnd)


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.decisions, cls.templates, cls.warnings = generate(BPMN, [DMN], 1)

    def test_counts_and_coverage(self):
        self.assertEqual(len(self.templates), 42)       # 14 resale variants x (refund + reship 0/1 loop)
        cov = coverage(self.templates, self.model, self.decisions)
        self.assertEqual(cov["nodeCoverage"]["percent"], 100.0)
        self.assertEqual(cov["flowCoverage"]["percent"], 100.0)
        self.assertEqual(cov["dmnRuleCoverage"]["percent"], 100.0)
        self.assertEqual(self.warnings, [])

    def test_all_templates_valid_and_start_to_end(self):
        for t in self.templates:
            self.assertEqual(validate_template(t), [], t["templateId"])
            self.assertEqual(t["path"][0]["type"], "startEvent")
            self.assertEqual(t["path"][-1]["type"], "endEvent")

    def test_paper_example_rule2_warehouse_refund(self):
        hits = [t for t in self.templates if t["decisions"][0]["rule"] == 2
                and "Put Away in Warehouse" in names(t) and "Execute Refund" in names(t)]
        self.assertEqual(len(hits), 1)
        f = {x["name"]: x for x in hits[0]["fields"]}
        self.assertEqual(f["Price"]["suggestedValues"], [101])           # matches paper's value help
        self.assertEqual(f["ProductCondition"]["suggestedValues"], ["VeryGood"])
        self.assertEqual(f["ProductBroken"]["suggestedValues"], [False])
        self.assertEqual(hits[0]["derivedOutputs"], {"ProductScore": 0.9})

    def test_low_score_forces_disposal_and_warehouse_needs_score_ge_half(self):
        for t in self.templates:
            rule, n = t["decisions"][0]["rule"], names(t)
            if rule == 7:
                self.assertIn("Dispose of Product", n)
            if "Put Away in Warehouse" in n:
                self.assertNotEqual(rule, 7)

    def test_loop_iterations_and_per_visit_inputs(self):
        looped = [t for t in self.templates if t["loops"]]
        self.assertEqual(len(looped), 14)
        for t in looped:
            pc = {f["instance"]: f for f in t["fields"] if f["name"] == "PackedCorrectly"}
            self.assertEqual(set(pc), {"PackedCorrectly", "PackedCorrectly@2"})
            self.assertEqual(pc["PackedCorrectly"]["suggestedValues"], [False])   # first pass fails
            self.assertEqual(pc["PackedCorrectly@2"]["suggestedValues"], [True])  # second pass succeeds
            self.assertEqual(t["loops"][0]["decisionNode"], "Gw_Packed")

    def test_more_iterations_more_templates(self):
        _, _, t2, _ = generate(BPMN, [DMN], 2)
        self.assertEqual(len(t2), 56)

    def test_parallel_branches_are_sequential_and_both_present(self):
        for t in self.templates:
            n = names(t)
            self.assertIn("Check Product Quality", n)
            self.assertIn("Get Customer Data", n)
            self.assertLess(n.index("Check Product Quality"), n.index("Get Customer Data"))
            self.assertEqual(n.count("Join"), 1)

    def test_json_serialisable(self):
        json.dumps(self.templates[0], default=list)


if __name__ == "__main__":
    unittest.main()
