import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock

from lab2.eval import CASES, main, score, summarize


class EvaluationTests(unittest.TestCase):
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    expected = cases[0]["expect"]
    call = {"type": "tool_call", "name": expected["tool"], "arguments": expected["arguments"]}

    def test_reference_calls_and_denominators(self):
        rows = []
        for case in self.cases:
            e = case["expect"]
            raw = json.dumps({"type": "tool_call", "name": e.get("tool"),
                              "arguments": e.get("arguments", {})})
            rows.append(score(raw, e))
        counts = summarize(rows)
        self.assertEqual(counts["tool_acc"], (20, 20))
        self.assertEqual(counts["args_exact"], (19, 19))
        self.assertEqual(counts["valid_rate"][1], 20)
        self.assertEqual(sum(r.get("review") == "clarification" for r in rows), 9)
        self.assertEqual(sum(r.get("review") == "unlabeled" for r in rows), 3)

    def test_wrong_argument_value(self):
        raw = json.dumps(dict(self.call, arguments={"order_id": "B123456789"}))
        result = score(raw, self.expected)
        self.assertTrue(result["tool_acc"])
        self.assertFalse(result["args_exact"])

    def test_wrong_tool(self):
        result = score(json.dumps(self.call), dict(self.expected, tool="cancel_order"))
        self.assertTrue(result["valid_rate"])
        self.assertFalse(result["tool_acc"])
        self.assertFalse(result["args_exact"])

    def test_bad_output(self):
        for raw in ["", "請稍等", "null", "[]", "{}", '{"type":"tool_call","name":[]}']:
            self.assertFalse(any(score(raw, self.expected).values()))

    def test_missing_arguments(self):
        result = score(json.dumps(dict(self.call, arguments={})), self.expected)
        self.assertTrue(result["tool_acc"])
        self.assertFalse(result["valid_rate"])
        self.assertFalse(result["args_exact"])

    def test_manual_cases_never_get_automatic_credit(self):
        rows = [score("", {"should_ask_clarification": True}), score("hello", {})]
        self.assertEqual(set(summarize(rows).values()), {(0, 0)})

    def test_empty_model_output(self):
        mock = Mock(return_value="")
        output = StringIO()
        with redirect_stdout(output):
            main(mock)
        self.assertEqual(mock.call_count, 32)
        self.assertIn("0/19", output.getvalue())
        self.assertEqual(output.getvalue().count("0/20"), 2)
        self.assertIn("人工檢視 12 題", output.getvalue())
