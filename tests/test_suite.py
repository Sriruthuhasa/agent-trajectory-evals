import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from trajectory_evals import (Case, Contains, ExpectedCall as E, Report, evaluate, load_cases,
                              load_runs, pass_at_k, pass_hat_k, run_suite, score_runs)
from trajectory_evals.__main__ import main


def oa(name, args, cid="c"):
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": cid, "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


def say(text):
    return {"role": "assistant", "content": text}


class EvaluateTest(unittest.TestCase):
    def test_all_checks(self):
        case = Case("c", expected=[E("search")], forbidden=["delete"], max_calls=2,
                    answer=Contains("done"), no_duplicates=True)
        ok = evaluate(case, [oa("search", {"q": 1}), say("done")])
        self.assertTrue(ok.passed)
        self.assertEqual(set(ok.checks), {"trajectory", "valid_args", "forbidden", "max_calls",
                                          "no_duplicates", "answer"})
        bad = evaluate(case, [oa("search", {"q": 1}), oa("search", {"q": 1}), oa("delete", {}), say("oops")])
        self.assertFalse(bad.passed)
        self.assertEqual({k for k, v in bad.checks.items() if not v},
                         {"forbidden", "max_calls", "no_duplicates", "answer"})
        self.assertEqual(len(bad.failures), 4)

    def test_invalid_json_fails(self):
        msg = {"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "s", "arguments": "{"}}]}
        r = evaluate(Case("c", expected=[E("s")]), [msg])
        self.assertFalse(r.checks["valid_args"])
        self.assertTrue(r.checks["trajectory"])

    def test_case_accepts_dict_expected_and_validates_mode(self):
        self.assertEqual(Case("c", expected=[{"name": "f"}]).expected[0].name, "f")
        with self.assertRaises(ValueError):
            Case("c", mode="nope")


class PassKTest(unittest.TestCase):
    def test_values(self):
        self.assertEqual(pass_at_k(5, 0, 3), 0.0)
        self.assertEqual(pass_at_k(5, 5, 1), 1.0)
        self.assertAlmostEqual(pass_at_k(5, 2, 2), 1 - 3 / 10)
        self.assertAlmostEqual(pass_hat_k(5, 2, 2), 1 / 10)
        self.assertEqual(pass_hat_k(5, 5, 5), 1.0)
        with self.assertRaises(ValueError):
            pass_at_k(3, 1, 4)


class RunSuiteTest(unittest.TestCase):
    def test_trials_errors_and_report(self):
        state = {"n": 0}

        def agent(task):
            state["n"] += 1
            if task == "boom":
                raise RuntimeError("bad tool")
            if task == "flaky" and state["n"] % 2 == 0:
                return [say("no tools")]
            return [oa("f", {}), say("ok")]

        cases = [Case("a", input="ok", expected=[E("f")], tags=["t1"]),
                 Case("b", input="flaky", expected=[E("f")], tags=["t1", "t2"]),
                 Case("c", input="boom", expected=[E("f")])]
        rep = run_suite(cases, agent, trials=4)
        self.assertEqual(rep.trials, 4)
        self.assertEqual([sum(r.passed for r in rep.results[c]) for c in "abc"], [4, 2, 0])
        self.assertAlmostEqual(rep.pass_rate, 6 / 12)
        self.assertAlmostEqual(rep.pass_at_k(4), (1 + 1 + 0) / 3)
        self.assertAlmostEqual(rep.pass_hat_k(4), 1 / 3)
        self.assertEqual(rep.failure_counts(), {"agent_error": 4, "trajectory": 2})
        self.assertEqual(rep.by_tag(), {"t1": 6 / 8, "t2": 0.5})
        self.assertIn("agent raised RuntimeError", rep.results["c"][0].failures[0])
        md = rep.to_markdown()
        self.assertIn("| b | 2/4 |", md)
        d = json.loads(rep.to_json())
        self.assertEqual(d["pass@4"], rep.pass_at_k(4))
        self.assertEqual(d["results"]["a"][0]["calls"], [{"name": "f", "args": {}}])

    def test_duplicate_ids_and_bad_trials(self):
        with self.assertRaises(ValueError):
            run_suite([Case("x"), Case("x")], lambda t: [])
        with self.assertRaises(ValueError):
            run_suite([Case("x")], lambda t: [], trials=0)

    def test_score_runs_missing(self):
        rep = score_runs([Case("a", expected=[E("f")]), Case("b")], {"a": [[oa("f", {})]]})
        self.assertTrue(rep.results["a"][0].passed)
        self.assertEqual(rep.results["b"][0].checks, {"missing_run": False})

    def test_empty_report(self):
        rep = Report({})
        self.assertEqual((rep.pass_rate, rep.trials, rep.mean_metrics()), (0.0, 0, {}))


class FilesAndCliTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.cases = os.path.join(self.dir.name, "cases.jsonl")
        self.runs = os.path.join(self.dir.name, "runs.jsonl")
        with open(self.cases, "w") as fh:
            fh.write("# comment line\n")
            fh.write(json.dumps({"id": "w", "expected": [{"name": "get_weather",
                     "args": {"city": "Paris", "unit": {"$oneof": ["C", "F"]}}}],
                     "answer": {"$contains": "paris"}, "tags": ["read"]}) + "\n\n")
            fh.write(json.dumps({"id": "chat", "expected": [], "mode": "exact"}) + "\n")
        good = [oa("get_weather", {"city": "Paris", "unit": "C"}), say("Paris is 18C")]
        bad = [oa("get_weather", {"city": "Paris", "unit": "K"}), say("Paris is warm")]
        with open(self.runs, "w") as fh:
            for msgs in (good, bad):
                fh.write(json.dumps({"id": "w", "messages": msgs}) + "\n")
            for _ in range(2):
                fh.write(json.dumps({"id": "chat", "messages": [say("hi")]}) + "\n")

    def tearDown(self):
        self.dir.cleanup()

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_load(self):
        cases = load_cases(self.cases)
        self.assertEqual([c.id for c in cases], ["w", "chat"])
        self.assertEqual(len(load_runs(self.runs)["w"]), 2)

    def test_bad_case_files(self):
        bad = os.path.join(self.dir.name, "bad.jsonl")
        for line, msg in (('{"id": "x", "expectd": []}', "unknown keys"), ("{oops", "invalid JSON"),
                          ("[1]", "JSON object"), ('{"input": 1}', "missing 'id'")):
            with open(bad, "w") as fh:
                fh.write(line + "\n")
            with self.assertRaises(ValueError) as cm:
                load_cases(bad)
            self.assertIn(msg, str(cm.exception))

    def test_cli_score_text_and_gate(self):
        code, out, _ = self.run_cli("score", self.cases, self.runs)
        self.assertEqual(code, 0)
        self.assertIn("FLAKY w  1/2", out)
        self.assertIn("PASS  chat  2/2", out)
        self.assertIn("pass@2 100.0%   pass^2 50.0%", out)
        code, _, err = self.run_cli("score", self.cases, self.runs, "--min-pass-rate", "0.9")
        self.assertEqual(code, 1)
        self.assertIn("below", err)

    def test_cli_formats(self):
        code, out, _ = self.run_cli("score", self.cases, self.runs, "--format", "json", "--k", "1")
        self.assertEqual(json.loads(out)["pass@1"], 0.75)
        code, out, _ = self.run_cli("score", self.cases, self.runs, "--format", "markdown")
        self.assertIn("| w | 1/2 |", out)

    def test_cli_calls_and_errors(self):
        path = os.path.join(self.dir.name, "t.json")
        with open(path, "w") as fh:
            json.dump({"messages": [oa("f", {"a": 1}), say("done")]}, fh)
        code, out, _ = self.run_cli("calls", path)
        self.assertEqual((code, out), (0, "1. f(a=1)\nanswer: done\n"))
        code, _, err = self.run_cli("score", "/nonexistent.jsonl", self.runs)
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
