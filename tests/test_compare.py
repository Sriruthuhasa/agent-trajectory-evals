import unittest

from trajectory_evals import ExpectedCall as E, Regex, ToolCall as T, match_trajectory, trajectory_metrics


class MatchTrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.actual = [T("search", {"q": "a"}), T("read", {"id": 1}), T("read", {"id": 2}), T("answer")]

    def test_in_order_allows_extras(self):
        r = match_trajectory([E("search"), E("read", {"id": 2}), E("answer")], self.actual, "in_order")
        self.assertTrue(r.ok)
        self.assertEqual(r.pairs, [(0, 0), (1, 2), (2, 3)])
        self.assertEqual(r.extra, [1])

    def test_in_order_detects_wrong_order(self):
        r = match_trajectory([E("answer"), E("search")], self.actual, "in_order")
        self.assertFalse(r.ok)
        self.assertEqual(len(r.missing), 1)
        self.assertIn("out of order", r.reason)

    def test_exact(self):
        exp = [E("search"), E("read"), E("read"), E("answer")]
        self.assertTrue(match_trajectory(exp, self.actual, "exact").ok)
        r = match_trajectory(exp[:3], self.actual, "exact")
        self.assertFalse(r.ok)
        self.assertIn("unexpected calls: answer()", r.reason)

    def test_any_order_needs_distinct_calls(self):
        self.assertTrue(match_trajectory([E("answer"), E("search")], self.actual, "any_order").ok)
        self.assertTrue(match_trajectory([E("read"), E("read")], self.actual, "any_order").ok)
        self.assertFalse(match_trajectory([E("read"), E("read"), E("read")], self.actual, "any_order").ok)

    def test_any_order_uses_max_matching_not_greedy(self):
        # greedy would give the generic expectation the only call with id=1 and fail
        actual = [T("read", {"id": 1}), T("read", {"id": 2})]
        exp = [E("read"), E("read", {"id": 1})]
        self.assertTrue(match_trajectory(exp, actual, "any_order").ok)

    def test_unordered_exact(self):
        exp = [E("answer"), E("read"), E("search"), E("read")]
        self.assertTrue(match_trajectory(exp, self.actual, "unordered_exact").ok)
        self.assertFalse(match_trajectory(exp[:3], self.actual, "unordered_exact").ok)

    def test_name_matcher_and_exact_args(self):
        self.assertTrue(match_trajectory([E(Regex("^sea"))], self.actual).ok)
        self.assertFalse(match_trajectory([E("read", {}, exact_args=True)], self.actual).ok)
        self.assertTrue(match_trajectory([E("answer", {}, exact_args=True)], self.actual).ok)

    def test_empty_expected(self):
        self.assertTrue(match_trajectory([], self.actual, "in_order").ok)
        self.assertFalse(match_trajectory([], self.actual, "exact").ok)
        self.assertTrue(match_trajectory([], [], "exact").ok)

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            match_trajectory([], [], "fuzzy")


class MetricsTest(unittest.TestCase):
    def test_perfect(self):
        m = trajectory_metrics([E("a"), E("b")], [T("a"), T("b")])
        self.assertEqual((m["call_f1"], m["order_score"], m["steps"]), (1.0, 1.0, 2))

    def test_partial(self):
        exp = [E("a", {"x": 1}), E("b")]
        act = [T("b"), T("a", {"x": 2}), T("c")]
        m = trajectory_metrics(exp, act)
        self.assertAlmostEqual(m["call_precision"], 1 / 3)
        self.assertAlmostEqual(m["call_recall"], 1 / 2)
        self.assertAlmostEqual(m["tool_recall"], 1.0)
        self.assertAlmostEqual(m["tool_precision"], 2 / 3)
        self.assertAlmostEqual(m["order_score"], 1 / 2)

    def test_redundant_and_invalid(self):
        bad = T("f", {}, raw_args="{", parse_error=True)
        m = trajectory_metrics([], [T("f", {"a": 1}), T("f", {"a": 1}), T("f", {"a": 1}), bad])
        self.assertEqual(m["redundant_calls"], 2)
        self.assertEqual(m["invalid_args"], 1)
        self.assertEqual(m["call_precision"], 0.0)

    def test_both_empty(self):
        m = trajectory_metrics([], [])
        self.assertEqual((m["call_precision"], m["call_recall"], m["call_f1"]), (1.0, 1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
