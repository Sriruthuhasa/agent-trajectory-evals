import unittest

from trajectory_evals import ANY, Approx, Contains, Not, OneOf, Predicate, Regex, from_spec, match_value


class MatchValueTest(unittest.TestCase):
    def test_subset_vs_exact_dicts(self):
        self.assertTrue(match_value({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(match_value({"a": 1}, {"a": 1, "b": 2}, exact=True))
        self.assertTrue(match_value({"a": {"x": 1}}, {"a": {"x": 1, "y": 2}}))
        self.assertFalse(match_value({"a": {"x": 1}}, {"a": {"x": 1, "y": 2}}, exact=True))

    def test_missing_key_fails_even_with_any(self):
        self.assertFalse(match_value({"a": ANY}, {}))
        self.assertTrue(match_value({"a": ANY}, {"a": None}))

    def test_lists_and_bools(self):
        self.assertTrue(match_value([1, ANY], [1, "x"]))
        self.assertFalse(match_value([1], [1, 2]))
        self.assertFalse(match_value(True, 1))
        self.assertFalse(match_value(1, True))
        self.assertTrue(match_value(1, 1.0))

    def test_matchers(self):
        self.assertTrue(Contains("ROME").matches("cheap flights to rome"))
        self.assertFalse(Contains("ROME", case_sensitive=True).matches("rome"))
        self.assertTrue(Contains({"id": 1}).matches([{"id": 1, "x": 2}]))
        self.assertTrue(Contains("k").matches({"k": 0}))
        self.assertFalse(Contains(1).matches(1))
        self.assertTrue(Regex(r"^\d{4}-").matches("2026-01-01"))
        self.assertFalse(Regex("1").matches(1))
        self.assertTrue(OneOf("C", "F").matches("F"))
        self.assertTrue(Approx(100, rel=0.05).matches(104))
        self.assertFalse(Approx(1).matches(True))
        self.assertTrue(Not("x").matches("y"))
        self.assertTrue(Predicate(lambda v: v > 3).matches(5))
        self.assertFalse(Predicate(lambda v: v > 3).matches("str"))  # TypeError -> False

    def test_matcher_equality(self):
        self.assertEqual(Regex("a"), Regex("a"))
        self.assertNotEqual(Regex("a"), Regex("b"))
        self.assertEqual(Contains("x"), Contains("x"))


class FromSpecTest(unittest.TestCase):
    def test_all_spec_forms(self):
        spec = from_spec({"a": {"$any": True}, "b": {"$contains": "x"}, "c": {"$regex": "^z"},
                          "d": {"$oneof": [1, {"$regex": "q"}]}, "e": {"$approx": [2.0, 0.5]},
                          "f": {"$not": {"$contains": "bad"}}, "g": [{"$approx": 1}]})
        good = {"a": 0, "b": "xx", "c": "zed", "d": "qq", "e": 2.4, "f": "fine", "g": [1.0000001]}
        self.assertTrue(match_value(spec, good))
        self.assertFalse(match_value(spec, dict(good, f="so bad")))
        self.assertFalse(match_value(spec, dict(good, e=2.6)))

    def test_unknown_operator(self):
        with self.assertRaises(ValueError):
            from_spec({"$regx": "a"})

    def test_plain_values_untouched(self):
        self.assertEqual(from_spec({"a": [1, "b"]}), {"a": [1, "b"]})


if __name__ == "__main__":
    unittest.main()
