import unittest

from trajectory_evals import ToolCall, extract_calls, final_answer


class ExtractCallsTest(unittest.TestCase):
    def test_openai_chat_parallel_calls(self):
        msgs = [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": ""}},
        ]}]
        calls = extract_calls(msgs)
        self.assertEqual([(c.name, c.args, c.id) for c in calls], [("f", {"x": 1}, "a"), ("g", {}, "b")])

    def test_anthropic_blocks_with_text(self):
        msgs = [{"role": "assistant", "content": [
            {"type": "text", "text": "Let me check."},
            {"type": "tool_use", "id": "t1", "name": "search", "input": {"q": "x"}},
        ]}]
        calls = extract_calls(msgs)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args, {"q": "x"})

    def test_responses_api_items(self):
        items = [{"type": "function_call", "call_id": "c9", "name": "lookup", "arguments": '{"id": 3}'},
                 {"type": "function_call_output", "call_id": "c9", "output": "ok"}]
        calls = extract_calls(items)
        self.assertEqual([(c.name, c.args, c.id) for c in calls], [("lookup", {"id": 3}, "c9")])

    def test_plain_records_and_toolcall_objects(self):
        calls = extract_calls([{"name": "a", "args": {"k": 1}}, ToolCall("b"), {"name": "c", "input": None}])
        self.assertEqual([c.name for c in calls], ["a", "b", "c"])

    def test_ignores_user_and_tool_messages(self):
        msgs = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]},
                {"role": "tool", "tool_call_id": "a", "content": "x"}, "junk", None]
        self.assertEqual(extract_calls(msgs), [])

    def test_bad_json_is_flagged_not_raised(self):
        msgs = [{"role": "assistant", "tool_calls": [
            {"id": "a", "function": {"name": "f", "arguments": '{"x": 1,'}}]}]
        (c,) = extract_calls(msgs)
        self.assertTrue(c.parse_error)
        self.assertEqual(c.args, {})
        self.assertEqual(c.raw_args, '{"x": 1,')

    def test_non_object_args_are_wrapped(self):
        (c,) = extract_calls([{"name": "f", "arguments": "[1, 2]"}])
        self.assertEqual(c.args, {"__value__": [1, 2]})

    def test_key_is_order_independent(self):
        self.assertEqual(ToolCall("f", {"a": 1, "b": 2}).key(), ToolCall("f", {"b": 2, "a": 1}).key())
        self.assertNotEqual(ToolCall("f", {"a": 1}).key(), ToolCall("f", {"a": 2}).key())


class FinalAnswerTest(unittest.TestCase):
    def test_last_assistant_text(self):
        msgs = [{"role": "assistant", "content": "first"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x", "input": {}}]},
                {"role": "user", "content": "thanks"}]
        self.assertEqual(final_answer(msgs), "first")

    def test_blocks_and_responses_output_text(self):
        msgs = [{"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": "a"}, {"type": "output_text", "text": "b"}]}]
        self.assertEqual(final_answer(msgs), "a\nb")

    def test_empty(self):
        self.assertEqual(final_answer([]), "")
        self.assertEqual(final_answer(None), "")


if __name__ == "__main__":
    unittest.main()
