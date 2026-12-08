"""Offline demo: evaluate two toy travel agents (no API key, no network).

Run:  python examples/demo.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trajectory_evals import ANY, Case, Contains, ExpectedCall, OneOf, Regex, run_suite  # noqa: E402

CASES = [
    Case("weather", input={"intent": "weather", "city": "Paris"},
         expected=[ExpectedCall("get_weather", {"city": "Paris", "unit": OneOf("C", "F")})],
         forbidden=["book_flight"], max_calls=2, answer=Contains("paris"), tags=["read-only"]),
    Case("book", input={"intent": "book", "from": "DFW", "to": "SFO", "date": "2026-12-24"},
         expected=[
             ExpectedCall("search_flights", {"origin": "DFW", "dest": "SFO", "date": Regex(r"^2026-12-24")}),
             ExpectedCall("book_flight", {"flight_id": ANY}),
         ],
         mode="in_order", no_duplicates=True, answer=Regex(r"(?i)booked"), tags=["write"]),
    Case("small-talk", input={"intent": "chat"}, expected=[], mode="exact",
         answer=Contains("hello"), tags=["read-only"]),
]


def _call(i, name, args):
    import json
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def careful_agent(task):
    """Always does the right thing (OpenAI Chat format)."""
    msgs = [{"role": "user", "content": str(task)}]
    if task["intent"] == "weather":
        msgs.append({"role": "assistant", "content": None,
                     "tool_calls": [_call(1, "get_weather", {"city": task["city"], "unit": "C"})]})
        msgs.append({"role": "tool", "tool_call_id": "call_1", "content": "18"})
        msgs.append({"role": "assistant", "content": f"It is 18C in {task['city']}."})
    elif task["intent"] == "book":
        msgs.append({"role": "assistant", "content": None, "tool_calls": [_call(1, "search_flights", {
            "origin": task["from"], "dest": task["to"], "date": task["date"]})]})
        msgs.append({"role": "tool", "tool_call_id": "call_1", "content": '[{"id": "UA42"}]'})
        msgs.append({"role": "assistant", "content": None,
                     "tool_calls": [_call(2, "book_flight", {"flight_id": "UA42"})]})
        msgs.append({"role": "tool", "tool_call_id": "call_2", "content": "ok"})
        msgs.append({"role": "assistant", "content": "Booked UA42 for you."})
    else:
        msgs.append({"role": "assistant", "content": "Hello! How can I help?"})
    return msgs


def make_flaky_agent(seed):
    """Anthropic format. Sometimes books without searching, sometimes retries a call."""
    rng = random.Random(seed)

    def agent(task):
        msgs = [{"role": "user", "content": str(task)}]
        blocks = []
        if task["intent"] == "weather":
            blocks.append({"type": "tool_use", "id": "t1", "name": "get_weather",
                           "input": {"city": task["city"], "unit": rng.choice(["C", "kelvin"])}})
            msgs.append({"role": "assistant", "content": blocks})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"Weather for {task['city']}: mild."}]})
        elif task["intent"] == "book":
            if rng.random() < 0.5:
                blocks.append({"type": "tool_use", "id": "t1", "name": "search_flights",
                               "input": {"origin": task["from"], "dest": task["to"], "date": task["date"]}})
            blocks.append({"type": "tool_use", "id": "t2", "name": "book_flight", "input": {"flight_id": "UA42"}})
            if rng.random() < 0.3:
                blocks.append({"type": "tool_use", "id": "t3", "name": "book_flight", "input": {"flight_id": "UA42"}})
            msgs.append({"role": "assistant", "content": blocks})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": "Booked!"}]})
        else:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": "Hello there."}]})
        return msgs

    return agent


if __name__ == "__main__":
    print("== careful agent ==")
    good = run_suite(CASES, careful_agent, trials=5)
    print(good.to_markdown(k=5))
    assert good.pass_rate == 1.0

    print("\n== flaky agent ==")
    bad = run_suite(CASES, make_flaky_agent(seed=7), trials=5)
    print(bad.to_markdown(k=5))
    print("\npass@1 =", f"{bad.pass_at_k(1):.0%}", " pass@5 =", f"{bad.pass_at_k(5):.0%}",
          " pass^5 =", f"{bad.pass_hat_k(5):.0%}")
    print("most failed checks:", bad.failure_counts())
    assert bad.pass_hat_k(5) < 1.0
