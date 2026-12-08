# agent-trajectory-evals

Test LLM agents the way you test code: **did the agent call the right tools, with the right
arguments, in the right order - and how reliably?** Pure Python 3.9+, no dependencies,
works offline.

Checking only the final answer hides most agent bugs. An agent can say "Booked!" after
booking without searching first, retry the same write call twice, call a tool it should
never touch, or send arguments that are not valid JSON. This library reads the agent's
transcript, pulls out the tool-call *trajectory*, and checks it against what you expected.

## Install

```bash
pip install git+https://github.com/Sriruthuhasa/agent-trajectory-evals
```

## Quick start

```python
from trajectory_evals import ANY, Case, Contains, ExpectedCall, OneOf, Regex, run_suite

cases = [
    Case("weather", input="Weather in Paris?",
         expected=[ExpectedCall("get_weather", {"city": "Paris", "unit": OneOf("C", "F")})],
         forbidden=["book_flight"], max_calls=2, answer=Contains("paris")),
    Case("book", input="Book DFW->SFO on Dec 24",
         expected=[ExpectedCall("search_flights", {"origin": "DFW", "dest": "SFO",
                                                   "date": Regex(r"^2026-12-24")}),
                   ExpectedCall("book_flight", {"flight_id": ANY})],
         mode="in_order", no_duplicates=True),
]

report = run_suite(cases, my_agent, trials=5)   # my_agent(input) -> list of messages
print(report.to_markdown())
print(report.pass_at_k(1), report.pass_hat_k(5))
```

`my_agent` returns the message list from your agent loop. These formats are read
(and can be mixed):

| Format | Where tool calls live |
|---|---|
| OpenAI Chat Completions | assistant `tool_calls` (parallel calls included) |
| Anthropic Messages / Amazon Bedrock | assistant `content` blocks with `type: "tool_use"` |
| OpenAI Responses API | items with `type: "function_call"` |
| Plain records | `{"name": "...", "args": {...}}` |

## What a case can check

| Field | Check |
|---|---|
| `expected` + `mode` | the trajectory (see modes below) |
| `forbidden` | these tools (names or matchers) are never called |
| `max_calls` | at most N tool calls |
| `no_duplicates` | no identical call (same name + same args) repeated |
| `answer` | the final assistant text matches a value or matcher |
| always | every call's arguments were valid JSON |

**Modes**

| Mode | Passes when |
|---|---|
| `in_order` (default) | expected calls appear in order; other calls in between are fine |
| `exact` | exactly these calls in this order, nothing else |
| `any_order` | each expected call matches a *different* actual call (maximum bipartite matching, not greedy) |
| `unordered_exact` | same set of calls in any order, nothing extra |

**Argument matching.** Dicts match as a subset by default (extra keys allowed);
`ExpectedCall(..., exact_args=True)` forbids extra keys. `args=None` skips argument checks.
Matchers: `ANY`, `Contains` (case-insensitive substring / list membership), `Regex`,
`OneOf`, `Approx(value, tol, rel)`, `Not`, `Predicate(fn)`. Tool *names* can be matchers too,
e.g. `ExpectedCall(Regex("^search_"))`. `True` never equals `1`.

## Graded metrics

Pass/fail is coarse, so every result also has scores (averaged by `report.mean_metrics()`):

- `call_precision / call_recall / call_f1` - matched on name **and** args
- `tool_precision / tool_recall / tool_f1` - matched on name only (did it pick the right tools?)
- `order_score` - longest in-order match divided by expected calls
- `redundant_calls`, `invalid_args`, `steps`

## Reliability: pass@k and pass^k

Agents are not deterministic. Run each case several times (`trials=n`):

- `report.pass_at_k(k)` - chance that **at least one** of k tries passes (unbiased estimator)
- `report.pass_hat_k(k)` - chance that **all** k tries pass - the number that matters for an
  agent that runs unattended in production

Also: `report.pass_rate`, `report.failure_counts()` (which checks fail most),
`report.by_tag()`, `report.to_json()`, `report.to_markdown()`. If the agent raises, that trial
fails with check `agent_error` instead of crashing the suite.

## Scoring saved runs (CI)

Write cases and logged transcripts as JSONL (repeat an `id` for more trials):

```json
{"id": "book", "expected": [{"name": "search_flights", "args": {"date": {"$regex": "^2026-12-24"}}}, {"name": "book_flight"}], "no_duplicates": true, "answer": {"$regex": "(?i)booked"}}
```

```json
{"id": "book", "messages": [ ...your agent's messages... ]}
```

JSON matchers: `{"$any": true}`, `{"$contains": x}`, `{"$regex": "..."}`, `{"$oneof": [...]}`,
`{"$approx": [value, tol]}`, `{"$not": spec}`.

```bash
python -m trajectory_evals score examples/cases.jsonl examples/runs.jsonl --min-pass-rate 0.9
python -m trajectory_evals score cases.jsonl runs.jsonl --format markdown   # for a PR comment
python -m trajectory_evals calls transcript.json                            # print the tool calls
```

```
PASS  weather  1/1
FLAKY book  1/2
      - trajectory (in_order): missing or out of order: search_flights(origin='DFW', dest='SFO', date=Regex('^2026-12-24'))

pass rate 66.7%  (2 cases x 1 trials)
```

`score` exits with code 1 when the pass rate is below `--min-pass-rate`, so it can gate a merge.

## Demo

```bash
python examples/demo.py
```

Runs two offline toy travel agents (one careful, one flaky) through the same suite, 5 trials
each, and prints both reports - including how pass^5 exposes the flaky agent.

## Tests

```bash
python -m unittest discover -s tests     # or: pytest (also runs the doctests)
```

## License

MIT
