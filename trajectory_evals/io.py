"""Load cases and saved agent runs from JSONL files.

cases.jsonl - one case per line::

    {"id": "weather-paris", "input": "Weather in Paris?",
     "expected": [{"name": "get_weather", "args": {"city": "Paris", "unit": {"$any": true}}}],
     "mode": "in_order", "forbidden": ["book_flight"], "max_calls": 3,
     "answer": {"$contains": "paris"}, "no_duplicates": true, "tags": ["weather"]}

runs.jsonl - one transcript per line; repeat an id for multiple trials::

    {"id": "weather-paris", "messages": [ ...OpenAI / Anthropic / Responses messages... ]}
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List

from .compare import ExpectedCall
from .match import from_spec
from .suite import Case

__all__ = ["read_jsonl", "case_from_dict", "load_cases", "load_runs"]

_CASE_KEYS = {"id", "input", "expected", "mode", "forbidden", "max_calls", "answer",
              "no_duplicates", "tags"}


def read_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from None
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: each line must be a JSON object")
            yield obj


def case_from_dict(d: Dict[str, Any]) -> Case:
    unknown = set(d) - _CASE_KEYS
    if unknown:
        raise ValueError(f"case {d.get('id')!r}: unknown keys {sorted(unknown)}")
    if "id" not in d:
        raise ValueError("case is missing 'id'")
    expected = []
    for e in d.get("expected", []):
        if isinstance(e, str):
            e = {"name": e}
        args = e.get("args")
        expected.append(ExpectedCall(from_spec(e["name"]),
                                     None if args is None else from_spec(args),
                                     bool(e.get("exact_args", False))))
    return Case(
        id=str(d["id"]), input=d.get("input"), expected=expected,
        mode=d.get("mode", "in_order"),
        forbidden=[from_spec(f) for f in d.get("forbidden", [])],
        max_calls=d.get("max_calls"),
        answer=from_spec(d["answer"]) if "answer" in d else None,
        no_duplicates=bool(d.get("no_duplicates", False)),
        tags=list(d.get("tags", [])),
    )


def load_cases(path: str) -> List[Case]:
    return [case_from_dict(d) for d in read_jsonl(path)]


def load_runs(path: str) -> Dict[str, List[List[Any]]]:
    runs: Dict[str, List[List[Any]]] = {}
    for d in read_jsonl(path):
        if "id" not in d or "messages" not in d:
            raise ValueError(f"{path}: every run needs 'id' and 'messages'")
        runs.setdefault(str(d["id"]), []).append(d["messages"])
    return runs
