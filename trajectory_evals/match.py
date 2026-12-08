"""Flexible matchers for tool-call arguments and final answers.

Plain values must be equal; dicts match as a *subset* by default (extra keys in the
actual value are allowed) or exactly with ``exact=True``; lists match element by element.
Matcher objects let you say "anything", "contains", "regex", "one of", "approx".

>>> match_value({"city": "Paris"}, {"city": "Paris", "unit": "C"})
True
>>> match_value({"city": "Paris"}, {"city": "Paris", "unit": "C"}, exact=True)
False
>>> match_value({"q": Contains("flight")}, {"q": "cheap Flights to Rome"})
True
>>> match_value(Approx(0.3, tol=1e-9), 0.1 + 0.2)
True
>>> match_value(from_spec({"date": {"$regex": "^2026-"}}), {"date": "2026-12-24"})
True
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

__all__ = [
    "Matcher", "ANY", "AnyValue", "Contains", "Regex", "OneOf", "Approx", "Not",
    "Predicate", "match_value", "from_spec",
]


class Matcher:
    """Base class. Subclasses implement ``matches(value) -> bool``."""

    def matches(self, value: Any) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    def __eq__(self, other: Any) -> bool:
        return type(self) is type(other) and vars(self) == vars(other)

    __hash__ = None  # type: ignore[assignment]


class AnyValue(Matcher):
    """Matches anything (the key still has to be present when used inside a dict)."""

    def matches(self, value: Any) -> bool:
        return True

    def __repr__(self) -> str:
        return "ANY"


ANY = AnyValue()


class Contains(Matcher):
    """Substring for strings (case-insensitive by default), membership for lists/dicts."""

    def __init__(self, item: Any, case_sensitive: bool = False):
        self.item = item
        self.case_sensitive = case_sensitive

    def matches(self, value: Any) -> bool:
        if isinstance(value, str):
            if not isinstance(self.item, str):
                return False
            if self.case_sensitive:
                return self.item in value
            return self.item.casefold() in value.casefold()
        if isinstance(value, (list, tuple)):
            return any(match_value(self.item, v) for v in value)
        if isinstance(value, dict):
            return self.item in value
        return False

    def __repr__(self) -> str:
        return f"Contains({self.item!r})"


class Regex(Matcher):
    """``re.search`` on a string value (non-strings never match)."""

    def __init__(self, pattern: str, flags: int = 0):
        self.pattern = pattern
        self.flags = flags
        self._re = re.compile(pattern, flags)

    def matches(self, value: Any) -> bool:
        return isinstance(value, str) and self._re.search(value) is not None

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Regex) and (self.pattern, self.flags) == (other.pattern, other.flags)

    def __repr__(self) -> str:
        return f"Regex({self.pattern!r})"


class OneOf(Matcher):
    """Matches if any option matches (options may themselves be matchers)."""

    def __init__(self, *options: Any):
        self.options = list(options)

    def matches(self, value: Any) -> bool:
        return any(match_value(o, value) for o in self.options)

    def __repr__(self) -> str:
        return "OneOf(" + ", ".join(map(repr, self.options)) + ")"


class Approx(Matcher):
    """Number within ``tol`` (absolute) or ``rel`` (relative) of ``value``."""

    def __init__(self, value: float, tol: float = 1e-6, rel: float = 0.0):
        self.value = value
        self.tol = tol
        self.rel = rel

    def matches(self, value: Any) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return math.isclose(value, self.value, abs_tol=self.tol, rel_tol=self.rel)

    def __repr__(self) -> str:
        return f"Approx({self.value!r}, tol={self.tol!r})"


class Not(Matcher):
    """Inverts another matcher or value."""

    def __init__(self, inner: Any):
        self.inner = inner

    def matches(self, value: Any) -> bool:
        return not match_value(self.inner, value)

    def __repr__(self) -> str:
        return f"Not({self.inner!r})"


class Predicate(Matcher):
    """Wraps any ``fn(value) -> bool``. Exceptions count as no match."""

    def __init__(self, fn: Callable[[Any], bool], name: str = ""):
        self.fn = fn
        self.name = name or getattr(fn, "__name__", "predicate")

    def matches(self, value: Any) -> bool:
        try:
            return bool(self.fn(value))
        except Exception:
            return False

    def __repr__(self) -> str:
        return f"Predicate({self.name})"


def match_value(expected: Any, actual: Any, exact: bool = False) -> bool:
    """True if ``actual`` satisfies ``expected`` (see module docstring)."""
    if isinstance(expected, Matcher):
        return expected.matches(actual)
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        if exact and set(expected) != set(actual):
            return False
        return all(k in actual and match_value(v, actual[k], exact) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(expected) != len(actual):
            return False
        return all(match_value(e, a, exact) for e, a in zip(expected, actual))
    if isinstance(expected, bool) or isinstance(actual, bool):
        # keep True != 1 and False != 0
        return isinstance(expected, bool) and isinstance(actual, bool) and expected == actual
    return expected == actual


_SPEC_KEYS = {"$any", "$contains", "$regex", "$oneof", "$approx", "$not"}


def from_spec(spec: Any) -> Any:
    """Turn a JSON-friendly spec into matchers, recursively.

    ``{"$any": true}``, ``{"$contains": "x"}``, ``{"$regex": "^a"}``,
    ``{"$oneof": [1, 2]}``, ``{"$approx": 3.0}`` or ``{"$approx": [3.0, 0.1]}``,
    ``{"$not": spec}``. Anything else is returned with its children converted.
    """
    if isinstance(spec, dict):
        if len(spec) == 1:
            (key, val), = spec.items()
            if key in _SPEC_KEYS:
                if key == "$any":
                    return ANY
                if key == "$contains":
                    return Contains(from_spec(val))
                if key == "$regex":
                    return Regex(val)
                if key == "$oneof":
                    return OneOf(*[from_spec(v) for v in val])
                if key == "$approx":
                    if isinstance(val, (list, tuple)):
                        return Approx(val[0], tol=val[1] if len(val) > 1 else 1e-6)
                    return Approx(val)
                return Not(from_spec(val))
        unknown = [k for k in spec if isinstance(k, str) and k.startswith("$") and k not in _SPEC_KEYS]
        if unknown and len(spec) == 1:
            raise ValueError(f"unknown matcher {unknown[0]!r}")
        return {k: from_spec(v) for k, v in spec.items()}
    if isinstance(spec, list):
        return [from_spec(v) for v in spec]
    return spec
