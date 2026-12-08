"""Compare an actual tool-call trajectory with the expected one.

Match modes:

* ``exact``          - same calls, same order, nothing extra
* ``in_order``       - expected calls appear in this order; extra calls allowed in between
* ``any_order``      - every expected call appears (each matched to a different actual
                       call); order and extra calls do not matter
* ``unordered_exact``- same calls in any order, nothing extra

>>> from trajectory_evals.trajectory import ToolCall
>>> actual = [ToolCall("search", {"q": "x"}), ToolCall("log"), ToolCall("answer")]
>>> match_trajectory([ExpectedCall("search"), ExpectedCall("answer")], actual, "in_order").ok
True
>>> match_trajectory([ExpectedCall("search"), ExpectedCall("answer")], actual, "exact").ok
False
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .match import match_value
from .trajectory import ToolCall

__all__ = ["ExpectedCall", "MatchResult", "MODES", "call_matches", "match_trajectory",
           "trajectory_metrics"]

MODES = ("exact", "in_order", "any_order", "unordered_exact")


@dataclass
class ExpectedCall:
    """A call the agent should make.

    ``name`` may be a string or a matcher (e.g. ``Regex("^search_")``).
    ``args=None`` means "do not check arguments". ``exact_args=True`` forbids extra keys.
    """

    name: Any
    args: Optional[Dict[str, Any]] = None
    exact_args: bool = False

    def __str__(self) -> str:
        if self.args is None:
            return f"{self.name}(...)"
        inner = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        return f"{self.name}({inner})"


def call_matches(expected: ExpectedCall, actual: ToolCall) -> bool:
    if not match_value(expected.name, actual.name):
        return False
    if expected.args is None:
        return True
    return match_value(expected.args, actual.args, exact=expected.exact_args)


def _name_only(expected: ExpectedCall, actual: ToolCall) -> bool:
    return match_value(expected.name, actual.name)


@dataclass
class MatchResult:
    ok: bool
    mode: str
    pairs: List[Tuple[int, int]] = field(default_factory=list)  # (expected idx, actual idx)
    missing: List[int] = field(default_factory=list)            # expected idx not matched
    extra: List[int] = field(default_factory=list)              # actual idx not matched
    reason: str = ""


def _bipartite(expected: Sequence[ExpectedCall], actual: Sequence[ToolCall],
               ok=call_matches) -> Dict[int, int]:
    """Maximum matching expected->actual (Kuhn's algorithm). Returns {exp_idx: act_idx}."""
    adj = [[j for j, a in enumerate(actual) if ok(e, a)] for e in expected]
    owner: Dict[int, int] = {}  # actual idx -> expected idx

    def try_assign(i: int, seen: set) -> bool:
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or try_assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(expected)):
        try_assign(i, set())
    return {i: j for j, i in owner.items()}


def _lcs_pairs(expected: Sequence[ExpectedCall], actual: Sequence[ToolCall],
               ok=call_matches) -> List[Tuple[int, int]]:
    n, m = len(expected), len(actual)
    hit = [[ok(e, a) for a in actual] for e in expected]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if hit[i][j]:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        if hit[i][j] and dp[i][j] == dp[i + 1][j + 1] + 1:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def match_trajectory(expected: Sequence[ExpectedCall], actual: Sequence[ToolCall],
                     mode: str = "in_order") -> MatchResult:
    """Check ``actual`` against ``expected`` using ``mode`` (see module docstring)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    expected, actual = list(expected), list(actual)

    if mode in ("exact", "in_order"):
        pairs = _lcs_pairs(expected, actual)
    else:
        pairs = sorted(_bipartite(expected, actual).items())

    matched_e = {i for i, _ in pairs}
    matched_a = {j for _, j in pairs}
    missing = [i for i in range(len(expected)) if i not in matched_e]
    extra = [j for j in range(len(actual)) if j not in matched_a]

    ok = not missing
    reason = ""
    if missing:
        reason = "missing or out of order: " + ", ".join(str(expected[i]) for i in missing)
        if mode in ("any_order", "unordered_exact"):
            reason = "missing: " + ", ".join(str(expected[i]) for i in missing)
    if ok and mode in ("exact", "unordered_exact") and extra:
        ok = False
        reason = "unexpected calls: " + ", ".join(str(actual[j]) for j in extra)
    return MatchResult(ok, mode, pairs, missing, extra, reason)


def _prf(matched: int, n_expected: int, n_actual: int) -> Tuple[float, float, float]:
    precision = matched / n_actual if n_actual else (1.0 if n_expected == 0 else 0.0)
    recall = matched / n_expected if n_expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def trajectory_metrics(expected: Sequence[ExpectedCall], actual: Sequence[ToolCall]) -> Dict[str, float]:
    """Graded scores in [0, 1] (plus counts) - useful when pass/fail is too coarse.

    * ``call_precision/recall/f1`` - calls matched on name + args (any order)
    * ``tool_precision/recall/f1`` - matched on tool name only
    * ``order_score`` - longest in-order match / number of expected calls
    * ``redundant_calls`` - calls repeating an earlier call with identical args
    * ``invalid_args`` - calls whose JSON arguments did not parse
    * ``steps`` - number of calls made
    """
    expected, actual = list(expected), list(actual)
    m_full = len(_bipartite(expected, actual))
    m_name = len(_bipartite(expected, actual, _name_only))
    cp, cr, cf = _prf(m_full, len(expected), len(actual))
    tp, tr, tf = _prf(m_name, len(expected), len(actual))
    order = len(_lcs_pairs(expected, actual)) / len(expected) if expected else 1.0
    seen, redundant = set(), 0
    for c in actual:
        k = c.key()
        if k in seen:
            redundant += 1
        seen.add(k)
    return {
        "call_precision": cp, "call_recall": cr, "call_f1": cf,
        "tool_precision": tp, "tool_recall": tr, "tool_f1": tf,
        "order_score": order,
        "redundant_calls": redundant,
        "invalid_args": sum(1 for c in actual if c.parse_error),
        "steps": len(actual),
    }
