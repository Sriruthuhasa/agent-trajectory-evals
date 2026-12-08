"""Test cases, scoring, multi-trial runs and reports (pass@k and pass^k).

>>> from trajectory_evals.match import Contains
>>> case = Case("weather", input="Weather in Paris?",
...             expected=[ExpectedCall("get_weather", {"city": "Paris"})],
...             forbidden=["book_flight"], answer=Contains("paris"))
>>> msgs = [{"role": "assistant", "content": [
...     {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Paris"}}]},
...     {"role": "assistant", "content": "Paris: 18C and sunny."}]
>>> evaluate(case, msgs).passed
True
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .compare import MODES, ExpectedCall, match_trajectory, trajectory_metrics
from .match import match_value
from .trajectory import ToolCall, extract_calls, final_answer

__all__ = ["Case", "CaseResult", "Report", "evaluate", "run_suite", "score_runs",
           "pass_at_k", "pass_hat_k"]


@dataclass
class Case:
    """One scenario for the agent.

    expected       calls the agent should make (see ``mode``)
    mode           exact | in_order | any_order | unordered_exact
    forbidden      tool names (or matchers) that must never be called
    max_calls      upper limit on the number of tool calls
    answer         value/matcher the final answer text must satisfy
    no_duplicates  fail if the agent repeats an identical call
    """

    id: str
    input: Any = None
    expected: List[ExpectedCall] = field(default_factory=list)
    mode: str = "in_order"
    forbidden: List[Any] = field(default_factory=list)
    max_calls: Optional[int] = None
    answer: Any = None
    no_duplicates: bool = False
    tags: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"case {self.id!r}: mode must be one of {MODES}")
        self.expected = [e if isinstance(e, ExpectedCall) else ExpectedCall(**e) for e in self.expected]


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    checks: Dict[str, bool]
    failures: List[str]
    metrics: Dict[str, float]
    calls: List[ToolCall]
    answer: str
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.case_id, "passed": self.passed, "checks": self.checks,
            "failures": self.failures, "metrics": self.metrics,
            "calls": [{"name": c.name, "args": c.args} for c in self.calls],
            "answer": self.answer, "tags": self.tags,
        }


def evaluate(case: Case, messages: Iterable[Any]) -> CaseResult:
    """Score one transcript against one case."""
    messages = list(messages or [])
    calls = extract_calls(messages)
    answer = final_answer(messages)
    checks: Dict[str, bool] = {}
    failures: List[str] = []

    m = match_trajectory(case.expected, calls, case.mode)
    checks["trajectory"] = m.ok
    if not m.ok:
        failures.append(f"trajectory ({case.mode}): {m.reason}")

    bad_args = [c for c in calls if c.parse_error]
    checks["valid_args"] = not bad_args
    if bad_args:
        failures.append("invalid JSON arguments: " + ", ".join(c.name for c in bad_args))

    if case.forbidden:
        hit = [c.name for c in calls if any(match_value(f, c.name) for f in case.forbidden)]
        checks["forbidden"] = not hit
        if hit:
            failures.append("forbidden tool called: " + ", ".join(dict.fromkeys(hit)))

    if case.max_calls is not None:
        checks["max_calls"] = len(calls) <= case.max_calls
        if not checks["max_calls"]:
            failures.append(f"too many calls: {len(calls)} > {case.max_calls}")

    metrics = trajectory_metrics(case.expected, calls)

    if case.no_duplicates:
        checks["no_duplicates"] = metrics["redundant_calls"] == 0
        if not checks["no_duplicates"]:
            failures.append(f"repeated identical calls: {metrics['redundant_calls']}")

    if case.answer is not None:
        checks["answer"] = match_value(case.answer, answer)
        if not checks["answer"]:
            short = answer if len(answer) <= 80 else answer[:77] + "..."
            failures.append(f"answer {short!r} does not match {case.answer!r}")

    return CaseResult(case.id, all(checks.values()), checks, failures, metrics, calls, answer,
                      list(case.tags))


def _comb(n: int, k: int) -> int:
    return math.comb(n, k) if 0 <= k <= n else 0


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k trials passes (unbiased, from n trials with c passes).

    >>> pass_at_k(4, 1, 1), pass_at_k(4, 1, 4)
    (0.25, 1.0)
    """
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    if n - c < k:
        return 1.0
    return 1.0 - _comb(n - c, k) / _comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that all k trials pass (pass^k, a reliability score).

    >>> pass_hat_k(4, 3, 1), pass_hat_k(4, 3, 4)
    (0.75, 0.0)
    """
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    return _comb(c, k) / _comb(n, k)


@dataclass
class Report:
    """Results of a suite. ``results[case_id]`` holds one CaseResult per trial."""

    results: Dict[str, List[CaseResult]]

    @property
    def trials(self) -> int:
        return min((len(v) for v in self.results.values()), default=0)

    @property
    def pass_rate(self) -> float:
        """Share of all trials that passed."""
        flat = [r for rs in self.results.values() for r in rs]
        return sum(r.passed for r in flat) / len(flat) if flat else 0.0

    def pass_at_k(self, k: int = 1) -> float:
        """Mean over cases of pass@k."""
        vals = [pass_at_k(len(rs), sum(r.passed for r in rs), k) for rs in self.results.values()]
        return sum(vals) / len(vals) if vals else 0.0

    def pass_hat_k(self, k: int = 1) -> float:
        """Mean over cases of pass^k."""
        vals = [pass_hat_k(len(rs), sum(r.passed for r in rs), k) for rs in self.results.values()]
        return sum(vals) / len(vals) if vals else 0.0

    def mean_metrics(self) -> Dict[str, float]:
        flat = [r for rs in self.results.values() for r in rs]
        if not flat:
            return {}
        keys = flat[0].metrics.keys()
        return {k: sum(r.metrics[k] for r in flat) / len(flat) for k in keys}

    def failure_counts(self) -> Dict[str, int]:
        """How many trials failed each check, most common first."""
        counts: Dict[str, int] = {}
        for rs in self.results.values():
            for r in rs:
                for name, ok in r.checks.items():
                    if not ok:
                        counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def by_tag(self) -> Dict[str, float]:
        """Pass rate per tag."""
        acc: Dict[str, List[bool]] = {}
        for rs in self.results.values():
            for r in rs:
                for t in r.tags:
                    acc.setdefault(t, []).append(r.passed)
        return {t: sum(v) / len(v) for t, v in sorted(acc.items())}

    def to_dict(self, k: Optional[int] = None) -> Dict[str, Any]:
        k = k or self.trials
        out: Dict[str, Any] = {
            "cases": len(self.results), "trials": self.trials, "pass_rate": self.pass_rate,
            "failure_counts": self.failure_counts(), "by_tag": self.by_tag(),
            "mean_metrics": self.mean_metrics(),
            "results": {cid: [r.to_dict() for r in rs] for cid, rs in self.results.items()},
        }
        if k and self.trials:
            out[f"pass@{k}"] = self.pass_at_k(k)
            out[f"pass^{k}"] = self.pass_hat_k(k)
        return out

    def to_json(self, k: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(k), indent=2, default=str)

    def to_markdown(self, k: Optional[int] = None) -> str:
        k = k or self.trials
        lines = ["| case | passed | failures |", "|---|---|---|"]
        for cid, rs in self.results.items():
            n_ok = sum(r.passed for r in rs)
            fails = sorted({f for r in rs for f in r.failures})
            text = "<br>".join(fails).replace("|", "\\|") or "-"
            lines.append(f"| {cid} | {n_ok}/{len(rs)} | {text} |")
        lines.append("")
        lines.append(f"**Pass rate:** {self.pass_rate:.1%} over {len(self.results)} cases "
                     f"x {self.trials} trial(s)")
        if k and self.trials:
            lines.append(f"**pass@{k}:** {self.pass_at_k(k):.1%} &nbsp; "
                         f"**pass^{k}:** {self.pass_hat_k(k):.1%}")
        mm = self.mean_metrics()
        if mm:
            lines.append(f"**Mean call F1:** {mm['call_f1']:.2f} &nbsp; "
                         f"**order score:** {mm['order_score']:.2f} &nbsp; "
                         f"**steps:** {mm['steps']:.1f}")
        return "\n".join(lines)


def run_suite(cases: Sequence[Case], agent: Callable[[Any], Iterable[Any]],
              trials: int = 1) -> Report:
    """Call ``agent(case.input)`` ``trials`` times per case and score each transcript.

    If the agent raises, that trial fails with check ``agent_error``.
    """
    if trials < 1:
        raise ValueError("trials must be >= 1")
    _check_ids(cases)
    results: Dict[str, List[CaseResult]] = {}
    for case in cases:
        rs = results.setdefault(case.id, [])
        for _ in range(trials):
            try:
                messages = agent(case.input)
            except Exception as exc:  # the agent's bug is a test failure, not a crash
                rs.append(CaseResult(case.id, False, {"agent_error": False},
                                     [f"agent raised {type(exc).__name__}: {exc}"],
                                     trajectory_metrics(case.expected, []), [], "",
                                     list(case.tags)))
                continue
            rs.append(evaluate(case, messages))
    return Report(results)


def score_runs(cases: Sequence[Case], runs: Mapping[str, Sequence[Iterable[Any]]]) -> Report:
    """Score saved transcripts: ``runs[case_id]`` is a list of transcripts (one per trial).

    Cases with no transcript get one failed result with check ``missing_run``.
    """
    _check_ids(cases)
    results: Dict[str, List[CaseResult]] = {}
    for case in cases:
        transcripts = runs.get(case.id) or []
        if not transcripts:
            results[case.id] = [CaseResult(case.id, False, {"missing_run": False},
                                           ["no transcript for this case"],
                                           trajectory_metrics(case.expected, []), [], "",
                                           list(case.tags))]
        else:
            results[case.id] = [evaluate(case, t) for t in transcripts]
    return Report(results)


def _check_ids(cases: Sequence[Case]) -> None:
    seen = set()
    for c in cases:
        if c.id in seen:
            raise ValueError(f"duplicate case id {c.id!r}")
        seen.add(c.id)
