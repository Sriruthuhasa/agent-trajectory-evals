"""agent-trajectory-evals: test whether an LLM agent called the right tools, with the
right arguments, in the right order - and how reliably (pass@k / pass^k)."""

from .compare import MODES, ExpectedCall, MatchResult, call_matches, match_trajectory, trajectory_metrics
from .io import case_from_dict, load_cases, load_runs
from .match import ANY, Approx, Contains, Matcher, Not, OneOf, Predicate, Regex, from_spec, match_value
from .suite import Case, CaseResult, Report, evaluate, pass_at_k, pass_hat_k, run_suite, score_runs
from .trajectory import ToolCall, extract_calls, final_answer

__version__ = "0.1.0"

__all__ = [
    "MODES", "ExpectedCall", "MatchResult", "call_matches", "match_trajectory", "trajectory_metrics",
    "case_from_dict", "load_cases", "load_runs",
    "ANY", "Approx", "Contains", "Matcher", "Not", "OneOf", "Predicate", "Regex", "from_spec",
    "match_value",
    "Case", "CaseResult", "Report", "evaluate", "pass_at_k", "pass_hat_k", "run_suite", "score_runs",
    "ToolCall", "extract_calls", "final_answer",
]
