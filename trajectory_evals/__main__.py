"""Command line: score saved agent runs, or show the tool calls in a transcript.

    python -m trajectory_evals score cases.jsonl runs.jsonl [--k 3] [--min-pass-rate 0.9]
                                     [--format text|markdown|json]
    python -m trajectory_evals calls transcript.json

Exit code of ``score`` is 1 when the pass rate is below ``--min-pass-rate`` (for CI).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .io import load_cases, load_runs
from .suite import score_runs
from .trajectory import extract_calls, final_answer


def _text(report, k: int) -> str:
    out = []
    for cid, rs in report.results.items():
        n_ok = sum(r.passed for r in rs)
        mark = "PASS" if n_ok == len(rs) else ("FLAKY" if n_ok else "FAIL")
        out.append(f"{mark:5} {cid}  {n_ok}/{len(rs)}")
        for f in sorted({f for r in rs for f in r.failures}):
            out.append(f"      - {f}")
    out.append("")
    out.append(f"pass rate {report.pass_rate:.1%}  ({len(report.results)} cases x {report.trials} trials)")
    if k:
        out.append(f"pass@{k} {report.pass_at_k(k):.1%}   pass^{k} {report.pass_hat_k(k):.1%}")
    fc = report.failure_counts()
    if fc:
        out.append("failed checks: " + ", ".join(f"{n} x{c}" for n, c in fc.items()))
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="trajectory_evals", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score", help="score runs.jsonl against cases.jsonl")
    sc.add_argument("cases")
    sc.add_argument("runs")
    sc.add_argument("--k", type=int, default=0, help="k for pass@k / pass^k (default: trials)")
    sc.add_argument("--min-pass-rate", type=float, default=None)
    sc.add_argument("--format", choices=("text", "markdown", "json"), default="text")
    ca = sub.add_parser("calls", help="print the tool calls in a JSON transcript")
    ca.add_argument("transcript")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "calls":
            with open(args.transcript, encoding="utf-8") as fh:
                data = json.load(fh)
            msgs = data.get("messages", data) if isinstance(data, dict) else data
            for i, c in enumerate(extract_calls(msgs), 1):
                flag = "  [invalid JSON args]" if c.parse_error else ""
                print(f"{i}. {c}{flag}")
            ans = final_answer(msgs)
            if ans:
                print(f"answer: {ans}")
            return 0

        report = score_runs(load_cases(args.cases), load_runs(args.runs))
        k = args.k or report.trials
        if k > report.trials:
            ap.error(f"--k {k} is larger than the number of trials ({report.trials})")
        if args.format == "json":
            print(report.to_json(k))
        elif args.format == "markdown":
            print(report.to_markdown(k))
        else:
            print(_text(report, k))
        if args.min_pass_rate is not None and report.pass_rate < args.min_pass_rate:
            print(f"pass rate {report.pass_rate:.1%} is below {args.min_pass_rate:.1%}",
                  file=sys.stderr)
            return 1
        return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
