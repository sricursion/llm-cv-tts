#!/usr/bin/env python3
"""Aggregate CV-TTS harness outputs into comparison tables + a summary CSV.

Reads <out-dir>/runs.jsonl and <out-dir>/rounds.jsonl (produced by run_grid.py)
and emits:

  * <out-dir>/summary.csv             one row per method
  * printed: method comparison table
  * printed: false-acceptance table   (run-level + round-level verifier FAR/FRR)
  * printed: refinement-thrash table
  * printed: verifier-cost table
  * printed: DECISIVE B4-vs-full deltas

Stdlib only.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

# Stable display order if present.
METHOD_ORDER = [
    "original_tts_single_verifier",
    "cvtts_verdict_only_k3", "cvtts_full_k3",
    "cvtts_verdict_only_k5", "cvtts_full_k5",
]


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else 0.0


def _rate(num, den):
    return (num / den) if den else 0.0


def _order(methods):
    known = [m for m in METHOD_ORDER if m in methods]
    rest = sorted(m for m in methods if m not in METHOD_ORDER)
    return known + rest


def aggregate(out_dir: Path):
    runs = [r for r in _read_jsonl(out_dir / "runs.jsonl") if "error" not in r]
    rounds = _read_jsonl(out_dir / "rounds.jsonl")
    errors = [r for r in _read_jsonl(out_dir / "runs.jsonl") if "error" in r]

    by_method_runs = defaultdict(list)
    for r in runs:
        by_method_runs[r["method"]].append(r)
    by_method_rounds = defaultdict(list)
    for r in rounds:
        by_method_rounds[r["method"]].append(r)

    methods = _order(set(by_method_runs) | set(by_method_rounds))

    summary = {}
    for m in methods:
        mr = by_method_runs.get(m, [])
        rr = by_method_rounds.get(m, [])
        n = len(mr)

        n_accept = sum(1 for r in mr if r["accepted"])
        n_fa = sum(1 for r in mr if r["false_acceptance"])
        n_fr = sum(1 for r in mr if r["false_rejection"])

        # round-level verifier calibration (higher N)
        n_wrong = sum(1 for r in rr if not r["round_correct"])
        n_correct = sum(1 for r in rr if r["round_correct"])
        round_fa = sum(1 for r in rr if r["round_false_accept"])
        round_fr = sum(1 for r in rr if r["round_false_reject"])

        summary[m] = {
            "method": m,
            "n_runs": n,
            "n_rounds": len(rr),
            "pass@1": round(_mean([r["final_correct"] for r in mr]), 4),
            "accept_rate": round(_mean([r["accepted"] for r in mr]), 4),
            "run_FA_rate": round(_mean([r["false_acceptance"] for r in mr]), 4),
            "run_FA_among_accepted": round(_rate(n_fa, n_accept), 4),
            "run_FR_rate": round(_mean([r["false_rejection"] for r in mr]), 4),
            "round_FAR": round(_rate(round_fa, n_wrong), 4),   # P(accept | wrong)
            "round_FRR": round(_rate(round_fr, n_correct), 4),  # P(reject | correct)
            "mean_rounds": round(_mean([r["n_rounds"] for r in mr]), 3),
            "mean_rounds_to_accept": round(_mean([r["rounds_to_accept"] for r in mr]), 3),
            "mean_flips": round(_mean([r["flips_vs_single"] for r in mr]), 3),
            "mean_gen_calls": round(_mean([r["gen_calls"] for r in mr]), 3),
            "mean_verifier_calls": round(_mean([r["verifier_calls"] for r in mr]), 3),
            "thrash_per_run": round(_mean([r["thrash_total"] for r in mr]), 4),
            "thrash_consensus_total": sum(r["thrash_consensus"] for r in mr),
            "thrash_single_total": sum(r["thrash_single"] for r in mr),
        }

    return summary, methods, len(runs), len(errors)


def _print_table(title, columns, rows):
    print(f"\n=== {title} ===")
    widths = [len(c) for c in columns]
    for row in rows:
        for i, c in enumerate(columns):
            widths[i] = max(widths[i], len(str(row.get(c, ""))))
    header = "  ".join(c.ljust(widths[i]) for i, c in enumerate(columns))
    print(header)
    print("  ".join("-" * widths[i] for i in range(len(columns))))
    for row in rows:
        print("  ".join(str(row.get(c, "")).ljust(widths[i]) for i, c in enumerate(columns)))


def _decisive(summary):
    print("\n=== DECISIVE: consensus localization delta (full - verdict_only) ===")
    print("(positive pass@1 delta and negative FA/thrash deltas => consensus adds value)")
    for k in ("k3", "k5"):
        b4 = summary.get(f"cvtts_verdict_only_{k}")
        full = summary.get(f"cvtts_full_{k}")
        if not b4 or not full:
            continue
        print(f"\n  [{k}]  verdict_only -> full")
        for metric, better in (("pass@1", "higher"), ("run_FA_rate", "lower"),
                               ("round_FAR", "lower"), ("thrash_per_run", "lower"),
                               ("run_FR_rate", "lower")):
            d = round(full[metric] - b4[metric], 4)
            mark = "[+]" if ((better == "higher" and d > 0) or (better == "lower" and d < 0)) \
                else ("[0]" if d == 0 else "[-]")
            print(f"    {metric:16s} {b4[metric]:>8} -> {full[metric]:>8}  delta={d:+.4f} "
                  f"(want {better}) {mark}")
    print("\n  NOTE: in --dry-run the mock generator ignores critique *content*, so B4 and")
    print("  full are expected to tie on correctness/thrash; they still differ in the trace")
    print("  (critique_is_consensus / consensus_issue_count). Real models are where the")
    print("  decisive delta appears.")


def main():
    if len(sys.argv) < 2:
        print("usage: python aggregate_results.py <out-dir>")
        return 2
    out_dir = Path(sys.argv[1]).expanduser().resolve()
    summary, methods, n_runs, n_err = aggregate(out_dir)
    if not summary:
        print(f"No results found under {out_dir} (expected runs.jsonl / rounds.jsonl).")
        return 1

    rows = [summary[m] for m in methods]

    _print_table("Method comparison",
                 ["method", "n_runs", "pass@1", "accept_rate", "mean_rounds",
                  "mean_flips"], rows)
    _print_table("False acceptance / rejection",
                 ["method", "run_FA_rate", "run_FA_among_accepted", "run_FR_rate",
                  "round_FAR", "round_FRR"], rows)
    _print_table("Refinement thrash",
                 ["method", "thrash_per_run", "thrash_consensus_total",
                  "thrash_single_total"], rows)
    _print_table("Verifier cost",
                 ["method", "mean_verifier_calls", "mean_gen_calls",
                  "mean_rounds_to_accept"], rows)
    _decisive(summary)

    # summary.csv
    csv_path = out_dir / "summary.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"\n[aggregate] {n_runs} runs, {n_err} errors. summary.csv -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
