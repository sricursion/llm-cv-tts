#!/usr/bin/env python3
"""CV-TTS research harness: the decisive B4-vs-full experiment, one command away.

Primary research question
-------------------------
Does *consensus critique localization* add value beyond ordinary verifier
*verdict ensembling*?

    B4   (cvtts_verdict_only_*) = K-sample verdict ensemble, consensus OFF
    Full (cvtts_full_*)         = K-sample verdict ensemble, consensus ON

If full CV-TTS does not beat B4 on false acceptance, refinement thrash, or final
correctness, the novelty collapses toward "GenRM in a loop". This runner makes
that comparison reproducible on answer-verifiable tasks (exact correctness, so
exact false-acceptance — no subjective proof judging).

It drives the instrumented `tts_gen.py` as a subprocess, reads the per-round
JSONL trace it emits (`--cvtts-trace-out`), grades each round's candidate against
ground truth, and writes:

    <out-dir>/rounds.jsonl   one row per refinement round (enriched w/ correctness)
    <out-dir>/runs.jsonl     one row per (method, seed, problem)

Then run `aggregate_results.py <out-dir>` to get the comparison tables.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TTS_SCRIPT = HERE.parent / "tts_gen.py"

sys.path.insert(0, str(HERE))
from answer_check import extract_final_answer, grade  # noqa: E402

# --- Method presets ---------------------------------------------------------
# B4 (verdict_only) and Full differ ONLY in `consensus`; same K and threshold.
# That isolation is the whole point of the decisive experiment.
METHODS = {
    "original_tts_single_verifier": dict(k=1, threshold=1.0, consensus=False, selection="legacy"),
    "cvtts_verdict_only_k3":        dict(k=3, threshold=0.5, consensus=False, selection="legacy"),
    "cvtts_full_k3":                dict(k=3, threshold=0.5, consensus=True,  selection="legacy"),
    "cvtts_verdict_only_k5":        dict(k=5, threshold=0.5, consensus=False, selection="legacy"),
    "cvtts_full_k5":                dict(k=5, threshold=0.5, consensus=True,  selection="legacy"),
}

# Defaults used only in --dry-run when a problem does not specify its own pattern.
# verdicts "yes,no,no" => majority rejects (pass_rate 1/3); answers "7,42" cycle
# so the init candidate is correct (gold 42) but refinement regresses it => a
# deterministic refinement-thrash event for plumbing tests.
DEFAULT_DRYRUN_VERDICTS = "yes,no,no"
DEFAULT_DRYRUN_ANSWERS = "7,42"


def load_problems(path: Path) -> list[dict]:
    problems = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            problems.append(json.loads(line))
    return problems


def build_cmd(method_cfg, problem_file, trace_path, metrics_path, out_path, log_path,
              dataset_name, max_runs, parallel_runs, dry_run):
    cmd = [
        sys.executable, str(TTS_SCRIPT), str(problem_file),
        "--dataset_name", dataset_name,
        "--max_runs", str(max_runs),
        "--parallel_runs", str(parallel_runs),
        "--verify-samples", str(method_cfg["k"]),
        "--accept-threshold", str(method_cfg["threshold"]),
        "--selection-metric", method_cfg["selection"],
        "--cvtts-trace-out", str(trace_path),
        "--cvtts-metrics-out", str(metrics_path),
        "--out", str(out_path),
        "--log", str(log_path),
    ]
    if method_cfg["consensus"]:
        cmd.append("--consensus-bug-localization")
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def make_env(args, problem):
    env = os.environ.copy()
    env["MODEL_NAME"] = args.model
    if args.api_url:
        env["API_URL"] = args.api_url
    if args.api_key is not None:
        env["OPENAI_API_KEY"] = args.api_key
    if args.dry_run:
        env["DECODE_DRY_RUN"] = "1"
        env.setdefault("OPENAI_API_KEY", "dummy")
        env["CVTTS_DRYRUN_VERDICTS"] = str(problem.get("dryrun_verdicts", DEFAULT_DRYRUN_VERDICTS))
        env["CVTTS_DRYRUN_ANSWERS"] = str(problem.get("dryrun_answers", DEFAULT_DRYRUN_ANSWERS))
    return env


def read_trace(trace_path: Path) -> list[dict]:
    if not trace_path.is_file():
        return []
    rows = []
    with trace_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def analyze_run(trace, method, seed, problem):
    """Grade each round + final candidate, derive FA/FR + thrash for one run."""
    gold = str(problem.get("answer", ""))
    pid = problem.get("id", "?")

    round_rows = [r for r in trace if r.get("phase") in ("init", "refine")]
    round_rows.sort(key=lambda r: (r.get("run_idx", 0), r.get("round_index", 0)))
    final_rows = [r for r in trace if r.get("phase") == "final"]
    final = final_rows[-1] if final_rows else {}

    enriched_rounds = []
    for r in round_rows:
        ans = extract_final_answer(r.get("candidate_excerpt", ""))
        correct = grade(ans, gold)
        accepted_round = bool(r.get("accepted"))
        enriched = dict(r)
        enriched.update({
            "method": method, "seed": seed, "problem_id": pid, "gold": gold,
            "round_answer": ans, "round_correct": correct,
            # round-level verifier calibration ingredients:
            "round_false_accept": bool(accepted_round and not correct),
            "round_false_reject": bool((not accepted_round) and correct),
        })
        # drop the bulky excerpt/critique from the persisted round row to keep
        # rounds.jsonl small; keep a short critique preview for inspection.
        enriched["critique_preview"] = (enriched.pop("critique_used", "") or "")[:200]
        enriched.pop("candidate_excerpt", None)
        enriched_rounds.append(enriched)

    # Run-level outcome
    success = bool(final.get("success", False))
    final_answer = extract_final_answer(final.get("candidate_excerpt", "")) if final else None
    final_correct = grade(final_answer, gold)

    best_seen_correct = any(r["round_correct"] for r in enriched_rounds)
    flips = sum(1 for r in enriched_rounds if r.get("flipped"))
    gen_calls = max((r.get("gen_calls_cum", 0) for r in enriched_rounds), default=0)
    verifier_calls = max((r.get("verifier_calls_cum", 0) for r in enriched_rounds), default=0)

    # Refinement thrash: correct -> incorrect across consecutive rounds, attributed
    # to the critique produced by the EARLIER round.
    thrash_total = thrash_consensus = thrash_single = 0
    thrash_events = []
    for a, b in zip(enriched_rounds, enriched_rounds[1:]):
        if a["round_correct"] and not b["round_correct"]:
            thrash_total += 1
            if a.get("critique_is_consensus"):
                thrash_consensus += 1
            else:
                thrash_single += 1
            thrash_events.append({
                "from_round": a.get("round_index"),
                "to_round": b.get("round_index"),
                "critique_is_consensus": bool(a.get("critique_is_consensus")),
                "from_agreement": a.get("agreement"),
            })

    run_row = {
        "method": method, "seed": seed, "problem_id": pid, "gold": gold,
        "final_answer": final_answer, "final_correct": final_correct,
        "accepted": success,
        "false_acceptance": bool(success and not final_correct),
        "false_rejection": bool((not success) and best_seen_correct),
        "best_seen_correct": best_seen_correct,
        "n_rounds": len(enriched_rounds),
        "rounds_to_accept": len(enriched_rounds) if success else None,
        "flips_vs_single": flips,
        "gen_calls": gen_calls,
        "verifier_calls": verifier_calls,
        "thrash_total": thrash_total,
        "thrash_consensus": thrash_consensus,
        "thrash_single": thrash_single,
        "thrash_events": thrash_events,
        "trace_rows": len(trace),
    }
    return run_row, enriched_rounds


def main():
    ap = argparse.ArgumentParser(description="CV-TTS B4-vs-full experiment runner.")
    ap.add_argument("--problems", type=Path, required=True, help="JSONL with id/question/answer.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--methods", default=",".join(METHODS),
                    help="Comma-separated subset of: " + ", ".join(METHODS))
    ap.add_argument("--seeds", default="0", help="Comma-separated seeds.")
    ap.add_argument("--max-runs", type=int, default=1, help="Parallel rollouts per problem (best-of-N).")
    ap.add_argument("--parallel-runs", type=int, default=1)
    ap.add_argument("--dataset-name", default="aime",
                    help="Passed to tts_gen; keep non-proof so answers are graded.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=os.environ.get("MODEL_NAME", "SU01"))
    ap.add_argument("--api-url", default=os.environ.get("API_URL"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--limit", type=int, default=None, help="Cap number of problems.")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in METHODS:
            ap.error(f"unknown method {m!r}; choose from {list(METHODS)}")
    seeds = [int(s) for s in str(args.seeds).split(",") if str(s).strip()]
    problems = load_problems(args.problems)
    if args.limit:
        problems = problems[:args.limit]

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.jsonl"
    rounds_path = out_dir / "rounds.jsonl"

    n_total = len(methods) * len(seeds) * len(problems)
    print(f"[run_grid] methods={methods}")
    print(f"[run_grid] seeds={seeds} problems={len(problems)} -> {n_total} runs "
          f"(dry_run={args.dry_run})")

    n_done = n_fail = 0
    with runs_path.open("w", encoding="utf-8") as runs_f, \
         rounds_path.open("w", encoding="utf-8") as rounds_f:
        for method in methods:
            cfg = METHODS[method]
            mdir = out_dir / method
            mdir.mkdir(parents=True, exist_ok=True)
            for problem in problems:
                pid = problem.get("id", "p")
                # Write the question to a temp problem file for tts_gen.
                pf = mdir / f"{pid}.txt"
                pf.write_text(str(problem.get("question", "")), encoding="utf-8")
                for seed in seeds:
                    tag = f"{pid}_s{seed}"
                    trace_path = mdir / f"{tag}.trace.jsonl"
                    metrics_path = mdir / f"{tag}.metrics.json"
                    out_path = mdir / f"{tag}.out.txt"
                    log_path = mdir / f"{tag}.log"
                    cmd = build_cmd(cfg, pf, trace_path, metrics_path, out_path, log_path,
                                    args.dataset_name, args.max_runs, args.parallel_runs,
                                    args.dry_run)
                    env = make_env(args, problem)
                    try:
                        with log_path.open("w", encoding="utf-8") as logf:
                            rc = subprocess.run(cmd, cwd=str(HERE.parent), env=env,
                                                stdout=logf, stderr=subprocess.STDOUT).returncode
                    except Exception as e:  # noqa: BLE001
                        rc = -1
                        print(f"[run_grid] EXC {method}/{tag}: {e}")

                    trace = read_trace(trace_path)
                    if rc != 0 or not trace:
                        n_fail += 1
                        runs_f.write(json.dumps({
                            "method": method, "seed": seed, "problem_id": pid,
                            "error": f"rc={rc} trace_rows={len(trace)}",
                        }) + "\n")
                        print(f"[run_grid] FAIL {method}/{tag} rc={rc} trace_rows={len(trace)}")
                        continue

                    run_row, enriched_rounds = analyze_run(trace, method, seed, problem)
                    runs_f.write(json.dumps(run_row, ensure_ascii=False) + "\n")
                    for r in enriched_rounds:
                        rounds_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n_done += 1
                    print(f"[run_grid] ok  {method}/{tag} "
                          f"final_correct={run_row['final_correct']} "
                          f"accepted={run_row['accepted']} thrash={run_row['thrash_total']} "
                          f"verifier_calls={run_row['verifier_calls']}")

    print(f"\n[run_grid] done: {n_done} ok, {n_fail} failed")
    print(f"[run_grid] runs   -> {runs_path}")
    print(f"[run_grid] rounds -> {rounds_path}")
    print(f"[run_grid] next: python {HERE.name}/aggregate_results.py {out_dir}")
    return 1 if n_fail and not n_done else 0


if __name__ == "__main__":
    raise SystemExit(main())
