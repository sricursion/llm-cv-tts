#!/usr/bin/env python3
"""Optional plots for the CV-TTS harness. Degrades gracefully without matplotlib.

    python make_figs.py <out-dir>

Reads <out-dir>/summary.csv and <out-dir>/rounds.jsonl and writes PNGs to
<out-dir>/figs/. If matplotlib is unavailable it prints the data it *would*
plot and exits 0 (so it never breaks a pipeline / smoke test).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def _read_csv(path: Path):
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def calibration_bins(rounds, nbins=5):
    """Bin rounds by pass_rate and return (bin_center, empirical_correct, n)."""
    buckets = defaultdict(list)
    for r in rounds:
        pr = float(r.get("pass_rate", 0.0))
        b = min(nbins - 1, int(pr * nbins))
        buckets[b].append(1.0 if r.get("round_correct") else 0.0)
    pts = []
    for b in range(nbins):
        vals = buckets.get(b, [])
        if vals:
            pts.append(((b + 0.5) / nbins, sum(vals) / len(vals), len(vals)))
    return pts


def main():
    if len(sys.argv) < 2:
        print("usage: python make_figs.py <out-dir>")
        return 2
    out_dir = Path(sys.argv[1]).expanduser().resolve()
    summary = _read_csv(out_dir / "summary.csv")
    rounds = _read_jsonl(out_dir / "rounds.jsonl")
    if not summary:
        print(f"No summary.csv under {out_dir}; run aggregate_results.py first.")
        return 1

    cal = calibration_bins(rounds)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[make_figs] matplotlib unavailable ({e}); printing data instead.")
        print("\ncorrectness vs verifier calls:")
        for s in summary:
            print(f"  {s['method']:30s} verifier_calls={s['mean_verifier_calls']:>8} "
                  f"pass@1={s['pass@1']}")
        print("\nFA / thrash by method:")
        for s in summary:
            print(f"  {s['method']:30s} run_FA_rate={s['run_FA_rate']:>6} "
                  f"round_FAR={s['round_FAR']:>6} thrash_per_run={s['thrash_per_run']:>6}")
        print("\npass-rate calibration (bin_center, empirical_correct, n):")
        for c, acc, n in cal:
            print(f"  {c:.2f}  {acc:.3f}  (n={n})")
        return 0

    figs = out_dir / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    methods = [s["method"] for s in summary]

    def _flt(s, k):
        try:
            return float(s[k])
        except (KeyError, ValueError):
            return 0.0

    # 1) correctness vs verifier calls
    plt.figure(figsize=(6, 4))
    for s in summary:
        plt.scatter(_flt(s, "mean_verifier_calls"), _flt(s, "pass@1"))
        plt.annotate(s["method"], (_flt(s, "mean_verifier_calls"), _flt(s, "pass@1")),
                     fontsize=7)
    plt.xlabel("mean verifier calls"); plt.ylabel("pass@1")
    plt.title("Correctness vs verifier cost"); plt.tight_layout()
    plt.savefig(figs / "correctness_vs_verifier_calls.png", dpi=120); plt.close()

    # 2) FAR by method
    plt.figure(figsize=(7, 4))
    x = range(len(methods))
    plt.bar([i - 0.2 for i in x], [_flt(s, "run_FA_rate") for s in summary], width=0.4,
            label="run FA rate")
    plt.bar([i + 0.2 for i in x], [_flt(s, "round_FAR") for s in summary], width=0.4,
            label="round FAR")
    plt.xticks(list(x), methods, rotation=30, ha="right", fontsize=7)
    plt.ylabel("false acceptance"); plt.legend(); plt.title("False acceptance by method")
    plt.tight_layout(); plt.savefig(figs / "false_acceptance.png", dpi=120); plt.close()

    # 3) thrash by method
    plt.figure(figsize=(7, 4))
    plt.bar(methods, [_flt(s, "thrash_per_run") for s in summary])
    plt.xticks(rotation=30, ha="right", fontsize=7)
    plt.ylabel("thrash events / run"); plt.title("Refinement thrash by method")
    plt.tight_layout(); plt.savefig(figs / "thrash_by_method.png", dpi=120); plt.close()

    # 4) calibration
    if cal:
        plt.figure(figsize=(5, 5))
        plt.plot([0, 1], [0, 1], "--", color="gray")
        plt.plot([c for c, _, _ in cal], [a for _, a, _ in cal], "o-")
        plt.xlabel("verifier pass-rate"); plt.ylabel("empirical correctness")
        plt.title("Pass-rate calibration"); plt.tight_layout()
        plt.savefig(figs / "calibration.png", dpi=120); plt.close()

    print(f"[make_figs] wrote PNGs to {figs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
