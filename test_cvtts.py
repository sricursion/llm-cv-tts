"""Unit tests for CV-TTS (Consensus-Verified Test-Time Scaling) aggregation.

These tests exercise the pure decision logic added to ``tts_gen.py`` without
contacting any model server, so they run anywhere:

    python su01-eval/decode/test_cvtts.py        # standalone
    pytest su01-eval/decode/test_cvtts.py        # under pytest

The key property under test is *backward compatibility*: with K=1 and
accept_threshold=1.0 the ensemble verdict is identical to a single verifier
verdict, so the default decode path is unchanged.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tts_gen as T  # noqa: E402


def test_aggregate_backward_compatible_single_verifier():
    # K=1, threshold=1.0 must reproduce the single verdict exactly.
    assert T.aggregate_verdicts(["yes"], 1.0) == ("yes", 1.0)
    assert T.aggregate_verdicts(["no"], 1.0) == ("no", 0.0)


def test_aggregate_pass_rate_and_threshold():
    v, pr = T.aggregate_verdicts(["yes", "yes", "no"], 0.5)
    assert abs(pr - 2 / 3) < 1e-9
    assert v == "yes"

    v, pr = T.aggregate_verdicts(["yes", "no", "no"], 0.5)
    assert abs(pr - 1 / 3) < 1e-9
    assert v == "no"

    # Strict threshold: 2/3 passes 0.66 but not 0.7.
    assert T.aggregate_verdicts(["yes", "yes", "no"], 0.66)[0] == "yes"
    assert T.aggregate_verdicts(["yes", "yes", "no"], 0.70)[0] == "no"


def test_aggregate_handles_messy_input():
    # Case-insensitivity, whitespace, and None entries.
    v, pr = T.aggregate_verdicts([" YES ", "No", None, "yes"], 0.5)
    assert abs(pr - 2 / 3) < 1e-9  # 2 yes out of 3 non-None
    assert v == "yes"
    assert T.aggregate_verdicts([], 1.0) == ("no", 0.0)


def test_verifier_agreement():
    assert T.verifier_agreement(1.0) == 1.0   # unanimous yes
    assert T.verifier_agreement(0.0) == 1.0   # unanimous no
    assert T.verifier_agreement(0.5) == 0.0   # maximal split
    assert abs(T.verifier_agreement(0.75) - 0.5) < 1e-9


def test_extract_findings():
    report = (
        "**Final Verdict:** invalid.\n"
        "**List of Findings:**\n"
        '*   **Location:** "By interchanging limit and integral"\n'
        "    *   **Issue:** Justification Gap.\n"
        '*   **Location:** "From A>B and C>D it follows A-C>B-D"\n'
    )
    findings = T.extract_findings(report)
    assert len(findings) == 2
    assert any("interchanging" in f for f in findings)


def test_consensus_filters_spurious_single_verifier_bugs():
    # Issue A is cited by 2 of 3 dissenting verifiers (note case/spacing differ,
    # so normalization must match them); issues B and C are each cited once.
    # With min_fraction=0.5 (need ceil(1.5) = 2), only A survives as consensus.
    r1 = '*   **Location:** "Step 3 divides by x"\n'
    r2 = '*   **Location:** "step 3 divides by X"\n*   **Location:** "unrelated nitpick B"\n'
    r3 = '*   **Location:** "different nitpick C"\n'
    report, n = T.consensus_bug_report([r1, r2, r3], ["no", "no", "no"], 0.5)
    assert n == 1, f"expected exactly one consensus issue, got {n}"
    assert "divides by x" in report.lower()
    assert "nitpick" not in report.lower()                       # B and C filtered
    assert "2/3 verifiers" in report or "flagged by 2" in report


def test_consensus_empty_when_all_pass():
    report, n = T.consensus_bug_report(["", "", ""], ["yes", "yes", "yes"], 0.5)
    assert report == "" and n == 0


def test_consensus_graceful_fallback_without_structure():
    # No parseable "Location:" lines -> fall back to longest dissent, 0 issues.
    long_report = "The proof is hand-wavy in several places " * 5
    report, n = T.consensus_bug_report(["short", long_report], ["no", "no"], 0.5)
    assert n == 0
    assert report == long_report


def test_metrics_summary_means():
    # Reset accumulator and record two rounds; check derived means.
    for k in list(T._CVTTS_METRICS.keys()):
        if isinstance(T._CVTTS_METRICS[k], (int, float)) and k not in (
            "verify_samples", "accept_threshold",
        ):
            T._CVTTS_METRICS[k] = 0
    T._record_round_metrics(pass_rate=1.0, agreement=1.0,
                            first_verdict="yes", ensemble_verdict="yes", k=3)
    T._record_round_metrics(pass_rate=0.5, agreement=0.0,
                            first_verdict="yes", ensemble_verdict="no",
                            k=3, consensus_issues=2)
    m = T.cvtts_metrics_summary()
    assert m["verification_rounds"] == 2
    assert m["verifier_calls"] == 6
    assert abs(m["pass_rate_mean"] - 0.75) < 1e-9
    assert m["flips_vs_single"] == 1          # round 2 flipped yes->no
    assert m["consensus_issue_count"] == 2


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {t.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
