"""Minimal, dependency-free answer extraction + grading for answer-verifiable tasks.

This is intentionally small. It supports the boxed numeric/string answers used by
AIME/AMO-style benchmarks so the harness can measure *exact* correctness and
*exact* verifier false-acceptance without subjective proof judging.

For production use you would swap in the repo's full grader
(`su01-train-slime/slime/rollout/rm_hub/math_utils.py`), but that pulls heavy
deps; this module keeps the harness self-contained and importable anywhere.
"""

import re
from fractions import Fraction

__all__ = ["extract_final_answer", "grade", "normalize"]


def _extract_boxed(text):
    """Return the content of the LAST \\boxed{...}, handling nested braces."""
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    open_i = text.find("{", idx)
    if open_i == -1:
        return None
    depth = 0
    for j in range(open_i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[open_i + 1:j]
    return None


_FALLBACK_PATTERNS = [
    re.compile(r"final\s+answer\s*(?:is|:)\s*\$?([^\n.$]+)", re.IGNORECASE),
    re.compile(r"\banswer\s*:\s*\$?([^\n.$]+)", re.IGNORECASE),
]


def extract_final_answer(text):
    """Best-effort extraction of the final answer string from a solution."""
    if not text:
        return None
    boxed = _extract_boxed(text)
    if boxed is not None:
        return boxed.strip()
    for pat in _FALLBACK_PATTERNS:
        m = None
        for m in pat.finditer(text):
            pass  # keep last match
        if m:
            return m.group(1).strip()
    return None


def normalize(s):
    """Normalize an answer string for robust comparison."""
    if s is None:
        return ""
    s = str(s).strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    for tok in ("$", "\\!", "\\,", "\\ ", "\\left", "\\right", "%", "\\%", " "):
        s = s.replace(tok, "")
    s = s.rstrip(".").strip()
    s = s.replace(",", "")  # 1,234 -> 1234
    return s


def _to_number(s):
    """Try to parse a normalized string as a number (int/float/fraction)."""
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        pass
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        try:
            return float(Fraction(int(m.group(1)), int(m.group(2))))
        except (ValueError, ZeroDivisionError):
            return None
    m = re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    if m:
        try:
            return float(Fraction(int(m.group(1)), int(m.group(2))))
        except (ValueError, ZeroDivisionError):
            return None
    return None


def grade(pred, gold):
    """Return True iff pred matches gold (numeric tolerance, else normalized eq)."""
    if pred is None or gold is None:
        return False
    p, g = normalize(pred), normalize(gold)
    if p == g and p != "":
        return True
    fp, fg = _to_number(p), _to_number(g)
    if fp is not None and fg is not None:
        return abs(fp - fg) <= 1e-6 * max(1.0, abs(fg))
    return p.lower() == g.lower() and p != ""


if __name__ == "__main__":
    # Tiny self-check.
    cases = [
        ("The final answer is \\boxed{42}.", "42", True),
        ("\\boxed{42.0}", "42", True),
        ("\\boxed{7}", "42", False),
        ("Answer: 1,234", "1234", True),
        ("\\boxed{\\frac{1}{2}}", "0.5", True),
        ("\\boxed{\\text{yes}}", "yes", True),
        ("no boxed here, final answer is 13", "13", True),
    ]
    ok = 0
    for text, gold, exp in cases:
        got = grade(extract_final_answer(text), gold)
        flag = "PASS" if got == exp else "FAIL"
        if got == exp:
            ok += 1
        print(f"{flag} extract({text!r})={extract_final_answer(text)!r} grade vs {gold!r}={got} (exp {exp})")
    print(f"{ok}/{len(cases)} passed")
    raise SystemExit(0 if ok == len(cases) else 1)
