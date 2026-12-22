"""Detection of degenerate replies: unfinished (finish == "length") or repetition loops.

is_degenerate(x, finish=None) -> (bool, reason)
  x: response text (str) or a list of token ids. Token ids are exact and therefore preferred. Text is split into
  words and punctuation. Reasons: "unfinished", "tail_period", "distinct_ngram", "line_repeat", "" (clean).
The thresholds were set so that no GSM8K reference solution is flagged.
"""
from __future__ import annotations

import re

WINDOWS = ((32, 8), (64, 4), (128, 4), (256, 3))   # (tail window in tokens, min number of repeated periods)
MAX_PERIOD = 85       # responses shorter than the smallest window are never flagged for periodic repetition
PERIOD_MATCH = 0.95   # fraction of tail positions equal to the position one period earlier
DISTINCT_WIN = 400
DISTINCT_N = 4
DISTINCT_MIN = 0.20   # distinct n-grams / n-grams in last DISTINCT_WIN tokens
LINE_REPEATS = 6      # same non-trivial line repeated this many times consecutively

_TOK = re.compile(r"\w+|[^\w\s]")


def _tokens(x):
    if isinstance(x, str):
        return _TOK.findall(x)
    return list(x)


def tail_period(toks, windows=WINDOWS, max_period=MAX_PERIOD):
    """Smallest period p such that the last w tokens (for some window w) are (>=PERIOD_MATCH) a repetition of
    period p with >= repeats copies -> p, else 0. Several windows catch loops that started mid-response."""
    for w, reps in windows:
        t = toks[-w:]
        n = len(t)
        if n < w:
            continue
        for p in range(1, min(max_period, int(n / reps)) + 1):
            m = sum(1 for i in range(p, n) if t[i] == t[i - p])
            if m >= PERIOD_MATCH * (n - p):
                return p
    return 0


def distinct_ratio(toks, n=DISTINCT_N, win=DISTINCT_WIN):
    t = toks[-win:]
    if len(t) < max(100, n + 1):
        return 1.0
    grams = [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams)


def line_repeat(text: str, k=LINE_REPEATS):
    lines = [l.strip() for l in text.split("\n")]
    lines = [l for l in lines if len(l) >= 12]
    run = 1
    for a, b in zip(lines, lines[1:]):
        run = run + 1 if a == b else 1
        if run >= k:
            return True
    return False


def is_degenerate(x, finish=None):
    if finish == "length":
        return True, "unfinished"
    toks = _tokens(x)
    if tail_period(toks):
        return True, "tail_period"
    if distinct_ratio(toks) < DISTINCT_MIN:
        return True, "distinct_ngram"
    if isinstance(x, str) and line_repeat(x):
        return True, "line_repeat"
    return False, ""
