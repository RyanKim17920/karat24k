"""Answer extraction for GSM8K and MATH-500. The equivalence check is the one of the RL math reward (rl/rewards/math.py)."""
import re

from rl.rewards.math import equivalent, last_boxed  # noqa: F401  (used by eval/score.py)

_FINAL_PATTERNS = [
    re.compile(r"final answer\s*(?:is)?\s*[:=]?\s*(.+)", re.I),
    re.compile(r"(?:the )?answer is\s*[:=]?\s*(.+)", re.I),
    re.compile(r"####\s*(.+)"),
]


def extract_answer(text: str):
    """-> (answer_str | None, explicit: bool)."""
    if not text:
        return None, False
    b = last_boxed(text)
    if b is not None:
        return b.strip(), True
    for pat in _FINAL_PATTERNS:
        ms = list(pat.finditer(text))
        if ms:
            line = ms[-1].group(1).strip().split("\n")[0].strip()
            line = line.rstrip(".").strip()
            line = re.sub(r"^\$+|\$+$", "", line).strip()
            line = re.sub(r"^\\\(|\\\)$", "", line).strip()
            line = line.rstrip(".").strip()
            if line:
                return line, True
    nums = re.findall(r"-?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?", text)
    if nums:
        return nums[-1], False
    return None, False
