"""Release table in Markdown: one column per run folder, each with the scores.json of eval.score.

    python -m eval.report OUT [OUT ...] [--names Karat-24K,LFM2-350M,...]

A value is a mean with its binomial standard error, sqrt(p (1 - p) / n). Karat fills the off and on rows. A baseline has one mode and
fills the off rows. An empty cell has no score. N/A means that the task does not apply to the model: its context is too short, or the task
is for Karat only. A run with --limit is marked with its number of items, or with "limited" for BFCL v4.
"""
import argparse
import json
import math
from pathlib import Path

from eval.data import EXPECTED

ROWS = [  # label, task, mode, metric, has a standard error
    ("GSM8K, reasoning off", "gsm8k", "off", "acc_strict", True),
    ("GSM8K, reasoning on", "gsm8k", "on", "acc_strict", True),
    ("MATH-500, reasoning off", "math500", "off", "acc_strict", True),
    ("MATH-500, reasoning on", "math500", "on", "acc_strict", True),
    ("IFEval, mean of 4", "ifeval", "off", "avg4", True),
    ("IFEval, prompt strict", "ifeval", "off", "prompt_strict", True),
    ("HumanEval+", "humanevalp", "off", "acc", True),
    ("MBPP+", "mbppp", "off", "acc", True),
    ("MMLU", "mmlu", "off", "acc", True),
    ("BFCL simple", "bfcl_simple", "off", "acc", True),
    ("BFCL multiple", "bfcl_multiple", "off", "acc", True),
    ("BFCL parallel", "bfcl_parallel", "off", "acc", True),
    ("Needle, 8k", "niah8k", "off", "acc", True),
    ("Needle, 32k", "niah32k", "off", "acc", True),
    ("BFCL v4, overall without web search", "bfcl4", "off", "overall_run", False),
    ("BFCL v4, non-live", "bfcl4", "off", "non_live", False),
    ("BFCL v4, live", "bfcl4", "off", "live", False),
    ("BFCL v4, irrelevance", "bfcl4", "off", "irrelevance", False),
    ("BFCL v4, multi-turn", "bfcl4", "off", "multi_turn", False),
    ("BFCL v4, memory", "bfcl4", "off", "memory", False),
    ("Agentic simulator, success", "agentic_sim", "off", "success", True),
    ("Reasoning Gym, reasoning off", "rg_heldout", "off", "success", True),
    ("Reasoning Gym, reasoning on", "rg_heldout", "on", "success", True),
    ("Workplace assistant, success", "wp_heldout", "off", "success", True),
]

FULL_SIZE = dict(EXPECTED, agentic_sim=600, rg_heldout=600, wp_heldout=545)


def cell(tasks, task, mode, metric, with_se):
    modes = tasks.get(task, {})
    entry = modes.get(mode) or (modes.get("chat") if mode == "off" else None) or {}
    if "na" in entry:
        return "N/A"
    value = entry.get(metric)
    if value is None:
        return ""
    if not with_se:
        return f"{value:.3f}" + (" (limited)" if entry.get("limit") else "")
    n = entry["n"]
    return f"{value:.3f} ±{math.sqrt(value * (1 - value) / n):.3f}" + (f" (n={n})" if n != FULL_SIZE[task] else "")


def table(columns):
    """columns: [(name, scores dict)] -> Markdown. Rows without any value are left out."""
    lines = ["| metric | " + " | ".join(name for name, _ in columns) + " |", "|" + "---|" * (len(columns) + 1)]
    for label, *key in ROWS:
        cells = [cell(scores["tasks"], *key) for _, scores in columns]
        if any(cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outs", nargs="+", type=Path)
    ap.add_argument("--names", default="", help="comma list of column names (default: folder names)")
    a = ap.parse_args()
    names = a.names.split(",") if a.names else [p.resolve().name for p in a.outs]
    if len(names) != len(a.outs):
        ap.error(f"{len(names)} names for {len(a.outs)} folders")
    print(table([(n, json.loads((p / "scores.json").read_text())) for n, p in zip(names, a.outs)]))


if __name__ == "__main__":
    main()
