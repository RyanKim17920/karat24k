"""Scoring stage. Needs Linux for the code tasks (model-written code runs in the sandbox), and no GPU.

    python -m eval.score --out DIR [--only gsm8k,ifeval] [--workers 32]

Reads DIR/<task>__<mode>.jsonl from eval.generate, writes DIR/<task>__<mode>.scored.jsonl and DIR/scores.json.

Metrics (one greedy answer per item):
  gsm8k        acc_strict: the last \\boxed{}, '#### x' or 'answer is x', compared as a number with the gold answer.
               acc_flex: the last number in the answer as a fallback.
  math500      acc_strict: the last \\boxed{}, compared with math_equiv. acc_flex: other explicit answers and the last number too.
  ifeval       prompt and instruction accuracy, strict and loose (official checkers). avg4 is the mean of the four.
  humanevalp, mbppp   the solution and all EvalPlus tests run in the sandbox (rl/rewards/sandbox.py) within 30 s and exit with code 0.
               Known hole, kept as in the release table: a solution that calls exit(0) itself passes, because the tests never run.
  bfcl_*       AST match (scoring/bfcl_ast.py).
  mmlu         extracted letter, micro average. macro averages over the 57 subjects.
  niah*        the 7-digit value appears in the answer.
  agentic_sim, rg_heldout, wp_heldout   success and reward from the environment, computed during generation.
  bfcl4        official bfcl_eval scorer plus the repeat-call diagnostics.
The answer is the output without its think block. An unterminated think block gives an empty answer.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from eval.scoring import bfcl_ast, math_equiv
from rl.rewards import sandbox
from rl.rewards.code import extract_code

CODE_TIMEOUT_S = 30
CODE_MEM_MB = 4096
CODE_TASKS = ("humanevalp", "mbppp")
EPISODE_TASKS = ("agentic_sim", "rg_heldout", "wp_heldout")


# ------------------------------------------------------------------------------------------------ math
def to_number(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").rstrip(".").strip()
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    s = re.sub(r"\\(?:!|,|;|:)", "", s)
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return float(s)
    m = re.fullmatch(r"\\?(?:d|t)?frac\{(-?\d+)\}\{(\d+)\}", s)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    m = re.search(r"-?\d+(?:\.\d+)?", s)  # "18 dollars", "x = 18"
    return float(m.group(0)) if m else None


def score_gsm8k(it):
    answer, gold = it["answer"], float(it["gold"]["answer"])
    boxed = math_equiv.last_boxed(answer)
    if boxed is not None:
        extracted, how = boxed, "boxed"
    else:
        m = list(re.finditer(r"####\s*([^\n]+)", answer)) or \
            list(re.finditer(r"(?i)(?:final answer|the answer is|answer:)\s*[:\-]?\s*\$?([^\n]+)", answer))
        extracted, how = (m[-1].group(1), "explicit") if m else (None, None)
    value = to_number(extracted)
    strict = value is not None and abs(value - gold) < 1e-6
    if extracted is None:
        numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", answer)
        value = to_number(numbers[-1]) if numbers else None
    flex = value is not None and abs(value - gold) < 1e-6
    return dict(correct=strict, correct_flex=flex, extracted=extracted, how=how)


def score_math500(it):
    answer, gold = it["answer"], str(it["gold"]["answer"])
    boxed = math_equiv.last_boxed(answer)
    strict = boxed is not None and math_equiv.equivalent(boxed.strip(), gold)
    if boxed is not None:
        flex, extracted = strict, boxed
    else:
        extracted, _ = math_equiv.extract_answer(answer)
        flex = extracted is not None and math_equiv.equivalent(extracted, gold)
    return dict(correct=bool(strict), correct_flex=bool(flex), extracted=extracted)


# ------------------------------------------------------------------------------------------------ ifeval
def score_ifeval(it):
    import langdetect
    from eval.scoring.ifeval import checker
    langdetect.DetectorFactory.seed = 0  # langdetect is randomised per call, so re-scoring would flip language and case checks
    random.seed(0)  # two prompts ask for letter '#', for which the official checker draws a random letter
    r = checker.process_results(it["gold"], [it["answer"]])
    return dict(correct=bool(r["prompt_level_strict_acc"]), prompt_strict=bool(r["prompt_level_strict_acc"]),
                prompt_loose=bool(r["prompt_level_loose_acc"]), inst_strict=[bool(x) for x in r["inst_level_strict_acc"]],
                inst_loose=[bool(x) for x in r["inst_level_loose_acc"]])


# ------------------------------------------------------------------------------------------------ code
def code_program(it):
    """Model code plus the EvalPlus tests as one program, or None when the answer holds no code."""
    code = extract_code(it["answer"] or "")
    if code is None:
        return None
    code = re.sub(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\n", "", code)  # unclosed or stray fences
    code = re.sub(r"\n```\s*$", "\n", code)
    gold = it["gold"]
    if it["task"] == "mbppp":
        return "\n".join(gold.get("test_imports") or []) + "\n" + code + "\n\n" + gold["test"] + "\n"
    entry = gold["entry_point"]
    if re.search(rf"def\s+{re.escape(entry)}\s*\(", code):
        header = "\n".join(line for line in gold["prompt"].splitlines() if re.match(r"^(import |from \S+ import )", line))
        program = header + "\n" + code
    else:  # body-only completion
        program = gold["prompt"] + code
    return program + "\n\n" + gold["test"] + f"\n\ncheck({entry})\n"


def _run_program(program):
    if program is None:
        return dict(correct=False, status="no_code")
    r = sandbox.run_python(program, timeout=CODE_TIMEOUT_S, mem_mb=CODE_MEM_MB)
    ok = r["status"] == "ok"
    return dict(correct=ok, status=r["status"], err="" if ok else (r["stderr"] or "")[-300:])


def score_code(rows, workers):
    probe = sandbox.run_python("import numpy")  # the EvalPlus tests import it, so without it every solution would score as wrong
    if probe["status"] != "ok":
        raise RuntimeError("numpy cannot be imported in the sandbox. Install it for the interpreter in SANDBOX_PYTHON.\n" + probe["stderr"])
    with mp.get_context("fork").Pool(max(1, workers)) as pool:
        return pool.map(_run_program, [code_program(it) for it in rows], chunksize=1)


# ------------------------------------------------------------------------------------------------ mmlu, needle, bfcl
def mmlu_letter(answer):
    """'answer is (X)' or 'Answer: X', then a leading letter, then a line that starts with 'X.' or '(X)'. There is no fallback to any
    other letter, because a truncated explanation mentions option letters everywhere."""
    text = (answer or "").strip()
    for pattern in (r"(?i)answer\s*(?:is|:)?\s*[:\-]?\s*\(?\**([ABCD])\b", r"^\(?\**([ABCD])\**\)?(?:[.:)\s]|$)",
                    r"(?m)^\s*\(?\**([ABCD])\**[.):](?:\s|$)"):
        m = re.search(pattern, text)
        if m:
            return m.group(1)
    return None


def score_mmlu(it):
    letter = mmlu_letter(it["answer"])
    return dict(correct=letter == it["gold"]["answer"], extracted=letter)


def score_niah(it):
    return dict(correct=it["gold"]["value"] in re.sub(r"[,\s]", "", it["answer"] or ""))


def score_bfcl(it):
    return bfcl_ast.score(it, it["answer"])


SCORERS = dict(gsm8k=score_gsm8k, math500=score_math500, ifeval=score_ifeval, mmlu=score_mmlu, niah8k=score_niah, niah32k=score_niah,
               bfcl_simple=score_bfcl, bfcl_multiple=score_bfcl, bfcl_parallel=score_bfcl)


# ------------------------------------------------------------------------------------------------ aggregation
def aggregate(task, rows):
    n = len(rows)

    def rate(key):
        return sum(bool(r["score"].get(key)) for r in rows) / max(1, n)

    def flat_rate(key):
        values = [x for r in rows for x in r["score"][key]]
        return sum(values) / max(1, len(values))

    out = dict(n=n, acc=rate("correct"))
    if task in ("gsm8k", "math500"):
        out.update(acc_strict=rate("correct"), acc_flex=rate("correct_flex"))
    if task == "ifeval":
        out = dict(n=n, prompt_strict=rate("prompt_strict"), prompt_loose=rate("prompt_loose"),
                   inst_strict=flat_rate("inst_strict"), inst_loose=flat_rate("inst_loose"))
        out["avg4"] = out["acc"] = (out["prompt_strict"] + out["inst_strict"] + out["prompt_loose"] + out["inst_loose"]) / 4
    if task == "mmlu":
        subjects = defaultdict(list)
        for r in rows:
            subjects[r["meta"]["subject"]].append(bool(r["score"]["correct"]))
        out["macro"] = sum(sum(v) / len(v) for v in subjects.values()) / max(1, len(subjects))
        out["extract_rate"] = sum(r["score"]["extracted"] is not None for r in rows) / max(1, n)
    if task.startswith("bfcl"):
        out["parse_rate"] = sum(r["score"]["n_calls"] > 0 for r in rows) / max(1, n)
    if task in CODE_TASKS:
        for status in ("no_code", "timeout"):
            out[status] = sum(r["score"].get("status") == status for r in rows) / max(1, n)
    out["finish_length"] = sum(r["finish"] == "length" for r in rows) / max(1, n)
    out["mean_gen_tokens"] = sum(r["gen_tokens"] for r in rows) / max(1, n)
    if rows and rows[0]["mode"] == "on":
        out["think_closed"] = sum(r.get("think_closed") is True for r in rows) / max(1, n)
    return out


def aggregate_episodes(rows):
    """Multi-turn tasks: success overall and by group, mean reward, call-repeat rates over all calls, and the share of cut episodes."""
    n = max(1, len(rows))
    parts = [r["parts"] for r in rows]
    calls = sum(p["n_calls"] for p in parts)

    def success(rs):
        return sum(bool(r["success"]) for r in rs) / max(1, len(rs))

    out = dict(n=len(rows), acc=success(rows), success=success(rows), mean_reward=sum(r["reward"] for r in rows) / n,
               repeat_prev_rate=sum(p["repeat_prev"] for p in parts) / max(1, calls), dup_rate=sum(p["n_dup"] for p in parts) / max(1, calls),
               ep_repeat_prev_frac=sum(p["repeat_prev"] > 0 for p in parts) / n, ep_dup_frac=sum(p["n_dup"] > 0 for p in parts) / n,
               state_ok=sum(bool(p["state_ok"]) for p in parts) / n, grounded=sum(bool(p.get("grounded", True)) for p in parts) / n,
               answer_frac=sum(p["answer_frac"] for p in parts) / n, mean_calls=calls / n,
               error_rate=sum(p["errors"] for p in parts) / max(1, calls),
               cut={k: v / n for k, v in sorted(Counter(p["cut"] or "none" for p in parts).items())})
    keys = dict(by_tier=lambda r: r["tier"], by_domain=lambda r: r["domain"],
                by_task=lambda r: r["parts"].get("task") or r["parts"].get("category"))
    for name, key in keys.items():
        groups = defaultdict(list)
        for r in rows:
            groups[str(key(r))].append(r)
        out[name] = {k: dict(n=len(v), success=success(v), mean_reward=sum(r["reward"] for r in v) / len(v)) for k, v in sorted(groups.items())}
    out["finish_length"] = sum(t.get("finish") == "length" for r in rows for t in r["turns"]) / max(1, sum(len(r["turns"]) for r in rows))
    out["mean_gen_tokens"] = sum(r.get("gen_tokens", 0) for r in rows) / n
    return out


def score_rows(task, rows, workers):
    """Adds row['score'] to every row and returns the aggregate."""
    if task in EPISODE_TASKS:
        for r in rows:
            r["score"] = dict(correct=bool(r["success"]), reward=r["reward"], **r["parts"])
        return aggregate_episodes(rows)
    scores = score_code(rows, workers) if task in CODE_TASKS else [SCORERS[task](r) for r in rows]
    for r, s in zip(rows, scores):
        r["score"] = s
    return aggregate(task, rows)


def score_bfcl4(out):
    """Runs the official scorer with $BFCL_PYTHON (an environment with bfcl-eval) and adds the repeat-call diagnostics."""
    from eval import bfcl_v4_repeat
    subprocess.run([os.getenv("BFCL_PYTHON", sys.executable), "-m", "eval.bfcl_v4_score", str(out)], check=True)
    summary = json.loads((out / "bfcl4" / "summary.json").read_text())
    limit = json.loads((out / "bfcl4" / "meta.json").read_text())["limit"]
    s = summary["summary"]
    entry = dict(n=sum(c["n"] for c in summary["categories"].values()), acc=s.get("overall_run", s.get("overall_run_partial")), limit=limit, **s,
                 categories=summary["categories"])
    repeat = bfcl_v4_repeat.compute(out)
    if repeat:
        entry["multi_turn_repeat"] = repeat
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", default="", help="comma list of tasks (default: every output file in the folder)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 2))
    a = ap.parse_args()
    only = [t for t in a.only.split(",") if t]
    scores_path = a.out / "scores.json"
    scores = json.loads(scores_path.read_text()) if only and scores_path.exists() else {}
    tasks = scores.setdefault("tasks", {})
    for path in sorted(glob.glob(f"{a.out}/*__*.jsonl")):
        if path.endswith(".scored.jsonl") or (only and os.path.basename(path).split("__")[0] not in only):
            continue
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if not rows:
            continue
        task, mode = rows[0]["task"], rows[0]["mode"]
        tasks.setdefault(task, {})[mode] = result = score_rows(task, rows, a.workers)
        with open(path[:-len(".jsonl")] + ".scored.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{task:14s} {mode:4s} n={result['n']:5d} acc={result['acc']:.4f}", flush=True)
    bfcl4_meta = a.out / "bfcl4" / "meta.json"
    if bfcl4_meta.exists() and (not only or "bfcl4" in only):
        tasks.setdefault("bfcl4", {})[json.loads(bfcl4_meta.read_text())["mode"]] = score_bfcl4(a.out)
    gen_meta = a.out / "gen_meta.json"
    if gen_meta.exists():
        meta = json.loads(gen_meta.read_text())
        scores.update(model=meta.get("model"), arch=meta.get("arch"), ctx_len=meta.get("ctx_len"), gen=meta.get("tasks"))
        for key, info in (meta.get("tasks") or {}).items():  # tasks that do not apply to this model (context too short)
            if "na" in info:
                task, mode = key.split("__")
                tasks.setdefault(task, {})[mode] = dict(na=info["na"])
    scores_path.write_text(json.dumps(scores, indent=1))
    print(f"-> {scores_path}", flush=True)


if __name__ == "__main__":
    main()
