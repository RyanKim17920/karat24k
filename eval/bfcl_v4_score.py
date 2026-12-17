"""BFCL v4 scoring with the official scorer. Needs bfcl-eval, no GPU.

    python -m eval.bfcl_v4_score OUT        -> OUT/bfcl4/root/score (official layout) and OUT/bfcl4/summary.json

The official overall score is 10% non-live + 10% live + 10% irrelevance + 30% multi-turn + 40% agentic. Web search is not run, so agentic is
the memory score alone here, and `overall_run` cannot be compared with the leaderboard. When a group is missing, `overall_run_partial`
reweights the groups that were run.
"""
import json
import os
import sys
from pathlib import Path

WEIGHTS = dict(non_live=10, live=10, irrelevance=10, multi_turn=30, memory=40)
NOT_RUN = ["web_search_base", "web_search_no_snippet", "simple_java", "simple_javascript"]


def summarize(categories):
    """{category: {acc, n, correct}} -> group scores and the overall score. A group with a missing category is None."""
    def mean(*names):
        return sum(categories[c]["acc"] for c in names) / len(names) if all(c in categories for c in names) else None

    live = [categories.get(c) for c in ("live_simple", "live_multiple", "live_parallel", "live_parallel_multiple")]
    s = dict(non_live=mean("simple_python", "multiple", "parallel", "parallel_multiple"),
             live=sum(c["correct"] for c in live) / sum(c["n"] for c in live) if all(live) else None,
             irrelevance=mean("irrelevance", "live_irrelevance"),
             live_relevance=mean("live_relevance"),
             multi_turn=mean("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"),
             memory=mean("memory_kv", "memory_vector", "memory_rec_sum"))
    present = [(s[group], weight) for group, weight in WEIGHTS.items() if s[group] is not None]
    key = "overall_run" if len(present) == len(WEIGHTS) else "overall_run_partial"
    s[key] = sum(v * w for v, w in present) / sum(w for _, w in present) if present else None
    return s


def with_entry(evaluate):
    """Tells the handler which entry comes next, because decode_execute accepts only the functions of that entry."""
    def run(handler, entry_id, result, answer, test_entry, *rest):
        handler.set_entry(test_entry)
        return evaluate(handler, entry_id, result, answer, test_entry, *rest)
    return run


def main(out):
    folder = (Path(out) / "bfcl4").resolve()
    root, meta = folder / "root", json.loads((folder / "meta.json").read_text())
    os.environ["BFCL_PROJECT_ROOT"] = str(root)  # read by bfcl_eval at import time
    from bfcl_eval.eval_checker import eval_runner

    from eval.bfcl_v4_handler import register
    name = register(meta["registry"])
    for step in ("_evaluate_single_multi_turn_entry", "_evaluate_single_agentic_entry"):
        setattr(eval_runner, step, with_entry(getattr(eval_runner, step)))

    def files(kind):
        prefix, suffix = "BFCL_v4_", f"_{kind}.json"
        return {p.name[len(prefix):-len(suffix)]: p for p in sorted((root / kind / name).rglob(f"{prefix}*{suffix}"))}

    categories = [c for c in sorted(files("result")) if "prereq" not in c]
    eval_runner.main([name], categories, root / "result", root / "score", partial_eval=bool(meta["limit"]))
    scores = {}
    for category, path in files("score").items():
        with open(path, encoding="utf-8") as f:
            header = json.loads(f.readline())
        scores[category] = dict(acc=header["accuracy"], n=header["total_count"], correct=header["correct_count"])
    summary = summarize(scores)
    (folder / "summary.json").write_text(json.dumps(dict(registry=name, categories=scores, summary=summary, not_run=NOT_RUN), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
