"""Downloads the benchmarks from their public sources and writes one uniform JSONL file per task.

    python -m eval.data [task ...]          -> $EVAL_DATA/<task>.jsonl   (default: $DATA_DIR/eval)

Nothing from a benchmark is stored in this repository. Every source is pinned to a commit of its Hugging Face dataset repo in
eval/sources.lock.json. The needle tasks are synthetic and are built here from a fixed seed. The held-out sets of the agentic simulator,
Reasoning Gym and workplace tasks come from the data pipeline (data/), and BFCL v4 ships inside the bfcl-eval package.

Item = {id, task, messages: [{role, content}], tools?, gold: {...}, meta: {...}}
"""
import argparse
import json
import os
import random
from pathlib import Path

from karat.config import DEFAULT_DATA_DIR

LOCK = json.loads(Path(__file__).with_name("sources.lock.json").read_text())  # every pinned source of the evaluation
SOURCES = {name: (d["repo"], d["revision"]) for name, d in LOCK["datasets"].items()}
EXPECTED = LOCK["items"]
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
NIAH_KEYS = ("amber falcon cobalt drift ember fjord garnet harbor indigo jasper kestrel lagoon marble nectar obsidian pepper quartz raven "
             "saffron thistle umber velvet willow xenon yarrow zephyr anchor beacon cedar dune").split()


def release_data():
    """Folder of the published data and of the data pipeline."""
    return Path(os.getenv("DATA_DIR", DEFAULT_DATA_DIR))


def data_dir():
    """Folder of the benchmark files."""
    return Path(os.getenv("EVAL_DATA") or release_data() / "eval")


def fetch(source, filename):
    from huggingface_hub import hf_hub_download
    repo, revision = SOURCES[source]
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def user(text):
    return [dict(role="user", content=text)]


def gsm8k():
    rows = read_parquet(fetch("gsm8k", "main/test-00000-of-00001.parquet"))
    return [dict(id=f"gsm8k/{i}", task="gsm8k", messages=user(r["question"].strip() + MATH_SUFFIX),
                 gold=dict(answer=r["answer"].split("####")[-1].strip().replace(",", "")), meta={}) for i, r in enumerate(rows)]


def math500():
    rows = read_jsonl(fetch("math500", "test.jsonl"))
    return [dict(id=f"math500/{r['unique_id']}", task="math500", messages=user(r["problem"].strip() + MATH_SUFFIX),
                 gold=dict(answer=r["answer"]), meta=dict(level=r.get("level"), subject=r.get("subject"))) for r in rows]


def ifeval():
    rows = read_jsonl(fetch("ifeval", "ifeval_input_data.jsonl"))
    return [dict(id=f"ifeval/{r['key']}", task="ifeval", messages=user(r["prompt"]),
                 gold=dict(key=r["key"], prompt=r["prompt"], instruction_id_list=r["instruction_id_list"], kwargs=r["kwargs"]), meta={})
            for r in rows]


def humanevalp():
    out = []
    for r in read_parquet(fetch("humanevalp", "data/test-00000-of-00001-5973903632b82d40.parquet")):
        q = ("Complete the following Python function. Reply with the complete function (imports, signature and body) in a single "
             f"```python code block.\n\n```python\n{r['prompt'].strip()}\n```")
        out.append(dict(id=r["task_id"], task="humanevalp", messages=user(q),
                        gold=dict(prompt=r["prompt"], entry_point=r["entry_point"], test=r["test"]), meta={}))
    return out


def mbppp():
    out = []
    for r in read_parquet(fetch("mbppp", "data/test-00000-of-00001-d5781c9c51e02795.parquet")):
        tests = list(r["test_list"])
        q = (f"{r['prompt'].strip()}\nYour code should pass this test:\n{tests[0]}\n"
             "Reply with the complete Python function in a single ```python code block.")
        out.append(dict(id=f"Mbpp/{r['task_id']}", task="mbppp", messages=user(q),
                        gold=dict(test=r["test"], test_imports=list(r["test_imports"]), base_tests=tests), meta={}))
    return out


def bfcl(category):
    questions = read_jsonl(fetch("bfcl", f"BFCL_v3_{category}.json"))
    answers = {r["id"]: r["ground_truth"] for r in read_jsonl(fetch("bfcl", f"possible_answer/BFCL_v3_{category}.json"))}
    out = []
    for r in questions:
        turn = r["question"][0]  # these categories have one turn, stored as a list of messages
        out.append(dict(id=r["id"], task=f"bfcl_{category}", messages=[dict(role=m["role"], content=m["content"]) for m in turn],
                        tools=r["function"], gold=dict(ground_truth=answers[r["id"]]), meta={}))
    return out


def mmlu():
    from huggingface_hub import list_repo_files
    repo, revision = SOURCES["mmlu"]
    files = sorted(f for f in list_repo_files(repo, repo_type="dataset", revision=revision) if "/test-" in f and f.endswith(".parquet"))
    out = []
    for name in files:
        subject = name.split("/")[0]
        if subject in ("all", "auxiliary_train"):
            continue
        for i, r in enumerate(read_parquet(fetch("mmlu", name))):
            choices = list(r["choices"])
            assert len(choices) == 4
            q = (f"The following is a multiple choice question about {subject.replace('_', ' ')}.\n\n{r['question'].strip()}\n"
                 + "".join(f"{letter}. {c}\n" for letter, c in zip("ABCD", choices))
                 + "\nAnswer with the letter of the correct option (A, B, C or D) only.")
            out.append(dict(id=f"mmlu/{subject}/{i}", task="mmlu", messages=user(q), gold=dict(answer="ABCD"[int(r["answer"])]),
                            meta=dict(subject=subject)))
    return out


def niah(ctx, n=50, seed=0):
    """Needle tasks: key, 7-digit value and depth. The haystack is sized per model tokenizer at generation time (eval/needle.py)."""
    rng = random.Random(seed + ctx)
    out = []
    for i in range(n):
        key = f"{rng.choice(NIAH_KEYS)}-{rng.choice(NIAH_KEYS)}"
        value = str(rng.randint(1_000_000, 9_999_999))
        out.append(dict(id=f"niah{ctx // 1024}k/{i}", task=f"niah{ctx // 1024}k", messages=None, gold=dict(value=value),
                        meta=dict(key=key, value=value, depth=round(i / (n - 1), 4), ctx=ctx)))
    return out


BUILDERS = dict(gsm8k=gsm8k, math500=math500, ifeval=ifeval, humanevalp=humanevalp, mbppp=mbppp, mmlu=mmlu,
                bfcl_simple=lambda: bfcl("simple"), bfcl_multiple=lambda: bfcl("multiple"), bfcl_parallel=lambda: bfcl("parallel"),
                niah8k=lambda: niah(8192), niah32k=lambda: niah(32768))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*", metavar="task", help=f"default: all of {', '.join(BUILDERS)}")
    names = ap.parse_args(argv).tasks
    unknown = [name for name in names if name not in BUILDERS]
    if unknown:
        ap.error(f"unknown task {', '.join(unknown)}. Tasks: {', '.join(BUILDERS)}")
    out = data_dir()
    out.mkdir(parents=True, exist_ok=True)
    for name in names or BUILDERS:
        items = BUILDERS[name]()
        assert len(items) == EXPECTED[name], f"{name}: {len(items)} items, expected {EXPECTED[name]}"
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
        print(f"{name}: {len(items)} -> {out / name}.jsonl", flush=True)


if __name__ == "__main__":
    main()
