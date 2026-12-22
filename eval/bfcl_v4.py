"""BFCL v4 generation with the official bfcl_eval package (version 2026.3.23).

bfcl_eval runs every test entry in its own thread. Broker collects the waiting prompts of all threads into batches for the model backend.
Results go to OUT/bfcl4/root/result in the official layout, and an interrupted run resumes. Scoring: eval/bfcl_v4_score.py.

Not run: web search (needs a paid search API), Java and JavaScript.
"""
import gc
import json
import os
import threading
import time
import traceback
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

CATEGORIES = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance", "live_simple", "live_multiple", "live_parallel",
              "live_parallel_multiple", "live_irrelevance", "live_relevance", "multi_turn_base", "multi_turn_miss_func",
              "multi_turn_miss_param", "multi_turn_long_context", "memory_kv", "memory_vector", "memory_rec_sum"]
THREADS = 192
# Context caps of the release table. Other models use their own context length.
CONTEXT_CAPS = {"MinimaLabs/KLM-1.6-Chat": 16384, "HuggingFaceTB/SmolLM2-360M-Instruct": 8192}
LENGTH_BUCKETS = ((0, 3072, 256), (3072, 6144, 24), (6144, 1 << 30, 4))  # prompt tokens from, below, largest batch for Karat
QUIET_S = 2.0  # a batch starts when 90% of the live entries wait, or after this time without a new request


class Broker:
    def __init__(self, backend, mode, max_new):
        self.backend, self.mode, self.max_new = backend, mode, max_new
        self.max_rows = backend.rows
        self.limit = min(backend.ctx_len or 1 << 30, CONTEXT_CAPS.get(backend.name, 1 << 30))
        self.cond, self.pending, self.active, self.done, self.last = threading.Condition(), [], 0, False, time.time()
        self.stats = dict(queries=0, batches=0, gen_tokens=0, ctx_errors=0, solo_errors=0)

    # Called by the bfcl_eval threads
    def enter(self):
        with self.cond:
            self.active += 1
            self.cond.notify_all()

    def exit(self):
        with self.cond:
            self.active -= 1
            self.cond.notify_all()

    def submit(self, messages, tools, entry_id):
        request = dict(messages=[dict(m) for m in messages], tools=tools, id=entry_id, event=threading.Event(), result=None, error=None)
        with self.cond:
            self.pending.append(request)
            self.last = time.time()
            self.cond.notify_all()
        request["event"].wait()
        if request["error"] is not None:
            raise request["error"]
        return request["result"]

    def finish(self):
        with self.cond:
            self.done = True
            self.cond.notify_all()

    # Called by the main thread
    def serve(self):
        while (batch := self._next_batch()) is not None:
            items, requests = self._prepare(batch)
            for low, high, rows in LENGTH_BUCKETS:
                bucket = [i for i, it in enumerate(items) if low <= it["n_tokens"] < high]
                if self.backend.kind == "karat":
                    self.backend.rows = min(rows, self.max_rows)
                if bucket:
                    self._generate([items[i] for i in bucket], [requests[i] for i in bucket])
            self.backend.rows = self.max_rows
            self.stats["queries"] += len(batch)
            self.stats["batches"] += 1
            if self.stats["batches"] % 10 == 1:
                print(f"[bfcl4] {self.stats}, {self.active} live entries", flush=True)

    def _next_batch(self):
        with self.cond:
            while True:
                n = len(self.pending)
                if n and (n >= max(1, int(0.9 * self.active)) or time.time() - self.last > QUIET_S):
                    batch, self.pending = self.pending, []
                    return batch
                if self.done and not n:
                    return None
                self.cond.wait(timeout=0.5)

    def _prepare(self, batch):
        """Renders the prompts once to count tokens. A prompt that does not fit fails its test entry."""
        items, requests = [], []
        for request in batch:
            messages = request["messages"]
            if self.backend.kind == "hf" and not self.backend.tools_native:  # templates without a tool role get tool results as user turns
                messages = [dict(role="user", content="<tool_response>\n" + m["content"] + "\n</tool_response>") if m["role"] == "tool" else m
                            for m in messages]
            item = dict(task="bfcl4", id=request["id"], messages=messages, tools=request["tools"])
            try:
                item["n_tokens"] = n = self.backend.count_text(self.backend.render(item, self.mode))
                if n + self.max_new > self.limit:
                    raise RuntimeError(f"context length exceeded: {n} prompt tokens + {self.max_new} > {self.limit}")
            except Exception as error:  # noqa: BLE001  goes to the thread of this entry
                self.stats["ctx_errors"] += 1
                self._reply(request, error=error)
                continue
            items.append(item)
            requests.append(request)
        return items, requests

    def _generate(self, items, requests):
        """After a failure (out of memory) the batch is split in halves. Only an item that fails alone is reported as an error."""
        from eval.generate import split_think
        try:
            results = self.backend.generate(items, self.mode, self.max_new)
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            if len(items) == 1:
                self.stats["solo_errors"] += 1
                self._reply(requests[0], error=error)
                return
        else:
            for request, r in zip(requests, results):
                self.stats["gen_tokens"] += r["gen_tokens"]
                self._reply(request, dict(text=split_think(r["output"])[1], prompt_tokens=r["prompt_tokens"], gen_tokens=r["gen_tokens"]))
            return
        free_gpu_memory()
        half = len(items) // 2
        self._generate(items[half:], requests[half:])
        self._generate(items[:half], requests[:half])

    @staticmethod
    def _reply(request, result=None, error=None):
        request["result"], request["error"] = result, error
        request["event"].set()


def free_gpu_memory():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def first_per_category(entries, limit, category_of):
    seen, kept = {}, []
    for entry in entries:
        category = category_of(entry["id"])
        seen[category] = seen.get(category, 0) + 1
        if seen[category] <= limit:
            kept.append(entry)
    return kept


def failed_entries(paths):
    """bfcl_eval stores an exception in the result row and scores it as wrong. Prompts over the context cap are expected, but a missing
    package or embedding model also ends here. -> {file name: {first line of the error: entries}}"""
    failed = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        errors = Counter("context length exceeded" if "context length exceeded" in str(r["result"]) else str(r["result"]).split("\n")[0][:200]
                         for r in rows if "traceback" in r)
        if errors:
            failed[path.name] = dict(errors)
    return failed


def run(backend, out, mode, limit, max_new):
    root = (Path(out) / "bfcl4" / "root").resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = str(root)  # read by bfcl_eval at import time
    import bfcl_eval._llm_response_generation as bfcl
    from bfcl_eval.utils import extract_test_category_from_id, sort_file_content_by_id

    from eval.bfcl_v4_handler import HarnessHandler, register, registry_name
    name = register(registry_name(backend.name))
    categories = [c for c in CATEGORIES if not (limit and c.startswith("memory"))]  # a memory chain cannot be cut short
    meta = dict(registry=name, mode=mode, categories=categories, limit=limit, max_new=max_new, model=backend.name)
    (root.parent / "meta.json").write_text(json.dumps(meta, indent=1))
    # Temperature is only passed through to the handler, which ignores it. Decoding is greedy.
    args = SimpleNamespace(result_dir=root / "result", temperature=0.001, include_input_log=False, exclude_state_log=True, num_threads=THREADS,
                           run_ids=False, allow_overwrite=False)
    categories, entries = bfcl.get_involved_test_entries(categories, False)
    if limit:  # before the finished entries are left out, so that a resumed run keeps the same limit
        entries = first_per_category(entries, limit, extract_test_category_from_id)
    todo = bfcl.collect_test_cases(args, name, categories, deepcopy(entries))
    print(f"[bfcl4] {name}: {len(todo)} entries to generate in {len(categories)} categories", flush=True)
    if not todo:
        return dict(entries=0)

    broker = HarnessHandler.broker = Broker(backend, mode, max_new)
    errors = []

    def work():
        try:
            bfcl.generate_results(args, name, todo)
        except BaseException as error:  # noqa: BLE001  raised again in the main thread
            errors.append(error)
        finally:
            broker.finish()

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    broker.serve()
    thread.join()
    if errors:
        raise errors[0]
    paths = sorted((root / "result" / name).rglob("BFCL_v4_*_result.json"))
    for path in paths:
        sort_file_content_by_id(path)
    failed = failed_entries(paths)
    if failed:
        print(f"[bfcl4] WARNING: entries that raised an error and will score as wrong: {failed}", flush=True)
    return dict(entries=len(todo), failed_entries=failed, **broker.stats)
