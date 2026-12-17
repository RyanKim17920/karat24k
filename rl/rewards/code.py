"""Code reward: run the Python of a reply against the tests of the item, in the sandbox (sandbox.py, Linux only).

item["tests"] is a list of
    {"input": str, "output": str}            stdin/stdout test (whitespace-normalised comparison, float tolerance 1e-6)
    str | {"assert": str}                     test code appended to the solution. If it defines `def check(` and item["entry_point"] is set,
                                              `check(<entry_point>)` is appended too. "code" and "test" mean the same as "assert".
Optional item fields: entry_point, timeout_s (per test, default 4.0), mem_mb (default 3072), setup (code put before the solution in every
assert test, but after its `from __future__` imports). score_batch raises ValueError for an item without tests or with a test of another form.

The reward is 1 when every test passes, else 0. A reply without code, or with any test that runs out of time, scores 0.

An assert test must also reach its end: after the asserts the program writes a random marker to stderr, and the test passes only when the
marker is there. So exit(0) before the asserts does not pass. Known hole: solution, asserts and marker share one process, and the
solution can read its own source file. A solution that reads the marker, prints it and exits with code 0 passes without solving the task.
The release runs trained with this hole, and it is kept here so that the reward is the one they used.

score_batch(items, replies) runs on a pool of worker processes (_sandbox_worker.py) that all threads of the caller share. Workers are fresh
interpreters, never forks of the trainer, which holds GPU state. Each handles one item at a time and runs every test in a new sandbox
child. A worker that dies or hangs is replaced, and its item scores 0 with parts["error"] = "worker_died" or "worker_hung".
SandboxUnavailable is raised when the machine cannot sandbox. It never turns into a score.
Environment: SANDBOX_WORKERS (default: half of the available CPUs, at most 32). Standard library only.
"""
from __future__ import annotations

import ast
import atexit
import json
import os
import queue
import re
import secrets
import select
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from rl.rewards import sandbox
from rl.rewards.sandbox import DEFAULT_MEM_MB, DEFAULT_TIMEOUT_S, SandboxUnavailable

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_sandbox_worker.py")

# ---------------------------------------------------------------------------------------------- extraction
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+\-]*)[ \t]*\n(.*?)```", re.S)


def extract_code(response: str) -> str | None:
    """Last fenced block tagged python, py or python3 (or untagged), else the last fenced block of any language. A text without a fence
    counts as code when a line starts like Python (def, import, print, input, ...)."""
    if "</think>" in response:
        response = response.rsplit("</think>", 1)[-1]
    blocks = _FENCE.findall(response)
    py = [c for lang, c in blocks if lang.lower() in ("python", "py", "python3", "")]
    if py:
        return py[-1]
    if blocks:
        return blocks[-1][1]
    if re.search(r"^(def |import |from \S+ import |print\(|class |for |if |input\()", response, re.M):
        return response
    return None


# ---------------------------------------------------------------------------------------------- comparison
def _tok_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        fa, fb = float(a), float(b)
        return abs(fa - fb) <= 1e-6 * max(1.0, abs(fa), abs(fb))
    except ValueError:
        return False


def outputs_match(got: str, want: str) -> bool:
    got_lines = [line.rstrip() for line in got.strip().splitlines()]
    want_lines = [line.rstrip() for line in want.strip().splitlines()]
    if got_lines == want_lines:
        return True
    gt, wt = got.split(), want.split()
    return len(gt) == len(wt) and all(_tok_equal(a, b) for a, b in zip(gt, wt))


# ---------------------------------------------------------------------------------------------- scoring
def check_tests(item) -> list:
    """-> [("io", (input, output)) or ("assert", code)]. ValueError for an item without tests or with a test that cannot be read."""
    tests, out = item.get("tests"), []
    if not isinstance(tests, list) or not tests:
        raise ValueError(f"code item {item.get('id')!r} needs a list of tests")
    for i, t in enumerate(tests):
        if isinstance(t, dict) and "input" in t and "output" in t:
            out.append(("io", (str(t["input"]), str(t["output"]))))
            continue
        body = t.get("assert") or t.get("code") or t.get("test") if isinstance(t, dict) else t
        if not isinstance(body, str) or not body:
            raise ValueError(f"code item {item.get('id')!r}: test {i} is neither input and output nor test code: {str(t)[:200]}")
        out.append(("assert", body))
    return out


def assert_program(setup: str, code: str, body: str, marker: str) -> str:
    """The program of one assert test. It writes the marker to stderr when it reaches the end."""
    if setup and "__future__" in code:     # these imports must come first, so the setup goes behind them
        try:
            last = max((n.end_lineno for n in ast.parse(code).body if isinstance(n, ast.ImportFrom) and n.module == "__future__"), default=0)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            last = 0     # the solution cannot run anyway
        lines = code.split("\n")
        setup, code = "\n".join([*lines[:last], setup]), "\n".join(lines[last:])
    end = f"\nimport sys as _end_sys\n_end_sys.stderr.write('\\n{marker}\\n'); _end_sys.stderr.flush()\n"
    return setup + "\n" + code + "\n\n" + body + "\n" + end


def score_item(item: dict, response: str) -> dict:
    """Score one reply in THIS process. The trainer uses score_batch, so that sandbox children belong to the workers."""
    code = extract_code(response or "")
    if code is None:
        return {"reward": 0.0, "success": False, "parts": {"error": "no_code", "passed": 0, "total": 0}}
    tests = check_tests(item)
    timeout = float(item.get("timeout_s", DEFAULT_TIMEOUT_S))
    mem = int(item.get("mem_mb", DEFAULT_MEM_MB))
    entry = item.get("entry_point")
    setup = item.get("setup") or ""
    passed, timed_out, details = 0, False, []
    for kind, t in tests:
        if kind == "io":
            r = sandbox.run_python(code, stdin=t[0], timeout=timeout, mem_mb=mem)
            ok = r["status"] == "ok" and outputs_match(r["stdout"], t[1])
        else:
            body = t
            if entry and re.search(r"def\s+check\s*\(", body):
                body = body + f"\ncheck({entry})\n"
            marker = f"__TESTS_DONE_{secrets.token_hex(12)}__"
            r = sandbox.run_python(assert_program(setup, code, body, marker), timeout=timeout, mem_mb=mem)
            ok = r["status"] == "ok" and marker in r["stderr"]
        passed += ok
        details.append("pass" if ok else r["status"])
        if r["status"] == "timeout":     # the reward is 0 whatever the remaining tests do
            timed_out = True
            details += ["skipped"] * (len(tests) - len(details))
            break
    n = len(tests)
    success = passed == n
    return {"reward": float(success), "success": success,
            "parts": {"passed": passed, "total": n, "frac": passed / n, "timed_out": timed_out, "tests": details[:50]}}


def _fail(msg):
    return {"reward": 0.0, "success": False, "parts": {"error": msg[:300]}}


def score_safely(item, response):
    """score_item, but an item that raises scores 0, so that it cannot stop the batch. SandboxUnavailable is passed on."""
    try:
        return score_item(item, response)
    except SandboxUnavailable:
        raise
    except Exception as e:  # noqa: BLE001
        return _fail(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------------------------- worker pool
def default_workers() -> int:
    n = int(os.environ.get("SANDBOX_WORKERS", 0) or 0)
    if n > 0:
        return n
    try:
        ncpu = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        ncpu = os.cpu_count() or 8
    return max(1, min(32, ncpu // 2))


def _job_deadline(item) -> float:
    n = max(1, len(item.get("tests") or []))
    return n * (float(item.get("timeout_s", DEFAULT_TIMEOUT_S)) + 6.0) + 60.0


class _Worker:
    def __init__(self):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        self.p = subprocess.Popen([sandbox.PYTHON, "-I", WORKER, str(os.getpid())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                                  start_new_session=True, close_fds=True, cwd="/")
        self.buf = b""

    def call(self, item, response, deadline_s):
        """-> (reply, None) or (None, error)"""
        line = (json.dumps({"item": item, "response": response}) + "\n").encode()
        try:
            self.p.stdin.write(line)
            self.p.stdin.flush()
        except OSError:
            return None, "worker_died"
        fd = self.p.stdout.fileno()
        t_end = time.time() + deadline_s
        while b"\n" not in self.buf:
            left = t_end - time.time()
            if left <= 0:
                return None, "worker_hung"
            r, _, _ = select.select([fd], [], [], min(left, 5.0))
            if r:
                chunk = os.read(fd, 1 << 20)
                if not chunk:
                    return None, "worker_died"
                self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line), None

    def kill(self):
        try:
            os.killpg(self.p.pid, signal.SIGKILL)
        except OSError:
            pass
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass
        try:
            self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


class SandboxPool:
    """n threads, each with at most one worker process at a time. Several threads may call map at once."""

    def __init__(self, n: int):
        self.ex = ThreadPoolExecutor(max_workers=n, thread_name_prefix="sandbox")
        self.idle = queue.SimpleQueue()
        self.lock = threading.Lock()
        self.live = set()

    def _run(self, item, response):
        try:
            w = self.idle.get_nowait()
        except queue.Empty:
            w = _Worker()
            with self.lock:
                self.live.add(w)
        res, err = w.call(item, response, _job_deadline(item))
        if err is not None:
            w.kill()
            with self.lock:
                self.live.discard(w)
            return _fail(err)
        self.idle.put(w)
        if "fatal" in res:
            raise SandboxUnavailable(res["fatal"])
        return res["result"]

    def map(self, items, responses):
        return [f.result() for f in [self.ex.submit(self._run, i, r) for i, r in zip(items, responses)]]

    def close(self):
        self.ex.shutdown(wait=False, cancel_futures=True)
        with self.lock:
            workers, self.live = list(self.live), set()
        for w in workers:
            w.kill()


_POOLS: dict = {}
_POOLS_LOCK = threading.Lock()


def get_pool(workers: int | None = None) -> SandboxPool:
    n = workers or default_workers()
    with _POOLS_LOCK:
        if n not in _POOLS:
            _POOLS[n] = SandboxPool(n)
        return _POOLS[n]


@atexit.register
def _close_pools():
    for p in list(_POOLS.values()):
        p.close()


def score_batch(items, responses, workers: int | None = None) -> list[dict]:
    """Score items[i] against responses[i] on the shared pool, in order. Raises SandboxUnavailable if the machine cannot sandbox, and
    ValueError for an item whose tests cannot be read."""
    for item in items:     # here and not in a worker, where an error would only score 0
        check_tests(item)
    return get_pool(workers).map(items, responses) if len(items) else []
