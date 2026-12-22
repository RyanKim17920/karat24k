"""Checks the rewards on the machine that will train, before the trainer starts. scripts/rl_launch.sh runs it.

    python -m rl.rewards.preflight --config configs/rl_joint.json [--name value ...]

  imports      the packages of the rewards and the NLTK data are installed
  sandbox      code runs, and the network, files outside the work directory and signals to other processes are closed
  rewards      one right and one wrong reply for math, code and if get reward 1 (if: 1.5) and 0
  pools        train.jsonl and panel.jsonl of every domain in the config parse and have the fields that the rewards read
  constraints  every constraint id in the if pool has a checker (configs with the domain if)
  replay       the expert calls of a recorded episode of the agentic panel get reward 1 (configs with the domain agentic)

The arguments are those of the trainer. Exit code 0 when every check passes, else 1.
"""
from __future__ import annotations

import importlib
import json
import os
import secrets
import sys
import tempfile
import time
from pathlib import Path

from rl.config import build_config
from rl.rewards.code import check_tests

PACKAGES = ("math_verify", "sympy", "nltk", "langdetect", "immutabledict", "absl", "yaml", "xmltodict", "openapi_schema_validator",
            "tokenizers")
FIELDS = {"math": ("answer",), "code": ("tests",), "if": ("constraints",), "agentic": ("expected",), "agentic_mt": ("spec", "meta")}

PROBE = """
import os, socket
def closed(f):
    try:
        f()
    except OSError:
        return True
    return False
print(closed(lambda: socket.create_connection(("1.1.1.1", 53), timeout=2)), closed(lambda: open(PATH, "w")), closed(lambda: os.kill(-1, 0)))
"""


class CheckFailed(Exception):
    pass


def check_imports():
    for name in PACKAGES:
        importlib.import_module(name)
    from rl.rewards import ifeval
    return f"{len(ifeval.supported_ids())} constraint ids supported"


def check_sandbox():
    from rl.rewards import sandbox
    outside = os.path.join(tempfile.gettempdir(), f"preflight_{secrets.token_hex(8)}")
    try:
        r = sandbox.run_python(f"PATH = {outside!r}\n{PROBE}", timeout=10.0)
        escaped = os.path.exists(outside)
    finally:
        if os.path.exists(outside):
            os.unlink(outside)
    if r["status"] != "ok" or r["stdout"].split() != ["True"] * 3 or escaped:
        raise CheckFailed(f"network, file and signal closed should be True True True: {r}")
    return "warning: running as root, so the process limit of the sandbox does not bind" if os.getuid() == 0 else ""


def check_rewards():
    from rl.rewards.dispatch import score_batch
    math = {"domain": "math", "answer": "\\frac{1}{2}"}
    io = {"domain": "code", "tests": [{"input": "3 4\n", "output": "7\n"}]}
    asserts = {"domain": "code", "tests": ["assert add(3, 4) == 7"]}
    no_comma = {"domain": "if", "prompt": "Say hello.", "constraints": [{"id": "punctuation:no_comma", "kwargs": {}}]}
    cases = [(math, "so \\boxed{0.5}", 1.0), (math, "so \\boxed{0.6}", 0.0),
             (io, "```python\nprint(sum(map(int, input().split())))\n```", 1.0), (io, "```python\nprint(8)\n```", 0.0),
             (asserts, "```python\ndef add(a, b):\n    return a + b\n```", 1.0),
             (asserts, "```python\ndef add(a, b):\n    return a - b\n```", 0.0),
             (no_comma, "Hello to you.", 1.5), (no_comma, "Hello, you.", 0.0)]
    results = score_batch([c[0] for c in cases], [c[1] for c in cases], ["eos"] * len(cases), [{}] * len(cases), strip_eos=True)
    wrong = [f"{item['domain']}: {reply!r} got {r}, expected {want}" for (item, reply, want), r in zip(cases, results) if r["reward"] != want]
    if wrong:
        raise CheckFailed("\n".join(wrong))


def read_pool(path: Path, domain: str):
    """Yields the items of one file. Raises CheckFailed with the line number for a bad one, and for a file without items."""
    empty = True
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError as e:
                raise CheckFailed(f"{path}:{n}: {e}") from e
            missing = [k for k in ("id", "prompt_text", *FIELDS[domain]) if not isinstance(item, dict) or item.get(k) in (None, "", [], {})]
            if missing:
                raise CheckFailed(f"{path}:{n}: missing or empty {', '.join(missing)}")
            if domain == "code":
                try:
                    check_tests(item)
                except ValueError as e:
                    raise CheckFailed(f"{path}:{n}: {e}") from e
            empty = False
            yield item
    if empty:
        raise CheckFailed(f"{path} is empty")


class Pools:
    """Reads every pool once and keeps what the later checks need."""

    def __init__(self, cfg):
        self.folders = {d: Path(cfg.domain_pools.get(d) or os.path.join(cfg.pools_dir, d)) for d in cfg.domains}
        self.constraint_ids, self.episode = set(), None

    def check_files(self):
        counts = []
        for domain, folder in self.folders.items():
            for split in ("train", "panel"):
                n = 0
                for item in read_pool(folder / f"{split}.jsonl", domain):
                    n += 1
                    if domain == "if":
                        self.constraint_ids.update(c["id"] for c in item["constraints"])
                    elif domain == "agentic" and split == "panel":
                        self._keep_episode(item)
                counts.append(f"{domain}/{split} {n}")
        return ", ".join(counts)

    def _keep_episode(self, item):
        """The first episode with at least three steps, or the first one when there is none."""
        if self.episode is None or len(self.episode["expected"]["steps"]) < 3 <= len(item["expected"]["steps"]):
            self.episode = item

    def check_constraints(self):
        from rl.rewards import ifeval
        unknown = sorted(self.constraint_ids - ifeval.supported_ids())
        if unknown or not self.constraint_ids:
            raise CheckFailed(f"no checker for {unknown}" if unknown else "the if pool was not read")
        return f"{len(self.constraint_ids)} ids"

    def check_replay(self):
        if self.episode is None:
            raise CheckFailed("no recorded episode was read")
        result = replay(self.episode)
        if result["reward"] != 1.0:
            raise CheckFailed(f"the expert calls of {self.episode['id']} got {result}")
        return f"{len(self.episode['expected']['steps'])} steps"


def replay(item) -> dict:
    """final_reward() of a recorded episode in which the model repeats the expert."""
    from rl import template
    from rl.environments import make_env
    env = make_env(dict(item, domain="agentic"), err_resend_pen=0.0)
    env.reset()
    for step in item["expected"]["steps"]:
        _, done, _ = env.step(template.assistant_text("", step["calls"]) if "calls" in step else "Here is the answer.")
        if done:
            break
    return env.final_reward()


def main(argv=None) -> int:
    pools = Pools(build_config(sys.argv[1:] if argv is None else argv))
    checks = [("imports", check_imports), ("sandbox", check_sandbox), ("rewards", check_rewards), ("pools", pools.check_files)]
    if "if" in pools.folders:
        checks.append(("constraints", pools.check_constraints))
    if "agentic" in pools.folders:
        checks.append(("replay", pools.check_replay))
    failed = 0
    for name, check in checks:
        t = time.time()
        try:
            verdict, detail = "ok", check()
        except Exception as e:  # noqa: BLE001  (every check is reported, whatever breaks it)
            failed += 1
            verdict, detail = "FAILED", str(e) if isinstance(e, CheckFailed) else f"{type(e).__name__}: {e}"
        print(f"[preflight] {name}: {verdict} ({time.time() - t:.1f} s){' ' + detail if detail else ''}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
