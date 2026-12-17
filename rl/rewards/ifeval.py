"""Instruction-following reward: the share of the item's constraints that the reply meets, plus 0.5 when it meets all of them.

item["constraints"] = [{"id": "length_constraints:number_words", "kwargs": {...}}, ...]. Kwargs that are None are dropped.
The checkers come from two sources: ifevalg/ (open-instruct, IFEval and IFBench-train constraints) and nemo_verifiers.py (NeMo-Gym).
Checkers that need the prompt take it from kwargs["prompt_to_repeat"] or from the item. Only the text after the last </think> is checked,
and an empty reply meets nothing.

A check depends only on the constraint, the prompt and the reply:
  * The ifevalg classes draw a missing argument at random (a missing `relation` is "less than" or "at least", for example). Their `random`
    module is replaced by a generator per thread that is seeded from the constraint before every check. The global generator is not used.
  * langdetect samples internally, so its seed is fixed.
  * A check that takes longer than CHECK_TIMEOUT_S counts as not met.
"""
from __future__ import annotations

import hashlib
import json
import random as _random
import threading

from rl.rewards import nemo_verifiers
from rl.rewards.math import run_with_timeout

ALL_MET_BONUS = 0.5
CHECK_TIMEOUT_S = 5
NLTK_RESOURCES = ("tokenizers/punkt_tab",)

_registry = None


class _SeededRandom:
    """Stand-in for the `random` module inside ifevalg: one random.Random per thread, seeded before every check."""

    def __init__(self):
        self._local = threading.local()

    def reseed(self, key: str):
        self._local.rng = _random.Random(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big"))

    def __getattr__(self, name):
        if getattr(self._local, "rng", None) is None:
            self._local.rng = _random.Random(0)
        return getattr(self._local.rng, name)


_RNG = _SeededRandom()


def check_nltk():
    """Raise if the NLTK data is missing. Nothing is downloaded at run time."""
    import nltk
    for r in NLTK_RESOURCES:
        try:
            nltk.data.find(r)
        except LookupError as e:
            raise LookupError(f"NLTK data {r} is missing. Run: python -m nltk.downloader {r.split('/')[-1]}") from e


def registry() -> dict:
    """constraint id -> ifevalg class"""
    global _registry
    if _registry is None:
        check_nltk()
        import langdetect
        langdetect.DetectorFactory.seed = 0
        from rl.rewards.ifevalg import instructions, instructions_util
        from rl.rewards.ifevalg.instructions_registry import INSTRUCTION_DICT
        instructions.random = instructions_util.random = _RNG
        _registry = INSTRUCTION_DICT
    return _registry


def supported_ids() -> set:
    return set(registry()) | set(nemo_verifiers.NEMO_IDS)


def _item_prompt(item: dict):
    if item.get("prompt"):
        return item["prompt"]
    for m in reversed(item.get("messages") or []):
        if m.get("role") == "user":
            return m.get("content")
    return item.get("prompt_text")


def check_one(cid: str, kwargs: dict | None, response: str, prompt: str | None = None) -> bool:
    if cid not in supported_ids():
        raise ValueError(f"unknown constraint id {cid!r}")
    if not response or not response.strip():
        return False
    if cid in nemo_verifiers.NEMO_IDS:
        return bool(run_with_timeout(lambda: nemo_verifiers.check(cid, dict(kwargs or {}), response), CHECK_TIMEOUT_S, False))
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}

    def run():
        _RNG.reseed(json.dumps([cid, kw, prompt], sort_keys=True, default=str, ensure_ascii=False))
        ins = registry()[cid](cid)
        ins.build_description(**kw)
        args = ins.get_instruction_args()
        if args and "prompt" in args and prompt is not None:
            ins.build_description(prompt=prompt)
        return bool(ins.check_following(response))

    return bool(run_with_timeout(run, CHECK_TIMEOUT_S, False))


def score(item: dict, response: str) -> dict:
    constraints = item.get("constraints") or []
    if not constraints:
        raise ValueError("instruction-following item needs 'constraints'")
    text = (response or "").rsplit("</think>", 1)[-1]
    prompt = _item_prompt(item)
    met = [check_one(c["id"], c.get("kwargs"), text, prompt) for c in constraints]
    frac = sum(met) / len(met)
    return {"reward": frac + (ALL_MET_BONUS if all(met) else 0.0), "success": all(met),
            "parts": {"frac": frac, "all_met": float(all(met)), "per_constraint": met}}
