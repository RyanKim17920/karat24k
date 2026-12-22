"""Training environments of the tool-use domains.

    agentic       recorded expert episodes (recorded.py)
    agentic_mt    live tool simulator, the package agentic_sim at the root of the repository

Both have reset() -> context text, step(reply) -> (text to append or None, done, info) and final_reward() -> dict(reward, success, parts).
The release runs trained on these two. Reasoning Gym and the workplace tasks are held-out evaluations and belong to eval/.
"""
from __future__ import annotations


def make_env(item: dict, err_resend_pen: float):
    """err_resend_pen: reward penalty of the simulator for repeating a call whose last result was a schema error.

    The simulator does not cut episodes by tokens here, the trainer does that. A recorded episode still ends when its whole context reaches
    recorded.MAX_TOKENS or after recorded.MAX_TURNS turns. It then keeps its partial reward, as in the release runs."""
    if item["domain"] == "agentic":
        from rl.environments.recorded import RecordedEnv
        return RecordedEnv(item)
    if item["domain"] == "agentic_mt":
        from agentic_sim.env import SimEnv
        return SimEnv(item, max_tokens=1 << 40, count_tokens=lambda text: 0, err_resend_pen=err_resend_pen)
    raise ValueError(f"no environment for domain {item['domain']!r}")
