"""Environments of the tool-use domains, alone and inside the trainer's Roller. All episodes are made up or come from the simulator."""
import copy
from types import SimpleNamespace

import pytest

from agentic_sim.env import is_schema_error, make_item, scripted_texts
from agentic_sim.episode import make_episode
from rl import template as T
from rl.config import RLConfig
from rl.environments import make_env, recorded
from rl.environments.recorded import RecordedEnv, _equal, call_match, match_step, validate_call
from rl.rollout import Roller, Tasks
from rl.scheduler import Request

BROKEN = '<tool_call>{"name": "x", "arguments": {broken</tool_call>'
BOOK = {"name": "book", "description": "", "parameters": {"type": "object", "required": ["city", "n"], "properties": {
    "city": {"type": "string"}, "n": {"type": "integer"}, "vip": {"type": "boolean", "default": False}, "tags": {"type": "array"},
    "class": {"type": "string", "enum": ["first", "second"]}}}}
WEATHER = {"name": "weather", "description": "", "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}
TOOLS = {t["name"]: t for t in (BOOK, WEATHER)}


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def turn(*calls):
    return T.assistant_text("", list(calls))


def item(*steps, kind="chain", reasoning="off"):
    return {"id": "made-up", "domain": "agentic", "messages": [{"role": "user", "content": "go"}], "tools": [BOOK, WEATHER],
            "expected": {"kind": kind, "steps": list(steps)}, "meta": {"reasoning": reasoning}}


def play(env, replies):
    """-> (observations, final reward)"""
    env.reset()
    observations = []
    for reply in replies:
        obs, done, _ = env.step(reply)
        observations.append(obs)
        assert done == (obs is None)
        if done:
            break
    return observations, env.final_reward()


THREE = item({"calls": [call("book", city="Oslo", n=2)], "outputs": ["BOOKED"]}, {"calls": [call("weather", city="Oslo")], "outputs": ["RAINY"]},
             {"message": "Booked, and it rains."})


# ------------------------------------------------------------------------------------------------ recorded episodes
def test_expert_calls_get_reward_one():
    obs, result = play(make_env(THREE, err_resend_pen=0.0), [turn(call("book", city="Oslo", n=2)), turn(call("weather", city="Oslo")), "It rains."])
    assert result["reward"] == 1.0 and result["success"] and result["parts"]["ast"] == result["parts"]["format"] == 1.0
    assert "BOOKED" in obs[0] and "RAINY" in obs[1] and obs[2] is None
    assert obs[0].startswith("\n") and obs[0].endswith(T.gen_prompt("off"))


def test_results_follow_the_order_of_the_calls():
    it = item({"calls": [call("book", city="Oslo", n=2), call("weather", city="Oslo")], "outputs": ["BOOKED", "RAINY"]}, {"message": "ok"})
    obs, result = play(RecordedEnv(it), [turn(call("weather", city="oslo"), call("book", n="2", city="Oslo", vip=False)), "Done."])
    assert obs[0].index("RAINY") < obs[0].index("BOOKED") and result["success"]


def test_partial_reward():
    first, good = turn(call("book", city="Oslo", n=2)), recorded.W_AST
    cases = [([turn(call("book", city="Rome", n=2))], recorded.W_NAME),                          # right name, wrong argument
             ([first, turn(call("weather", city="Rome"))], good / 2 + recorded.W_NAME),          # one of two call steps, right name
             ([first, "It rains."], good / 2),                                                   # text where a call is due
             ([first, turn(call("weather", city="Oslo")), turn(call("weather", city="Oslo"))], good)]      # a call where text is due
    for replies, reward in cases:
        result = play(RecordedEnv(THREE), replies)[1]
        assert result["reward"] == pytest.approx(reward) and not result["success"] and not result["parts"]["malformed"]


@pytest.mark.parametrize("reply", [BROKEN, turn(call("no_such_tool")), turn(call("book", city="Oslo")), turn(call("book", city="Oslo", n="two"))])
def test_malformed_turn_gets_zero(reply):
    first = turn(call("book", city="Oslo", n=2))
    for replies in ([reply], [first, reply]):
        result = play(RecordedEnv(THREE), replies)[1]
        assert result["reward"] == 0.0 and result["parts"]["malformed"]


def test_open_think_is_malformed():
    it = item({"message": "ok"}, kind="no_call", reasoning="on")
    assert play(RecordedEnv(it), ["<think>\nhm\n</think>\nNo tool fits."])[1]["reward"] == 1.0
    assert play(RecordedEnv(it), ["<think>\nhm"])[1]["parts"]["malformed"]


def test_no_call_episode():
    it = item({"message": "ok"}, kind="no_call")
    assert play(RecordedEnv(it), ["No tool fits."])[1]["success"]
    assert not play(RecordedEnv(it), [turn(call("weather", city="Oslo"))])[1]["success"]
    assert not play(RecordedEnv(it), [""])[1]["success"]


def test_a_step_without_recorded_results_ends_the_episode():
    it = item({"calls": [call("weather", city="Oslo")], "outputs": None}, {"message": "never reached"})
    obs, result = play(RecordedEnv(it), [turn(call("weather", city="Oslo"))])
    assert obs == [None] and result["reward"] == 1.0


def test_stepping_after_the_end_raises():
    env = RecordedEnv(item({"message": "ok"}, kind="no_call"))
    env.step("Fine.")
    with pytest.raises(RuntimeError):
        env.step("Fine.")


def repeated(n, output="SUNNY"):
    """n call steps and a final answer, and the replies that solve it"""
    it = item(*[{"calls": [call("weather", city=f"City {i}")], "outputs": [output]} for i in range(n)], {"message": "ok"})
    return it, [turn(call("weather", city=f"City {i}")) for i in range(n)] + ["Done."]


def test_turn_limit_keeps_the_partial_reward():
    it, replies = repeated(recorded.MAX_TURNS - 1)
    assert play(RecordedEnv(it), replies)[1]["reward"] == 1.0
    it, replies = repeated(recorded.MAX_TURNS)
    obs, result = play(RecordedEnv(it), replies)
    assert len(obs) == recorded.MAX_TURNS == 8 and result["parts"]["truncated"] and not result["success"]
    assert result["reward"] == pytest.approx(recorded.W_AST)              # all call steps matched, the answer is missing


def test_token_limit_keeps_the_partial_reward():
    assert recorded.MAX_TOKENS == 4096
    it, replies = repeated(4, output="rain " * 1800)
    obs, result = play(RecordedEnv(it), replies)
    assert 1 < len(obs) < 5 and obs[-1] is None and result["parts"]["truncated"]
    assert result["reward"] == pytest.approx(recorded.W_AST * len(obs) / 4)


def test_schema_check():
    for arguments in (dict(city="Oslo", n=2), dict(city="Oslo", n="2", tags=["a"]), dict(city="Oslo", n=2.0, vip="true"),
                      {"city": "Oslo", "n": 2, "class": "First"}, dict(city="Oslo", n=2, vip=None)):
        assert validate_call(call("book", **arguments), TOOLS) == ""
    bad = [(dict(city="Oslo"), "missing"), (dict(city="Oslo", n=2, x=1), "unknown param"), (dict(city="Oslo", n="two"), "type"),
           (dict(city="Oslo", n=2.5), "type"), (dict(city="Oslo", n=True), "type"), ({"city": "Oslo", "n": 2, "class": "third"}, "enum")]
    for arguments, reason in bad:
        assert validate_call(call("book", **arguments), TOOLS).startswith(reason)
    assert validate_call({"name": "book", "arguments": "x"}, TOOLS) == "arguments not an object"
    assert validate_call(call("f"), TOOLS).startswith("unknown tool")
    free = {"f": {"name": "f", "parameters": '{"type": "object", "properties": {"a": {"type": ["string", "null"]}}, "additionalProperties": true}'}}
    assert validate_call(call("f", a=None, b=1), free) == ""


def test_equality():
    for a, b in [([1, 2], [2, 1]), ({"a": [1]}, '{"a": [1]}'), ("Yes.", "yes"), (" a  b ", "A b"), ("3.0", 3), (True, "true"), (None, "")]:
        assert _equal(a, b) and _equal(b, a)
    for a, b in [("a", "b"), ([1, 2], [1]), ([1, 1], [1, 2]), ({"a": 1}, {"b": 1}), ({"a": 1}, "{a"), (True, False), (None, 0), (1, 1.001)]:
        assert not _equal(a, b) and not _equal(b, a)


def test_arguments_with_the_default_value_may_be_missing():
    plain, vip = call("book", city="Oslo", n=2), call("book", city="Oslo", n=2, vip=True)
    assert call_match(plain, call("book", city="Oslo", n=2, vip=False), BOOK) and call_match(call("book", city="Oslo", n=2, vip=False), plain, BOOK)
    assert not call_match(plain, vip, BOOK) and not call_match(vip, plain, BOOK)
    assert not call_match(plain, dict(plain, name="weather"), BOOK)


def test_match_step_needs_the_same_number_of_calls():
    a, b = call("weather", city="Oslo"), call("weather", city="Rome")
    assert match_step([a, b], [b, a], TOOLS) == ([1, 0], 1.0)
    assert match_step([a, b], [a], TOOLS) == (None, 0.5) and match_step([a], [a, b], TOOLS) == (None, 1.0)
    assert match_step([a, b], [a, a], TOOLS) == (None, 1.0)


# ------------------------------------------------------------------------------------------------ simulator
def simulated(seeds, tier=None):
    """[(pool item, replies of the scripted planner)]"""
    episodes = [make_episode(s, tier=tier) for s in seeds]
    return [(make_item(e["spec"]), scripted_texts(e["record"])) for e in episodes if e is not None]


def simulate(it, replies, pen=0.0):
    return play(make_env(it, err_resend_pen=pen), replies)


@pytest.mark.parametrize("tier", [1, 2, 3])
def test_planner_gets_reward_one(tier):
    episodes = simulated(range(1000, 1030), tier)
    assert len(episodes) > 20
    for it, replies in episodes:
        assert it["domain"] == "agentic_mt" and it["meta"]["tier"] == tier
        result = simulate(it, replies)[1]
        assert result["reward"] == 1.0 and result["success"] and result["parts"]["n_dup"] == 0 and result["parts"]["cut"] == ""


def test_simulator_is_deterministic():
    for it, replies in simulated(range(2000, 2010)):
        assert simulate(it, replies) == simulate(copy.deepcopy(it), replies)


def test_answers_without_calls_get_zero():
    for it, replies in simulated(range(3000, 3040)):
        if any("<tool_call>" in r for r in replies):
            assert simulate(it, [r for r in replies if "<tool_call>" not in r])[1]["reward"] == 0.0


def test_repeated_call_is_penalised():
    penalised = 0
    for it, replies in simulated(range(4000, 4040)):
        last = max(i for i, r in enumerate(replies) if "<tool_call>" in r)
        result = simulate(it, replies[:last + 1] + replies[last:])[1]
        if n := result["parts"]["n_dup"]:
            penalised += 1
            assert result["reward"] <= max(0.0, 1.0 - 0.25 * n)
    assert penalised > 10


def test_resending_a_schema_error_costs_the_penalty():
    assert is_schema_error({"error": "f: unexpected parameter 'path'"}) and not is_schema_error({"error": "no device with id 1"})
    compared = 0
    for it, replies in simulated(range(5000, 5030), tier=1):
        bad = turn({"name": it["spec"]["tools"][0]["name"], "arguments": {"not_a_parameter": "x"}})
        runs = (([bad] + replies, 0.3), ([bad, bad] + replies, 0.0), ([bad, bad] + replies, 0.3))
        once, twice, costly = (simulate(it, r, pen)[1] for r, pen in runs)
        assert once["parts"]["n_err_resend"] == 0 and twice["parts"]["n_err_resend"] == costly["parts"]["n_err_resend"] == 1
        if once["success"] and twice["success"]:
            compared += 1
            assert (once["reward"], twice["reward"], costly["reward"]) == pytest.approx((1.0, 0.75, 0.45))
    assert compared > 10


def test_malformed_turn_and_loop_get_zero():
    for it, replies in simulated(range(6000, 6010)):
        result = simulate(it, [BROKEN])[1]
        assert result["reward"] == 0.0 and result["parts"]["cut"] == "malformed"
        result = simulate(it, [next(r for r in replies if "<tool_call>" in r)] * 100)[1]
        assert result["reward"] == 0.0 and result["parts"]["cut"] == "loop"


def test_simulator_does_not_cut_by_tokens():
    it, replies = simulated([7000])[0]
    assert simulate(it, ["word " * 8000 + "\n" + replies[0]] + replies[1:])[1]["parts"]["cut"] == ""


def test_unknown_domain():
    with pytest.raises(ValueError):
        make_env({"domain": "math"}, err_resend_pen=0.0)


# ------------------------------------------------------------------------------------------------ inside the trainer's Roller
class Script:
    """Stands in for the policy: turn k of an episode gets reply k and the stop token of the next role."""

    def __init__(self, replies):
        self.replies, self.turn = replies, 0

    def sample(self, prompts, n, max_new, seed, **_):
        ids = T.encode(self.replies[self.turn]) + [T.USER_ID]
        self.turn += 1
        finish = "stop" if len(ids) <= max_new[0] else "length"
        return [[dict(ids=ids[:m], logp=[-1.0] * len(ids[:m]), finish=finish) for _ in range(k)] for k, m in zip(n, max_new)]

    @staticmethod
    def encode(text):
        return T.encode(text)

    @staticmethod
    def decode(ids):
        return T.tokenizer().decode(ids, skip_special_tokens=False)


def roll(it, replies, **limits):
    cfg = RLConfig(**limits)
    tasks = Tasks(None, make_env, None, tuple(T.STOP_IDS))
    request = SimpleNamespace(item=it, n=2, tag="", prompt_ids=[], hint_ids=[])
    (a, b), = Roller(cfg, Script(replies), tasks, T.encode)([request])
    assert (a.ids, a.mask, a.reward) == (b.ids, b.mask, b.reward)
    return a


def test_request_has_the_fields_used_here():
    assert {"item", "n", "tag", "prompt_ids", "hint_ids"} <= set(Request.__dataclass_fields__)


def test_rollout_of_both_domains():
    it, replies = repeated(2)
    sim, planner = simulated([8000])[0]
    for each, texts in ((it, replies), (sim, planner)):
        r = roll(each, texts)
        assert r.reward == 1.0 and r.success and r.finish == "eos" and r.turns == len(texts)
        sampled = [i for i, m in zip(r.ids, r.mask) if m]
        assert sampled == sum((T.encode(t) for t in texts), [])          # observations have mask 0


def test_recorded_limits_end_the_episode_before_the_trainer_does():
    """With the limits of the release (4,096 tokens, 8 turns) the trainer keeps the partial reward of the environment."""
    cfg = RLConfig()
    assert (cfg.agent_episode_tokens, cfg.agent_max_turns) == (recorded.MAX_TOKENS, recorded.MAX_TURNS)
    for it, replies in (repeated(recorded.MAX_TURNS), repeated(4, output="rain " * 1800)):
        r = roll(it, replies)
        assert r.finish == "eos" and r.parts["truncated"] and 0 < r.reward <= recorded.W_AST and not r.success


def test_a_trainer_limit_gives_zero():
    it, replies = repeated(3)
    for limits in (dict(agent_max_turns=2), dict(agent_episode_tokens=60)):
        r = roll(it, replies, **limits)
        assert r.finish == "length" and r.reward == 0.0 and not r.success
