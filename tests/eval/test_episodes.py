"""Multi-turn environments and the episode loop, with scripted replies. The workplace tools are replaced by one small table."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import agentic_sim
from agentic_sim.env import make_item
from agentic_sim.episode import make_episode
from eval import chat_format, episodes, open_envs
from eval.score import aggregate_episodes

ROOT = Path(__file__).resolve().parents[2]
DONE = "All done."


@pytest.fixture(autouse=True)
def tokenizer():
    chat_format.set_tokenizer(ROOT / "tokenizer")


def call(name, **arguments):
    return chat_format.call_json(dict(name=name, arguments=arguments))


def play(item, replies, mode="off"):
    """Plays one item. The last reply is repeated when the script is over."""
    queue = list(replies)

    def generate_turns(batch):
        return [dict(text=queue.pop(0) if len(queue) > 1 else queue[0], finish="stop", gen_tokens=1, prompt_tokens=1) for _ in batch]

    return episodes.play([item], generate_turns, "task", mode)[0]


# ------------------------------------------------------------------------------------------------ simulator
@pytest.fixture(scope="module")
def sim_items():
    chat_format.set_tokenizer(ROOT / "tokenizer")
    found = [make_episode(seed, tier=tier) for tier in (1, 2, 3) for seed in range(100, 103)]
    items = [make_item(e["spec"], T=chat_format) for e in found if e]
    assert items
    return items


def test_the_simulator_is_the_package_of_this_repository():
    assert Path(agentic_sim.__file__).parent == ROOT / "agentic_sim"


def test_scripted_solutions_succeed(sim_items):
    rows = episodes.check(sim_items)
    assert all(r["success"] and r["reward"] == 1.0 for r in rows)
    total = aggregate_episodes(rows)
    for item, row in zip(sim_items, rows):  # the transcript is the prompt, then every reply with the observation after it
        assert row["transcript"].startswith(item["prompt_text"] + row["turns"][0]["text"])
        assert row["transcript"].endswith(row["turns"][-1]["text"])
    assert total["n"] == len(sim_items) and total["success"] == 1.0 and total["cut"] == dict(none=1.0)


def test_bad_replies_fail(sim_items):
    for item in sim_items[:3]:
        assert not play(item, [DONE])["success"]
        row = play(item, ["<tool_call>{broken</tool_call>"])
        assert row["reward"] == 0 and row["parts"]["cut"] == "malformed"
        row = play(item, [call("no_such_tool")])
        assert row["reward"] == 0 and row["parts"]["cut"] == "loop" and row["parts"]["repeat_prev"] > 0


def test_token_budget_ends_an_episode(sim_items):
    assert play(sim_items[0], ["word " * 7000 + call("no_such_tool")])["parts"]["cut"] == "tokens"


def test_a_changed_prompt_is_detected(sim_items):
    item = dict(sim_items[0])
    env = episodes.make_env(item, "off")
    assert env.ctx == item["prompt_text"]
    item = dict(item, prompt_text="another prompt", meta=dict(item["meta"], reasoning="on"))
    assert episodes.make_env(item, "off").ctx == env.ctx  # another mode than the stored prompt is rendered again


def test_load_items_takes_the_same_number_from_every_tier(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    path = tmp_path / episodes.FILES["wp_heldout"]
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(dict(id=i, meta=dict(tier=i % 10 // 7))) + "\n" for i in range(30)))
    assert [it["id"] for it in episodes.load_items("wp_heldout", 4)] == [0, 1, 7, 8]
    assert len(episodes.load_items("wp_heldout")) == 30


# ------------------------------------------------------------------------------------------------ reasoning gym
def rg_item(**spec):
    spec = dict(dict(ext="rgym", task="t", entry=dict(answer="4"), users=["2+2?"], tools=[], tier=1, domain="rgym/t", n_steps=0, max_attempts=1), **spec)
    return dict(id="rg", spec=spec, meta=dict(reasoning="off", tier=1))


@pytest.fixture
def exact_match(monkeypatch):
    """Scores the raw answer text, so that the test does not need the reasoning_gym package."""
    scores = {"4": 1.0, "four": 0.5}
    monkeypatch.setattr(open_envs, "rg_score", lambda spec, text: (scores.get(text, 0.0), text))


def test_reasoning_gym_episode(exact_match):
    assert play(rg_item(), ["4"])["success"]
    row = play(rg_item(), ["four"])  # partial credit is a reward and not a success
    assert row["reward"] == 0.5 and not row["success"]
    assert play(rg_item(max_attempts=2), ["5", "4"])["success"]
    assert not play(rg_item(), ["5", "4"])["success"]
    assert play(rg_item(), ["<think>hm</think>4"], "on")["success"]
    assert play(rg_item(), ["<think>hm 4"], "on")["parts"]["cut"] == "malformed"


def test_reasoning_gym_answer_extraction():
    pytest.importorskip("reasoning_gym")
    assert open_envs.rg_extract("x <answer> 4 </answer>") == "4"
    assert open_envs.rg_extract("\\boxed{1} then \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert open_envs.rg_extract(" 4 ") == "4"


# ------------------------------------------------------------------------------------------------ workplace
@pytest.fixture
def tasks(monkeypatch):
    """A workplace module with one table: get_tools and is_correct as in eval.workplace.load()."""
    pd = pytest.importorskip("pandas")

    def get_tools(toolkits=None):
        table = SimpleNamespace(rows=pd.DataFrame(dict(id=["1", "2"], status=["open", "open"]), dtype=object))

        def update(id, status):
            table.rows.loc[table.rows["id"] == id, "status"] = [status]
            return "updated"

        def search(status):
            return table.rows[table.rows["status"] == status].to_dict("records")

        return dict(functions=dict(update=update, search=search), containers=dict(tasks=table))

    def is_correct(calls, truth, error):
        states = []
        for actions in (calls, truth):
            env = get_tools()
            for a in actions:
                try:
                    env["functions"][a["name"]](**json.loads(a["arguments"]))
                except Exception:
                    pass
            states.append(env["containers"]["tasks"].rows)
        return states[0].equals(states[1])

    monkeypatch.setattr(open_envs.workplace, "load", lambda: SimpleNamespace(get_tools=get_tools, is_correct=is_correct))


def wp_item(*truth):
    spec = dict(ext="workplace", system="Today is Monday.", users=["Close task 1"], tools=[], tier=1, domain="workplace/tasks", category="tasks",
                ground_truth=[dict(name=n, arguments=json.dumps(a)) for n, a in truth], n_steps=len(truth) + 1)
    return dict(id="wp", spec=spec, meta=dict(reasoning="off", tier=1))


CLOSE = ("update", dict(id="1", status="closed"))


def test_workplace_success_and_failure(tasks):
    item = wp_item(CLOSE)
    row = play(item, [call("search", status="open"), call("update", id="1", status="closed"), DONE])
    assert row["success"] and row["reward"] == 1.0 and row["parts"]["n_calls"] == 2
    assert '"status": "open"' in row["transcript"]
    assert not play(item, [call("update", id="2", status="closed"), DONE])["success"]
    assert play(item, [call("update", id="1", status="closed"), call("update")[:-5]])["parts"]["cut"] == "malformed"
    assert play(item, [call("search", status="open")])["parts"]["cut"] == "loop"


def test_workplace_repeats_lower_the_reward(tasks):
    read, write = call("search", status="open"), call("update", id="1", status="closed")
    row = play(wp_item(CLOSE), [read, read, write, read, DONE])
    assert row["success"] and row["parts"]["n_dup"] == 1 and row["parts"]["repeat_prev"] == 1  # reading again after a change is fine
    assert row["reward"] == 1.0 - open_envs.DUP_PEN


def test_workplace_item_without_changes_needs_a_call(tasks):
    item = wp_item()
    assert not play(item, [DONE])["success"]
    assert play(item, [call("search", status="open"), DONE])["success"]


def test_workplace_errors_are_shown_to_the_model(tasks):
    row = play(wp_item(CLOSE), [call("update", id="1"), call("update", id="1"), call("drop"), DONE])
    assert row["parts"]["errors"] == 3 and row["parts"]["n_err_resend"] == 1 and not row["parts"]["grounded"]
    assert "Error executing tool 'update'" in row["transcript"] and "Error executing tool 'drop': 'drop'" in row["transcript"]


def test_workplace_null_argument_runs_but_fails_the_check(tasks):
    """NeMo-Gym drops null arguments during the episode and not in the replay of its verifier."""
    row = play(wp_item(CLOSE), [call("update", id="1", status="closed", note=None), DONE])
    assert row["parts"]["errors"] == 0 and not row["success"]


def test_workplace_survives_an_object_in_a_table_cell(tasks):
    row = play(wp_item(CLOSE), [call("update", id="1", status={"a": [1]}), DONE])
    assert row["parts"]["cut"] == "" and not row["success"]
