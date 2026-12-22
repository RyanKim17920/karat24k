import copy
import json
import os

import pytest
import torch

import tiny
import workers
from rl.rollout import RewardSigns
from rl.scheduler import Request
from rl.train import Trainer, flip_mode


def whole_batch_gradient(policy, rows, coefficient, ntok):
    """Clipped gradient of - sum_i sum_t coefficient(i, log-probs) m_it log p_it / ntok, one sequence at a time."""
    model = copy.deepcopy(policy.model)
    loss = 0
    for r in rows:
        seq = torch.tensor([r.prompt_ids + r.ids])
        logp = model.token_logprobs(seq[:, :-1], seq[:, 1:])[0, len(r.prompt_ids) - 1:]
        loss = loss - (coefficient(r, logp.detach()) * torch.tensor(r.mask) * logp).sum() / ntok
    grads = torch.autograd.grad(loss, [p for p in model.parameters() if p.requires_grad])
    norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
    return [g * min(1.0, 1.0 / (float(norm) + 1e-6)) for g in grads], float(loss.detach())


def one_step(trainer):
    """(policy before the step, training rows, record of the step)"""
    before, backward = trainer.policy.with_model(copy.deepcopy(trainer.model)), trainer.backward

    def keep(rows, ntok):
        trainer.rows = rows
        return backward(rows, ntok)

    trainer.backward = keep
    rec = trainer.train_step()
    return before, trainer.rows, rec


def assert_gradients(trainer, expected):
    for p, g in zip(trainer.params, expected):
        assert torch.allclose(p.grad, g, atol=1e-6, rtol=1e-4)


def test_rloo_step_matches_the_formula(tmp_path):
    t = tiny.trainer(Trainer, tmp_path, groups_per_step=24)
    build, groups = t.sched.build_batch, []

    def keep(*args):
        batch, stats = build(*args)
        groups.extend(batch)
        return batch, stats

    t.sched.build_batch = keep
    before, rows, rec = one_step(t)
    assert len(groups) > 3 and rec["groups"] == len(groups)
    advantages = []
    for g in groups:
        rewards = [r.reward for r in g.rollouts]
        advantages += [x - (sum(rewards) - x) / (len(rewards) - 1) for x in rewards]
    assert [r.advantage for r in rows] == pytest.approx(advantages)
    ntok = sum(sum(r.mask) for g in groups for r in g.rollouts)
    grads, loss = whole_batch_gradient(before, rows, lambda r, _: r.advantage, ntok)
    assert rec["ntok"] == ntok and rec["loss"] == pytest.approx(loss, abs=1e-5) and rec["lr"] == t.cfg.lr / 2     # warmup over 2 steps
    assert_gradients(t, grads)
    assert abs(rec["mismatch_kl"]) < 1e-5


def test_only_the_ngram_tables_are_frozen(tmp_path):
    t = tiny.trainer(Trainer, tmp_path)
    before = copy.deepcopy(t.model.state_dict())
    t.train_step()
    same = {k for k, v in t.model.state_dict().items() if torch.equal(v, before[k])}
    assert same == {"ngram_table_0", "freq"}


def test_a_freeze_pattern_without_a_match_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="matches no parameter"):
        tiny.trainer(Trainer, tmp_path, freeze_regex="no_such_table")


def episodes(t, domain, n=64, tag="probe", hint=()):
    item = t.train_pools[domain][0]
    return item, t.roller([Request(item, t.sched.prompt_ids(item) + list(hint), n, tag, hint_ids=list(hint))])[0]


@pytest.mark.parametrize("domain", ["agentic", "agentic_mt"])
def test_episode_structure(tmp_path, domain):
    t = tiny.trainer(Trainer, tmp_path)
    item, rollouts = episodes(t, domain, n=400)
    observation = tiny.encode(" ok:")
    finished = [r for r in rollouts if r.finish == "eos"]
    assert finished and len(finished) < len(rollouts)
    for r in rollouts:
        assert r.prompt_ids == [tiny.EOS] + tiny.encode(item["prompt_text"]) and len(r.ids) == len(r.mask) == len(r.logp) <= 24
        hidden = [i for i, m in enumerate(r.mask) if m == 0]
        assert [r.ids[i] for i in hidden] == observation[: len(hidden)] and len(hidden) in (0, len(observation))
        if r.finish == "length":
            assert r.reward == 0 and not r.success
        else:
            assert r.turns == 2 and hidden
    # the log-probs of both turns are those of the whole episode
    full = t.policy.token_logprobs([r.prompt_ids + r.ids for r in finished], [len(r.prompt_ids) for r in finished])
    for r, lp in zip(finished, full):
        on = torch.tensor(r.mask) > 0
        assert torch.allclose(lp[on], torch.tensor(r.logp)[on], atol=2e-5)


def test_stop_token_is_removed_from_the_turn(tmp_path):
    t = tiny.trainer(Trainer, tmp_path)
    stop = tiny.encode("e")[0]
    t.roller.tasks.stop_ids = (stop,)
    _, rollouts = episodes(t, "agentic", n=400)
    assert any(r.finish == "eos" for r in rollouts) and not any(i == stop for r in rollouts for i in r.ids)


def test_hint_is_scored_with_the_answer_but_ignored_in_agentic_domains(tmp_path):
    t = tiny.trainer(Trainer, tmp_path)
    hint = tiny.encode("ab")
    _, rollouts = episodes(t, "math", hint=hint)
    assert all(r.text.startswith("ab") and r.prompt_ids is None for r in rollouts)
    plain, hinted = (episodes(t, "agentic", hint=h)[1] for h in ([], hint))
    assert plain[0].prompt_ids == hinted[0].prompt_ids


def test_curriculum_does_not_see_the_panel(tmp_path):
    t = tiny.trainer(Trainer, tmp_path)
    episodes(t, "agentic_mt", tag="panel")
    assert t.curriculum.pop() == {}
    item, rollouts = episodes(t, "agentic_mt")
    assert t.curriculum.pop() == {item["meta"]["tier"]: (sum(r.success for r in rollouts), 64)}


def test_reward_signs():
    a, b = RewardSigns(), RewardSigns()
    for i, text in enumerate(["7", "7", r"\infty", r"(-\infty, 3]"]):
        a.add(dict(id=f"m{i}", domain="math"), text, str)
    a.add(dict(id="m0", domain="math"), "7", str)                         # the same prompt again
    b.add(dict(id="c", domain="code"), "import sys\nsys.exit(0)", str)
    b.add(dict(id="d", domain="code"), "print(1)", str)
    assert RewardSigns.merge([a, b]) == dict(math_prompts=4, math_nonfinite=0.25, math_top="7", math_top_share=0.5, code_n=2, code_exit=0.5)
    assert RewardSigns.merge([RewardSigns()])["math_prompts"] == 0


def test_flip_mode_is_its_own_inverse():
    from rl.template import EMPTY_THINK
    on = dict(id="x", prompt_text="<|system|>\nReasoning: on\n<|assistant|>\n", meta=dict(reasoning="on"))
    off = flip_mode(on, 1.0)
    assert off["meta"]["reasoning"] == "off" and "Reasoning: off" in off["prompt_text"] and off["prompt_text"].endswith(EMPTY_THINK)
    assert flip_mode(off, 1.0) == on and flip_mode(on, 0.0) == on
    share = sum(flip_mode(dict(on, id=str(i)), 0.3)["meta"]["reasoning"] == "off" for i in range(4000)) / 4000
    assert 0.27 < share < 0.33


def test_files_and_stop_rule(tmp_path):
    t = workers.run("rl", tmp_path, steps=3, loop_stop_abs=-1.0, loop_stop_steps=1, ent_smooth=1)
    assert t.step == 1 and t.stop["rule"] == "loop_abs"
    assert json.loads((tmp_path / "STOPPED").read_text())["rule"] == "loop_abs"
    assert {"config.json", "rolling.pt", "final.pt", "STOPPED", "logs", "panel"} == set(os.listdir(tmp_path))
    again = workers.run("rl", tmp_path, steps=3)
    assert again.step == 0 and len((tmp_path / "logs" / "train.jsonl").read_text().splitlines()) == 1


def test_panel_records(tmp_path):
    workers.run("rl", tmp_path, steps=2)
    panel, counts = ([json.loads(x) for x in open(tmp_path / "logs" / f"{n}.jsonl")] for n in ("panel", "panel_counts"))
    assert [r["step"] for r in panel] == [0, 2] and all(len(x["counts"]) == len(x["ids"]) == 12 for x in counts[1]["domains"].values())
    weights = torch.load(tmp_path / "panel" / "step_000002.pt", weights_only=True)
    final = torch.load(tmp_path / "final.pt", weights_only=True)
    assert weights["step"] == 2 and all(torch.equal(v, final["model"][k]) for k, v in weights["model"].items())


def test_empty_domain_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="agentic_mt"):
        tiny.trainer(Trainer, tmp_path, agentic_mt_tiers=[9])
