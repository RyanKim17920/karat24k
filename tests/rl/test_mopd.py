import copy

import pytest
import torch

import tiny
from rl.mopd import MOPDTrainer, in_anchor_share
from test_trainer import assert_gradients, one_step, whole_batch_gradient


def checkpoints(folder):
    paths = {}
    for i, name in enumerate(("math", "agentic_code", "joint", "anchor")):
        paths[name] = str(folder / f"{name}.pt")
        torch.save(dict(model=tiny.TinyModel(seed=10 + i).state_dict()), paths[name])
    return paths


def settings(paths):
    """The teacher assignment and the sampling settings of configs/mopd.json."""
    agentic_code = paths["agentic_code"]
    return dict(teachers={"math": paths["math"], "code": agentic_code, "agentic": agentic_code, "agentic_mt": agentic_code, "if": paths["joint"]},
                mopd_anchor=paths["anchor"], mopd_anchor_frac=0.3, mopd_anchor_domains=["math", "code", "agentic", "agentic_mt"],
                filter_zero_var=False, hint=False, replay_frac=0.0, probe_yield0=1.0, oversample_cap=1.0, max_rounds=2, g_min=4, g_max=4)


def test_mopd_step_matches_the_formula(tmp_path):
    paths = checkpoints(tmp_path)
    t = tiny.trainer(MOPDTrainer, tmp_path / "run", groups_per_step=24, mopd_adv_clip=2.0, **settings(paths))
    before, rows, rec = one_step(t)
    assert rec["groups"] == 24 and len(rows) == rec["rollouts"] == 96     # every prompt is a group of 4
    models = {}
    for path in paths.values():
        models[path] = tiny.TinyModel()
        models[path].load_state_dict(torch.load(path)["model"])
    used, kl = set(), []

    def coefficient(r, logp):
        anchored = r.domain != "if" and in_anchor_share(r.prompt_ids, 0.3)
        path = paths["anchor"] if anchored else t.cfg.teachers[r.domain]
        used.add(path)
        seq = torch.tensor([r.prompt_ids + r.ids])
        teacher = models[path].token_logprobs(seq[:, :-1], seq[:, 1:])[0, len(r.prompt_ids) - 1:].detach()
        kl.append(float(((logp - teacher) * torch.tensor(r.mask)).sum()))
        return (teacher - logp).clamp(-2.0, 2.0)

    ntok = sum(sum(r.mask) for r in rows)
    grads, loss = whole_batch_gradient(before, rows, coefficient, ntok)
    assert used == set(paths.values())
    assert rec["ntok"] == ntok and rec["loss"] == pytest.approx(loss, rel=1e-4) and rec["mopd_kl"] == pytest.approx(sum(kl) / ntok, rel=1e-4)
    assert 0 < rec["mopd_clip_frac"] < 1
    assert_gradients(t, grads)


def test_no_gradient_toward_itself(tmp_path):
    paths = checkpoints(tmp_path)
    torch.save(dict(model=tiny.TinyModel(seed=0).state_dict()), paths["math"])
    t = tiny.trainer(MOPDTrainer, tmp_path / "run", **dict(settings(paths), mopd_anchor_frac=0.0, domains=["math"]))
    rec = t.train_step()
    assert rec["mopd_kl"] == pytest.approx(0, abs=1e-6) and rec["grad_norm"] < 1e-5


def test_teachers_do_not_change(tmp_path):
    paths = checkpoints(tmp_path)
    t = tiny.trainer(MOPDTrainer, tmp_path / "run", **settings(paths))
    before = copy.deepcopy(t.teacher_weights)
    for _ in range(3):
        t.train_step()
        t.step += 1
    assert set(before) == set(paths.values())
    for path, state in before.items():
        assert all(torch.equal(v, t.teacher_weights[path][k]) for k, v in state.items())
    assert not any(p.requires_grad for p in t.teacher.model.parameters())


def test_anchor_share():
    assert 0.28 < sum(in_anchor_share([i, 5, 9], 0.3) for i in range(5000)) / 5000 < 0.32
    assert not in_anchor_share([1, 2], 0.0)


def test_every_domain_needs_a_teacher(tmp_path):
    paths = checkpoints(tmp_path)
    with pytest.raises(ValueError, match="agentic"):
        tiny.trainer(MOPDTrainer, tmp_path / "run", **dict(settings(paths), teachers={"math": paths["math"]}))


def test_checkpoint_of_another_architecture_is_refused(tmp_path):
    paths = checkpoints(tmp_path)
    torch.save(dict(model=tiny.TinyModel(dim=12).state_dict()), paths["anchor"])
    with pytest.raises(RuntimeError):
        tiny.trainer(MOPDTrainer, tmp_path / "run", **settings(paths))
