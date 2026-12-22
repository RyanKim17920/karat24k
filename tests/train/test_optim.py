"""MuonH, the parameter split, the guards and the EMA."""

import copy
import json
import math

import pytest
import torch
from tiny_train import MODEL, ROOT, stage

from karat import checkpoint
from karat.config import KaratConfig
from karat.model import Karat
from karat.optim import Guards, KaratOptimizer, MuonH, orthogonalize, split_parameters


def tiny(loop=True, seed=0):
    torch.manual_seed(seed)
    return Karat(KaratConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in MODEL.items()}, loop=loop))


def fill_gradients(model, seed):
    gen = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator=gen) * 0.01


def test_orthogonalize():
    g = torch.randn(2, 24, 48, generator=torch.Generator().manual_seed(0))
    values = torch.linalg.svdvals(orthogonalize(g).float())
    assert values.min() > 0.6 and values.max() < 1.3    # five steps reach the neighbourhood of 1, not 1
    assert torch.allclose(orthogonalize(g.mT), orthogonalize(g).mT)


def test_muonh_keeps_the_norm_and_descends():
    torch.manual_seed(0)
    target, w = torch.randn(12, 20), torch.nn.Parameter(torch.randn(12, 20))
    target *= w.norm().item() / target.norm()
    opt, radius, losses = MuonH([w], lr=0.05), w.norm().item(), []
    for _ in range(60):
        loss = (w - target).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        assert w.norm().item() == pytest.approx(radius, rel=1e-5)
    assert losses[-1] < 0.1 * losses[0]


def test_muonh_rejects_what_has_no_hyperball():
    for bad in (torch.zeros(3, 4), torch.ones(5)):
        with pytest.raises(ValueError):
            MuonH([torch.nn.Parameter(bad)], lr=0.1)


def test_split_of_the_full_size_model():
    """The tensor counts of the released run: 475 AdamW, 192 MuonH, 3 tables, 65 loop tensors."""
    torch.manual_seed(0)
    split = split_parameters(Karat(KaratConfig(ngram_rows=1024)))
    assert {k: len(v) for k, v in split.items()} == {"muon": 192, "decay": 33, "no_decay": 442, "tables": 3, "loop": 65}


def test_every_parameter_has_one_optimizer():
    model = tiny()
    opt = KaratOptimizer(model, stage("midtrain2_s1")["optimizer"])
    ids = [id(p) for o in opt.optimizers for g in o.param_groups for p in g["params"]]
    assert sorted(ids) == sorted(id(p) for p in model.parameters())


def test_learning_rate_ratios():
    opt = KaratOptimizer(tiny(), stage("midtrain2_s1")["optimizer"])
    opt.set_lr(3e-4)
    assert [o.param_groups[0]["lr"] for o in opt.optimizers] == pytest.approx([3e-4, 5e-4, 3e-4, 3e-3])


def test_optimizer_state_round_trip():
    a = tiny()
    opt_a = KaratOptimizer(a, stage("midtrain2_s1")["optimizer"])
    fill_gradients(a, 1)
    opt_a.step()
    b = tiny(seed=1)
    opt_b = KaratOptimizer(b, stage("midtrain2_s2")["optimizer"])
    b.load_state_dict(a.state_dict())
    opt_b.load_state_dict(copy.deepcopy(opt_a.state_dict()))
    assert opt_b.optimizers[1].param_groups[0]["lr"] == 5e-4    # hyperparameters come from the config, not from the file
    for model, opt in ((a, opt_a), (b, opt_b)):
        fill_gradients(model, 2)
        opt.set_lr(1e-4)
        opt.step()
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_incomplete_optimizer_state_is_rejected():
    opt = KaratOptimizer(tiny(), stage("midtrain2_s1")["optimizer"])
    with pytest.raises(ValueError, match="covers 0"):
        opt.load_state_dict(copy.deepcopy(opt.state_dict()))


def guarded(source, caps=None):
    model = tiny(loop=False)
    return model, Guards(model, {**stage("midtrain1")["guards"], "kda_cap_source": source}, caps)


def move(model, guards, amount):
    guards.before_step()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(amount)
    guards.after_step()


def test_guards_slow_the_named_parameters():
    model, guards = guarded("off")
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    move(model, guards, 0.5)
    slow = 0
    for name, p in model.named_parameters():
        is_slow = "log_decay_rate" in name or "ssmax_scale" in name
        slow += is_slow
        assert torch.allclose(p - before[name], torch.full_like(p, 0.05 if is_slow else 0.5), atol=1e-5), name
    assert slow == 6    # one tensor per block


def test_guards_cap_the_kda_decay():
    model, guards = guarded("off")
    move(model, guards, 1000.0)
    assert all(p.max().item() == pytest.approx(math.log(1024)) for p in guards.log_rates.values())
    model, guards = guarded("bind")
    move(model, guards, 0.0)
    caps = dict(guards.caps)
    assert caps == {n: pytest.approx(p.max().item() + math.log(2)) for n, p in guards.log_rates.items()}
    move(model, guards, 1000.0)
    assert guards.caps == caps    # bound once
    assert all(p.max().item() == pytest.approx(min(caps[n], math.log(1024))) for n, p in guards.log_rates.items())


def test_inherited_caps_are_required_and_checked():
    for caps in (None, {"blocks.0.attn.log_decay_rate": 1.0}):
        with pytest.raises(ValueError):
            guarded("inherit", caps)


def test_shipped_caps_match_the_full_size_model():
    caps = json.loads((ROOT / "configs" / "kda_caps.json").read_text())
    blocks = [i for i in range(24) if i not in KaratConfig().softmax_layers]
    assert list(caps["caps"]) == [f"blocks.{i}.attn.log_decay_rate" for i in blocks]
    assert all(math.log(2) < v < math.log(1024) for v in caps["caps"].values())


def test_ema():
    p = torch.nn.Parameter(torch.ones(3))
    ema = checkpoint.update_ema(None, [p], 0.9)
    assert torch.equal(ema[0], p) and ema[0] is not p
    with torch.no_grad():
        p.fill_(2.0)
    ema = checkpoint.update_ema(ema, [p], 0.9)
    assert torch.allclose(ema[0], torch.full((3,), 1.1))
    with checkpoint.swapped([p], ema):
        assert torch.equal(p, ema[0])
    assert torch.equal(p, torch.full((3,), 2.0))
