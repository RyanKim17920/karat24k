"""Learning rates, context segments and the copy-head ramp of the shipped stage configs."""

import pytest
from tiny_train import STAGES, stage, to_toml

from karat import schedule

PEAK = {"pretrain": 3e-3, "midtrain1": 3e-3, "midtrain2_s1": 7.5e-4, "midtrain2_s2": 3e-4, "sft": 1.5e-4}
STEPS = {"pretrain": 73099, "midtrain1": 19133, "midtrain2_s1": 7694, "midtrain2_s2": 2920, "sft": 3382}


def rate(name, step):
    cfg = stage(name)
    return schedule.learning_rate(step, cfg["optimizer"]["adamw_lr"], schedule.total_steps(cfg), cfg["schedule"])


@pytest.mark.parametrize("name", STAGES)
def test_steps_and_peak(name):
    cfg = stage(name)
    assert schedule.total_steps(cfg) == STEPS[name]
    assert cfg["optimizer"]["adamw_lr"] == PEAK[name]
    assert cfg["optimizer"]["muon_lr"] == pytest.approx(PEAK[name] * 5 / 3)


# values printed in the logs of the released run
@pytest.mark.parametrize("name,step,value", [
    ("midtrain2_s1", 0, 7.5000e-4), ("midtrain2_s1", 1, 7.4994e-4), ("midtrain2_s1", 10, 7.4942e-4), ("midtrain2_s1", 100, 7.4415e-4),
    ("midtrain2_s1", 1923, 6.3753e-4), ("midtrain2_s1", 3847, 5.2500e-4), ("midtrain2_s1", 5770, 4.1253e-4),
    ("midtrain2_s1", 7692, 3.0012e-4), ("midtrain2_s1", 7693, 3.0006e-4),
    ("midtrain2_s2", 0, 3.0000e-4), ("midtrain2_s2", 1, 2.9995e-4), ("midtrain2_s2", 100, 2.9486e-4), ("midtrain2_s2", 730, 2.6250e-4),
    ("midtrain2_s2", 1460, 2.2500e-4), ("midtrain2_s2", 2918, 1.5010e-4), ("midtrain2_s2", 2919, 1.5005e-4)])
def test_logged_learning_rates(name, step, value):
    assert f"{rate(name, step):.4e}" == f"{value:.4e}"


def test_pretrain_warmup_then_constant():
    assert rate("pretrain", 0) == pytest.approx(3e-3 / 1845)
    assert rate("pretrain", 1844) == pytest.approx(3e-3)
    assert {rate("pretrain", s) for s in (1845, 40000, 73098)} == {3e-3}


def test_midtrain1_decays_to_a_quarter_on_its_last_step():
    assert rate("midtrain1", 0) == 3e-3
    assert rate("midtrain1", 19132) == pytest.approx(0.75e-3, rel=1e-12)


def test_sft_holds_then_falls():
    assert {rate("sft", s) for s in (0, 1000, 2875)} == {1.5e-4}
    assert rate("sft", 2876) < 1.5e-4
    assert 0 < rate("sft", 3381) == pytest.approx(1.5e-4 / 507)


@pytest.mark.parametrize("name", STAGES[1:])
def test_never_rises_after_pretraining(name):
    rates = [rate(name, s) for s in range(0, STEPS[name], 37)]
    assert all(a >= b for a, b in zip(rates, rates[1:]))


def test_unknown_decay_shape():
    with pytest.raises(ValueError):
        schedule.decay_factor(0.5, "cosine")


def test_copy_ramp():
    ramp = stage("pretrain")["copy_ramp_steps"]
    assert schedule.copy_ramp(0, ramp) == pytest.approx(1 / 1844.64)
    assert schedule.copy_ramp(1843, ramp) < 1.0
    assert schedule.copy_ramp(1844, ramp) == 1.0
    assert all(schedule.copy_ramp(0, stage(name)["copy_ramp_steps"]) == 1.0 for name in STAGES[1:])


def test_context_segments():
    segments = stage("midtrain2_s2")["segments"]
    locate = schedule.SegmentMap(segments)
    found = [(segments[locate(s).segment]["seq_len"], locate(s).local_step) for s in (0, 583, 584, 1604, 1605, 2919)]
    assert found == [(8192, 0), (8192, 583), (16384, 0), (16384, 1020), (32768, 0), (32768, 1314)]
    for step in (-1, 2920):
        with pytest.raises(IndexError):
            locate(step)


@pytest.mark.parametrize("change", [
    lambda c: c.pop("guards"), lambda c: c["segments"][0].update(seq_len=1000), lambda c: c["segments"][0].update(steps=0),
    lambda c: c["segments"][0].update(ssmax_pos="token"), lambda c: c["ema"].update(mode="restart")])
def test_bad_configs_are_rejected(change, tmp_path):
    cfg = stage("pretrain")
    (tmp_path / "ok.toml").write_text(to_toml(cfg))
    assert schedule.load_stage(tmp_path / "ok.toml") == cfg
    change(cfg)
    (tmp_path / "bad.toml").write_text(to_toml(cfg))
    with pytest.raises(ValueError):
        schedule.load_stage(tmp_path / "bad.toml")
