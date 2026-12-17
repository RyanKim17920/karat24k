"""Model configs, parameter names and counts, and loading of weight files."""

import dataclasses
import json
import pathlib
import pickle
import shutil

import pytest
import torch
from safetensors.torch import save_file
from tiny_karat import SMALL, build, gap, tokens

from karat import checkpoint
from karat.config import KaratConfig
from karat.generate import load_model
from karat.model import Karat

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_the_shipped_config_is_the_default():
    assert KaratConfig.from_json(ROOT / "configs" / "model.json") == KaratConfig()


def test_config_round_trip(tmp_path):
    """The model_config.json of a checkpoint holds every field. Here with the values of the stages before the loop."""
    cfg = KaratConfig(loop=False, rope_scale=1.0, ssmax_pos="row")
    (tmp_path / "model_config.json").write_text(json.dumps(dataclasses.asdict(cfg)))
    assert KaratConfig.from_json(tmp_path / "model_config.json") == cfg


def test_bad_fields_are_refused(tmp_path):
    (tmp_path / "c.json").write_text('{"dimension": 768}')
    with pytest.raises(ValueError, match="dimension"):
        KaratConfig.from_json(tmp_path / "c.json")
    with pytest.raises(ValueError, match="value width"):
        KaratConfig(heads=10)
    with pytest.raises(ValueError, match="ssmax_pos"):
        KaratConfig(ssmax_pos="none")


@pytest.mark.parametrize("loop, tensors, parameters", [(True, 736, 247_682_217), (False, 671, 247_440_681)])
def test_size_of_the_release(loop, tensors, parameters):
    with torch.device("meta"):
        model = Karat(KaratConfig(loop=loop))
    assert sum(p.numel() for p in model.parameters()) == parameters
    assert len(model.state_dict()) == tensors
    assert any(name.startswith("loop.") for name in model.state_dict()) == loop


@pytest.fixture
def folder(tmp_path):
    """A model folder without weights, and the model."""
    (tmp_path / "model_config.json").write_text(json.dumps(dataclasses.asdict(KaratConfig(**SMALL))))
    (tmp_path / "tokenizer").mkdir()
    shutil.copy(ROOT / "tokenizer" / "tokenizer.json", tmp_path / "tokenizer")
    return tmp_path, build()


@pytest.mark.parametrize("name", ["model.safetensors", "model.pt", "model_ema.pt"])
def test_load_model_restores_every_tensor(folder, name):
    path, model = folder
    state = {k: v.clone() for k, v in model.state_dict().items()}
    (save_file if name.endswith("safetensors") else torch.save)(state, path / name)
    loaded, tokenizer = load_model(path)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    assert all(torch.equal(t, state[k]) for k, t in loaded.state_dict().items())
    assert gap(loaded(tokens(2, 40)), model(tokens(2, 40))) == 0
    assert tokenizer.token_to_id("<|system|>") == 32755


def test_load_model_names_what_is_missing(folder):
    path, _ = folder
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        load_model(path)


def test_full_states_prefixes_and_bfloat16(tmp_path):
    model, other = build(), build(seed=1)
    weights = checkpoint.weights(model)
    assert {t.dtype for t in weights.values()} == {torch.bfloat16}
    for number, state in enumerate((weights, {"model": weights, "step": 3}, {f"module.{k}": v for k, v in weights.items()},
                                    {f"_orig_mod.{k}": v for k, v in weights.items()})):
        with torch.no_grad():
            other.wte.weight.zero_()
        checkpoint.write(state, str(tmp_path / f"{number}.pt"))
        checkpoint.load_weights(other, tmp_path / f"{number}.pt")
        assert all(t.dtype == torch.float32 and torch.equal(t, weights[k].float()) for k, t in other.state_dict().items())
    assert not list(tmp_path.glob("*.tmp"))


def test_loading_is_strict(tmp_path):
    model = build()
    weights = checkpoint.weights(model)
    for state in ({k: v for k, v in weights.items() if k != "ln_f.bias"}, {**weights, "extra": torch.zeros(1)}):
        torch.save(state, tmp_path / "w.pt")
        with pytest.raises(RuntimeError, match="ln_f.bias|extra"):
            checkpoint.load_weights(model, tmp_path / "w.pt")


class Harmful:
    def __reduce__(self):
        return pathlib.Path.touch, (pathlib.Path("should_not_exist"),)


def test_a_weight_file_cannot_run_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.save({"model": Harmful()}, tmp_path / "w.pt")
    with pytest.raises(pickle.UnpicklingError):
        checkpoint.load_weights(build(), tmp_path / "w.pt")
    assert not (tmp_path / "should_not_exist").exists()
