"""What fails without an error: released optimizer states and EMA lists are indexed by parameter position, and three settings select parameters
by name. A wrong order loads the state of another tensor. A name that selects nothing trains the tables in RL or turns the slow rate off.

The positions below belong to the released training checkpoints. Never adapt them to the code.
"""

import json
import pathlib
import re
import tomllib

import pytest
import torch

from karat.config import KaratConfig
from karat.model import Karat
from karat.optim import Guards, split_parameters
from rl.config import RLConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
STAGES = ("pretrain", "midtrain1", "midtrain2_s1", "midtrain2_s2", "sft")
RL_RUNS = sorted(path.name for path in (ROOT / "configs").glob("*.json") if path.name not in ("model.json", "kda_caps.json"))

BEFORE_THE_BLOCKS = """
    ngram_table_0 ngram_table_1 ngram_bigram_proj ngram_trigram_mlp_gate ngram_trigram_mlp_up ngram_trigram_mlp_down ngram_trigram_proj
    ngram_bigram_mlp_gate ngram_bigram_mlp_up ngram_bigram_mlp_down ngram_inject_scale ngram_inject_query_gain ngram_inject_key_gain
    ngram_inject_key_proj ngram_inject_conv ngram_inject_conv_gain value_embed_table value_embed_gate copy_query_gain copy_sink_key
    copy_match_bonus value_embed_proj wte.weight""".split()
KDA = """
    short_conv log_decay_rate decay_bias output_norm_gain qkv.weight decay_down.weight decay_up.weight write_strength.weight
    output_gate_down.weight output_gate_up.weight output_gate_up.bias proj.weight""".split()
SOFTMAX = "ssmax_scale query_norm_gain key_norm_gain qkv.weight proj.weight output_gate.weight".split()
DEPTH_READS = (("reader_proj", 25), ("query_mlp_heads", 49), ("value_heads", 24), ("key_heads", 24))

NGRAM_TABLES = [0, 1]
VALUE_TABLE = [16]
KDA_RATES = [26, 44, 62, 80, 110, 128, 158, 176, 206, 224, 254, 272, 302, 320, 350, 368, 386, 404]
SSMAX_SCALES = [97, 145, 193, 241, 289, 337]


def expected_order(loop):
    names = list(BEFORE_THE_BLOCKS)
    for i in range(24):
        attn = SOFTMAX if i in (4, 7, 10, 13, 16, 19) else KDA
        inner = ["ln1.weight", "ln1.bias", *(f"attn.{name}" for name in attn), "ln2.weight", "ln2.bias", "fc.weight", "fc2.weight"]
        names += [f"blocks.{i}.{name}" for name in inner]
    names += ["ln_f.weight", "ln_f.bias", *(f"depth_reads.chunk_weights.{k}" for k in range(3))]
    names += [f"depth_reads.{kind}.{n}.{part}" for kind, count in DEPTH_READS for n in range(count) for part in ("weight", "bias")]
    names += ["copy_query.weight", "copy_key.weight"]
    if loop:
        names += ["loop.gate", *(f"loop.read_heads.{n}.{reader}.{part}" for n in range(8) for reader in range(4) for part in ("weight", "bias"))]
    return names


@pytest.fixture(scope="module", params=[False, True], ids=["before the loop", "with the loop"])
def model(request):
    torch.manual_seed(0)
    return Karat(KaratConfig(loop=request.param, ngram_rows=1024))


def positions(model, chosen):
    index = {id(p): i for i, p in enumerate(model.parameters())}
    return [index[id(p)] for p in chosen]


def test_parameter_order(model):
    names = [name for name, _ in model.named_parameters()]
    assert names == expected_order(model.cfg.loop)
    assert len(names) == (735 if model.cfg.loop else 670)
    assert [name for name in model.state_dict() if name not in names] == ["ngram_sign"]


def test_the_table_optimizer_has_the_ngram_tables_and_the_value_table(model):
    split = split_parameters(model)
    assert positions(model, [p for _, p in split["tables"]]) == NGRAM_TABLES + VALUE_TABLE
    assert positions(model, [p for _, p in split["loop"]]) == (list(range(670, 735)) if model.cfg.loop else [])


@pytest.mark.parametrize("name", STAGES)
def test_slow_parameters_of_every_stage(model, name):
    guards = tomllib.loads((ROOT / "configs" / f"{name}.toml").read_text())["guards"]
    guards = Guards(model, {**guards, "kda_cap_source": "off"})
    assert positions(model, guards.slow) == sorted(KDA_RATES + SSMAX_SCALES)
    assert positions(model, guards.log_rates.values()) == KDA_RATES


def test_a_slow_parameter_that_does_not_exist_is_an_error(model):
    guards = tomllib.loads((ROOT / "configs" / "sft.toml").read_text())["guards"]
    with pytest.raises(ValueError, match="no_such_name"):
        Guards(model, {**guards, "kda_cap_source": "off", "slow_params": ["log_decay_rate", "no_such_name"]})


@pytest.mark.parametrize("run", ["defaults", *RL_RUNS])
def test_rl_freezes_the_ngram_tables_but_not_the_value_table(model, run):
    pattern = RLConfig().freeze_regex if run == "defaults" else json.loads((ROOT / "configs" / run).read_text())["freeze_regex"]
    assert positions(model, [p for name, p in model.named_parameters() if re.search(pattern, name)]) == NGRAM_TABLES
