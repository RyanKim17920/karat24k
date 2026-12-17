"""Window orders, batches, staged context and SFT masking."""

import numpy as np
import pytest
import torch
from tiny_train import stage

from karat import data

LENGTH, ROWS, STEPS = 16, 8, 5


@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(0)
    count = LENGTH * ROWS * STEPS + 2
    tokens = np.arange(count, dtype="<u2")    # the token is its own position
    mask = (rng.random(count) < 0.5).astype(np.uint8)
    mask[1:2 * LENGTH + 1] = 0    # no target in the first two windows
    tokens.tofile(tmp_path / "tokens.bin")
    mask.tofile(tmp_path / "mask.bin")
    return tmp_path, tokens, mask


def segment(folder, masked, rank=0, world=1, order=None):
    seg = dict(seq_len=LENGTH, steps=STEPS, file="tokens.bin", global_rope_scale=8.0, ssmax_pos="doc")
    if masked:
        seg["mask_file"] = "mask.bin"
    cfg = dict(tokens_per_step=LENGTH * ROWS, micro_tokens=LENGTH * 2, data=order or dict(order="file"))
    return data.Segment(seg, cfg, folder, rank, world)


def test_document_ids():
    end = data.DOC_END
    assert data.document_ids(torch.tensor([[5, end, 6, end, end, 7], [end, 1, 2, 3, 4, 5]])).tolist() == [[0, 1, 1, 2, 3, 3], [1] * 6]


def test_orders():
    assert data.window_order("file", 0, None, 4, 16, 9).tolist() == [0, 1, 2, 3]
    drawn = data.window_order("permutation", 3, "drawn", 50, 16, 90)
    assert sorted(drawn) == list(range(50))
    whole = data.window_order("permutation", 3, "file", 50, 16, 90)
    assert len(set(whole)) == 50 and max(whole) >= 50
    assert (whole == np.random.default_rng(3 + 16).permutation(90)[:50]).all()
    with pytest.raises(ValueError, match="never repeated"):
        data.window_order("file", 0, None, 10, 16, 9)


def test_every_context_fits_the_step():
    for name in ("pretrain", "midtrain1", "midtrain2_s1", "midtrain2_s2", "sft"):
        cfg = stage(name)
        for seg in cfg["segments"]:
            for world in (1, 2, 4, 8, 16):
                rows, per_rank, micro = data.micro_batches(cfg["tokens_per_step"], cfg["micro_tokens"], seg["seq_len"], world)
                assert rows * seg["seq_len"] == 524288 and per_rank * world == rows and per_rank % micro == 0
                assert micro * seg["seq_len"] <= 32768
    with pytest.raises(ValueError):
        data.micro_batches(524288, 32768, 32768, 32)    # 16 windows cannot feed 32 processes


def test_targets_are_shifted_and_steps_do_not_overlap(files):
    folder, _, _ = files
    seg, seen = segment(folder, False), []
    for step in range(STEPS):
        inputs, targets, count = seg.batch(step)
        assert torch.equal(targets, inputs + 1) and count == LENGTH * ROWS
        seen += inputs[:, 0].tolist()
    assert sorted(seen) == [i * LENGTH for i in range(ROWS * STEPS)]


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("world", [2, 4])
def test_ranks_split_the_batch(files, masked, world):
    folder, _, _ = files
    order = dict(order="permutation", order_seed=1, order_population="file")
    whole = segment(folder, masked, order=order).batch(2)
    parts = [segment(folder, masked, r, world, order).batch(2) for r in range(world)]
    for i in (0, 1):
        assert torch.equal(torch.cat([p[i] for p in parts]), whole[i])
    assert {p[2] for p in parts} == {whole[2]}


def test_sft_mask(files):
    """A position is trained on only if the mask of its target token is 1."""
    folder, _, mask = files
    inputs, targets, count = segment(folder, True).batch(1)
    keep = torch.from_numpy(mask[(inputs + 1).numpy()] == 1)
    assert torch.equal(targets, torch.where(keep, inputs + 1, data.IGNORE))
    assert count == int(keep.sum())


@pytest.mark.parametrize("world", [1, 2, 4])
def test_weights_give_the_mean_over_all_targets(files, world):
    folder, _, _ = files
    loss_of = torch.rand(LENGTH * ROWS * STEPS + 2)
    whole = segment(folder, True).batch(0)[1]
    expected = loss_of[whole[whole != data.IGNORE]].mean()
    total, empty = 0.0, 0
    for rank in range(world):
        seg = segment(folder, True, rank, world)
        _, targets, count = seg.batch(0)
        for i in range(0, seg.per_rank, seg.micro):
            y, weight = data.micro_weight(targets[i:i + seg.micro], count, world)
            total += loss_of[y[y != data.IGNORE]].mean() * weight / world
            empty += weight == 0
    assert total == pytest.approx(expected.item(), rel=1e-6)
    assert empty == 1    # the micro-batch without targets has one dummy target and weight 0


def test_mask_must_match_the_tokens(files):
    folder, _, mask = files
    mask[:-1].tofile(folder / "mask.bin")
    with pytest.raises(ValueError, match="entries"):
        segment(folder, True)
