"""Cached decoding against the full forward pass, and generate()."""

import pytest
import torch
from tiny_karat import DOC, VOCAB, build, gap, tokens

from karat.generate import _sample, generate

CLOSE = 2e-2  # depth reads are rounded to bfloat16, so other batch shapes give slightly other numbers


@pytest.fixture(scope="module")
def model():
    return build()


@torch.no_grad()
@pytest.mark.parametrize("options", [{}, dict(loop_k=1), dict(rope_scale=1.0, ssmax_pos="row")])
def test_cache_equals_the_full_pass(model, options):
    """Prompts of different length, several rows per prompt, rows that were used before, and idle rows."""
    T, idx = 100, tokens(2, 100, seed=4)
    full = model(idx, **options)
    cache = model.new_cache(4, T, **options)
    model.prefill(cache, tokens(1, 30, seed=9), [30], [torch.arange(4)])  # old content that the next prefill must drop
    prompt = idx[:, :70].clone()
    prompt[1, 41:] = 0
    first = model.prefill(cache, prompt, [70, 41], [torch.tensor([2, 0]), torch.tensor([3])])
    assert gap(first, torch.stack([full[0, 69], full[0, 69], full[1, 40]])) < CLOSE
    source, length, checked = {2: 0, 0: 0, 3: 1}, {2: 70, 0: 70, 3: 41}, 0
    for step in range(40):
        live = torch.tensor([step < 10, False, step % 2 == 0, True])
        token = torch.tensor([int(idx[source[r], min(length[r], T - 1)]) if r in source else 5 for r in range(4)])
        for r in source:
            live[r] &= length[r] < T
            length[r] += int(live[r])
        out = model.decode_step(cache, token, live, max(length.values()))
        for r in source:
            if live[r]:
                assert gap(out[r], full[source[r], length[r] - 1]) < CLOSE
                checked += 1
    assert checked == 10 + 20 + 40
    assert (idx[0, 70:80] == DOC).any() or (idx[1, 41:81] == DOC).any()  # a document started while decoding


def test_cache_size_formula(model):
    cache = model.new_cache(3, 50)
    model.prefill(cache, tokens(1, 20), [20], [torch.arange(3)])
    used = sum(t.nbytes for store in (cache.steps, cache.tails, cache.states) for t in store.values())
    assert used / 3 == pytest.approx(model.cache_row_bytes(50), rel=0.01)


def prompts():
    return [tokens(1, n, seed=n)[0].tolist() for n in (5, 23, 12, 40, 1)]


def test_greedy_generation_is_the_argmax_of_the_full_pass(model):
    new = generate(model, prompts(), max_new_tokens=25, stop_ids=(), batch_size=1)
    for prompt, out in zip(prompts(), new):
        assert len(out) == 25
        log_p = model(torch.tensor([prompt + out[:-1]]))[0, len(prompt) - 1 :]
        chosen = log_p.gather(-1, torch.tensor(out)[:, None])[:, 0]
        assert (log_p.amax(-1) - chosen).max().item() < 2 * CLOSE


def test_batched_equals_single(model):
    single = generate(model, prompts(), max_new_tokens=25, stop_ids=(), batch_size=1)
    assert len({tuple(x) for x in single}) > 1
    assert generate(model, prompts(), max_new_tokens=25, stop_ids=(), batch_size=3) == single
    assert generate(model, prompts(), max_new_tokens=25, stop_ids=(), batch_size=8) == single


def test_stop_tokens_end_a_row(model):
    free = generate(model, prompts(), max_new_tokens=20, stop_ids=())
    stop = free[1][4]
    events = []
    stopped = generate(model, prompts(), max_new_tokens=20, stop_ids=(stop,), on_token=lambda i, t: events.append((i, t)))
    for a, b in zip(free, stopped):
        assert b == (a[: a.index(stop) + 1] if stop in a else a)
    assert [[t for i, t in events if i == row] for row in range(5)] == stopped


def test_limits_and_errors(model):
    assert generate(model, prompts(), max_new_tokens=0) == [[]] * 5
    assert [len(x) for x in generate(model, prompts(), max_new_tokens=1, stop_ids=())] == [1] * 5
    assert generate(model, []) == []
    with pytest.raises(ValueError, match="empty prompt"):
        generate(model, [[DOC], []])


def test_sampling(model):
    def run(**kw):
        return generate(model, prompts(), max_new_tokens=15, stop_ids=(), temperature=1.0, **kw)

    greedy = generate(model, prompts(), max_new_tokens=15, stop_ids=())
    assert run(seed=1) == run(seed=1) != run(seed=2)
    assert run(seed=1, top_p=1e-6) == greedy
    assert all(t != VOCAB - 1 for out in run(seed=3) for t in out)  # the copy token is never drawn


def test_top_p_keeps_the_smallest_sufficient_set():
    log_p = torch.tensor([[0.1, 0.5, 0.3, 0.1]]).log().expand(4000, -1)
    rng = torch.Generator().manual_seed(0)
    drawn = _sample(log_p, 1.0, 0.7, rng).bincount(minlength=4) / 4000
    assert drawn.tolist() == pytest.approx([0, 0.625, 0.375, 0], abs=0.03)
    assert _sample(log_p, 0.5, 1.0, rng).bincount(minlength=4)[1] / 4000 == pytest.approx(0.25 / 0.36, abs=0.03)
