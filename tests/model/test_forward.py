"""The full forward pass: output distribution, loop, documents, and the loss functions."""

import pytest
import torch
from tiny_karat import DOC, VOCAB, build, gap, tokens

from karat import copy_head


@pytest.fixture(scope="module")
def model():
    return build()


def test_output_is_a_distribution_without_the_copy_token(model):
    log_p = model(tokens(3, 70))
    assert log_p.shape == (3, 70, VOCAB) and log_p.dtype == torch.float32
    assert torch.allclose(log_p.exp().sum(-1), torch.ones(3, 70), atol=1e-5)
    assert torch.isneginf(log_p[..., VOCAB - 1]).all() and torch.isfinite(log_p[..., :-1]).all()


def test_single_token_input(model):
    assert model(torch.tensor([[DOC]])).shape == (1, 1, VOCAB)


def test_causality(model):
    idx = tokens(2, 150)
    changed = idx.clone()
    changed[:, 90:] = torch.randint(0, 12, (2, 60))
    a, b = model(idx), model(changed)
    assert gap(a[:, :90], b[:, :90]) < 1e-5 and gap(a[:, 90:], b[:, 90:]) > 0.01


def test_rows_do_not_see_each_other(model):
    idx = tokens(3, 80)
    assert max(gap(model(idx)[i : i + 1], model(idx[i : i + 1])) for i in range(3)) < 1e-2


def test_documents_do_not_see_each_other(model):
    """The second document gives the same output alone and behind another one. SSMax counts from the document start."""
    first, second = tokens(1, 75, seed=1, documents=0), tokens(1, 60, seed=2, documents=0)
    joined = model(torch.cat([first, second], 1))
    assert gap(joined[:, 75:], model(second)) < 2e-2
    merged = model(torch.cat([first, second], 1), doc_ids=torch.ones(1, 135, dtype=torch.int32))
    assert gap(merged[:, 75:], model(second)) > 0.1


def test_loop_passes(model):
    idx = tokens(2, 50)
    one, two, default = model(idx, loop_k=1), model(idx, loop_k=2), model(idx)
    assert gap(two, default) == 0 and gap(one, two) > 0.01
    plain = build(loop=False)
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("loop.")})
    assert gap(plain(idx), one) == 0
    with pytest.raises(ValueError, match="loop_k"):
        plain(idx, loop_k=2)
    with pytest.raises(ValueError, match="loop_k"):
        model(idx, loop_k=0)


def test_a_closed_loop_gate_keeps_the_first_pass():
    model, idx = build(), tokens(1, 40)
    model.loop.gate.zero_()
    assert gap(model(idx, loop_k=2), model(idx, loop_k=1)) < 1e-5


def test_options_default_to_the_config(model):
    idx = tokens(1, 60)
    assert gap(model(idx), model(idx, rope_scale=32.0, ssmax_pos="doc")) == 0
    assert gap(model(idx), model(idx, rope_scale=1.0)) > 1e-4
    assert gap(model(idx), model(idx, ssmax_pos="row")) > 1e-4


def test_token_logprobs_entropy_and_loss(model, monkeypatch):
    idx = tokens(2, 71)
    x, y = idx[:, :-1], idx[:, 1:].clone()
    log_p = model(x)
    expected = log_p.gather(-1, y[..., None]).squeeze(-1)
    entropy = -(log_p[..., :-1].exp() * log_p[..., :-1]).sum(-1)
    for block in (copy_head.BLOCK_ELEMENTS, 1000):  # one block of rows, then many
        monkeypatch.setattr(copy_head, "BLOCK_ELEMENTS", block)
        got, got_entropy = model.token_logprobs(x, y, entropy=True)
        assert torch.allclose(got, expected, atol=1e-5) and torch.allclose(got_entropy, entropy, atol=1e-5)
    y[:, ::3] = -100
    keep = y != -100
    got = model.token_logprobs(x, y)
    assert (got[~keep] == 0).all() and torch.allclose(got[keep], expected[keep], atol=1e-5)
    assert model.loss(x, y).item() == pytest.approx(-expected[keep].mean().item(), abs=1e-5)
    assert model.loss(x, torch.full_like(y, -100)).item() == 0


def test_copy_head_against_the_formula():
    """p = (1 - lambda) p_LM + lambda p_pointer, position by position, with a ramp."""
    model, idx, ramp = build(), tokens(1, 40, seed=5), 0.3
    model.copy_match_bonus.copy_(torch.tensor([0.5, 1.0, 2.0]))
    idx[0, 25:33] = idx[0, 5:13]  # a repeated phrase, so that matches of order 3 occur
    targets = idx.roll(-1, 1)
    h, docs = model.hidden(idx)
    logits = (h @ model.wte.weight.T)[0]
    q = torch.nn.functional.rms_norm(model.copy_query(h), (8,), eps=1e-6)[0] * model.copy_query_gain
    k = torch.nn.functional.rms_norm(model.copy_key(h), (8,), eps=1e-6)[0]
    sink, text, ids = model.copy_sink_key, idx[0].tolist(), docs.ids[0].tolist()
    expected = []
    for t in range(len(text)):
        p_all = logits[t].softmax(-1)
        c, p_lm = p_all[-1] * ramp, p_all / (1 - p_all[-1])
        weights = {}
        for j in range(t):
            if ids[j] == ids[t]:
                order = 0
                while order < 3 and j - 1 - order >= 0 and text[j - 1 - order] == text[t - order]:
                    order += 1
                score = q[t].to(torch.bfloat16).float() @ k[j].to(torch.bfloat16).float() / 8**0.5
                weights[j] = (score + model.copy_match_bonus[:order].sum()).exp()
        total = sum(weights.values()) + ramp * (q[t] @ sink / 8**0.5).exp()
        y = targets[0, t]
        copied = sum((w for j, w in weights.items() if text[j] == y), torch.tensor(0.0)) / total
        lam = c * sum(weights.values()) / total
        expected.append(((1 - lam) * p_lm[y] + c * copied).log())
    assert torch.allclose(model.token_logprobs(idx, targets, copy_ramp=ramp)[0], torch.stack(expected), atol=1e-4)


def test_every_parameter_gets_a_gradient():
    model, idx = build().requires_grad_(True), tokens(2, 80)
    model.loss(idx[:, :-1], idx[:, 1:]).backward()
    without = [name for name, p in model.named_parameters() if p.grad is None or not p.grad.isfinite().all() or not p.grad.any()]
    assert not without


def test_gradient_matches_a_finite_difference():
    model, idx = build().requires_grad_(True), tokens(1, 60)
    args = idx[:, :-1], idx[:, 1:]
    model.loss(*args).backward()
    for p in (model.copy_match_bonus, model.loop.gate, model.ngram_table_0):
        step = p.grad / p.grad.norm() * 0.02
        with torch.no_grad():
            p.add_(step)
            up = model.loss(*args)
            p.sub_(2 * step)
            down = model.loss(*args)
            p.add_(step)
        assert (up - down).item() == pytest.approx(2 * 0.02 * p.grad.norm().item(), rel=0.1, abs=1e-5)
