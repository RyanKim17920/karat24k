"""Kimi Delta Attention: choice of the implementation, and the PyTorch version against a token-by-token loop."""

import sys
import types
import warnings

import pytest
import torch

from karat import kda


@pytest.fixture
def choose(monkeypatch):
    """choose(setting, capability, missing packages) -> use_gpu_kernel() as decided on such a machine."""
    def run(setting, capability, missing=()):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
        monkeypatch.setattr(kda.importlib.util, "find_spec", lambda name: None if name in missing else object())
        if setting is None:
            monkeypatch.delenv("KARAT_KDA", raising=False)
        else:
            monkeypatch.setenv("KARAT_KDA", setting)
        kda._choose_kernel.cache_clear()
        return kda.use_gpu_kernel()
    yield run
    kda._choose_kernel.cache_clear()


def test_h100_class_gets_the_kernel_without_a_warning(choose):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert choose(None, (9, 0)) and choose("auto", (9, 0))


@pytest.mark.parametrize("capability", [(7, 5), (8, 0), (8, 9), (10, 0), (12, 0)])
def test_other_gpus_fall_back_with_one_warning(choose, capability):
    with pytest.warns(UserWarning, match=f"{capability[0]}.{capability[1]}.*KARAT_KDA=kernel") as caught:
        assert not choose("auto", capability)
        assert not kda.use_gpu_kernel()  # decided once, so no second warning
    assert len(caught) == 1


def test_missing_packages_are_named(choose):
    with pytest.warns(UserWarning, match="triton and tilelang are not installed"):
        assert not choose("auto", (9, 0), ("triton", "tilelang"))


def test_forced_choices(choose):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not choose("torch", (9, 0))
        assert choose("kernel", (8, 9), ("triton", "tilelang"))
    with pytest.raises(ValueError, match="KARAT_KDA"):
        choose("fast", (9, 0))


class OnGpu:
    """Stands for a tensor on a GPU."""
    is_cuda, shape = True, (1, 64, 6, kda.KERNEL_WIDTH)

    def __getitem__(self, _):
        return "output of the kernel"


def test_dispatch_and_errors_of_the_kernel(choose, monkeypatch):
    def broken(*_):
        raise RuntimeError("kernel does not compile")

    choose("auto", (9, 0))
    x = OnGpu()
    monkeypatch.setitem(sys.modules, "karat.kernels", types.SimpleNamespace(chunk_kda=lambda *args: x))
    assert kda.delta_attention(x, x, x, x, x) == "output of the kernel"
    monkeypatch.setitem(sys.modules, "karat.kernels", types.SimpleNamespace(chunk_kda=broken))
    with pytest.raises(RuntimeError, match="does not compile"):  # no silent fallback
        kda.delta_attention(x, x, x, x, x)
    choose("torch", (9, 0))
    monkeypatch.setattr(kda, "delta_attention_reference", lambda *args: ("PyTorch", None))
    assert kda.delta_attention(x, x, x, x, x) == "PyTorch"


def inputs(B=2, T=150, H=2, K=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q, k, v, g = (torch.randn(B, T, H, K, generator=gen, dtype=torch.float32) for _ in range(4))
    return q, k, v, -0.1 * g.abs(), torch.rand(B, T, H, generator=gen)


def token_loop(q, k, v, g, beta):
    """The recurrence of the module docstring, literally."""
    q, k = (x / (x.pow(2).sum(-1, keepdim=True) + kda.L2_EPS).sqrt() for x in (q, k))
    state, outs = torch.zeros(q.shape[0], q.shape[2], q.shape[3], q.shape[3]), []
    for t in range(q.shape[1]):
        state = g[:, t].exp()[..., None] * state
        error = v[:, t] - torch.einsum("bhkv,bhk->bhv", state, k[:, t])
        state = state + beta[:, t, :, None, None] * k[:, t, :, :, None] * error[:, :, None, :]
        outs.append(q.shape[-1] ** -0.5 * torch.einsum("bhkv,bhk->bhv", state, q[:, t]))
    return torch.stack(outs, 1), state


def test_chunks_equal_the_token_loop():
    x = inputs()
    out, state = kda.delta_attention_reference(*x)
    expected, expected_state = token_loop(*x)
    assert torch.allclose(out, expected, atol=2e-5) and torch.allclose(state, expected_state, atol=2e-5)


def test_the_state_continues_a_sequence():
    x = inputs()
    out, state = kda.delta_attention_reference(*x)
    first, middle = kda.delta_attention_reference(*(z[:, :77] for z in x))
    second, end = kda.delta_attention_reference(*(z[:, 77:] for z in x), state=middle)
    assert torch.allclose(torch.cat([first, second], 1), out, atol=2e-5) and torch.allclose(end, state, atol=2e-5)


def test_short_convolution_stays_in_its_document():
    x, taps = torch.randn(1, 10, 3), torch.randn(3, 1, kda.CONV_WIDTH)
    ids = torch.tensor([[0] * 4 + [1] * 6])
    both = kda.causal_conv_silu(x, taps, ids)
    assert torch.allclose(both[:, 4:], kda.causal_conv_silu(x[:, 4:], taps, ids[:, 4:]))
    assert torch.allclose(both[0, 3, 1], torch.nn.functional.silu((x[0, :4, 1] * taps[1, 0]).sum()))
