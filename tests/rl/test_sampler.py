import json

import pytest
import torch

import tiny
from karat.config import KaratConfig
from karat.model import Karat
from rl.sampler import check_cached_decoding, load_policy, sample, token_logprobs

REAL_MODEL = dict(dim=32, mlp_widths=[48, 40, 48, 40, 48, 40], softmax_layers=[2, 4], heads=2, head_dim=16, rope_dims=8, kda_heads=1,
                  kda_head_dim=32, value_embed_dim=8, value_embed_layers=[1, 2, 4], ngram_heads=2, ngram_head_dim=4, ngram_rows=512,
                  ngram_decoder_dim=16, copy_dim=8, read_rank=4, read_groups=2, read_chunks=[[1, 2], [3, 6]], loop_first=2, loop_last=3)


def random_seqs(n, seed=0, eos_every=9):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        length = int(torch.randint(12, 200, (1,), generator=g))
        s = torch.randint(1, tiny.VOCAB, (length,), generator=g)
        s[torch.rand(length, generator=g) < 1 / eos_every] = tiny.EOS          # several documents per sequence
        out.append([tiny.EOS] + s.tolist())
    return out


def test_cached_decoding_equals_full_forward():
    policy, seqs = tiny.policy(), random_seqs(12)
    assert check_cached_decoding(policy, seqs, [1 + 7 * i % 11 for i in range(12)]) < 2e-5


@pytest.mark.parametrize("rows", [1, 3, 64])
def test_samples_have_the_logprobs_of_the_full_forward(rows):
    policy = tiny.policy()
    prompts = [[0] + tiny.encode(t) for t in ("abc", "a longer prompt 123:", "q", "never used")]
    n, max_new = [5, 4, 6, 0], [40, 7, 25, 3]
    out = sample(policy, prompts, n, max_new, seed=3, stop_ids=[tiny.encode("e")[0]], rows=rows)
    assert [len(x) for x in out] == n
    flat = [(p, s, m) for p, ss, m in zip(prompts, out, max_new) for s in ss]
    full = token_logprobs(policy, [p + s["ids"] for p, s, _ in flat], [len(p) for p, _, _ in flat])
    for (_, s, m), lp in zip(flat, full):
        assert torch.allclose(torch.tensor(s["logp"]), lp, atol=2e-5)
        ends = [t in (tiny.EOS, tiny.encode("e")[0]) for t in s["ids"]]
        assert not any(ends[:-1])
        if s["finish"] == "length":
            assert len(s["ids"]) == m and not ends[-1]
        else:
            assert ends[-1] and (s["finish"] == "eos") == (s["ids"][-1] == tiny.EOS)


def test_same_seed_same_samples():
    policy, prompts = tiny.policy(), [[0] + tiny.encode("abc")]
    a, b, c = (sample(policy, prompts, [8], [20], seed=s) for s in (1, 1, 2))
    assert a == b != c


def test_small_cache_budget_limits_the_rows():
    policy, prompts = tiny.policy(), [[0] + tiny.encode("abc")] * 3
    out = sample(policy, prompts, [4, 4, 4], [20] * 3, seed=1, cache_gb=1e-9)
    assert all(s is not None for ss in out for s in ss)


def test_sampling_frequencies_follow_the_distribution():
    policy, prompt = tiny.policy(), [0] + tiny.encode("ab")
    first = [s["ids"][0] for s in sample(policy, [prompt], [20000], [1], seed=0, rows=20000)[0]]
    freq = torch.bincount(torch.tensor(first), minlength=tiny.VOCAB) / len(first)
    p = policy.model._full(torch.tensor([prompt]))[0][0, -1].exp()
    assert (freq - p).abs().max() < 0.015


def test_greedy_decoding():
    policy, prompt = tiny.policy(), [0] + tiny.encode("ab")
    ids = sample(policy, [prompt], [1], [6], seed=0, temperature=0.0)[0][0]["ids"]
    for t in range(len(ids)):
        assert policy.model._full(torch.tensor([prompt + ids[:t]]))[0][0, -1].argmax() == ids[t]


def test_logprobs_do_not_depend_on_the_batch_and_have_gradients():
    policy, seqs = tiny.policy(), random_seqs(6, seed=1)
    lens = [3] * 6
    lps, ents = token_logprobs(policy, seqs, lens, grad=True, entropy=True)
    for s, lp, e in zip(seqs, lps, ents):
        alone = token_logprobs(policy, [s], [3])[0]
        assert torch.allclose(alone, lp, atol=1e-5) and len(lp) == len(e) == len(s) - 3 and (e > 0).all()
    sum(lp.sum() for lp in lps).backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.model.parameters() if p.grad is not None)
    with pytest.raises(ValueError):
        token_logprobs(policy, [[0, 1]], [2])


def real_policy(folder):
    """The shipped model class at a small size, loaded like a checkpoint of a run. All weights are non-zero, so every module takes part."""
    (folder / "model.json").write_text(json.dumps(REAL_MODEL))
    torch.manual_seed(0)
    model = Karat(KaratConfig.from_json(folder / "model.json"))
    with torch.no_grad():
        for p in model.parameters():
            if not p.any():
                p.normal_(0, 0.05)
    torch.save(dict(model=model.state_dict(), step=0), folder / "weights.pt")
    return load_policy(folder / "weights.pt", folder / "model.json", "cpu")


def real_seqs(eos, lengths):
    g = torch.Generator().manual_seed(0)
    out = [[eos] + torch.randint(100, 130, (n - 1,), generator=g).tolist() for n in lengths]
    out[0][len(out[0]) // 2] = eos                                             # two documents
    return out


def test_real_model_cached_decoding(tmp_path):
    # The model rounds intermediate values to bfloat16, so cached and full log-probs differ by more than float32 rounding.
    policy = real_policy(tmp_path)
    assert policy.decode(policy.encode("<|user|>\nhi\n")) == "<|user|>\nhi\n"
    # The prompts are padded to 256 tokens, more than any sequence holds.
    assert check_cached_decoding(policy, real_seqs(policy.eos, [150, 40, 145, 9]), [135, 10, 140, 1]) < 1e-3


def test_real_model_samples_have_the_logprobs_of_the_full_forward(tmp_path):
    policy = real_policy(tmp_path)
    prompts = real_seqs(policy.eos, [140, 12, 5])
    out = sample(policy, prompts, [2, 3, 1], [4, 12, 8], seed=0, rows=2)
    flat = [(p, s) for p, ss in zip(prompts, out) for s in ss]
    for (_, s), lp in zip(flat, token_logprobs(policy, [p + s["ids"] for p, s in flat], [len(p) for p, _ in flat])):
        assert torch.allclose(torch.tensor(s["logp"]), lp, atol=1e-3)
