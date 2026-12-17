"""Load a released model folder and generate text.

Generation keeps a cache, so every new token costs one step. It uses plain PyTorch for Kimi Delta Attention on every device (karat/kda.py),
and needs no GPU kernels.
"""

import contextlib
import functools
import os

import torch

from karat.checkpoint import load_weights
from karat.config import KaratConfig
from karat.model import Karat
from karat.tokenizer import STOP_IDS, load_tokenizer

WEIGHT_FILES = ("model.safetensors", "model.pt", "model_ema.pt")


def load_model(folder, device="cpu", tokenizer=None):
    """(model, tokenizer) from a folder with model_config.json, a weight file and tokenizer.json. Weights are kept in float32.

    tokenizer: path to tokenizer.json or its folder, for checkpoint folders that do not have one.
    """
    folder = os.fspath(folder)
    paths = [os.path.join(folder, name) for name in WEIGHT_FILES]
    weights = next((path for path in paths if os.path.exists(path)), None)
    if weights is None:
        raise FileNotFoundError(f"none of {', '.join(WEIGHT_FILES)} in {folder}")
    cfg = KaratConfig.from_json(os.path.join(folder, "model_config.json"))
    with torch.device("meta"):  # skips the init
        model = Karat(cfg)
    model = model.to_empty(device=device)
    load_weights(model, weights)
    return model.eval().requires_grad_(False), load_tokenizer(tokenizer or folder)


@torch.inference_mode()
def generate(model, prompts, max_new_tokens=512, temperature=0.0, top_p=1.0, stop_ids=STOP_IDS, batch_size=8, loop_k=None, seed=None,
             on_token=None):
    """Continue each prompt. Returns one list of new token ids per prompt, including the stop token when one was generated.

    prompts: lists of token ids. They should start with <|endoftext|>, as in training (karat.tokenizer.encode_prompt).
    temperature: 0 takes the most likely token. top_p: sample from the smallest set of tokens with at least this much probability.
    loop_k: passes over the looped blocks, default 2. 1 is faster and less accurate.
    on_token: called as on_token(prompt index, token id) for every new token.
    """
    if any(len(p) == 0 for p in prompts):
        raise ValueError("empty prompt")
    device = model.wte.weight.device
    rng = torch.Generator(device)
    if seed is None:
        rng.seed()
    else:
        rng.manual_seed(seed)
    stops = set(stop_ids)
    results = [[] for _ in prompts]
    if max_new_tokens < 1:
        return results
    autocast = torch.autocast("cuda", torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # similar lengths together
    for begin in range(0, len(order), batch_size):
        rows = order[begin : begin + batch_size]
        lengths = [len(prompts[i]) for i in rows]
        idx = torch.tensor([list(prompts[i]) + [0] * (lengths[0] - len(prompts[i])) for i in rows], device=device)
        cache, active = model.new_cache(len(rows), lengths[0] + max_new_tokens, loop_k=loop_k), [True] * len(rows)
        with autocast:
            log_p = model.prefill(cache, idx, lengths, [torch.tensor([row]) for row in range(len(rows))])
        advance = _GraphStep(model, cache) if device.type == "cuda" else functools.partial(model.decode_step, cache)
        for step in range(1, max_new_tokens + 1):
            token = _sample(log_p, temperature, top_p, rng)
            for row, t in enumerate(token.tolist()):
                if active[row]:
                    results[rows[row]].append(t)
                    active[row] = t not in stops
                    if on_token is not None:
                        on_token(rows[row], t)
            if not any(active) or step == max_new_tokens:
                break
            with autocast:
                log_p = advance(token, torch.tensor(active, device=device), lengths[0] + step)
    return results


class _GraphStep:
    """model.decode_step as a replayed CUDA graph. A step is thousands of small GPU operations, and launching them from Python takes several
    times longer than running them. A graph has fixed shapes, so one is recorded for every WINDOW tokens of length. Same results.
    """

    WINDOW = 256

    def __init__(self, model, cache):
        self.model, self.cache, self.window, self.calls = model, cache, 0, 0

    def __call__(self, token, live, length):
        self.calls += 1
        if self.calls <= 2:  # the first steps create cache entries, and a recording must not
            return self.model.decode_step(self.cache, token, live, length)
        if length > self.window:
            self.window = min(self.cache.max_len, -(-length // self.WINDOW) * self.WINDOW)
            self.token, self.live = token.clone(), live.clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.log_p = self._step()
        self.token.copy_(token)
        self.live.copy_(live)
        self.graph.replay()
        return self.log_p.clone()

    def _step(self):
        """decode_step that writes the new state into the old tensors, where the next replay reads it."""
        cache = self.cache
        tails, states, length = dict(cache.tails), dict(cache.states), cache.length
        log_p = self.model.decode_step(cache, self.token, self.live, self.window)
        for old, new in ((tails, cache.tails), (states, cache.states)):
            for name in new:
                new[name] = old[name].copy_(new[name])
        cache.length = length.copy_(cache.length)
        return log_p


def _sample(log_p, temperature, top_p, rng):
    if temperature <= 0:
        return log_p.argmax(-1)
    p = torch.softmax(log_p / temperature, -1)
    if top_p < 1:
        ranked, index = p.sort(-1, descending=True)
        ranked = ranked.masked_fill(ranked.cumsum(-1) - ranked >= top_p, 0.0)
        p = torch.zeros_like(p).scatter_(-1, index, ranked)
    return torch.multinomial(p, 1, generator=rng).squeeze(-1)
