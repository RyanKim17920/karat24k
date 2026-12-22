"""Karat-24K: 24 pre-norm blocks over one residual stream, 248M parameters.

A block takes separate depth reads for its query, key, value and MLP inputs (karat/depth_reads.py). Its token mixer is Kimi Delta Attention
(karat/kda.py), or softmax attention in six of the blocks (karat/attention.py). Hashed n-gram embeddings enter before block 1
(karat/ngram.py). Blocks 10 to 17 can run a second time with shared weights. A copy head forms the output distribution (karat/copy_head.py).

Do not change the order in which parameters are registered: optimizer states and EMA lists in the training checkpoints are indexed by it.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from karat import copy_head, ngram
from karat.attention import Documents, SoftmaxAttention, rope_tables
from karat.cache import Cache
from karat.depth_reads import DepthReads, LoopReads
from karat.kda import CONV_WIDTH, KimiDeltaAttention


class Block(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.softmax = index in cfg.softmax_layers
        self.ln1 = nn.LayerNorm(cfg.dim)
        self.attn = (SoftmaxAttention if self.softmax else KimiDeltaAttention)(cfg)
        self.ln2 = nn.LayerNorm(cfg.dim)
        self.fc = nn.Linear(cfg.dim, cfg.mlp_widths[index], bias=False)
        self.fc2 = nn.Linear(cfg.mlp_widths[index], cfg.dim, bias=False)

    def forward(self, x, reads, docs, rope, value_embed, cache, name):
        read_q, read_k, read_v, read_mlp = reads
        inputs = [self.ln1(x + read) for read in (read_q, read_k, read_v)]
        rope = (rope,) if self.softmax else ()
        x = x + self.attn(*inputs, docs, *rope, value_embed=value_embed, cache=cache, name=name)
        return x + self.fc2(F.gelu(self.fc(self.ln2(x + read_mlp))))


class Karat(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        ngram.add_parameters(self, cfg)
        ngram.add_value_embedding(self, cfg)
        copy_head.add_parameters(self, cfg)
        ngram.add_value_projection(self, cfg)
        self.wte = nn.Embedding(cfg.vocab_size, cfg.dim)  # also the output matrix
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.dim)
        self.depth_reads = DepthReads(cfg)
        copy_head.add_projections(self, cfg)
        if cfg.loop:
            self.loop = LoopReads(cfg)
        if not self.wte.weight.is_meta:
            self.reset_parameters(torch.initial_seed())

    @torch.no_grad()
    def reset_parameters(self, seed):
        """The init distributions of the released run. The draws differ, so a run from scratch does not start from the same weights."""
        gen = torch.Generator().manual_seed(seed)

        def normal_(p, std=0.02):
            p.copy_(torch.empty(p.shape).normal_(0.0, std, generator=gen))

        normal_(self.wte.weight)
        for block in self.blocks:
            for norm in (block.ln1, block.ln2):
                norm.reset_parameters()
            block.attn.reset_parameters(self.cfg.n_layers, gen)
            normal_(block.fc.weight)
            normal_(block.fc2.weight, 0.02 / math.sqrt(2 * self.cfg.n_layers))
        self.ln_f.reset_parameters()
        self.depth_reads.reset_parameters(gen)
        ngram.reset_parameters(self, self.cfg, seed)
        copy_head.reset_parameters(self, gen)
        if self.cfg.loop:
            self.loop.reset_parameters()

    def forward(self, idx, doc_ids=None, rope_scale=None, ssmax_pos=None, loop_k=None):
        """Log-probabilities of the next token, [B, T, vocab_size]. Arguments as in `hidden`."""
        h, docs = self.hidden(idx, doc_ids, rope_scale, ssmax_pos, loop_k)
        return copy_head.log_probs(self, self.cfg, h, idx, docs)

    def token_logprobs(self, idx, targets, doc_ids=None, entropy=False, rope_scale=None, ssmax_pos=None, loop_k=None, copy_ramp=1.0):
        """Differentiable log p(targets), [B, T], 0 where the target is -100. With entropy=True: (that, entropy [B, T] in nats)."""
        h, docs = self.hidden(idx, doc_ids, rope_scale, ssmax_pos, loop_k)
        return copy_head.token_logprobs(self, self.cfg, h, idx, targets, docs, copy_ramp, entropy)

    def loss(self, idx, targets, **kwargs):
        """Mean negative log-likelihood over the targets that are not -100. Arguments as in `token_logprobs`."""
        return -self.token_logprobs(idx, targets, **kwargs).sum() / (targets != copy_head.IGNORE).sum().clamp_min(1)

    def new_cache(self, rows, max_len, rope_scale=None, ssmax_pos=None, loop_k=None):
        """Decoding state of `rows` independent sequences of up to max_len tokens. Call under no_grad or inference_mode."""
        options = {"rope_scale": rope_scale, "ssmax_pos": ssmax_pos, "loop_k": loop_k}
        return Cache(rows, max_len, self.wte.weight.device, options)

    def cache_row_bytes(self, max_len):
        """Size of one cache row. Counts bfloat16 attention keys and values on a GPU (as under autocast) and float32 on the CPU."""
        cfg = self.cfg
        element = 2 if self.wte.weight.is_cuda else 4
        blocks = list(range(cfg.n_layers)) + (list(range(cfg.loop_first, cfg.loop_last + 1)) if cfg.loop else [])
        n_softmax = sum(i in cfg.softmax_layers for i in blocks)
        width = cfg.heads * cfg.head_dim
        per_token = n_softmax * 2 * width * element + 2 * cfg.copy_dim + 8 + 4  # and the copy head's keys, tokens and document ids
        state = 4 * cfg.kda_heads * cfg.kda_head_dim**2 + (CONV_WIDTH - 1) * (3 * width * element + 4)
        return max_len * per_token + (len(blocks) - n_softmax) * state + ngram.cache_bytes(cfg)

    def prefill(self, cache, idx, lengths, rows):
        """Start new sequences in a cache and drop what their rows held before.

        idx: [U, T] prompts padded on the right, lengths: their U lengths, rows: U tensors of cache rows that receive a copy of the prompt.
        Returns the log-probabilities after each prompt, one line per entry of torch.cat(rows).
        """
        U, T = idx.shape
        lengths = torch.as_tensor(lengths, device=idx.device)
        prompts = Cache(U, T, idx.device, cache.options)
        log_p = self._cached_step(prompts, idx, torch.arange(T, device=idx.device) < lengths[:, None], T)
        source = torch.repeat_interleave(torch.arange(U, device=idx.device), torch.tensor([len(r) for r in rows], device=idx.device))
        cache.copy_rows(prompts, source, torch.cat(list(rows)).to(idx.device))
        return log_p[source]

    def decode_step(self, cache, tokens, live, window=None):
        """Append tokens [R] to the rows where live [R] is True. Returns the log-probabilities of the next token, [R, vocab_size].

        Other rows keep their state, and their output is meaningless. window: an upper bound of the live rows' lengths after this step.
        """
        return self._cached_step(cache, tokens[:, None], live[:, None], cache.max_len if window is None else window)

    def _cached_step(self, cache, idx, valid, window):
        cache.begin(valid, window)
        new_documents = torch.cumsum((idx == self.cfg.doc_end_id) & valid, 1, dtype=torch.int32)
        doc_ids = cache.tails.get("documents.ids", 0) + new_documents
        h, docs = self.hidden(idx, doc_ids, **cache.options, cache=cache)
        last = (cache.count - 1).clamp_min(0)[:, None]
        log_p = copy_head.log_probs(self, self.cfg, h, idx, docs, cache, last)[:, 0]
        cache.end()
        return log_p

    def hidden(self, idx, doc_ids=None, rope_scale=None, ssmax_pos=None, loop_k=None, cache=None):
        """Final hidden states [B, T, D] and the document layout.

        doc_ids: [B, T], default: every <|endoftext|> in idx opens a new document. No layer looks across documents.
        rope_scale, ssmax_pos: default to the config.
        loop_k: number of passes over the looped blocks, default 2 (1 for a model without the loop). More than 2 was never trained.
        """
        cfg = self.cfg
        loop_k = (2 if cfg.loop else 1) if loop_k is None else loop_k
        if loop_k < 1 or (loop_k > 1 and not cfg.loop):
            raise ValueError(f"loop_k = {loop_k} is not possible for this model")
        if doc_ids is None:
            doc_ids = torch.cumsum((idx == cfg.doc_end_id).to(torch.int32), 1, dtype=torch.int32)
        docs = Documents(doc_ids, ssmax_pos or cfg.ssmax_pos, cache)
        rope = rope_tables(docs.row, cfg, cfg.rope_scale if rope_scale is None else rope_scale)
        values = ngram.value_embedding(self, idx)
        context = (docs, rope, values, cache)

        x = self.wte(idx)
        pairs = ngram.lookup(self, cfg, idx, docs, cache)
        state = self.depth_reads.start(x)
        looped = range(cfg.loop_first, cfg.loop_last + 1)
        outputs = []
        for i in range(cfg.n_layers):
            if i == cfg.ngram_block:
                x = ngram.inject(self, cfg, x, pairs, docs, cache)
            if i == cfg.loop_first:
                before_loop = state.copy()
            x = self._run_block(i, x, state, context, "pass1")
            self.depth_reads.push(x, state)
            if i in looped:
                outputs.append(x)
            if i == cfg.loop_last and loop_k > 1:
                first_pass = list(state.entries)
                for k in range(2, loop_k + 1):
                    args = (outputs[-1], before_loop, first_pass, context, f"pass{k}")
                    again = checkpoint(self._loop_pass, *args, use_reentrant=False) if torch.is_grad_enabled() else self._loop_pass(*args)
                    gate = self.loop.gate[0].to(x.dtype)
                    outputs = [old + gate * (new - old) for old, new in zip(outputs, again)]
                state = before_loop.copy()  # later blocks read the mixed outputs instead of the first pass
                for x in outputs:
                    self.depth_reads.push(x, state)
        x = x + self.depth_reads.final_read(x, state)
        return self.ln_f(x), docs

    def _run_block(self, i, x, state, context, pass_name, loop_heads=None, first_pass=None):
        docs, rope, values, cache = context
        reads = self.depth_reads.block_reads(i, x, state, loop_heads, first_pass)
        value_embed = None
        if i in self.cfg.value_embed_layers:
            value_embed = values, self.value_embed_gate[self.cfg.value_embed_layers.index(i)]
        return self.blocks[i](x, reads, docs, rope, value_embed, cache, f"{pass_name}.block{i}")

    def _loop_pass(self, x, before_loop, first_pass, context, pass_name):
        """Run the looped blocks once more from the state before the loop. Returns the output of every block."""
        state, outputs = before_loop.copy(), []
        for n, i in enumerate(range(self.cfg.loop_first, self.cfg.loop_last + 1)):
            x = self._run_block(i, x, state, context, pass_name, self.loop.read_heads[n], first_pass)
            self.depth_reads.push(x, state)
            outputs.append(x)
        return outputs
