"""The two model backends of the harness. Both decode greedily and render every prompt from the same task items.

KaratBackend: a Karat-24K release folder, loaded with karat.generate.load_model, prompts in the format of eval/chat_format.py.
HFBackend:    a Hugging Face model (the baselines), with its own chat template, bf16, left padding.
"""
import json
import os
import time

from eval import chat_format
from eval.data import LOCK

# {model: revision}, the baselines of the release table. All four commits are older than the evaluation runs.
BASELINES = LOCK["baselines"]


class KaratBackend:
    kind = "karat"

    def __init__(self, folder, rows, device="cuda", ctx_len=65536):
        """ctx_len: prompts plus new tokens above 65536 are refused (BFCL v4). Cached decoding was checked against the training forward
        pass up to that length, and the model was fine-tuned with RoPE scaled for longer contexts."""
        from karat import generate
        self.name, self.rows, self.ctx_len = str(folder), rows, ctx_len
        self._generate = generate.generate
        self.model, _ = generate.load_model(folder, device)
        chat_format.set_tokenizer(folder)
        self.arch = dict(folder=str(folder))

    def render(self, item, mode):
        return chat_format.render_prompt(item["messages"], tools=item.get("tools"), reasoning=mode)

    def count_text(self, text):
        return 1 + len(chat_format.encode(text))

    def count(self, messages, mode="off"):
        return self.count_text(chat_format.render_prompt(messages, reasoning=mode))

    def generate_text(self, texts, max_new):
        """Prompt = end-of-text token + encode(text), with no further rendering."""
        prompts = [[chat_format.EOS_ID] + ids for ids in chat_format.encode_batch(texts)]
        stops = list(chat_format.EVAL_STOP_IDS)
        outputs = self._generate(self.model, prompts, max_new_tokens=max_new, temperature=0.0, stop_ids=stops, batch_size=self.rows)
        results = []
        for prompt, ids in zip(prompts, outputs):
            ids = [int(t) for t in ids]
            stopped = bool(ids) and ids[-1] in stops
            results.append(dict(prompt_tokens=len(prompt), gen_tokens=len(ids), finish=finish_reason(ids, stopped),
                                output=chat_format.tokenizer().decode(ids[:-1] if stopped else ids, skip_special_tokens=False)))
        return results

    def generate(self, items, mode, max_new):
        texts = [self.render(it, mode) for it in items]
        return [dict(prompt=t, **r) for t, r in zip(texts, self.generate_text(texts, max_new))]


def finish_reason(ids, stopped):
    if not stopped:
        return "length"
    return "eos" if ids[-1] == chat_format.EOS_ID else "stop"


class HFBackend:
    kind = "hf"

    def __init__(self, name, rows, revision=None, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.name, self.rows, self.device = torch, name, rows, device
        revision = revision or BASELINES.get(name)

        def load(remote_code):
            kw = dict(revision=revision, trust_remote_code=remote_code)
            return AutoTokenizer.from_pretrained(name, **kw), AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **kw)

        # KLM-1.6-Chat ships its own modeling code and needs EVAL_TRUST_REMOTE_CODE=1. The code is pinned by the revision.
        remote_code = os.getenv("EVAL_TRUST_REMOTE_CODE") == "1"
        self.tok, self.model = load(remote_code)
        self.model.to(device).eval()
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        config = self.model.generation_config
        eos = config.eos_token_id if config is not None and config.eos_token_id is not None else self.tok.eos_token_id
        self.eos = sorted({*(eos if isinstance(eos, list) else [eos]), self.tok.eos_token_id} - {None})
        self.ctx_len = getattr(self.model.config, "max_position_embeddings", None)
        template = self.tok.chat_template or ""
        self.tools_native = "tools" in template
        self.chat_kwargs = json.loads(os.getenv("EVAL_CHAT_KWARGS") or "{}")
        if "enable_thinking" in template:  # reasoning off by default, like the "off" mode of Karat
            self.chat_kwargs.setdefault("enable_thinking", False)
        # A template without tool support gets the tool prompt of the model card when we know it, and a generic one otherwise.
        self.tool_prompt = "native" if self.tools_native else "smollm2" if "smollm2" in name.lower() else "generic"
        self.arch = dict(hf=name, revision=revision, dtype="bf16", trust_remote_code=remote_code, eos=self.eos, max_position_embeddings=self.ctx_len,
                         chat_kwargs=self.chat_kwargs, tool_prompt=self.tool_prompt)

    def render(self, item, mode):
        messages, kwargs = list(item["messages"]), {}
        if item.get("tools"):
            schemas = [dict(type="function", function=dict(name=t["name"], description=t.get("description", ""),
                                                           parameters=json_schema(t.get("parameters") or {}))) for t in item["tools"]]
            if self.tools_native:
                kwargs["tools"] = schemas
            else:
                system = SMOLLM2_TOOL_PROMPT.replace("{{ tools }}", json.dumps(schemas)) if self.tool_prompt == "smollm2" else \
                    GENERIC_TOOL_PROMPT.replace("{{ tools }}", json.dumps(item["tools"], ensure_ascii=False))
                # One system message: the tool prompt, then the system text of the item (BFCL v4 has such items), as in eval/chat_format.py.
                system = "\n\n".join([system] + [m["content"] for m in messages if m["role"] == "system"])
                messages = [dict(role="system", content=system)] + [m for m in messages if m["role"] != "system"]
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs, **self.chat_kwargs)

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def count_text(self, text):
        return len(self.encode(text))

    def count(self, messages, mode="chat"):
        return self.count_text(self.render(dict(messages=messages), mode))

    def decode(self, ids):
        """Keeps <think> tags (they can be special tokens) and drops the bos, eos and pad strings."""
        text = self.tok.decode(ids, skip_special_tokens=False)
        for token in {self.tok.eos_token, self.tok.pad_token, self.tok.bos_token} - {None, ""}:
            text = text.replace(token, "")
        return text

    def generate(self, items, mode, max_new):
        torch = self.torch
        texts = [self.render(it, mode) for it in items]
        encoded = [self.encode(t) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: -len(encoded[i]))
        results, token_budget, i, start = [None] * len(texts), int(os.getenv("EVAL_HF_BATCH_TOKENS", "400000")), 0, time.time()
        while i < len(order):
            length = len(encoded[order[i]]) + max_new
            # One row above 16k tokens: eager attention materialises a full [length, length] mask.
            size = max(1, min(self.rows, token_budget // length, 1 if length > 16384 else self.rows))
            batch = order[i:i + size]
            i += size
            width = max(len(encoded[j]) for j in batch)
            ids = torch.full((len(batch), width), self.tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, j in enumerate(batch):
                ids[row, width - len(encoded[j]):] = torch.tensor(encoded[j])
                mask[row, width - len(encoded[j]):] = 1
            with torch.no_grad():
                out = self.model.generate(input_ids=ids.to(self.device), attention_mask=mask.to(self.device), do_sample=False,
                                          max_new_tokens=max_new, eos_token_id=self.eos, pad_token_id=self.tok.pad_token_id,
                                          temperature=None, top_p=None, top_k=None)
            for row, j in enumerate(batch):
                new = out[row, width:].tolist()
                end = next((k for k, t in enumerate(new) if t in self.eos), None)
                body = new if end is None else new[:end]
                results[j] = dict(prompt=texts[j], prompt_tokens=len(encoded[j]), output=self.decode(body),
                                  gen_tokens=len(body) + (end is not None), finish="length" if end is None else "eos")
            print(f"[{items[0]['task']}:{mode}] {min(i, len(order))}/{len(order)} {time.time() - start:.0f}s", flush=True)
        return results


GENERIC_TOOL_PROMPT = (
    "You are an expert in composing functions. You are given a question and a set of possible functions. Based on the question, "
    "make one or more function calls to achieve the purpose.\nHere is a list of functions in JSON format that you can invoke:\n"
    '{{ tools }}\nTo call a function, reply with <tool_call>{"name": <function name>, "arguments": {<argument>: <value>}}</tool_call>, '
    "one per call.")

# Function-calling prompt from the SmolLM2-360M-Instruct model card, verbatim (including the trailing spaces).
SMOLLM2_TOOL_PROMPT = """You are an expert in composing functions. You are given a question and a set of possible functions. 
Based on the question, you will need to make one or more function/tool calls to achieve the purpose. 
If none of the functions can be used, point it out and refuse to answer. 
If the given question lacks the parameters required by the function, also point it out.

You have access to the following tools:
<tools>{{ tools }}</tools>

The output MUST strictly adhere to the following format, and NO other text MUST be included.
The example format is as follows. Please make sure the parameter type is correct. If no function call is needed, please make the tool calls an empty list '[]'.
<tool_call>[
{"name": "func_name1", "arguments": {"argument1": "value1", "argument2": "value2"}},
... (more tool calls as required)
]</tool_call>"""


def json_schema(p):
    """BFCL schemas use Python type names. Chat templates expect JSON-schema names."""
    names = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
    if isinstance(p, dict):
        out = {k: json_schema(v) for k, v in p.items()}
        if isinstance(out.get("type"), str):
            out["type"] = names.get(out["type"], out["type"])
        return out
    return [json_schema(v) for v in p] if isinstance(p, list) else p
