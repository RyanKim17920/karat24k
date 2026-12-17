# Architecture

Karat-24K is a decoder that runs 8 of its 24 blocks twice and mixes linear and global attention. The code is in [`karat/`](../karat/).

- [Overview](#overview)
- [Loop and attention](#loop-and-attention)
- [Depth reads](#depth-reads)
- [N-gram memory](#n-gram-memory)
- [Output layer with copy head](#output-layer-with-copy-head)
- [Chat format](#chat-format)

## Overview

| Item | Value |
|---|---|
| Parameters | 247.7M, about 172M of them outside the lookup tables |
| Blocks, counted from 0 | 24, width 768: 10 input blocks (0 to 9), 8 middle blocks (10 to 17) and 6 output blocks (18 to 23) |
| Loop | the middle blocks run twice with the same weights, so one forward pass makes 32 block visits |
| Linear attention | Kimi Delta Attention (KDA) in 18 blocks, 6 heads × 128 |
| Global attention | softmax attention in 6 blocks (4, 7, 10, 13, 16 and 19), 12 heads × 64 |
| Feed forward | GELU, with a hidden size set per block, 1,664 to 7,158 |
| Context length | 32,768 tokens, the longest window used in training |
| Vocabulary | 32,768 byte-level BPE tokens |
| Language | English |

[![Architecture of Karat-24K, a 247.7M parameter decoder with 24 blocks. From the bottom: token embedding, the first block, an addition from the n-gram memory, which reads the tokens, 9 more input blocks, 8 middle blocks that run twice with the same weights, a gate that mixes both passes, 6 output blocks, a final LayerNorm, and an output layer mixed with a copy head. All blocks have the same design. Each block adds learned weighted sums of earlier outputs, called depth reads, to the inputs of its attention and feed forward layers. Bars show the feed forward hidden size of each block, from 6,166 in block 0 down to 1,664 in block 13 and up to 7,158 in block 23. Side panels show global attention, used in 6 blocks, and Kimi Delta Attention, used in 18.](../assets/karat24k-architecture.png)](../assets/karat24k-architecture.png)

*All 24 blocks have the design of the large gold block. The 8 middle blocks run twice with the same weights, and a learned gate g mixes both passes. Depth reads (pink) let a block use the outputs of earlier blocks, the n-gram memory (teal) adds a vector looked up from the last tokens, and the copy head (blue) can repeat tokens from earlier in the text. Blocks are counted from 0.*

The figures are simplified. We did not verify how much any single part contributes to the scores.

## Loop and attention

- **Loop:** pass 2 starts from the output of pass 1. A learned gate per channel mixes each block's pass 2 output into its pass 1 output.
- **Global attention:** normalized queries and keys, RoPE with NTK scaling on 32 of the 64 dimensions of each head, logits that grow with the log of the
  position in the document (SSMax), no output along the token's own value (XSA), and a sigmoid gate.
- **KDA:** a causal convolution of width 4 and a SiLU on queries, keys and values, a softplus decay per channel, a sigmoid write strength and no
  positional encoding. The decay and the output gate are low-rank projections.
- **Value embedding:** in 8 blocks (1, 4, 7, 10, 13, 16, 19 and 22) a table lookup for the current token is added to the attention values.
- **Documents:** attention, KDA, the n-gram tables and the copy head start fresh after an end-of-text token. One small exception: the GPU kernel for KDA
  works in 16-token blocks and keeps up to 4.5e-5 of the previous document's state until the block ends. The PyTorch version keeps nothing.

[![Four panels. Depth reads of block 17: the token embedding, learned mixes of blocks 0 to 3 and 4 to 13, and the outputs of blocks 14, 15 and 16 enter weighted sums for Q, K, V and the feed forward layer. N-gram memory: two tokens select rows of two hashed tables, and the gated result is added after the first block. Output layer and copy head: two sets of probabilities mixed with weight lambda. Parameters: bars for the 247.7M parameters by component.](../assets/karat24k-architecture-details.png)](../assets/karat24k-architecture-details.png)

*The depth reads, the n-gram memory, the output layer with its copy head, and the parameters of Karat-24K on one sheet.*

### Depth reads

- **What:** the query, key, value and feed forward inputs of a block each get their own weighted sum of earlier outputs. It is not added to the skip line.
- **Sources:** the token embedding, the last three block outputs, one learned mix of the outputs of blocks 0 to 3 and one of blocks 4 to 13. An output
  enters its learned mix once it is no longer among the last three. The first learned mix is read from block 4 on, the second from block 14 on.
- **Pass 2 of the loop:** a block also reads all pass 1 outputs.
- **Weights:** for all four reads, a small network on the block's input sets one weight per token, source and group of 64 channels.
- **End of the stack:** one more depth read comes before the final LayerNorm. It also reads a learned mix of blocks 14 to 20.

## N-gram memory

- **Lookup:** the previous and the current token pick one row in each of two hashed tables with about 725,000 rows of size 32. A second hash sets a
  pattern of signs.
- **Vector:** a linear layer and two MLPs turn the values of the rows into a vector. One of the MLPs also reads the values of the token pair before.
- **Injection:** a gate scales the vector, a dilated causal convolution over tokens with a SiLU adds a second term, and the sum goes into the input of block 1.

## Output layer with copy head

- **Mixture:** the output mixes the probabilities of the output layer with those of the copy head, an attention over earlier tokens of the same
  document.
- **Copy head:** it gives a learned bonus where the last one, two or three tokens match.
- **Copy weight λ:** an output row reserved for copying and a learned sink in the copy head set it.

## Chat format

`render_chat` in `karat/tokenizer.py` builds the prompt text. The first system line sets the reasoning mode, and your system message follows it.

```text
<|system|>
Reasoning: on
You are a helpful assistant.
<|user|>
What is 17 * 6?
<|assistant|>
```

- **`reasoning=True`:** the model writes `<think>`, its reasoning, `</think>` and then the answer.
- **`reasoning=False`:** the prompt already ends with `<think></think>`, so the model answers directly.
- **Earlier turns:** pass back only the answer, the text after `</think>`. `render_chat` puts an empty `<think></think>` block before it. It removes the
  tags but not the reasoning itself. `chat.py` does this for you.
- **Stop tokens** are the end-of-text token and the three role tokens. `encode_prompt` puts an end-of-text token before the prompt, as in training.

### Tool use

List the functions as Python signatures in the system message, in the form below. The model replies with one `<tool_call>` block per call. Send each
result back as a user message inside `<tool_response>`. `model` and `tokenizer` come from `load_model`, as in the [README](../README.md#run-the-model).

```python
import json
import re

from karat.generate import generate
from karat.tokenizer import STOP_IDS, decode, encode_prompt, render_chat

tools = """You can call the following functions. Use them when they help; otherwise answer directly.
<tools>
get_weather(city: str)
  Get the current weather for a city.
</tools>
To call a function, reply with <tool_call>{"name": <function name>, "arguments": {<argument>: <value>}}</tool_call>, one per call."""

messages = [{"role": "system", "content": tools}, {"role": "user", "content": "What is the weather in Oslo?"}]
prompt = encode_prompt(tokenizer, render_chat(messages, reasoning=False))
[ids] = generate(model, [prompt], max_new_tokens=256)
answer = decode(tokenizer, [t for t in ids if t not in STOP_IDS])

calls = [json.loads(c) for c in re.findall(r"<tool_call>(.*?)</tool_call>", answer, re.S)]   # [{"name": ..., "arguments": ...}]
messages += [{"role": "assistant", "content": answer},
             {"role": "user", "content": '<tool_response>\n{"temp_c": 4, "sky": "cloudy"}\n</tool_response>'}]
```

`render_prompt` in `eval/chat_format.py` builds the same text from JSON schemas.
