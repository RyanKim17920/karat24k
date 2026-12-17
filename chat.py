"""Chat with Karat-24K on the command line.

    python chat.py MODEL_FOLDER                          interactive, /reset clears the conversation, /quit ends it
    python chat.py MODEL_FOLDER --prompt "What is 17 * 23?"

MODEL_FOLDER is a download of huggingface.co/ryankim17920/karat-24k. Runs on a GPU or on the CPU.
"""

import argparse
import sys

import torch

from karat.generate import generate, load_model
from karat.tokenizer import STOP_IDS, decode, encode_prompt, render_chat


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="folder with model_config.json, model.safetensors or model.pt, and tokenizer/")
    ap.add_argument("--prompt", help="answer this one message and exit")
    ap.add_argument("--system", help="system message")
    ap.add_argument("--no-reasoning", action="store_true", help="answer directly, without a reasoning part")
    ap.add_argument("--raw", action="store_true", help="continue the text of --prompt without the chat format")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = always the most likely token")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--loop-k", type=int, choices=(1, 2), help="passes over the looped blocks (default 2)")
    ap.add_argument("--tokenizer", help="tokenizer.json, for a model folder that does not have one")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if args.raw and args.prompt is None:
        ap.error("--raw needs --prompt")
    if args.prompt is not None and not args.prompt.strip():
        ap.error("--prompt is empty")
    return args


class Printer:
    """Prints tokens as they arrive. Holds back text that ends in an incomplete UTF-8 sequence."""

    def __init__(self, tokenizer):
        self.tokenizer, self.ids, self.shown = tokenizer, [], 0

    def __call__(self, _, token):
        if token in STOP_IDS:
            return
        self.ids.append(token)
        text = decode(self.tokenizer, self.ids)
        if not text.endswith("\N{REPLACEMENT CHARACTER}"):
            sys.stdout.write(text[self.shown :])
            sys.stdout.flush()
            self.shown = len(text)


def reply(model, tokenizer, text, args):
    """Stream the continuation of `text` and return it."""
    [ids] = generate(model, [encode_prompt(tokenizer, text)], max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                     top_p=args.top_p, loop_k=args.loop_k, seed=args.seed, on_token=Printer(tokenizer))
    print()
    return decode(tokenizer, [t for t in ids if t not in STOP_IDS])


def without_reasoning(answer):
    """The part of an answer that the next turns see. Empty when the reasoning was cut off."""
    if "</think>" in answer:
        return answer.split("</think>", 1)[1]
    return "" if answer.lstrip().startswith("<think>") else answer


def main(argv=None):
    args = parse_args(argv)
    model, tokenizer = load_model(args.model, args.device, args.tokenizer)
    if args.raw:
        reply(model, tokenizer, args.prompt, args)
        return
    start = [{"role": "system", "content": args.system}] if args.system else []
    if args.prompt is not None:
        reply(model, tokenizer, render_chat(start + [{"role": "user", "content": args.prompt}], reasoning=not args.no_reasoning), args)
        return
    messages = list(start)
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text == "/quit":
            return
        if text == "/reset":
            messages = list(start)
            continue
        if not text:
            continue
        messages.append({"role": "user", "content": text})
        answer = reply(model, tokenizer, render_chat(messages, reasoning=not args.no_reasoning), args)
        messages.append({"role": "assistant", "content": without_reasoning(answer)})


if __name__ == "__main__":
    main()
