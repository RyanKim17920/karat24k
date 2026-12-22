"""Tokenizer, chat prompts, their agreement with eval/chat_format.py, and the command line of chat.py."""

import json
import pathlib
import random
import re

import pytest

import chat
from eval import chat_format
from karat import config
from karat import tokenizer as tok
from karat.config import KaratConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
FOLDER = ROOT / "tokenizer"


@pytest.fixture(scope="module")
def tokenizer():
    return tok.load_tokenizer(FOLDER)


def test_round_trip_and_control_ids(tokenizer):
    for text in ("Hello world", "x = 17 * 23\n\treturn x\n", "é 日本 🙂", "", " two  spaces "):
        ids = tok.encode_prompt(tokenizer, text)
        assert ids[0] == tok.END_OF_TEXT and tok.decode(tokenizer, ids[1:]) == text
    assert tok.encode_prompt(tokenizer, "<|system|><|user|><|assistant|><think></think>")[1:] == [32755, 32756, 32757, 32758, 32759]
    assert tok.END_OF_TEXT not in tok.encode_prompt(tokenizer, "<|endoftext|>")[1:]  # plain text cannot open a document
    assert set(tok.STOP_IDS) == set(chat_format.EVAL_STOP_IDS)


def test_loading_from_a_file_and_errors(tmp_path):
    assert tok.load_tokenizer(FOLDER / "tokenizer.json").get_vocab_size() == tok.load_tokenizer(FOLDER.parent).get_vocab_size()
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        tok.load_tokenizer(tmp_path)


def test_prompt_text():
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": " Hi <think>"},
                {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "Bye"}]
    assert tok.render_chat(messages, reasoning=False) == (
        "<|system|>\nReasoning: off\nBe brief.\n<|user|>\nHi\n<|assistant|>\n<think></think>\nHello\n<|user|>\nBye\n"
        "<|assistant|>\n<think></think>\n")
    assert tok.render_chat(messages[1:2]) == "<|system|>\nReasoning: on\n<|user|>\nHi\n<|assistant|>\n"


def test_tools_and_unknown_roles_are_refused():
    call = {"role": "assistant", "content": "", "tool_calls": [{"name": "f", "arguments": {}}]}
    for message in (call, {"role": "tool", "content": "3"}, {"role": "critic", "content": "x"}):
        with pytest.raises(ValueError):
            tok.render_chat([{"role": "user", "content": "x"}, message])


PIECES = ["hello", "17 * 23?", "\n", " ", "été", "日本", "🙂", '{"a": 1}', "```py\nx=1\n```", "\t", "\r\n", "\xa0", "Reasoning: off", "<", "|>",
          "<tool_call>", "</tool_call>", "<tool_response>"]
MARKERS = [*chat_format.MARKERS, "<|reserved_7|>", "<|reserved_12|>"]
CONTROL_IDS = range(tok.END_OF_TEXT, 32768)


def nested(rng, depth):
    """A marker with other markers inside it, so that removing the inner ones leaves a new marker."""
    marker = rng.choice(MARKERS)
    for _ in range(depth):
        outer = rng.choice(MARKERS)
        cut = rng.randrange(1, len(outer))
        marker = outer[:cut] + marker + outer[cut:]
    return marker


def conversation(rng):
    def text():
        words = [rng.choice(PIECES + MARKERS + [nested(rng, rng.randrange(1, 4))]) for _ in range(rng.randrange(8))]
        return rng.choice([None, ""]) if not words else rng.choice(["", " "]).join(words)

    messages = [{"role": "system", "content": text()} for _ in range(rng.choice([0, 0, 1, 2]))]
    messages += [{"role": "assistant" if turn % 2 else "user", "content": text()} for turn in range(rng.randrange(6))]
    if rng.random() < 0.1:
        rng.shuffle(messages)
    return messages


def test_same_prompts_as_the_evaluation_format(tokenizer):
    """karat.tokenizer.render_chat and eval.chat_format.render_prompt must not drift apart, in the text and in the token ids."""
    rng = random.Random(0)
    chat_format.set_tokenizer(FOLDER.parent)
    for _ in range(1500):
        messages, on = conversation(rng), rng.random() < 0.5
        text = tok.render_chat(messages, reasoning=on)
        assert text == chat_format.render_prompt(messages, reasoning="on" if on else "off"), messages
        assert tok.encode_prompt(tokenizer, text)[1:] == chat_format.encode(text)
    for text in MARKERS:  # not removed, but only the chat markers are control tokens in text
        assert tok.encode_prompt(tokenizer, text)[1:] == chat_format.encode(text)


@pytest.mark.parametrize("clean", [tok.clean, chat_format.clean])
def test_nested_markers_are_removed(tokenizer, clean):
    assert clean("a <|us<think>er|> b") == "a  b"
    assert clean("<|reserved_<|reserved_1|>2|><|pa<|reserved_<|bos|>3|>d|>x") == "x"
    assert clean("<|us er|> <think <|user> a|>b") == "<|us er|> <think <|user> a|>b"
    rng = random.Random(1)
    for _ in range(2000):
        text = clean("".join(rng.choice(PIECES + [nested(rng, rng.randrange(6))]) for _ in range(6)))
        assert not any(marker in text for marker in MARKERS), text
        assert not set(tok.encode_prompt(tokenizer, text)[1:]) & set(CONTROL_IDS), text


def test_command_line_arguments():
    args = chat.parse_args(["folder", "--prompt", "hi"])
    assert (args.model, args.prompt, args.no_reasoning, args.temperature, args.loop_k) == ("folder", "hi", False, 0.0, None)
    for bad in (["folder", "--raw"], ["folder", "--prompt", " "], ["folder", "--loop-k", "3"], []):
        with pytest.raises(SystemExit):
            chat.parse_args(bad)


def test_conversation_on_the_command_line(monkeypatch):
    """Earlier answers come back without their reasoning, and /reset keeps only the system message."""
    answers = iter(["<think>\nwhy\n</think>\nfirst", "<think>\ncut off", "third"])
    seen = []
    monkeypatch.setattr(chat, "load_model", lambda *args: (None, None))
    monkeypatch.setattr(chat, "reply", lambda model, tokenizer, text, args: seen.append(text) or next(answers))
    lines = iter(["one", "", "two", "/reset", "three", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    chat.main(["folder", "--system", "S"])
    head = "<|system|>\nReasoning: on\nS\n<|user|>\n"
    assert seen == [head + "one\n<|assistant|>\n", head + "one\n<|assistant|>\n<think></think>\nfirst\n<|user|>\ntwo\n<|assistant|>\n",
                    head + "three\n<|assistant|>\n"]


@pytest.mark.parametrize("prompt", ["/reset", "hello"])
def test_one_prompt_gives_one_answer(monkeypatch, prompt):
    seen = []
    monkeypatch.setattr(chat, "load_model", lambda *args: (None, None))
    monkeypatch.setattr(chat, "reply", lambda model, tokenizer, text, args: seen.append(text) or "x")
    chat.main(["folder", "--prompt", prompt, "--no-reasoning"])
    assert seen == [f"<|system|>\nReasoning: off\n<|user|>\n{prompt}\n<|assistant|>\n<think></think>\n"]


def test_streamed_text_never_splits_a_character(tokenizer, capsys):
    printer = chat.Printer(tokenizer)
    for token in tok.encode_prompt(tokenizer, "a 🙂🦜 b")[1:] + [tok.END_OF_TEXT]:
        printer(0, token)
    assert capsys.readouterr().out == "a 🙂🦜 b"


def test_every_list_of_special_tokens_matches_the_tokenizer():
    added = {t["content"]: t["id"] for t in json.loads((ROOT / "tokenizer" / "tokenizer.json").read_text())["added_tokens"]}
    names = ("<|endoftext|>", "<|bos|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>")
    ids = [config.END_OF_TEXT, config.BOS, config.PAD, config.SYSTEM, config.USER, config.ASSISTANT, config.THINK, config.END_THINK]
    f = chat_format
    assert ids == [added[n] for n in names]
    assert ids == [f.EOS_ID, f.BOS_ID, f.PAD_ID, f.SYSTEM_ID, f.USER_ID, f.ASSISTANT_ID, f.THINK_ID, f.ENDTHINK_ID]
    assert KaratConfig().doc_end_id == config.END_OF_TEXT


@pytest.mark.parametrize("pattern", [r"(?<![<>=])[=(,] ?3275[2-9]\b", r"[\"']data_out[\"']", r"[\"'][0-9a-f]{40,64}[\"']"])
def test_ids_default_folder_and_pins_are_written_once(pattern):
    files = [p for d in ("karat", "eval", "rl", "agentic_sim") for p in (ROOT / d).rglob("*.py")] + [ROOT / "train.py", ROOT / "chat.py"]
    assert len(files) > 60 and {p.name for p in files if re.search(pattern, p.read_text())} <= {"config.py"}
