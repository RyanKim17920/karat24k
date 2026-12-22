"""Chat format, generation helpers, needle prompts and the BFCL v4 broker, with fake backends instead of a model."""
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import bfcl_v4, chat_format, generate, needle
from eval.backends import HFBackend

TOKENIZER = Path(__file__).resolve().parents[2] / "tokenizer"


# ------------------------------------------------------------------------------------------------ chat format
def test_prompt_with_tools_and_history():
    tool = dict(name="add", description="Adds", parameters=dict(type="object", required=["a"], properties=dict(
        b=dict(type="integer", default=2), a=dict(type="array", items=dict(type="number"), description="Values"))))
    messages = [dict(role="system", content="Be brief."), dict(role="user", content="hi <think>"),
                dict(role="assistant", content="ok", tool_calls=[dict(name="add", arguments=dict(a=[1]))]), dict(role="tool", content="3")]
    assert chat_format.render_prompt(messages, [tool], "off") == (
        "<|system|>\nReasoning: off\n" + chat_format.PREAMBLE + "\n<tools>\nadd(a: list[float], b: int = 2)\n  Adds. a: Values.\n</tools>\n"
        + chat_format.CALL_JSON + "\nBe brief.\n<|user|>\nhi\n"
        '<|assistant|>\n<think></think>\nok\n<tool_call>{"name": "add", "arguments": {"a": [1]}}</tool_call>\n'
        "<|user|>\n<tool_response>\n3\n</tool_response>\n<|assistant|>\n<think></think>\n")


@pytest.mark.parametrize("answer, calls, bad", [
    ('<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>', [("f", {"x": 1})], 0),
    ("<tool_call>{'name': 'f', 'arguments': {'x': None}}</tool_call>", [("f", {"x": None})], 0),
    ('<tool_call>{"name": "f", "arguments": "{\\"x\\": 1}"}</tool_call>', [("f", {"x": 1})], 0),
    ("<tool_call>[f(x=1), g()]</tool_call>", [("f", {"x": 1}), ("g", {})], 0),
    ("<tool_call>[f(1)]</tool_call>", [], 1),
    ('<tool_call>{"name": "f", "arguments": [1]}</tool_call>', [], 1),
    ('<tool_call>{"name": "f"', [], 1),
    ("text", [], 0),
])
def test_parse_tool_calls(answer, calls, bad):
    got, n_bad, _ = chat_format.parse_tool_calls(answer)
    assert ([(c["name"], c["arguments"]) for c in got], n_bad) == (calls, bad)


def test_set_tokenizer_finds_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_format, "_TOKENIZER", None)
    with pytest.raises(AssertionError):
        chat_format.encode("x")
    (tmp_path / "tokenizer").symlink_to(TOKENIZER)
    for path in (TOKENIZER / "tokenizer.json", TOKENIZER, tmp_path):
        chat_format.set_tokenizer(path)
        ids = chat_format.encode("<|user|>\nhi")
        assert ids[0] == chat_format.USER_ID and chat_format.encode_batch(["<|user|>\nhi"]) == [ids]
        for marker in ("<|endoftext|>", "<|bos|>", "<|pad|>", "<|reserved_3|>"):  # plain text, only chat markers are read from text
            assert max(chat_format.encode(marker)) < chat_format.EOS_ID


@pytest.mark.parametrize("text, expected", [
    ("<think>a</think>\n b", ("a", "b", True)),
    ("plain", (None, "plain", None)),
    ("<think>never closed, the answer is 4", ("never closed, the answer is 4", "", False)),
])
def test_split_think(text, expected):
    assert generate.split_think(text) == expected


# ------------------------------------------------------------------------------------------------ generate
class FakeBackend:
    kind, name, ctx_len, rows, tools_native = "karat", "fake", 8192, 8, True

    def count(self, messages, mode):
        return len(messages[0]["content"].split())

    def render(self, item, mode):
        return item["messages"][-1]["content"]

    def count_text(self, text):
        return len(text.split())

    def generate(self, items, mode, max_new):
        return [dict(prompt="p", prompt_tokens=3, output="<think>x</think>" + self.render(it, mode), gen_tokens=5, finish="eos") for it in items]


def test_limits():
    assert generate.parse_limits("5") == {"*": 5}
    assert generate.parse_limits("mmlu=3,gsm8k=4") == dict(mmlu=3, gsm8k=4)
    assert generate.parse_limits("") == {}


def test_run_task(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_DATA", str(tmp_path))
    items = [dict(id=i, task="gsm8k", messages=[dict(role="user", content=f"q{i}")], gold=dict(answer=str(i)), meta={}) for i in range(20)]
    (tmp_path / "gsm8k.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    info = generate.run_task(FakeBackend(), "gsm8k", "on", tmp_path / "out.jsonl", 6, 10)
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert info["n"] == len(rows) == 6 and info["finish"] == dict(eos=6)
    assert [r["id"] for r in rows] == sorted(r["id"] for r in rows) != list(range(6))  # a seeded sample in file order
    assert all(r["answer"] == f"q{r['id']}" and r["gold"]["answer"] == str(r["id"]) and r["think_closed"] for r in rows)


def needle_items(ctx):
    return [dict(id=i, meta=dict(key="amber-drift", value="1234567", depth=d, ctx=ctx)) for i, d in enumerate((0.0, 0.5, 1.0))]


def test_needle_fills_the_context_and_keeps_the_value():
    backend = FakeBackend()
    for it in needle.build(needle_items(2000), lambda m: backend.count(m, "off"), 48):
        length, text = backend.count(it["messages"], "off"), it["messages"][0]["content"]
        assert 2000 - 48 - 8 - 25 < length <= 2000 - 48 - 8  # at most one filler sentence group is missing
        assert text.count("1234567") == 1


def test_needle_is_not_run_when_the_context_is_too_short(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_DATA", str(tmp_path))
    (tmp_path / "niah32k.jsonl").write_text(json.dumps(needle_items(32768)[0]) + "\n")
    info = generate.run_task(FakeBackend(), "niah32k", "off", tmp_path / "out.jsonl", 0, 48)
    assert set(info) == {"na"} and not (tmp_path / "out.jsonl").exists()


# ------------------------------------------------------------------------------------------------ prompts of the baselines
def hf_prompt(messages, tool_prompt, tools=({"name": "add"},)):
    """The messages and keywords that HFBackend.render gives to the chat template."""
    backend = object.__new__(HFBackend)
    backend.tools_native, backend.tool_prompt, backend.chat_kwargs = tool_prompt == "native", tool_prompt, {}
    backend.tok = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: (messages, kwargs))
    return backend.render(dict(messages=messages, tools=list(tools)), "chat")


@pytest.mark.parametrize("tool_prompt", ["smollm2", "generic"])
def test_system_message_is_kept_next_to_the_tool_prompt(tool_prompt):
    system, user = dict(role="system", content="Remember: {the user} is Ana."), dict(role="user", content="hi")
    (tools_only, plain_user), _ = hf_prompt([user], tool_prompt)
    (merged, same_user), kwargs = hf_prompt([system, user], tool_prompt)
    assert plain_user == same_user == user and "tools" not in kwargs
    assert tools_only["role"] == "system" and '"name": "add"' in tools_only["content"]
    assert merged == dict(role="system", content=tools_only["content"] + "\n\n" + system["content"])


def test_system_message_is_untouched_without_the_tool_prompt():
    messages = [dict(role="system", content="Be brief."), dict(role="user", content="hi")]
    native, kwargs = hf_prompt(messages, "native")
    assert native == messages and kwargs["tools"][0]["function"]["name"] == "add"
    assert hf_prompt(messages, "smollm2", tools=())[0] == messages


# ------------------------------------------------------------------------------------------------ bfcl v4 broker
def ask(broker, prompts):
    """Sends every prompt from its own thread, as bfcl_eval does, and returns the replies or errors."""
    results = [None] * len(prompts)

    def client(i):
        broker.enter()
        try:
            results[i] = broker.submit([dict(role="user", content=prompts[i])], [], f"id{i}")["text"]
        except RuntimeError as error:
            results[i] = str(error)
        finally:
            broker.exit()

    threads = [threading.Thread(target=client, args=(i,)) for i in range(len(prompts))]
    for t in threads:
        t.start()

    def finish():
        for t in threads:
            t.join()
        broker.finish()

    closer = threading.Thread(target=finish)
    closer.start()
    broker.serve()
    closer.join(10)
    return results


def test_broker_isolates_a_failing_prompt(monkeypatch):
    monkeypatch.setattr(bfcl_v4, "QUIET_S", 0.1)
    monkeypatch.setattr(bfcl_v4, "free_gpu_memory", lambda: None)
    monkeypatch.setattr(bfcl_v4, "traceback", SimpleNamespace(print_exc=lambda: None))

    class Failing(FakeBackend):
        def generate(self, items, mode, max_new):
            if any("bad" in it["messages"][0]["content"] for it in items):
                raise RuntimeError("out of memory")
            return super().generate(items, mode, max_new)

    broker = bfcl_v4.Broker(Failing(), "off", 10)
    assert ask(broker, ["a", "b", "bad", "c", "d"]) == ["a", "b", "out of memory", "c", "d"]
    assert broker.stats["solo_errors"] == 1 and broker.stats["queries"] == 5
    assert broker.backend.rows == FakeBackend.rows  # the batch size is restored


def test_broker_refuses_prompts_over_the_context_cap(monkeypatch):
    monkeypatch.setattr(bfcl_v4, "QUIET_S", 0.1)
    monkeypatch.setitem(bfcl_v4.CONTEXT_CAPS, "fake", 20)
    broker = bfcl_v4.Broker(FakeBackend(), "off", 10)
    short, long = ask(broker, ["w " * 10, "w " * 11])
    assert short == ("w " * 10).strip() and long.startswith("context length exceeded: 11 prompt tokens + 10 > 20")


def test_failed_entries_are_reported(tmp_path):
    rows = [dict(id=1, result=[["ok"]]), dict(id=2, result="Error during inference: context length exceeded: 9", traceback="t"),
            dict(id=3, result="No module named x\nmore", traceback="t")]
    (tmp_path / "r.json").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert bfcl_v4.failed_entries([tmp_path / "r.json"]) == {"r.json": {"context length exceeded": 1, "No module named x": 1}}
