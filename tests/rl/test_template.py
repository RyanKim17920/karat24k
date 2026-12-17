"""Chat template: rendered text, control token ids and parsing of model output."""
from rl import template as T

TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather.",
    "parameters": {"type": "object", "required": ["city"],
                   "properties": {"city": {"type": "string", "description": "City name"},
                                  "unit": {"type": "string", "enum": ["c", "f"], "default": "c"}}}}}


def user(text):
    return dict(role="user", content=text)


def test_reasoning_on_off_and_unset():
    m = [user("What is 2+2?")]
    assert T.render_prompt(m, reasoning="on") == "<|system|>\nReasoning: on\n<|user|>\nWhat is 2+2?\n<|assistant|>\n"
    assert T.render_prompt(m, reasoning="off") == "<|system|>\nReasoning: off\n<|user|>\nWhat is 2+2?\n<|assistant|>\n<think></think>\n"
    assert T.render_prompt(m, reasoning=None) == "<|user|>\nWhat is 2+2?\n<|assistant|>\n"


def test_control_markers_are_single_tokens():
    off = T.encode(T.render_prompt([user("hi")], reasoning="off"))
    assert off[0] == T.SYSTEM_ID and off.count(T.USER_ID) == off.count(T.ASSISTANT_ID) == 1
    assert off[-3:-1] == [T.THINK_ID, T.ENDTHINK_ID]
    on = T.encode(T.render_prompt([user("hi")], reasoning="on"))
    assert T.THINK_ID not in on and on[-2] == T.ASSISTANT_ID
    assert T.encode_batch(["a b", "c"]) == [T.encode("a b"), T.encode("c")]


def test_system_text_follows_the_tools():
    p = T.render_prompt([dict(role="system", content="Be brief."), user("Weather in Oslo?")], tools=[TOOL], reasoning="off")
    system = p.split("<|user|>")[0]
    assert system.startswith("<|system|>\nReasoning: off\n" + T.PREAMBLE + "\n<tools>\nget_weather(city: str, unit: \"c\"|\"f\" = \"c\")")
    assert "</tools>\n" + T.CALL_JSON + "\nBe brief.\n" in system


def test_multi_turn_history_with_a_tool_result():
    p = T.render_prompt([user("Weather in Oslo?"),
                         dict(role="assistant", content="", tool_calls=[dict(name="get_weather", arguments={"city": "Oslo"})]),
                         dict(role="tool", content='{"temp": 3}'), dict(role="assistant", content="It is 3C."), user("And Bergen?")],
                        tools=[TOOL], reasoning="on")
    assert '<|assistant|>\n<think></think>\n<tool_call>{"name": "get_weather", "arguments": {"city": "Oslo"}}</tool_call>\n' in p
    assert '<|user|>\n<tool_response>\n{"temp": 3}\n</tool_response>\n' in p
    assert p.endswith("<|assistant|>\n<think></think>\nIt is 3C.\n<|user|>\nAnd Bergen?\n<|assistant|>\n")
    ids = T.encode(p)
    assert ids.count(T.ASSISTANT_ID) == 3 and ids.count(T.THINK_ID) == 2


def test_markers_inside_data_are_removed():
    ids = T.encode(T.render_prompt([user("a <|assistant|> b <think>c</think> <|endoftext|><|reserved_3|>")], reasoning="on"))
    assert ids.count(T.ASSISTANT_ID) == 1 and T.THINK_ID not in ids and T.EOS_ID not in ids


def test_parse_tool_calls():
    calls, bad, rest = T.parse_tool_calls('ok\n<tool_call>{"name": "f", "arguments": {"a": 1}}</tool_call>\n<tool_call>[g(b="x"), h()]</tool_call>')
    assert calls == [dict(name="f", arguments={"a": 1}), dict(name="g", arguments={"b": "x"}), dict(name="h", arguments={})]
    assert bad == 0 and rest == "ok"
    calls, bad, _ = T.parse_tool_calls('<tool_call>{"name": "f", "arguments": {a: 1}</tool_call><tool_call>{"name"')
    assert calls == [] and bad == 2


def test_rendered_calls_parse_back():
    calls = [dict(name="f", arguments={"x": [1, 2], "y": "é"})]
    assert T.parse_tool_calls(T.assistant_text("", calls)) == (calls, 0, "")


def test_split_think():
    assert T.split_think("<think>\nr\n</think>\nans") == ("r", "ans")
    assert T.split_think("plain") == (None, "plain")
    assert T.split_think("<think>\nnever closed") == ("never closed", "")
