"""bfcl_eval passes the calls of the model to eval. These tests check what the handler writes, and that a limited run can resume.
Needs requirements/eval.txt."""
import ast
import json

import pytest

pytest.importorskip("bfcl_eval", exc_type=ImportError)
from eval import bfcl_v4, bfcl_v4_handler as H, bfcl_v4_score  # noqa: E402

ENTRY = {"function": [{"name": "cd"}, {"name": "mean"}], "missed_function": {"1": [{"name": "touch"}]}}
ALLOWED = H.function_names(ENTRY)


@pytest.mark.parametrize("name,args,source", [("cd", {"folder": "a'b\"c"}, "cd(folder='a\\'b\"c')"), ("touch", {}, "touch()"),
                                              ("mean", {"numbers": [1, 2.5, None, True, {"k": [-1]}]}, "mean(numbers=[1, 2.5, None, True, {'k': [-1]}])")])
def test_documented_calls(name, args, source):
    assert H.call_string(name, args, ALLOWED) == source
    ast.parse(source, mode="eval")


@pytest.mark.parametrize("name,args,error", [
    ("foo", {}, "name 'foo' is not defined"), ("print", {"x": 1}, "name 'print' is not defined"), ("A.cd", {}, "name 'A' is not defined"),
    ("cd(folder=1) or cd", {}, "is not defined"), ("cd", {"a=1, b": 2}, "invalid syntax"), ("cd", {"class": 2}, "invalid syntax"),
    ("cd", {"folder": float("nan")}, "invalid argument value"), ("cd", {"folder": {1, 2}}, "invalid argument value")])
def test_refused_calls_only_raise(name, args, error):
    source = H.call_string(name, args, ALLOWED)
    with pytest.raises(ValueError, match=error):
        eval(source, {})


def test_decoding_uses_the_functions_of_the_entry():
    handler = H.HarnessHandler.__new__(H.HarnessHandler)
    reply = '<tool_call>{"name": "cd", "arguments": {"folder": "x"}}</tool_call>'
    handler.set_entry(ENTRY)
    assert handler.decode_execute(reply, False) == ["cd(folder='x')"] and handler.decode_execute("done", False) == []
    seen = bfcl_v4_score.with_entry(lambda h, *rest: h.decode_execute(reply, False))
    assert "not defined" in seen(handler, "id", [], [], {"function": [{"name": "ls"}]})[0]


class StubBackend:
    kind, name, rows, ctx_len = "karat", "stub", 8, None

    def render(self, item, mode):
        return item["messages"][-1]["content"]

    def count_text(self, text):
        return len(text.split())

    def generate(self, items, mode, max_new):
        return [dict(output="no call", prompt_tokens=1, gen_tokens=1) for _ in items]


def test_resumed_run_keeps_the_limit(tmp_path, monkeypatch):
    """--limit counts the entries of a category, finished ones included. A resumed run once added N more each time."""
    monkeypatch.setenv("BFCL_PROJECT_ROOT", str(tmp_path))     # run() changes it, and this restores it afterwards
    monkeypatch.setattr(bfcl_v4, "CATEGORIES", ["simple_python", "irrelevance"])
    monkeypatch.setattr(bfcl_v4, "QUIET_S", 0.1)

    def run():
        return bfcl_v4.run(StubBackend(), tmp_path, "off", 3, 8)["entries"]

    def ids():
        return {p.name: sorted(json.loads(line)["id"] for line in p.read_text().splitlines()) for p in tmp_path.rglob("BFCL_v4_*_result.json")}
    assert run() == 6
    first = ids()
    assert [len(v) for v in first.values()] == [3, 3]
    assert run() == 0 and ids() == first
    path = next(tmp_path.rglob("BFCL_v4_simple_python_result.json"))
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:2]))     # interrupted before the third entry
    assert run() == 1 and ids() == first
