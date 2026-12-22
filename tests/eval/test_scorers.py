"""Scorers of eval/score.py, the BFCL checks and the BFCL v4 summaries. Offline and without a GPU."""
import json
import sys

import pytest

from eval import bfcl_v4_repeat, bfcl_v4_score, score
from eval.scoring import bfcl_ast
from eval.scoring.math_equiv import extract_answer

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the code sandbox needs Linux")


def call(name, **arguments):
    return "<tool_call>" + json.dumps(dict(name=name, arguments=arguments)) + "</tool_call>"


# ------------------------------------------------------------------------------------------------ math
@pytest.mark.parametrize("answer, strict, flex", [
    ("so \\boxed{1,200}", True, True),
    ("#### $1200", True, True),
    ("The answer is 1200.", True, True),
    ("we get 7 and then 1200", False, True),  # a bare last number only counts in the flexible score
    ("\\boxed{12} is wrong, I mean 1200", False, False),  # the box wins over later text
    ("", False, False),
])
def test_gsm8k(answer, strict, flex):
    r = score.score_gsm8k(dict(answer=answer, gold=dict(answer="1200")))
    assert (r["correct"], r["correct_flex"]) == (strict, flex)


@pytest.mark.parametrize("text, value", [("\\frac{3}{4}", 0.75), ("\\frac{3}{0}", 3.0), ("50\\%", 50.0), ("x = -2.5", -2.5), ("none", None), (None, None)])
def test_to_number(text, value):
    assert score.to_number(text) == value


def test_math500_needs_a_box_for_the_strict_score():
    pytest.importorskip("math_verify", exc_type=ImportError)  # sympy without mpmath raises a plain ImportError, and so does a wrong antlr4

    def run(answer):
        r = score.score_math500(dict(answer=answer, gold=dict(answer="\\frac{1}{2}")))
        return r["correct"], r["correct_flex"]

    assert run("\\boxed{\\frac{1}{2}}") == (True, True)
    assert run("The answer is \\frac{1}{2}.") == (False, True)
    assert run("\\boxed{\\frac{1}{3}}") == (False, False)
    assert extract_answer("a 3 b 4/5") == ("4/5", False)
    assert extract_answer("") == (None, False)


# ------------------------------------------------------------------------------------------------ mmlu, needle, ifeval
@pytest.mark.parametrize("answer, letter", [
    ("B", "B"), ("(C) because", "C"), ("The answer is **D**.", "D"), ("Let me see.\nA. Paris", "A"),
    ("Options A and B are both plausible", None), ("", None), (None, None),
])
def test_mmlu_letter(answer, letter):
    assert score.mmlu_letter(answer) == letter


def test_needle_ignores_separators():
    gold = dict(value="1234567")
    assert score.score_niah(dict(answer="It is 1,234,567.", gold=gold))["correct"]
    assert not score.score_niah(dict(answer="It is 123456.", gold=gold))["correct"]


def test_ifeval_strict_and_loose():
    for package in ("langdetect", "nltk", "immutabledict"):
        pytest.importorskip(package)
    gold = dict(key=1, prompt="No commas, please.", instruction_id_list=["punctuation:no_comma", "startend:quotation"], kwargs=[{}, {}])
    r = score.score_ifeval(dict(answer='Here you go\n"fine"', gold=gold))
    assert r["inst_strict"] == [True, False] and not r["prompt_strict"]
    assert r["inst_loose"] == [True, True] and r["prompt_loose"]  # the loose check may drop the first line


# ------------------------------------------------------------------------------------------------ code
HUMANEVAL = dict(prompt="import math\n\ndef area(r):\n    \"\"\"Area.\"\"\"\n", entry_point="area", test="def check(f):\n    assert f(0) == 0 and f(1) > 3")


def program(answer, task="humanevalp", gold=HUMANEVAL):
    return score.code_program(dict(answer=answer, task=task, gold=gold))


def test_code_program_parts():
    full = program("```python\ndef area(r):\n    return math.pi * r * r\n```")
    assert full.startswith("import math\ndef area(r):") and full.endswith("check(area)\n")
    body = program("```python\n    return math.pi * r * r\n```")  # a body alone is put behind the prompt
    assert body.startswith(HUMANEVAL["prompt"] + "    return math.pi")
    assert program("I cannot do that.") is None
    assert program("") is None
    mbpp = program("```python\ndef f():\n    return 1\n```", "mbppp", dict(test="assert f() == 1", test_imports=["import re"]))
    assert mbpp.startswith("import re\n") and mbpp.endswith("assert f() == 1\n")


def test_missing_numpy_stops_the_code_scoring(monkeypatch):
    monkeypatch.setattr(score.sandbox, "run_python", lambda *a, **k: dict(status="error", stderr="No module named 'numpy'"))
    with pytest.raises(RuntimeError, match="numpy"):
        score.score_code([], 1)


@linux_only
def test_code_verdicts_in_the_sandbox():
    def status(body):
        return score._run_program(program(f"```python\n{body}\n```"))["status"]

    assert status("def area(r):\n    return math.pi * r * r") == "ok"
    assert status("def area(r):\n    return r") == "error"
    assert status("import sys\nsys.exit(0)\ndef area(r): pass") == "ok"  # documented hole, the published scores have it too
    assert score._run_program(None) == dict(correct=False, status="no_code")


# ------------------------------------------------------------------------------------------------ bfcl
def bfcl(answer, truth, task="bfcl_simple", **extra):
    return bfcl_ast.score(dict(task=task, gold=dict(ground_truth=truth), **extra), answer)


TRUTH = [{"geo.area": {"base": [3], "unit": ["cm", ""], "opts": [{"deep": [True]}]}}]


@pytest.mark.parametrize("answer, correct", [
    (call("geo.area", base=3, opts=dict(deep=True)), True),
    (call("geo_area", base=3.0, unit="C M", opts=dict(deep=True)), True),  # dots, float, spacing and case do not matter
    (call("geo.area", base="3", opts=dict(deep=True)), False),
    (call("geo.area", base=3, opts=dict(deep=1)), False),  # a number is not a boolean
    (call("geo.area", base=3), False),  # opts is not optional
    (call("geo.area", base=3, opts=dict(deep=True), extra=1), False),
    (call("geo.area", base=3, opts=dict(deep=True)) * 2, False),
    ("[geo.area(base=3, opts={'deep': True})]", True),
    ("<|tool_call_start|>[geo.area(base=3, opts={'deep': True})]<|tool_call_end|>", True),
    ('<tool_call>[{"name": "geo.area", "arguments": {"base": 3, "opts": {"deep": true}}},]</tool_call>', True),
    ('{"geo.area": {"base": 3, "opts": {"deep": true}}}', True),
    ("no call", False),
])
def test_bfcl_simple(answer, correct):
    assert bfcl(answer, TRUTH)["correct"] is correct


def test_bfcl_parallel_matches_in_any_order():
    truth = [{"f": {"x": [1, 2]}}, {"f": {"x": [1]}}]
    assert bfcl(call("f", x=1) + call("f", x=2), truth, "bfcl_parallel")["correct"]
    assert not bfcl(call("f", x=2) + call("f", x=2), truth, "bfcl_parallel")["correct"]
    assert not bfcl(call("f", x=1), truth, "bfcl_parallel")["correct"]


def test_bfcl_schema_checks_only_run_with_tools():
    """The release scores were made without the tool schemas. See the note in bfcl_ast.py."""
    truth, answer = [{"f": {"x": [1], "y": ["", 2]}}], call("f", x=1)
    tools = [dict(name="f", parameters=dict(properties=dict(x={}, y={}), required=["x", "y"]))]
    assert bfcl(answer, truth)["correct"]
    assert bfcl(answer, truth, tools=tools)["reason"] == "missing_required:y"


# ------------------------------------------------------------------------------------------------ bfcl v4
def categories(drop=()):
    names = ["simple_python", "multiple", "parallel", "parallel_multiple", "live_simple", "live_multiple", "live_parallel",
             "live_parallel_multiple", "irrelevance", "live_irrelevance", "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param",
             "multi_turn_long_context", "memory_kv", "memory_vector", "memory_rec_sum"]
    accuracy = dict(irrelevance=1.0, live_irrelevance=0.0, live_simple=1.0)
    size = dict(live_simple=30)
    return {c: dict(acc=accuracy.get(c, 0.2), n=size.get(c, 10), correct=round(accuracy.get(c, 0.2) * size.get(c, 10))) for c in names if c not in drop}


def test_bfcl4_weights():
    s = bfcl_v4_score.summarize(categories())
    assert s["live"] == pytest.approx(36 / 60)  # live is weighted by the number of items
    assert s["irrelevance"] == pytest.approx(0.5)
    assert s["overall_run"] == pytest.approx((10 * 0.2 + 10 * 0.6 + 10 * 0.5 + 30 * 0.2 + 40 * 0.2) / 100)


def test_bfcl4_with_a_missing_category_has_no_overall_score():
    s = bfcl_v4_score.summarize(categories(drop=["memory_kv"]))
    assert s["memory"] is None and "overall_run" not in s
    assert s["overall_run_partial"] == pytest.approx((10 * 0.2 + 10 * 0.6 + 10 * 0.5 + 30 * 0.2) / 60)
    assert bfcl_v4_score.summarize({})["overall_run_partial"] is None


def test_bfcl4_repeat_counts():
    a, b = call("f", x=1), call("g")
    entries = [dict(result=[[a, a, b, a, "done"], [a, "done"]]), dict(result="Error during inference"), dict(result=[[b] * 21])]
    c = bfcl_v4_repeat.count(entries)
    assert (c["n_entries"], c["bad_entries"], c["n_turns"], c["n_calls"]) == (2, 1, 3, 26)
    assert (c["n_repeat"], c["turns_with_repeat"], c["turns_at_limit"], c["entries_at_limit"]) == (21, 2, 1, 1)
    assert bfcl_v4_repeat.rates(bfcl_v4_repeat.count([]))["repeat_call_rate"] is None


# ------------------------------------------------------------------------------------------------ main
def test_score_main_writes_scores(tmp_path, monkeypatch):
    rows = [dict(id=str(i), task="mmlu", mode="off", answer=a, gold=dict(answer="A"), meta=dict(subject=s), finish="eos", gen_tokens=2)
            for i, (a, s) in enumerate([("A", "x"), ("B", "x"), ("A", "y"), ("no", "y")])]
    (tmp_path / "mmlu__off.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "gen_meta.json").write_text(json.dumps(dict(model="m", tasks={"mmlu__off": dict(n=4), "niah32k__chat": dict(na="too short")})))
    monkeypatch.setattr(sys, "argv", ["score", "--out", str(tmp_path)])
    score.main()
    tasks = json.loads((tmp_path / "scores.json").read_text())["tasks"]
    assert set(tasks) == {"mmlu", "niah32k"}  # nothing for tasks without outputs
    assert tasks["mmlu"]["off"]["acc"] == 0.5 and tasks["mmlu"]["off"]["extract_rate"] == 0.75
    assert tasks["niah32k"]["chat"] == dict(na="too short")
