"""Rewards of math and if, loop detection, dispatch and preflight. All cases are made up for these tests. test_sandbox.py covers the code
reward. The if tests need the NLTK data punkt_tab."""
import json
import random
import shutil
import threading
import time
from pathlib import Path

import pytest

from rl.rewards import dispatch, ifeval, loops, preflight
from rl.rewards import math as M

CONFIGS = Path(__file__).parents[2] / "configs"

# ------------------------------------------------------------------------------------------------ math
EQUAL = [("\\frac{1}{2}", "0.5"), ("\\dfrac{3}{4}", "3/4"), ("1,234", "1234"), ("\\$18", "18"), ("18.0", "18"), ("50\\%", "50"), ("x = 5", "5"),
         ("\\sqrt{4}", "2"), ("2\\sqrt{3}", "\\sqrt{12}"), ("\\frac{\\sqrt{2}}{2}", "\\frac{1}{\\sqrt{2}}"), ("(1, 2)", "(1,2)"),
         ("\\left(1,2\\right)", "(1, 2)"), ("[0, \\infty)", "[0,\\infty)"), ("\\frac12", "0.5"), ("5 \\text{ cm}", "5"), ("30^\\circ", "30"),
         ("2\\pi", "6.283185307179586"), ("2, 1", "1, 2"), ("(x+1)^2", "x^2+2x+1"), ("\\frac{x^2-1}{x-1}", "x+1"), ("10", "10 dollars"),
         ("3.1416", "3.14"), ("2\\frac{1}{2}", "2.5"), ("1{,}000", "1000"), ("\\text{Monday}", "Monday")]
DIFFERENT = [("\\frac{1}{3}", "0.3"), ("(1,2)", "[1,2]"), ("(1,2)", "(2,1)"), ("5", "6"), ("\\sqrt{2}", "1.5"), ("x+1", "x+2"), ("", "5"),
             ("12", "21"), ("(1,2,3)", "(1,2)"), ("0.5", "5")]
FINITE = ["\\frac{14}{3}", "9", "0", "-5", "1.5", "\\sqrt{2}", "\\pi", "(3, 4)", "[1, 2)", "x^2+1", "p - q"]


@pytest.mark.parametrize("a,b", EQUAL)
def test_equal_answers(a, b):
    assert M.equivalent(a, b)


@pytest.mark.parametrize("a,b", DIFFERENT)
def test_different_answers(a, b):
    assert not M.equivalent(a, b)


@pytest.mark.parametrize("answer", ["\\infty", "-\\infty", "oo", "zoo", "nan", "\\infty + 1", "2\\infty", "\\pm\\infty", "\\frac{1}{0}",
                                    "\\infty - \\infty", "(-\\infty, \\infty)", "\\text{undefined}", "\\mathbb{R}", "10^{1000}", "1e308"])
def test_no_answer_matches_every_number(answer):
    """In an early run \\boxed{\\infty} was equal to every finite answer, and the policy collapsed onto it."""
    assert not [gold for gold in FINITE if M.equivalent(answer, gold)]


def test_infinity_matches_itself_only():
    for a, b in [("\\infty", "\\infty"), ("oo", "\\infty"), ("(-\\infty, 3)", "(-\\infty,3)")]:
        assert M.equivalent(a, b)
    assert not M.equivalent("\\infty", "-\\infty") and not M.equivalent("(-\\infty, 3)", "(-\\infty, 4)")


def test_literals_with_400_digits():
    """They overflow a float, so a comparison of floats would call all of them equal."""
    nines = "9" * 400
    assert M._to_float(nines) is None
    assert M.equivalent(nines, nines) and not M.equivalent(nines, "5") and not M.equivalent(nines, "8" * 400)


def test_timeout_cuts_off_code_that_catches_exceptions():
    """sympy catches Exception in many places. A timeout of that class once let a training step hang for half an hour."""
    def slow():
        end = time.time() + 20
        while time.time() < end:
            try:
                time.sleep(0.05)
            except Exception:  # noqa: BLE001
                pass
        return "finished"
    t = time.time()
    assert M.run_with_timeout(slow, 0.5, "cut off") == "cut off" and time.time() - t < 5


def test_slow_expressions_return():
    t = time.time()
    M.equivalent("(x+1)^{999}", "x^{999}+1")
    M.equivalent("2^{n}-1", "\\sum_{k=0}^{n-1} \\binom{n}{k}\\frac{(-1)^k}{k!^2} x^k")
    assert time.time() - t < 30


# Harmless, but each one would run Python code, or reach an object that can, if it got to eval.
CODE = ["eval(chr(49)+chr(43)+chr(49))", "chr(50)", "len(dir())", "int(2)", "().__class__", "x.__class__", "pi.evalf()", "x1.real", "5..real",
        "__import__", "(lambda: 2)()", "lambda x: 2", "'2'", "[2][0]", "x[0]", "1 if 1 else 2", "2 or 3", "x == x", "sympify(2)", "S(2)", "N(2)",
        "Symbol(2)", "Integer(2)", "open(2)", "globals()"]


@pytest.mark.parametrize("text", CODE)
def test_code_in_an_answer_is_not_parsed(text):
    assert not M._allowed(text) and M._to_sympy(text) is None


def test_code_in_a_box_gets_no_reward():
    assert M.score({"answer": "2"}, "\\boxed{eval(chr(49)+chr(43)+chr(49))}")["reward"] == 0.0


def test_the_parser_sees_only_listed_names():
    names = M._namespace()
    assert names["__builtins__"] == {} and not {"eval", "exec", "open", "getattr", "sympify", "lambdify", "S"} & set(names)


@pytest.mark.parametrize("text", ["\\frac{\\pi}{4}\\ln2", "x(x+1)", "\\binom{5}{2}", "5!", "7!!", "\\max(1,2)", "\\log_{2} 8", "\\Omega t", "a_1 + b", "1.5x^{2}"])
def test_normal_answers_are_still_parsed(text):
    assert M._to_sympy(M.normalize(text)) is not None


@pytest.mark.parametrize("text", ["9^{9^{9^{9}}}", "9**9**9", "((9^9)^{99})^{9999}", "(10^{8})!", "\\binom{10^8}{5}", "2^{-999999999}", "1e999999999", "(x+1)^{500000}",
                                  "(" * 5000 + "1" + ")" * 5000, "\\lfloor e^{10^{9}} \\rfloor", "factorial(10**8)"])
def test_huge_answers_return_at_once(text):
    """One operation on huge integers cannot be interrupted, so the timeout does not help."""
    t = time.time()
    assert M.too_big(text) and not M.equivalent(text, "5") and time.time() - t < 5


@pytest.mark.parametrize("text", ["2^{2010}", "3^{2005}-1", "2018!", "\\binom{2008}{1004}", "10^{1000}", "x^{10^{10}}", "(x+1)^{999}", "(-1)^{2019 \\cdot 1009}"])
def test_normal_powers_are_not_too_big(text):
    assert not M.too_big(text)


def test_long_digits_in_a_fraction_do_not_raise():
    for text in ("\\frac{" + "1" * 400 + "}{3}", "\\frac{" + "1" * 5000 + "}{3}"):
        assert not M.equivalent(text, "5")


def test_only_the_last_box_counts():
    item = {"answer": "5"}
    assert M.last_boxed("\\boxed{\\frac{1}{2}} and \\fbox{7}") == "7" and M.last_boxed("\\boxed{1") is None
    for reply in ("so \\boxed{5}.", "\\boxed{4} then \\boxed{5}"):
        assert M.score(item, reply)["reward"] == 1.0
    for reply in ("The answer is 5.", "#### 5", "300 / 60 = 5", "\\boxed{4} no, 5", "\\boxed{5} then \\boxed{4}", ""):
        result = M.score(item, reply)
        assert result["reward"] == 0.0 and not result["success"]


# ------------------------------------------------------------------------------------------------ loops
def words(n, seed=0):
    rng = random.Random(seed)
    return " ".join(f"w{rng.randrange(400)}" for _ in range(n))


@pytest.mark.parametrize("text", [words(60) + " red scarf" * 40,
                                  words(100) + " So the total is 5 + 3 = 8 and we multiply by 2 to get 16." * 12,
                                  words(80) + "\n" + "\\[ x = \\frac{105}{90} \\times 100 \\]\n" * 8])
def test_repeated_text_is_degenerate(text):
    assert loops.is_degenerate(text)[0]


def test_token_ids():
    rng = random.Random(0)
    ids = [rng.randrange(32000) for _ in range(500)]
    assert loops.is_degenerate(ids) == (False, "")
    assert loops.is_degenerate(ids + [7, 8, 9] * 80) == (True, "tail_period")
    assert loops.is_degenerate(ids[:30] + [1, 2] * 5) == (False, "")      # too short to judge
    assert loops.is_degenerate(ids, "length") == (True, "unfinished")
    blocks = [ids[:90], ids[90:180], ids[:90], ids[90:180], ids[:90], ids[90:180]]
    assert loops.distinct_ratio(sum(blocks, [])) < 0.5


def test_ordinary_text_is_not_degenerate():
    assert loops.is_degenerate("Let x be the number of pears. Then 3x + 4 = 19, so x = 5. Check: 3*5 + 4 = 19. So \\boxed{5}.") == (False, "")
    assert not loops.is_degenerate(" ".join(f"{i} + {i + 1} = {2 * i + 1}." for i in range(1, 40)))[0]


# ------------------------------------------------------------------------------------------------ instruction following
PROMPT = "Write a short note about rivers."
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer"}}}
OBJECT = {"schema": json.dumps(SCHEMA)}
ROWS = {"schema": json.dumps({"type": "array", "items": SCHEMA})}
ROOT = {"schema": json.dumps({"type": "object", "properties": {"root": SCHEMA}})}
CALENDAR = {"exp_cal_state": {"0": {"event_id": 0, "duration": 60, "constraint": "between 10am and 11:30am", "min_time": "09:00",
                                    "max_time": "16:00"}}}
EVENT = '[{"event_id": 0, "event_name": "call", "start_time": "%s", "duration": 60}]'

# Every constraint id of the release pool: (id, kwargs, reply that meets it, reply that does not)
CONSTRAINTS = [
    ("keywords:existence", {"keywords": ["alpha", "beta"]}, "alpha and beta", "only alpha"),
    ("keywords:frequency", {"keyword": "pear", "frequency": 2, "relation": "at least"}, "pear pear plum", "pear plum"),
    ("keywords:forbidden_words", {"forbidden_words": ["mud"]}, "clean water", "some mud here"),
    ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "at least"}, "zoo zebra", "zoo"),
    ("keywords:word_once", {"keyword": "river"}, "one river here", "a river and a river"),
    ("keywords:word_count_different_numbers", {"keyword": "river", "frequency": 3, "relation": "at least"}, "river river river", "river"),
    ("keywords:exclude_word_harder", {"keyword": "river"}, "riverside path", "the river path"),
    ("keywords:no_adjacent_consecutive", {}, "apple cat", "apple bat"),
    ("keywords:palindrome", {}, "keep it level please", "no such word"),
    ("keywords:start_end", {}, "Rivers feed other rivers", "Rivers feed lakes"),
    ("language:response_language", {"language": "es"}, "Esta es una frase sobre los ríos y las montañas que hay cerca de mi casa.",
     "This is a sentence about the rivers and mountains near my house."),
    ("length_constraints:number_sentences", {"num_sentences": 3, "relation": "less than"}, "One. Two.", "One. Two. Three. Four."),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "a b\n\n***\n\nc d", "a b c d"),
    ("length_constraints:number_words", {"num_words": 5, "relation": "at least"}, "one two three four five", "too short"),
    ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"},
     "first part\n\nsecond part", "first part\n\nthird part"),
    ("letters:letter_counting", {"N": 4, "relation": "less than"}, "a b c", "a b c d"),
    ("letters:letter_counting2", {"letter": "z", "let_frequency": 1, "let_relation": "less than"}, "a river", "a zoo"),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Dear [name] at [address]", "Dear [name]"),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hello.\nP.S. bye", "Hello bye"),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* a\n* b", "* a\n* b\n* c"),
    ("detectable_format:constrained_response", {}, "My answer is yes.", "I do not know"),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*one* and *two*", "*one* only"),
    ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2}, "Section 1\nx\nSection 2\ny", "just text"),
    ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "not json"),
    ("detectable_format:title", {}, "<<My Title>>\ntext", "no title"),
    ("detectable_format:square_brackets", {}, "[a] [b]", "[a] b"),
    ("detectable_format:bigram_wrapping", {}, "<<deep river>> <<cold lake>>", "deep river"),
    ("detectable_format:sentence_hyphens", {}, "Rivers flow.-Lakes rest.", "Rivers flow. Lakes rest."),
    ("combination:two_responses", {}, "answer one\n******\nanswer two", "single answer"),
    ("combination:repeat_prompt", {"prompt_to_repeat": PROMPT}, PROMPT + "\nRivers are long.", "Rivers are long."),
    ("startend:end_checker", {"end_phrase": "That is all."}, "Rivers are long. That is all.", "Rivers are long."),
    ("startend:quotation", {}, '"wrapped in quotes"', "not wrapped"),
    ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "less than"}, "ONE two three", "ONE TWO THREE"),
    ("change_case:english_capital", {}, "THE RIVER IS LONG AND THE WATER IS COLD", "The river is long and the water is cold"),
    ("change_case:english_lowercase", {}, "the river is long and the water is cold", "The river is long and the water is cold"),
    ("punctuation:no_comma", {}, "no commas here", "a, b"),
    ("punctuation:punctuation_dot", {}, "no dots here", "a dot."),
    ("punctuation:punctuation_exclamation", {}, "calm", "wow!"),
    ("paragraphs:paragraphs", {}, "one *** two", "one two"),
    ("paragraphs:paragraphs2", {}, "one\n\ntwo", "one two"),
    ("first_word:first_word_sent", {"first_word": "Rivers"}, "Rivers flow. Rivers bend.", "Rivers flow. Lakes rest."),
    ("first_word:first_word_answer", {"first_word": "Rivers"}, "Rivers flow. Lakes rest.", "Lakes rest."),
    ("last_word:last_word_sent", {"last_word": "water"}, "Rivers carry water. Lakes hold water.", "Rivers carry water. Lakes rest."),
    ("last_word:last_word_answer", {"last_word": "water"}, "Lakes rest. Rivers carry water.", "Rivers flow."),
    ("copy:repeat_phrase", {"phrase": "The slow river bends east", "small_n": 2}, "The slow creek bends east, The slow stream bends east",
     "The slow river bends east"),
    ("copy:copy", {"prompt_to_repeat": PROMPT}, PROMPT.upper(), "Rivers are long."),
    ("copy:copying_simple", {"prompt_to_repeat": PROMPT}, PROMPT, PROMPT + " Rivers are long."),
    ("copy:copying_multiple", {"prompt_to_repeat": PROMPT, "N": 2}, PROMPT + "\n******\n" + PROMPT, PROMPT),
    ("new:copy_span_idx", {"prompt_to_repeat": PROMPT, "n_start": 8, "n_end": 12}, "short", "note"),
    ("count:lowercase_counting", {"N": 2}, "go go stop stop", "go go go"),
    ("count:counting_composition", {"n_sent": 2, "n_words": 2}, "Rivers flow. Lakes rest.\n* * *\nBirds sing. Fish swim.\n* * *\nWe walk. They run.",
     "Rivers flow. Lakes rest."),
    ("count:count_unique", {}, "every single word differs here", "same same"),
    ("count:count_increment_word", {"keyword1": "river", "keyword2": "lake"}, "a river, a lake and a lake", "a river and a lake"),
    ("freeform:regex", {"verify_regex": ["^\\* .+"], "verify_min_matches": 2}, "* a\n* b", "* a\nplain"),
    ("freeform:inline_prose", {"verify_regex": ["\\*[^*]+\\*"], "verify_min_matches": 2}, "*a* x\n*b* y", "*a* and *b*"),
    ("citation:string_match", {"patterns": ["\\{ref:\\d+\\}"], "expected_markers": ["{ref:6}"]}, "x {ref:6} y", "x {ref:6} {ref:7}"),
    ("calendar:state", CALENDAR, "Here it is: " + EVENT % "10:00", EVENT % "11:00"),
    ("structured_output:json", OBJECT, '{"name": "a", "n": 3}', '{"name": "a", "n": "x"}'),
    ("structured_output:yaml", OBJECT, "name: a\nn: 3\n", "name: a\n"),
    ("structured_output:toml", OBJECT, 'name = "a"\nn = 3\n', 'name = "a"\nn = 3\nz = 1\n'),
    ("structured_output:xml", ROOT, "<root><name>a</name><n>3</n></root>", "<root><name>a</name><n>three</n></root>"),
    ("structured_output:csv", ROWS, "name,n\na,3\nb,4\n", "name,n\na,x\n"),
]


def if_item(*constraints):
    return {"id": "t", "domain": "if", "prompt": PROMPT, "constraints": [{"id": i, "kwargs": kw} for i, kw in constraints]}


@pytest.mark.parametrize("cid,kwargs,good,bad", CONSTRAINTS, ids=[c[0] for c in CONSTRAINTS])
def test_constraint(cid, kwargs, good, bad):
    item = if_item((cid, kwargs))
    assert ifeval.score(item, good)["reward"] == 1.5 and ifeval.score(item, good)["success"]
    assert ifeval.score(item, bad)["reward"] == 0.0 and not ifeval.score(item, bad)["success"]


def test_constraint_list_matches_the_pool():
    assert len({c[0] for c in CONSTRAINTS}) == len(CONSTRAINTS) == 62
    assert {c[0] for c in CONSTRAINTS} <= ifeval.supported_ids()


def test_a_code_fence_breaks_a_structured_output():
    assert not ifeval.score(if_item(("structured_output:json", OBJECT)), '```json\n{"name": "a", "n": 3}\n```')["success"]


def test_share_bonus_and_kwargs_without_value():
    item = if_item(("punctuation:no_comma", {"num_words": None}), ("change_case:english_lowercase", {}))
    result = ifeval.score(item, "the river is long, and the water is cold")
    assert result["parts"]["per_constraint"] == [False, True] and result["reward"] == 0.5 and not result["success"]
    assert ifeval.score(item, "the river is long and the water is cold")["reward"] == 1.5


def test_thinking_is_ignored_and_an_empty_reply_meets_nothing():
    item = if_item(("punctuation:no_comma", {}))
    assert ifeval.score(item, "<think>first, second</think>no comma")["success"]
    assert ifeval.score(item, "  \n")["reward"] == ifeval.score(item, "<think>x</think>")["reward"] == 0.0


def test_unknown_constraint_raises():
    with pytest.raises(ValueError, match="unknown constraint id"):
        ifeval.score(if_item(("no:such_id", {})), "x")


def test_missing_arguments_are_drawn_the_same_way_every_time():
    """`relation` is missing, so the checker draws it. The draw depends on the constraint and the prompt only."""
    def check(prompt):
        return ifeval.check_one("length_constraints:number_words", {"num_words": 30}, "word " * 10, prompt)
    prompts = [f"prompt {i}" for i in range(16)]
    first = [check(p) for p in prompts]
    assert set(first) == {True, False}
    state, results = random.getstate(), {}

    def work(k):
        results[k] = [check(p) for p in prompts]
    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(results[k] == first for k in range(4))
    for seed in range(5):
        random.seed(seed)
        assert [check(p) for p in reversed(prompts)] == first[::-1]
    random.setstate(state)


# ------------------------------------------------------------------------------------------------ dispatch
def test_strip_markers():
    assert dispatch.strip_markers("a<|endoftext|> <|endoftext|>\n") == "a"
    assert dispatch.strip_markers("mid <|endoftext|> text") == "mid <|endoftext|> text"
    assert dispatch.strip_markers("a \n") == "a \n" and dispatch.strip_markers("<|endoftext|>") == ""


def test_strip_eos_on_and_off():
    item, good = if_item(("structured_output:json", OBJECT)), '{"name": "a", "n": 3}'

    def success(reply, strip_eos):
        return dispatch.score_batch([item], [reply], ["eos"], [None], strip_eos)[0]["success"]
    assert success(good, True) and success(good, False)
    assert success(good + "<|endoftext|>", True) and success(good + "\n<|endoftext|>\n", True)
    assert not success(good + "<|endoftext|>", False)                     # as in the release runs rl_math and rl_agentic_code
    assert not success('{"name": "a"}<|endoftext|>', True)


def test_dispatch_order_and_degenerate_replies():
    math, rule = {"domain": "math", "answer": "5"}, if_item(("punctuation:no_comma", {}))
    good = "so \\boxed{5}"
    out = dispatch.score_batch([math, rule, math, math, math], [good, "no comma", good, good, "\\boxed{6}"], ["eos", "eos", "length", "eos", "eos"],
                               [{}, {}, {}, {"token_ids": [1, 2] * 60}, {"token_ids": [1, 2, 3], "math_strict": True}], True)
    assert [r["reward"] for r in out] == [1.0, 1.5, 0.0, 0.0, 0.0]
    assert [r["parts"]["degenerate"] for r in out] == ["", "", "unfinished", "tail_period", ""]


def test_dispatch_refuses_what_it_cannot_score():
    with pytest.raises(ValueError, match="math_strict"):
        dispatch.score_batch([{"domain": "math", "answer": "5"}], ["5"], ["eos"], [{"math_strict": False}], True)
    with pytest.raises(ValueError, match="unknown domain"):
        dispatch.score_batch([{"domain": "agentic"}], ["5"], ["eos"], [{}], True)


# ------------------------------------------------------------------------------------------------ preflight
TOOL = {"name": "depth", "description": "Depth of a river.", "parameters": {"type": "object", "properties": {"river": {"type": "string"}},
                                                                              "required": ["river"]}}


def call(river):
    return {"calls": [{"name": "depth", "arguments": {"river": river}}], "outputs": ["3 m"]}


@pytest.fixture
def pools(tmp_path):
    """Writes small pools where the configs read them and returns a function that replaces the items of one domain."""
    episode = {"kind": "chain", "steps": [call("Rhine"), call("Elbe"), {"message": "Both are 3 m deep."}]}
    items = {"math": {"answer": "5"}, "code": {"tests": ["assert True"]}, "if": {"constraints": [{"id": "punctuation:no_comma", "kwargs": {}}]},
             "agentic": {"messages": [{"role": "user", "content": "How deep are they?"}], "tools": [TOOL], "expected": episode, "meta": {}},
             "agentic_mt": {"spec": {"tier": 1}, "meta": {"tier": 1}}}

    def write(domain, **changes):
        folder = tmp_path / ("agentic_sim/rl" if domain == "agentic_mt" else f"rl/{domain}")
        folder.mkdir(parents=True, exist_ok=True)
        for split in ("train", "panel"):
            (folder / f"{split}.jsonl").write_text(json.dumps({"id": f"{domain}-{split}", "prompt_text": "p", **items[domain], **changes}) + "\n")
    for domain in items:
        write(domain)
    write.root = tmp_path / "rl"
    return write


@pytest.fixture
def run_preflight(monkeypatch, pools, capsys):
    """Runs main without the two checks that need Linux, on a shipped config. Returns the exit code and the names of the failed checks."""
    monkeypatch.setenv("DATA_DIR", str(pools.root.parent))
    monkeypatch.setenv("RUN_DIR", str(pools.root.parent / "runs"))
    monkeypatch.setattr(preflight, "check_sandbox", lambda: "")
    monkeypatch.setattr(preflight, "check_rewards", lambda: "")

    def run(config="rl_joint", *options):
        status = preflight.main(["--config", str(CONFIGS / f"{config}.json"), *options])
        return status, [line.split()[1].rstrip(":") for line in capsys.readouterr().out.splitlines() if "FAILED" in line]
    return run


def test_preflight_passes(run_preflight):
    assert run_preflight() == (0, [])


def test_preflight_fails_when_the_sandbox_fails(run_preflight, monkeypatch):
    def broken():
        raise RuntimeError("no lockdown")
    monkeypatch.setattr(preflight, "check_sandbox", broken)
    assert run_preflight() == (1, ["sandbox"])


def test_preflight_finds_an_unknown_constraint(run_preflight, pools):
    pools("if", constraints=[{"id": "no:such_id", "kwargs": {}}])
    assert run_preflight() == (1, ["constraints"])


def test_preflight_finds_an_episode_that_cannot_be_solved(run_preflight, pools):
    pools("agentic", tools=[dict(TOOL, name="other")])
    assert run_preflight() == (1, ["replay"])


@pytest.mark.parametrize("content", ["", '{"id": "x"\n', '{"id": "x", "prompt_text": "p"}\n', "[]\n", None])
def test_preflight_finds_a_bad_file(run_preflight, pools, content):
    path = pools.root / "math" / "panel.jsonl"
    path.unlink() if content is None else path.write_text(content)
    status, failed = run_preflight()
    assert status == 1 and "pools" in failed


def test_preflight_finds_a_file_with_blank_lines_only(run_preflight, pools):
    (pools.root / "math" / "panel.jsonl").write_text("\n\n")
    status, failed = run_preflight()
    assert status == 1 and "pools" in failed


@pytest.mark.parametrize("tests", [[{"asserts": "assert True"}], [{"input": "1"}], ["assert True", {}]])
def test_preflight_finds_a_code_item_with_unknown_tests(run_preflight, pools, tests):
    pools("code", tests=tests)
    status, failed = run_preflight()
    assert status == 1 and "pools" in failed


def test_preflight_reads_the_simulator_pool(run_preflight, pools):
    pools("agentic_mt", spec={})
    assert run_preflight() == (1, ["pools"])
    shutil.rmtree(pools.root.parent / "agentic_sim")
    assert run_preflight() == (1, ["pools"])


def test_preflight_needs_only_the_pools_of_the_config(run_preflight, pools):
    for domain in ("code", "if", "agentic"):
        shutil.rmtree(pools.root / domain)
    shutil.rmtree(pools.root.parent / "agentic_sim")
    assert run_preflight("rl_math") == (0, [])
    assert run_preflight("rl_agentic_code") == (1, ["pools", "replay"])
    assert run_preflight("rl_joint", "--domains", "math") == (0, [])
