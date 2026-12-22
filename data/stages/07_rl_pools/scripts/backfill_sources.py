#!/usr/bin/env python3
"""Step 1 of the backfill: read the 14 added sources into the item format of build_sources.py.
usage: backfill_sources.py [source ...]   (default: all sources) -> $RL_WORK/backfill/stage/<source>.jsonl and <source>.stats.json

Code items carry up to three `ref_candidates` (Python reference programs). backfill.py select keeps the one that passed all tests."""
import ast, collections, glob, json, os, re, sys
from build_sources import BOXED, CODE_FMT, STDIO_FMT, _tools_from_rec, item
from common import BF_STAGE, DL, FIRST, NPROC, STAGE, T, jdump, jl_read, jl_write, norm_text, norm_tool, run_jobs, validate_call

MAX_TESTS, MAX_TEST_BYTES, MAX_ITEM_TEST_BYTES, MAX_REFS = 20, 50_000, 200_000, 3


# =============================================================================================== MATH
def math_item(st, src, rid, q_src, q, ans, alt=(), ref=None, **meta):
    q = T.clean(q or ""); a = str(ans if ans is not None else "").strip()
    if not q: st["empty_question"] += 1; return None
    if not a: st["no_answer"] += 1; return None
    return item(src, rid, "math", q_src, [dict(role="user", content=q + BOXED)], "on", alt=list(alt) + [q], answer=a,
                ref_solution=(ref or None) and ref[:6000], meta=dict(answer_format="boxed", **meta))


def src_deepmath(st):
    import pyarrow.parquet as pq
    for p in sorted(glob.glob(f"{DL}/zwhe99__DeepMath-103K/data/*.parquet")):
        for i, r in enumerate(pq.read_table(p, columns=["question", "final_answer", "difficulty", "topic"]).to_pylist()):
            st["rows"] += 1
            it = math_item(st, "DeepMath-103K", f"{os.path.basename(p)[:-8]}/{i}", r["question"], r["question"], r["final_answer"],
                           difficulty=r["difficulty"], topic=r["topic"])
            if it: yield it


DAPO_PRE = re.compile(r"^\s*Solve the following math problem step by step\. The last line of your response should be of the form Answer: \$Answer \(without quotes\) where \$Answer is the answer to the problem\.\s*", re.S)
DAPO_SUF = re.compile(r"\s*Remember to put your answer on its own line after \"Answer:\"\.?\s*$", re.S)


def src_dapo(st):
    import pyarrow.parquet as pq
    seen = set()
    t = pq.read_table(f"{DL}/BytedTsinghua-SIA__DAPO-Math-17k/data/dapo-math-17k.parquet")
    for r in t.to_pylist():
        st["rows"] += 1; idx = r["extra_info"]["index"]
        if idx in seen: st["repeat_row"] += 1; continue
        seen.add(idx); raw = r["prompt"][0]["content"]; q = DAPO_SUF.sub("", DAPO_PRE.sub("", raw))
        if q == raw: st["unparsed_prompt"] += 1; continue
        it = math_item(st, "DAPO-Math-17k", idx, raw, q, r["reward_model"]["ground_truth"])
        if it: yield it


def src_polaris(st):
    for i, r in enumerate(jl_read(f"{DL}/POLARIS-Project__Polaris-Dataset-53K/polaris-data-53K.jsonl")):
        st["rows"] += 1
        it = math_item(st, "Polaris-Dataset-53K", i, r["problem"], r["problem"], r["answer"], difficulty=r.get("difficulty"))
        if it: yield it


def src_acereason(st):
    for i, r in enumerate(jl_read(f"{DL}/nvidia__AceReason-Math/math.jsonl")):
        st["rows"] += 1
        it = math_item(st, "AceReason-Math", i, r["problem"], r["problem"], r["answer"])
        if it: yield it


def src_cascade(st):
    for i, r in enumerate(json.load(open(f"{DL}/nvidia__Nemotron-Cascade-RL-Math/math.json"))):
        st["rows"] += 1
        it = math_item(st, "Nemotron-Cascade-RL-Math", i, r["problem"], r["problem"], r["answer"], origin=r.get("source"))
        if it: yield it


def src_omr_rl(st):
    for i, r in enumerate(jl_read(f"{DL}/nvidia__Nemotron-RL-math-OpenMathReasoning/train.jsonl")):
        st["rows"] += 1; u = r["responses_create_params"]["input"][0]["content"]
        it = math_item(st, "Nemotron-RL-math-OpenMathReasoning", i, u, r["question"], r["expected_answer"], alt=[r["question"]])
        if it: yield it


def src_deepscaler(st):
    for i, r in enumerate(json.load(open(f"{DL}/agentica-org__DeepScaleR-Preview-Dataset/deepscaler.json"))):
        st["rows"] += 1
        it = math_item(st, "DeepScaleR-Preview", i, r["problem"], r["problem"], r["answer"], ref=r.get("solution"))
        if it: yield it


# =============================================================================================== CODE
PY_BLOCK = re.compile(r"```(?:python|py|Python|python3)\s*\n(.*?)```", re.S)


def last_py(text):
    if not text: return None
    t = text.split("</think>")[-1]
    m = PY_BLOCK.findall(t)
    return m[-1].strip() if m else None


def _s(x):
    if isinstance(x, list): return "\n".join(map(str, x))
    return str(x)


def cap_stdio(st, cases):
    out, tot = [], 0
    for c in cases:
        i, o = _s(c[0]), _s(c[1])
        n = len(i) + len(o)
        if n > MAX_TEST_BYTES: st["test_too_big"] += 1; continue
        if tot + n > MAX_ITEM_TEST_BYTES: break
        out.append(dict(input=i, output=o)); tot += n
        if len(out) >= MAX_TESTS: break
    return out


def trivial_stdio(tests):
    outs = [norm_text(t["output"]) for t in tests]
    return len(set(outs)) <= 1


def code_stdio_item(st, src, rid, q_src, q, cases, refs, alt=(), **meta):
    q = T.clean(q or "")
    if not q: st["empty_question"] += 1; return None
    if "<image>" in q or re.search(r"!\[[^\]]*\]\(", q): st["has_image"] += 1; return None
    tests = cap_stdio(st, cases)
    if len(tests) < 2: st["lt2_tests"] += 1; return None
    if trivial_stdio(tests): st["trivial_tests_all_same_output"] += 1; return None
    refs = [r for r in dict.fromkeys(x for x in refs if x)][:MAX_REFS]
    return item(src, rid, "code", q_src, [dict(role="user", content=q + STDIO_FMT)], "on", alt=list(alt) + [q], tests=tests,
                ref_solution=None, ref_candidates=refs, meta=dict(entry_points=[], test_format="stdio", n_tests=len(tests), **meta))


def call_asserts(fn, starter, inputs, outputs):
    """TACO call-based tests -> python assert snippets. Expected values go through JSON so tuples == lists."""
    cls = re.search(r"^class\s+(\w+)", starter or "", re.M)
    call = f"{cls.group(1)}().{fn}" if cls and re.search(rf"def\s+{re.escape(fn)}\s*\(\s*self", starter or "") else fn
    out = []
    for a, e in zip(inputs, outputs):
        if not isinstance(a, list): return None
        try: ja, je = json.dumps(a), json.dumps(e)
        except Exception: return None
        if len(ja) + len(je) > MAX_TEST_BYTES: continue
        out.append(f"import json as _j\n_g = _j.loads(_j.dumps({call}(*_j.loads({ja!r}))))\n_e = _j.loads({je!r})\nassert _g == _e or [_g] == _e")
        if len(out) >= MAX_TESTS: break
    return out


def code_call_item(st, src, rid, q_src, q, fn, starter, inputs, outputs, refs, **meta):
    q = T.clean(q or "")
    if "<image>" in q: st["has_image"] += 1; return None
    tests = call_asserts(fn, starter, inputs, outputs)
    if not tests or len(tests) < 2: st["lt2_tests"] += 1; return None
    if len({json.dumps(o) for o in outputs[:len(tests)]}) <= 1: st["trivial_tests_all_same_output"] += 1; return None
    body = q + (f"\n\nUse this starter code:\n```python\n{starter.strip()}\n```" if (starter or "").strip() else "")
    body += f"\n\nYour code must define `{fn}`" + (" inside the class from the starter code" if "class " in (starter or "") else "") + " (the tests call it by name)."
    refs = [r for r in dict.fromkeys(x for x in refs if x)][:MAX_REFS]
    return item(src, rid, "code", q_src, [dict(role="user", content=body + CODE_FMT)], "on", alt=[q], tests=tests, ref_solution=None,
                ref_candidates=refs, meta=dict(entry_points=[fn], test_format="assert_lines", n_tests=len(tests), **meta))


def src_taco(st):
    for r in json.load(open(f"{DL}/likaixin__TACO-verified/taco_verified.json")):
        st["rows"] += 1
        if r.get("picture_num") not in (None, 0, "0"): st["has_picture"] += 1; continue
        try: io = json.loads(r["input_output"]) if isinstance(r["input_output"], str) else r["input_output"]
        except Exception: st["bad_io"] += 1; continue
        sols = sorted(r.get("solutions") or [], key=len)[:MAX_REFS]
        ins, outs = io.get("inputs") or [], io.get("outputs") or []
        if len(ins) != len(outs): st["io_len_mismatch"] += 1; continue
        meta = dict(difficulty=r.get("difficulty"), origin=r.get("source"), url=r.get("url"), tags=r.get("tags"))
        if io.get("fn_name"):
            it = code_call_item(st, "TACO-verified", r["id"], r["question"], r["question"], io["fn_name"], r.get("starter_code"), ins, outs, sols, **meta)
        else:
            it = code_stdio_item(st, "TACO-verified", r["id"], r["question"], r["question"], list(zip(ins, outs)), sols, **meta)
        if it: st["fmt_" + it["meta"]["test_format"]] += 1; yield it


S1_PRE = re.compile(r"^\s*Solve the following coding problem using the programming language python:\s*", re.S)
S1_SUF = re.compile(r"\s*(The input will be (given via stdin|stdin)[^\n]*\n*)?\s*Now solve the problem (by providing|and return) the code\.\s*$", re.S)


def _lit(s):
    try: return json.loads(s)
    except Exception: return ast.literal_eval(s)


def src_synthetic1(st):
    """PrimeIntellect/SYNTHETIC-1 verifiable_code, python prompts, stdin/stdout tests only. Refs: gold_standard_solution (python) +
    R1 responses with score == 1 (passed every test in the source's own verifier)."""
    import pyarrow.parquet as pq, pyarrow.compute as pc
    by = {}
    for p in sorted(glob.glob(f"{DL}/PrimeIntellect__SYNTHETIC-1/data/*.parquet")):
        t = pq.read_table(p, columns=["task_type", "problem_id", "source", "in_source_id", "prompt", "gold_standard_solution", "llm_response", "verification_info", "score", "metadata"])
        t = t.filter(pc.equal(t.column("task_type"), "verifiable_code"))
        for r in t.to_pylist():
            st["rows"] += 1
            if not S1_PRE.match(r["prompt"] or ""): st["not_python"] += 1; continue
            k = r["problem_id"]; cur = by.get(k)
            if cur is None:
                cur = by[k] = dict(r=r, refs=[])
                g = r["gold_standard_solution"] or ""
                gm = PY_BLOCK.findall(g)
                if gm: cur["refs"].append(gm[-1].strip())
            if (r["score"] or 0) >= 1.0:
                c = last_py(r["llm_response"])
                if c: cur["refs"].append(c)
    st["problems"] = len(by)
    for k, v in by.items():
        r = v["r"]
        try: vi = _lit(r["verification_info"])
        except Exception: st["bad_vi"] += 1; continue
        tcs = vi.get("test_cases") or []
        if not tcs or any(tc.get("type") != "stdin_stdout" for tc in tcs): st["not_all_stdio"] += 1; continue
        q = S1_SUF.sub("", S1_PRE.sub("", r["prompt"]))
        try: md = _lit(r["metadata"]) if r["metadata"] else {}
        except Exception: md = {}
        it = code_stdio_item(st, "SYNTHETIC-1", k, r["prompt"], q, [(tc["input"], tc["output"]) for tc in tcs], v["refs"],
                             origin=r["source"], in_source_id=r["in_source_id"], difficulty=md.get("difficulty") if isinstance(md, dict) else None)
        if it: yield it


NEMO_PRE = re.compile(r"^[\s\S]*?```python\n# Your code here\n```\s*", re.S)


def src_nemo_cc(st):
    import pyarrow.parquet as pq
    for p in sorted(glob.glob(f"{DL}/nvidia__Nemotron-RL-coding-competitive_coding/data/*.parquet")):
        for b in pq.ParquetFile(p).iter_batches(batch_size=256):
            for r in b.to_pylist():
                st["rows"] += 1; raw = r["responses_create_params"]["input"][0]["content"]
                q = NEMO_PRE.sub("", raw, count=1)
                ut = (r.get("verifier_metadata") or {}).get("unit_tests") or {}
                ins, outs = ut.get("inputs") or [], ut.get("outputs") or []
                if len(ins) != len(outs): st["io_len_mismatch"] += 1; continue
                it = code_stdio_item(st, "Nemotron-RL-coding-competitive_coding", r["hash_id"], raw, q, list(zip(ins, outs)), [],
                                     origin=f"{r['dataset']}/{r['source']}")
                if it: yield it


XC_TITLE = re.compile(r"^\s*#\s*(.+?)\s*\n")


def _xc_key(title, body):
    return norm_text(title) + "|" + " ".join(norm_text(body).split()[:30])


def src_xcoder(st):
    """IIGroup/X-Coder-RL-40k synthetic tasks (o3-mini tasks, Gemini-2.5-Pro tests). Ref candidates: the final code of the X-Coder-SFT-376k
    response whose query is the same task (matched by title + first 30 words), when one exists."""
    import pyarrow.parquet as pq
    sft = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{DL}/IIGroup__X-Coder-SFT-376k/data/*.parquet")):
        for b in pq.ParquetFile(p).iter_batches(batch_size=2048):
            for r in b.to_pylist():
                q = r["query"] or ""; lines = q.strip().split("\n", 1)
                if len(lines) < 2: continue
                c = last_py(r["response"])
                if c: sft[_xc_key(lines[0].lstrip("# "), lines[1])].append(c)
    st["sft_keys"] = len(sft)
    for p in sorted(glob.glob(f"{DL}/IIGroup__X-Coder-RL-40k/syn_rl_data/xcoder_data/sorted_by_passrate/*.parquet")):
        part = os.path.basename(p)[:-8]
        for b in pq.ParquetFile(p).iter_batches(batch_size=64):
            for r in b.to_pylist():
                st["rows"] += 1; q = r["problem"] or ""
                if r.get("type") != "stdin_stdout": st["not_stdio"] += 1; continue
                try: io = json.loads(r["input_output"])
                except Exception: st["bad_io"] += 1; continue
                m = XC_TITLE.match(q); refs = sft.get(_xc_key(m.group(1), q[m.end():]), []) if m else []
                st["sft_ref_match"] += bool(refs)
                it = code_stdio_item(st, "X-Coder-RL-40k", f"{part}/{r['id']}", r["prompt"][0]["content"], q, list(zip(io.get("inputs") or [], io.get("outputs") or [])),
                                     refs, difficulty_part=part)
                if it: yield it


# =============================================================================================== AGENTIC
def src_synth_apigen(st):
    """argilla/Synth-APIGen-v0.1: query + candidate python-library tools + gold calls (APIGen pipeline: format / execution / semantic
    checks). Calls -> single-step AST item; a text answer with tools present -> no_call item."""
    import pyarrow.parquet as pq
    for r in pq.read_table(f"{DL}/argilla__Synth-APIGen-v0.1/data/train-00000-of-00001.parquet").to_pylist():
        st["rows"] += 1
        try: tl = json.loads(r["tools"]) if r["tools"] else []
        except Exception: st["bad_tools"] += 1; continue
        tools = _tools_from_rec(dict(tools=[t for t in (norm_tool(t) for t in tl) if t]))
        if not tools: st["no_tools"] += 1; continue
        try: ans = json.loads(r["answers"]); calls = [dict(name=c["name"], arguments=c.get("arguments") or {}) for c in ans]
        except Exception: ans = None; calls = None
        q = T.clean(r["query"])
        if not q: st["empty_query"] += 1; continue
        if calls:
            exp = dict(kind="chain", steps=[dict(calls=calls, outputs=None)]); ref = T.assistant_text("", calls)
        elif ans is None and (r["answers"] or "").strip():
            exp = dict(kind="no_call", steps=[dict(message=r["answers"].strip())]); ref = r["answers"].strip()
        else: st["no_answer"] += 1; continue
        st[f"items_{exp['kind']}"] += 1
        yield item("Synth-APIGen-v0.1", r["hash_id"][:16], "agentic", r["query"], [dict(role="user", content=q)], "off", tools=tools, expected=exp,
                   ref_solution=ref, meta=dict(env="single", generator=r.get("model_name"), n_calls=len(calls or [])))


def src_xlam_irrel(st):
    fs = glob.glob(f"{DL}/MadeAgents__xlam-irrelevance-7.5k/xlam-*.json")
    for x in json.load(open(fs[0])):
        st["rows"] += 1
        try: tl = json.loads(x["tools"]) if isinstance(x["tools"], str) else x["tools"]; ans = json.loads(x["answers"]) if isinstance(x["answers"], str) else x["answers"]
        except Exception: st["bad_json"] += 1; continue
        if ans: st["has_answer_calls"] += 1; continue
        tools = _tools_from_rec(dict(tools=[t for t in (norm_tool(t) for t in tl) if t]))
        if not tools: st["no_tools"] += 1; continue
        q = T.clean(x["query"])
        yield item("xlam-irrelevance-7.5k", x.get("id", st["rows"]), "agentic", x["query"], [dict(role="user", content=q)], "off", tools=tools,
                   expected=dict(kind="no_call", steps=[dict(message="(no suitable function: answer in text / ask for what is missing)")]), ref_solution=None, meta=dict(env="single"))


def src_toolace_rest(st):
    """Team-ACE/ToolACE items already staged + bench-decontaminated by the first build that only its cap of 8,000 items left out."""
    pool_ids = set()
    for sp in ("train", "panel"):
        for r in jl_read(f"{FIRST}/agentic/{sp}.jsonl"):
            if r["source"] == "ToolACE": pool_ids.add(r["meta"]["source_row"])
    rem = json.load(open(f"{STAGE}/decon/toolace.json"))["removed_ids"]
    for it in jl_read(f"{STAGE}/toolace.prep.jsonl"):
        st["rows"] += 1
        if it["rid"] in rem: st["orig_decon_removed"] += 1; continue
        if it["rid"] in pool_ids: st["already_in_pool"] += 1; continue
        tb = {t["name"]: t for t in it["tools"]}
        if any(validate_call(cl, tb) for s in it["expected"]["steps"] for cl in s.get("calls", [])): st["expected_schema_invalid"] += 1; continue
        it.pop("prompt_text", None); it["meta"].pop("n_prompt_tokens", None); it["meta"]["note"] = "ToolACE row dropped only by the original cap_source=8000"
        yield it


SOURCES = dict(cascade=src_cascade, polaris=src_polaris, deepmath=src_deepmath, dapo=src_dapo, acereason=src_acereason, omr_rl=src_omr_rl,
               deepscaler=src_deepscaler, taco=src_taco, synthetic1=src_synthetic1, nemo_cc=src_nemo_cc, xcoder=src_xcoder,
               synth_apigen=src_synth_apigen, xlam_irrel=src_xlam_irrel, toolace_rest=src_toolace_rest)


def run(name):
    st = collections.Counter()
    n = jl_write(f"{BF_STAGE}/{name}.jsonl", SOURCES[name](st))
    s = dict(st, emitted=n); jdump(s, f"{BF_STAGE}/{name}.stats.json"); print(name, json.dumps(s), flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or list(SOURCES)
    os.makedirs(BF_STAGE, exist_ok=True)
    big = [n for n in names if n in ("synthetic1", "xcoder", "taco", "nemo_cc")]; small = [n for n in names if n not in big]
    for _ in run_jobs(run, [(n,) for n in big + small], min(NPROC, 8)): pass
