#!/usr/bin/env python3
"""Step 1 of the first pool build: read every source, apply the hold-out rule and write one staged item per prompt.
usage: build_sources.py [source ...]      (default: all sources) -> $RL_WORK/stage/<source>.jsonl and <source>.stats.json

item = {src, rid, domain, ukey, alt_ukeys, messages, tools?, reasoning, answer|tests|constraints|expected, ref_solution, meta}
  ukey      = hash of the first user turn as it appears in the source row. The hold-out rule and the SFT and midtrain builds use the same key.
  alt_ukeys = hashes of other forms of the same prompt (problem field, stripped prefix, rendered user turn)."""
import ast, collections, glob, json, os, random, re, sys
from common import DL, RECIPE, STAGE, T, clean, jdump, jl_write, norm_tool, parse_args, run_jobs, ukey

BOXED = "\n\nPut your final answer within \\boxed{}."
CODE_FMT = "\n\nWrite your solution in Python and put the complete code in a single ```python code block."
STDIO_FMT = "\n\nRead the input from standard input and write the answer to standard output. Put the complete Python program in a single ```python code block."
NUM = re.compile(r"^\s*[-+]?(\d[\d,]*(\.\d+)?|\.\d+)(\s*/\s*\d+)?\s*%?\s*$")


def first_user(msgs):
    for m in msgs:
        if m.get("role") == "user": return m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
    return None


def item(src, rid, domain, u_src, messages, reasoning, alt=(), **kw):
    rendered_user = first_user(messages) or ""
    alts = sorted({ukey(a) for a in list(alt) + [rendered_user] if a} - {ukey(u_src)})
    return dict(src=src, rid=str(rid), domain=domain, ukey=ukey(u_src), alt_ukeys=alts, messages=messages, reasoning=reasoning, **kw)


# =============================================================================================== MATH
def src_math_v4(st):
    """nvidia/Nemotron-SFT-Math-v4 (cot+tir): ukey(first user turn) % 50 == 0, one item per problem (cot row preferred for the ref)."""
    import pyarrow.parquet as pq
    by = {}
    for p in sorted(glob.glob(f"{DL}/nvidia__Nemotron-SFT-Math-v4/data/*.parquet")):
        for b in pq.ParquetFile(p).iter_batches(batch_size=512, columns=["uuid", "problem", "expected_answer", "messages", "subset", "source"]):
            for r in b.to_pylist():
                st["rows"] += 1; u = first_user(r["messages"] or [])
                if u is None: st["no_user"] += 1; continue
                if ukey(u) % 50: continue
                st["holdout_rows"] += 1
                if not (r["expected_answer"] or "").strip(): st["no_answer"] += 1; continue
                k = ukey(r["problem"]); fin = next((m.get("content") for m in reversed(r["messages"]) if m.get("role") == "assistant" and (m.get("content") or "").strip()), "")
                cur = by.get(k)
                if cur is None: by[k] = dict(r=r, users={u}, ref=fin if r["subset"] == "cot" else "")
                else:
                    cur["users"].add(u)
                    if r["subset"] == "cot" and not cur["ref"]: cur["ref"] = fin
    for k, v in by.items():
        r = v["r"]; prob = T.clean(r["problem"])
        yield item("Nemotron-SFT-Math-v4", r["uuid"], "math", sorted(v["users"])[0], [dict(role="user", content=prob + BOXED)], "on",
                   alt=list(v["users"]) + [r["problem"]], answer=r["expected_answer"].strip(), ref_solution=(v["ref"] or "")[:6000] or None,
                   meta=dict(subset=r["subset"], origin=r["source"], answer_format="boxed"))


def src_rl_math_v2(st):
    for r in map(json.loads, open(f"{DL}/nvidia__Nemotron-RL-Math-v2/data/train.jsonl")):
        st["rows"] += 1; q = r["question"]
        if not (r.get("expected_answer") or "").strip(): st["no_answer"] += 1; continue
        ans = re.sub(r"^\s*\\\[\s*|\s*\\\]\s*$", "", r["expected_answer"].replace("\r", "")).strip()
        yield item("Nemotron-RL-Math-v2", r["uuid"], "math", q, [dict(role="user", content=T.clean(q))], "on", answer=ans, ref_solution=None,
                   meta=dict(verifier_type=r.get("verifier_type"), answer_raw=r["expected_answer"], answer_format="boxed"))


def src_openthink(st):
    """FloorIsAwake/OpenThink-v1.1 strict, ukey(question) % 5 == 0, agreeing solvers, numeric answers only (math-verify binary)."""
    for i, r in enumerate(map(json.loads, open(f"{DL}/FloorIsAwake__OpenThink-v1.1/data/openthink_strict.jsonl"))):
        st["rows"] += 1; q = r["question"]
        if ukey(q) % 5: continue
        st["holdout_rows"] += 1
        if r.get("agree") is False: st["disagree"] += 1; continue
        a = str(r.get("answer") or "").strip()
        if not NUM.match(a): st["non_numeric_answer"] += 1; continue
        yield item("OpenThink-v1.1", r.get("source_row", i), "math", q, [dict(role="user", content=T.clean(q) + BOXED)], "on", answer=a.replace(",", "") if re.match(r"^-?\d{1,3}(,\d{3})+$", a) else a,
                   ref_solution=r.get("trace"), meta=dict(category=r.get("category"), subtopic=r.get("subtopic"), answer_format="boxed"))


def src_libremath(st):
    for i, r in enumerate(map(json.loads, open(f"{DL}/opencerebral__LibreMath-v1/data/train.jsonl"))):
        st["rows"] += 1; q = r["problem"]
        if ukey(q) % 5: continue
        st["holdout_rows"] += 1
        a = str(r.get("answer") or "").strip()
        if not a: st["no_answer"] += 1; continue
        yield item("LibreMath-v1", i, "math", q, [dict(role="user", content=T.clean(q) + BOXED)], "on", answer=a, ref_solution=r.get("solution"),
                   meta=dict(grade=r.get("grade"), topic=r.get("topic"), answer_format="boxed"))


def src_gsm8k(st):
    """openai/gsm8k train, all 7,473 rows. A seeded shuffle marks some rows (recipe.json) as "heldout" in meta.rl_split, which fixes the row order."""
    import pyarrow.parquet as pq
    rows = pq.read_table(f"{DL}/openai__gsm8k/main/train-00000-of-00001.parquet").to_pylist()
    R = RECIPE["gsm8k_split"]; n = R["heldout"]; idx = list(range(len(rows))); random.Random(R["seed"]).shuffle(idx)
    for split, ids in (("rl_train", idx[n:]), ("heldout", idx[:n])):
        for i in sorted(ids):
            st["rows"] += 1; q, sol = rows[i]["question"], rows[i]["answer"]
            yield item("gsm8k/train", f"train-{i}", "math", q, [dict(role="user", content=T.clean(q) + BOXED)], "on",
                       answer=sol.split("####")[-1].strip().replace(",", "").strip(), ref_solution=sol, meta=dict(rl_split=split, answer_format="boxed"))


# =============================================================================================== CODE
DEF = re.compile(r"^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(|^class\s+([A-Za-z_]\w*)", re.M)


def entry_hint(prompt, sol, tests):
    """names defined at top level of the reference that the tests use; if the prompt never names them, add an explicit instruction."""
    names = [a or b for a, b in DEF.findall(sol or "")]
    used = [n for n in dict.fromkeys(names) if any(re.search(rf"\b{re.escape(n)}\b", t) for t in tests)]
    if not used: return None, None
    missing = [n for n in used if not re.search(rf"\b{re.escape(n)}\b", prompt)]
    if not missing: return used, ""
    return used, "\n\nYour code must define " + ", ".join(f"`{n}`" for n in used) + " (the tests call " + ("it" if len(used) == 1 else "them") + " by name)."


def src_oci(st):
    """nvidia/OpenCodeInstruct shards 0-2, ukey(input) % 20 == 0, keep the unit tests the reference passes (>= 3)."""
    import pyarrow.parquet as pq
    for p in sorted(glob.glob(f"{DL}/nvidia__OpenCodeInstruct/data/*.parquet")):
        for b in pq.ParquetFile(p).iter_batches(batch_size=2048):
            for r in b.to_pylist():
                st["rows"] += 1; q = r["input"]
                if ukey(q) % 20: continue
                st["holdout_rows"] += 1
                try: tests = json.loads(r["unit_tests"]); stat = json.loads(r["tests_execution_status"])
                except Exception: st["bad_tests_json"] += 1; continue
                tests = [t.strip() for t, s in zip(tests, stat) if s == "pass" and t.strip()]
                if len(tests) < 3: st["lt3_passing_tests"] += 1; continue
                m = re.search(r"```python\n(.*?)```", r["output"] or "", re.S); sol = m.group(1) if m else (r["output"] or "")
                used, hint = entry_hint(q, sol, tests)
                if used is None: st["no_entry_point"] += 1; continue
                yield item("OpenCodeInstruct", r["id"], "code", q, [dict(role="user", content=T.clean(q) + hint + CODE_FMT)], "on", tests=tests, ref_solution=sol,
                           meta=dict(entry_points=used, oci_domain=r["domain"], generation_algorithm=r["generation_algorithm"], avg_test_score=r["average_test_score"],
                                     shard=os.path.basename(p), test_format="assert_lines"))


class _SafeUnpickler(__import__("pickle").Unpickler):
    def find_class(self, module, name): raise ValueError(f"blocked global {module}.{name}")     # plain list/dict/str payloads only


def dolci_tests(gt):
    """ground_truth[0] is one of: JSON list of assert lines | JSON list of {input, output} stdio cases | base64(zlib(pickle)) stdio cases."""
    import base64, io, zlib
    g = gt[0] if isinstance(gt, (list, tuple)) else gt
    if g.startswith("eJ"): o = _SafeUnpickler(io.BytesIO(zlib.decompress(base64.b64decode(g)))).load()
    else: o = json.loads(g)
    if isinstance(o, str): o = json.loads(o)
    if isinstance(o, list) and o and all(isinstance(t, str) for t in o): return "assert_lines", [t.strip() for t in o if t.strip()]
    if isinstance(o, list) and o and all(isinstance(t, dict) and "input" in t and "output" in t for t in o):
        return "stdio", [dict(input=str(t["input"]), output=str(t["output"])) for t in o]
    raise ValueError("unknown test format")


def src_dolci_code(st):
    import pyarrow.parquet as pq
    for p in sorted(glob.glob(f"{DL}/allenai__Dolci-RL-Zero-Code-7B/data/*.parquet")):
        for r in pq.read_table(p).to_pylist():
            st["rows"] += 1; raw = r["prompt"]; q = re.sub(r"^\s*user:\s*", "", raw)
            if re.search(r"\n\s*assistant:", q): st["multi_turn_prompt"] += 1; continue
            try: fmt, tests = dolci_tests(r["ground_truth"])
            except Exception: st["bad_tests"] += 1; continue
            st[f"fmt_{fmt}"] += 1
            if fmt == "assert_lines":
                used, hint = entry_hint(q, r.get("solution") or "", tests)
                if used is None: used, hint = [], ""
                fmt_line = CODE_FMT
            else:
                used, hint = [], ""
                fmt_line = STDIO_FMT
            yield item("Dolci-RL-Zero-Code-7B", r["id"], "code", raw, [dict(role="user", content=T.clean(q) + hint + fmt_line)], "on", alt=[q], tests=tests,
                       ref_solution=r.get("solution") or None, meta=dict(entry_points=used, test_format=fmt))


# =============================================================================================== IF
def rcp_messages(inp):
    out = []
    for m in inp:
        r = m.get("role") or ("assistant" if m.get("type") == "message" else None)
        c = m.get("content")
        if isinstance(c, list): c = "".join(z.get("text", "") for z in c if isinstance(z, dict))
        if r in ("system", "developer"): out.append(dict(role="system", content=c or ""))
        elif r in ("user", "assistant"): out.append(dict(role=r, content=c or ""))
        else: return None
    return out


def src_if_multi(st):
    import pyarrow.parquet as pq
    for r in pq.read_table(f"{DL}/allenai__IF_multi_constraints_upto5/data/train-00000-of-00001.parquet").to_pylist():
        st["rows"] += 1; msgs = [dict(role=m["role"], content=m["content"]) for m in r["messages"]]
        if not msgs or msgs[-1]["role"] != "user": st["not_user_last"] += 1; continue
        try: gt = ast.literal_eval(r["ground_truth"])
        except Exception: st["bad_gt"] += 1; continue
        cons = []
        for g in gt if isinstance(gt, list) else [gt]:
            for iid, kw in zip(g["instruction_id"], g["kwargs"]): cons.append(dict(id=iid, kwargs=kw or {}))
        if not cons: st["no_constraints"] += 1; continue
        yield item("IF_multi_constraints_upto5", r["key"], "if", first_user(msgs), msgs, "off", constraints=cons, ref_solution=None,
                   meta=dict(ifm_dataset=r["dataset"], constraint_type=r["constraint_type"], verifier="ifeval_ifbench_ids"))


def src_so_v2(st):
    """two of the three subsets. The third, tool_calling_extraction (8,783 rows), is not used."""
    import pyarrow.parquet as pq
    for sub in ("direct_generation", "diversified_tasks"):
        for i, r in enumerate(pq.read_table(f"{DL}/nvidia__Nemotron-RL-Instruction-Following-Structured-Outputs-v2/{sub}/train-00000-of-00001.parquet").to_pylist()):
            st["rows"] += 1; msgs = rcp_messages(r["responses_create_params"]["input"])
            if not msgs or msgs[-1]["role"] != "user": st["bad_messages"] += 1; continue
            yield item("Nemotron-RL-Instruction-Following-Structured-Outputs-v2", f"{sub}/{i}", "if", first_user(msgs), msgs, "off",
                       constraints=[dict(id=f"structured_output:{r['schema_type']}", kwargs=dict(schema=r["schema_str"], schema_type=r["schema_type"]))], ref_solution=None,
                       meta=dict(subset=sub, problem_type=r.get("problem_type"), verifier=r["agent_ref"]["name"]))


def src_freeform(st):
    for i, r in enumerate(map(json.loads, open(f"{DL}/nvidia__Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1/ds2_freeform_train.jsonl"))):
        st["rows"] += 1; msgs = rcp_messages(r["responses_create_params"]["input"])
        if not msgs or msgs[-1]["role"] != "user": st["bad_messages"] += 1; continue
        v = r["verifier"]
        yield item("Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1", i, "if", first_user(msgs), msgs, "off",
                   constraints=[dict(id=f"freeform:{v.get('type')}", kwargs={k: x for k, x in v.items() if k != "type"})], ref_solution=None, meta=dict(verifier=r["agent_ref"]["name"]))


def src_citation(st):
    for i, r in enumerate(map(json.loads, open(f"{DL}/nvidia__Nemotron-RL-Instruction-Following-Citation-Formatting-v1/ds3_citation_train.jsonl"))):
        st["rows"] += 1; msgs = rcp_messages(r["responses_create_params"]["input"])
        if not msgs or msgs[-1]["role"] != "user": st["bad_messages"] += 1; continue
        v = r["verifier"]
        yield item("Nemotron-RL-Instruction-Following-Citation-Formatting-v1", i, "if", first_user(msgs), msgs, "off",
                   constraints=[dict(id=f"citation:{v.get('type')}", kwargs={k: x for k, x in v.items() if k != "type"})], ref_solution=None, meta=dict(verifier=r["agent_ref"]["name"]))


def src_calendar(st):
    for i, r in enumerate(map(json.loads, open(f"{DL}/nvidia__Nemotron-RL-Instruction-Following-Calendar-v2/train.jsonl"))):
        st["rows"] += 1; msgs = rcp_messages(r["responses_create_params"]["input"])
        if not msgs or msgs[-1]["role"] != "user": st["bad_messages"] += 1; continue
        yield item("Nemotron-RL-Instruction-Following-Calendar-v2", i, "if", first_user(msgs), msgs, "off",
                   constraints=[dict(id="calendar:state", kwargs=dict(exp_cal_state=r["exp_cal_state"]))], ref_solution=None,
                   meta=dict(verifier=r["agent_ref"]["name"], n_turns=sum(m["role"] == "user" for m in msgs)))


# =============================================================================================== AGENTIC
def _call(name, args):
    a = parse_args(args) if not isinstance(args, dict) else args
    return None if a is None else dict(name=str(name), arguments=a)


def resp_events(inp):
    """Responses-API input -> events: (sys|user|msg, text) | (call, {name, arguments}, call_id) | (out, text, call_id); reasoning dropped."""
    ev = []
    for m in inp:
        ty, r = m.get("type"), m.get("role")
        if ty == "reasoning": continue
        if ty == "function_call":
            c = _call(m["name"], m.get("arguments") or "{}")
            if c is None: return None
            ev.append(("call", c, m.get("call_id"))); continue
        if ty == "function_call_output": ev.append(("out", str(m.get("output") or "").strip(), m.get("call_id"))); continue
        c = m.get("content")
        if isinstance(c, list): c = "".join(z.get("text", "") for z in c if isinstance(z, dict))
        if r in ("system", "developer"): ev.append(("sys", c or "", None))
        elif r == "user": ev.append(("user", c or "", None))
        elif r == "assistant": ev.append(("msg", c or "", None))
        else: return None
    return ev


def events_to_messages(ev):
    """events -> chat messages; consecutive calls form one assistant turn (parallel calls), each output is one tool turn."""
    msgs, prev = [], None
    for e in ev:
        k = e[0]
        if k == "sys": msgs.append(dict(role="system", content=e[1]))
        elif k == "user": msgs.append(dict(role="user", content=e[1]))
        elif k == "msg": msgs.append(dict(role="assistant", content=e[1], tool_calls=[]))
        elif k == "call" and prev == "call": msgs[-1]["tool_calls"].append(e[1])
        elif k == "call": msgs.append(dict(role="assistant", content="", tool_calls=[e[1]]))
        elif k == "out": msgs.append(dict(role="tool", content=e[1]))
        prev = k
    return msgs


def chains(ev, max_call_steps=4):
    """agent-turn chains: start right after a user event, consume (calls -> outputs)* then a final message.
    -> list of (start index, steps) ; steps = [{calls, outputs}] + [{message}] (complete chains only)."""
    out = []
    for p in range(1, len(ev)):
        if ev[p - 1][0] != "user" or ev[p][0] not in ("call", "msg"): continue
        steps, i, ok = [], p, False
        while i < len(ev):
            if ev[i][0] == "msg": steps.append(dict(message=ev[i][1])); ok = True; break
            if ev[i][0] != "call": break
            cs, ids = [], []
            while i < len(ev) and ev[i][0] == "call": cs.append(ev[i][1]); ids.append(ev[i][2]); i += 1
            outs = {}
            while i < len(ev) and ev[i][0] == "out": outs[ev[i][2]] = ev[i][1]; i += 1
            if len(outs) != len(cs): break
            ol = [outs.get(c, None) for c in ids]
            if any(o is None for o in ol): ol = list(outs.values())
            steps.append(dict(calls=cs, outputs=ol))
        if not ok: continue
        ncall = sum("calls" in s for s in steps)
        if ncall > max_call_steps:       # keep the first max_call_steps call steps; the episode ends after them (no final-message check)
            steps = [s for s in steps if "calls" in s][:max_call_steps]
        out.append((p, steps))
    return out


def norm_tools(tl):
    out = []
    for t in tl or []:
        t = parse_args(t) if isinstance(t, str) else t
        if not isinstance(t, dict): continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict): t = t["function"]
        props = t.get("parameters") if t.get("parameters") is not None else t.get("params")
        if isinstance(props, str): props = parse_args(props) or {}
        out.append(dict(name=t.get("name"), description=t.get("description") or t.get("doc") or "", parameters=props or {}))
    return [t for t in out if t["name"]]


def pivot_items(st, src, path):
    """Nemotron-RL-Agentic-*-Pivot-v1: decision points of recorded expert trajectories. Rebuild each trajectory from its longest prefix row
    + expected_action, then emit one replay episode per agent turn (recorded tool outputs = the mock tool results)."""
    best, pr = {}, {}
    with open(path) as fh:
        for l in fh:
            r = json.loads(l); st["rows"] += 1; t = r["trajectory_id"]; n = len(r["responses_create_params"]["input"])
            pr[(t, sum(1 for m in r["responses_create_params"]["input"] if m.get("type") != "reasoning"))] = r.get("pass_rate")
            if t not in best or n > best[t][0]: best[t] = (n, l)
    st["trajectories"] = len(best)
    for t, (n, l) in best.items():
        r = json.loads(l); rc = r["responses_create_params"]; ev = resp_events(rc["input"])
        if ev is None: st["bad_events"] += 1; continue
        ea = r["expected_action"]
        if ea.get("type") == "function_call":
            c = _call(ea["name"], ea.get("arguments") or "{}")
            if c is None: st["bad_expected"] += 1; continue
            ev.append(("call", c, "expected"))
        elif ea.get("type") == "message":
            c = ea.get("content"); c = "".join(z.get("text", "") for z in c if isinstance(z, dict)) if isinstance(c, list) else c
            ev.append(("msg", c or "", None))
        tools = norm_tools(rc.get("tools"))
        if not tools: st["no_tools"] += 1; continue
        u0 = next((e[1] for e in ev if e[0] == "user"), None)
        if u0 is None: st["no_user"] += 1; continue
        for p, steps in chains(ev):
            msgs = events_to_messages(ev[:p]); kind = "chain" if any("calls" in s for s in steps) else "no_call"
            st[f"chains_{kind}"] += 1
            yield item(src, f"{t}/{p}", "agentic", u0, msgs, "off", tools=tools, expected=dict(kind=kind, steps=steps),
                       ref_solution=T.assistant_text("", steps[0]["calls"]) if "calls" in steps[0] else steps[0]["message"],
                       meta=dict(env="multi" if len(steps) > 1 else "single", trajectory_id=t, start_event=p, n_call_steps=sum("calls" in s for s in steps),
                                 pivot_pass_rate=pr.get((t, p)), parallel_tool_calls=rc.get("parallel_tool_calls")))


def src_ctu_pivot(st): yield from pivot_items(st, "Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1", f"{DL}/nvidia__Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1/train.jsonl")


def src_fc_pivot(st): yield from pivot_items(st, "Nemotron-RL-Agentic-Function-Calling-Pivot-v1", f"{DL}/nvidia__Nemotron-RL-Agentic-Function-Calling-Pivot-v1/train.jsonl")


def src_agentic_v4(st):
    """nvidia/Nemotron-SFT-Agentic-v4 tool_calling, ukey(first user turn) % 20 == 0, rows with exactly ONE tool call in the whole conversation:
    episode = [call (+ recorded tool output)] + final assistant message (no call)."""
    with open(f"{DL}/nvidia__Nemotron-SFT-Agentic-v4/data/tool_calling.jsonl") as fh:
        for l in fh:
            st["rows"] += 1
            r = json.loads(l); msgs = r["messages"]; u = first_user(msgs)
            if u is None or ukey(u) % 20: continue
            st["holdout_rows"] += 1
            ncall = sum(len(m.get("tool_calls") or []) for m in msgs if m.get("role") == "assistant")
            if ncall != 1: st["not_single_call"] += 1; continue
            ev = []
            for m in msgs:
                ro = m.get("role")
                if ro == "system": ev.append(("sys", m.get("content") or "", None))
                elif ro == "user": ev.append(("user", m.get("content") or "", None))
                elif ro == "tool": ev.append(("out", str(m.get("content") or "").strip(), m.get("tool_call_id")))
                elif ro == "assistant":
                    if m.get("tool_calls"):
                        for tc in m["tool_calls"]:
                            c = _call(tc["function"]["name"], tc["function"].get("arguments") or "{}")
                            if c is None: ev = None; break
                            ev.append(("call", c, tc.get("id")))
                        if ev is None: break
                    else: ev.append(("msg", m.get("content") or "", None))
            if ev is None: st["bad_call_json"] += 1; continue
            tools = norm_tools(r.get("tools"))
            if not tools: st["no_tools"] += 1; continue
            ch = [(p, s) for p, s in chains(ev) if any("calls" in x for x in s)]
            if not ch: st["no_chain"] += 1; continue
            p, steps = ch[0]
            yield item("Nemotron-SFT-Agentic-v4", r["uuid"], "agentic", u, events_to_messages(ev[:p]), "off", tools=tools, expected=dict(kind="chain", steps=steps),
                       ref_solution=T.assistant_text("", steps[0]["calls"]), meta=dict(env="multi" if len(steps) > 1 else "single", subset="tool_calling",
                                                                                       n_call_steps=1, parallel_tool_calls=r.get("parallel_tool_calls")))


def _tools_from_rec(rec):
    return [dict(name=t["name"], description=t["desc"], parameters=dict(type="object", properties={p["name"]: dict(type=p["type"], description=p["desc"], **({"enum": p["enum"]} if p["enum"] else {}), **({"default": p["default"]} if p["has_default"] else {})) for p in t["params"]}, required=[p["name"] for p in t["params"] if p["required"]])) for t in rec["tools"]]


def parse_pythonic(s, names):
    """ToolACE '[Name With Spaces(a=1), g(b="x")]' -> calls; names may contain spaces/dots -> placeholders before ast."""
    s = s.strip()
    if not (s.startswith("[") and s.endswith("]")): return None
    ph = {}
    for i, n in enumerate(sorted(set(names), key=len, reverse=True)):
        if n + "(" in s: tok = f"__T{i}__"; s = s.replace(n + "(", tok + "("); ph[tok] = n
    try: tree = ast.parse(s, mode="eval").body
    except Exception: return None
    if not isinstance(tree, ast.List): return None
    out = []
    for e in tree.elts:
        if not isinstance(e, ast.Call) or e.args: return None
        fn = ast.unparse(e.func); fn = ph.get(fn, fn)
        try: a = {k.arg: ast.literal_eval(k.value) for k in e.keywords}
        except Exception: return None
        out.append(dict(name=fn, arguments=a))
    return out or None


def toolace_records(path):
    for i, x in enumerate(json.load(open(path))):
        s = x["system"]; j = s.find("[", s.find("invoke:")) if "invoke:" in s else s.find("[")
        try: tl, _ = json.JSONDecoder().raw_decode(s[j:])
        except Exception: yield None; continue
        tools = [t for t in (norm_tool(t) for t in tl) if t]; names = [t["name"] for t in tools]; turns = []; ok = True
        for m in x["conversations"]:
            r = {"user": "user", "assistant": "assistant", "tool": "tool"}.get(m["from"]); v = clean(m["value"])
            if r is None: ok = False; break
            if r == "assistant" and v.startswith("[") and v.endswith("]"):
                cs = parse_pythonic(v, names)
                if cs is None: ok = False; break
                turns.append(dict(role="assistant", content="", calls=cs))
            else: turns.append(dict(role=r, content=v))
        yield dict(src="toolace", id=str(i), tools=tools, sys="", turns=turns) if ok and turns else None


def when2call_records(sft, pref):
    for name, path in (("sft", sft), ("pref", pref)):
        for i, l in enumerate(open(path)):
            x = json.loads(l)
            try: tools = [t for t in (norm_tool(t) for t in x["tools"]) if t]
            except Exception: yield None; continue
            turns = [dict(role=m["role"], content=clean(m["content"])) for m in x["messages"] if m["role"] in ("user", "assistant")]
            if name == "pref":
                a = x["chosen_response"]["content"]; m = re.search(r"<TOOLCALL>(.*?)</TOOLCALL>", a, re.S)
                if m:
                    try: cs = [dict(name=c["name"], arguments=parse_args(c.get("arguments", {})) or {}) for c in json.loads(m.group(1))]
                    except Exception: yield None; continue
                    turns.append(dict(role="assistant", content=clean(a[:m.start()] + a[m.end():]), calls=cs))
                else: turns.append(dict(role="assistant", content=clean(a)))
            yield dict(src="when2call", id=f"{name}{i}", tools=tools, sys="", turns=turns)


def src_toolace(st):
    """Team-ACE/ToolACE: first assistant turn after the first user turn. Calls -> single-step AST item (the joint ToolACE tool turn is not
    per-call, so no replay); text -> no_call item."""
    for rec in toolace_records(f"{DL}/Team-ACE__ToolACE/data.json"):
        st["rows"] += 1
        if rec is None: st["parse_fail"] += 1; continue
        tr = rec["turns"]
        if len(tr) < 2 or tr[0]["role"] != "user" or tr[1]["role"] != "assistant": st["bad_shape"] += 1; continue
        a = tr[1]; tools = _tools_from_rec(rec)
        if not tools: st["no_tools"] += 1; continue
        exp = dict(kind="chain", steps=[dict(calls=a["calls"], outputs=None)]) if a.get("calls") else dict(kind="no_call", steps=[dict(message=a["content"])])
        st[f"items_{exp['kind']}"] += 1
        yield item("ToolACE", rec["id"], "agentic", tr[0]["content"], [dict(role="user", content=tr[0]["content"])], "off", tools=tools, expected=exp,
                   ref_solution=T.assistant_text(a["content"], a.get("calls")), meta=dict(env="single"))


def src_when2call(st):
    base = f"{DL}/nvidia__When2Call/train"
    for rec in when2call_records(f"{base}/when2call_train_sft.jsonl", f"{base}/when2call_train_pref.jsonl"):
        st["rows"] += 1
        if rec is None: st["parse_fail"] += 1; continue
        if not rec["id"].startswith("pref"): continue      # pref rows: chosen response is explicit (call / follow-up / refusal)
        turns = rec["turns"]
        if not turns or turns[-1]["role"] != "assistant" or turns[-2]["role"] != "user": st["bad_shape"] += 1; continue
        last = turns[-1]; ctx = turns[:-1]
        tools = _tools_from_rec(rec)
        if not tools: st["no_tools"] += 1; continue
        if last.get("calls"): exp = dict(kind="chain", steps=[dict(calls=last["calls"], outputs=None)])
        else: exp = dict(kind="no_call", steps=[dict(message=last["content"])])
        st[f"items_{exp['kind']}"] += 1
        msgs = [dict(role=t["role"], content=t["content"], **({"tool_calls": t.get("calls") or []} if t["role"] == "assistant" else {})) for t in ctx]
        yield item("When2Call", rec["id"], "agentic", first_user(msgs), msgs, "off", tools=tools, expected=exp,
                   ref_solution=T.assistant_text(last["content"], last.get("calls")), meta=dict(env="single"))


SOURCES = dict(math_v4=src_math_v4, rl_math_v2=src_rl_math_v2, openthink=src_openthink, libremath=src_libremath, gsm8k=src_gsm8k,
               oci=src_oci, dolci_code=src_dolci_code,
               if_multi=src_if_multi, so_v2=src_so_v2, freeform=src_freeform, citation=src_citation, calendar=src_calendar,
               ctu_pivot=src_ctu_pivot, fc_pivot=src_fc_pivot, agentic_v4=src_agentic_v4, toolace=src_toolace, when2call=src_when2call)


def run(name):
    st = collections.Counter()
    n = jl_write(f"{STAGE}/{name}.jsonl", SOURCES[name](st))
    s = dict(st, emitted=n); jdump(s, f"{STAGE}/{name}.stats.json"); print(name, json.dumps(s), flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or list(SOURCES)
    os.makedirs(STAGE, exist_ok=True)
    big = [n for n in names if n in ("agentic_v4", "math_v4", "ctu_pivot")]; small = [n for n in names if n not in big]
    for _ in run_jobs(run, [(n,) for n in big + small]): pass
