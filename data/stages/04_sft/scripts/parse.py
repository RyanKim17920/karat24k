#!/usr/bin/env python3
"""Parse one source into normalized records (chat_records schema). Every row passes these filters, in this order:
  RL hold-out rule and RL prompt keys (data/common/rl_holdout.py) -> records already used in midtrain1 ($USED_IDS)
  -> partition between SFT and the secondary midtrain (data/common/partition.py, owner() == "sft") -> format checks
  -> identity scrub and persona rule (chat_records.scrub) -> length of the rendering <= 32,768 tokens (dropped, never truncated) -> token cap per source.
Output: $SFT_RECS/<name>/p{k:03d}.jsonl (record + meta: ukey, n32_on, n32_off, think) and stats.json.
Stops if a file that sources.lock.json lists for the source is missing. Rows that cannot be read at all are skipped, counted and printed.
Usage: SFT_SRC=<output of fetch_sources.py> SFT_RECS=<dir> USED_IDS=<json> [RL_UKEYS=<npy>] TOKJ=<json> parse.py <name> [--nproc N]"""
import argparse
import ast
import collections
import glob
import html as _html
import json
import os
import re
import sys
import time

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
import chat_records as K
import rl_holdout as RL
import partition as PT
from settings import recipe, workers

SRC = os.environ["SFT_SRC"]; KD, AD = f"{SRC}/dl", f"{SRC}/ad"
RECS = os.environ["SFT_RECS"]
STAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); RECIPE = recipe(STAGE); CAP = RECIPE["parse"]["token_cap"]
USED = None
UNREADABLE = collections.Counter()   # file -> rows that could not be read


def used():
    global USED
    if USED is None: USED = {k: set(v) for k, v in json.load(open(os.environ["USED_IDS"])).items()}
    return USED


def _loads(x):
    if isinstance(x, (list, dict)) or x is None: return x
    try: return json.loads(x)
    except Exception: return None


THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)


def oai(x, src, sub="", train_mask=None):
    """OpenAI-style messages row -> record (reasoning_content -> think; inline <think> extracted) | None"""
    msgs = _loads(x.get("messages"))
    if not isinstance(msgs, list): return None
    meta = _loads(x.get("metadata")) or {}
    tl = _loads(x.get("tools")) or (meta.get("tools") if isinstance(meta, dict) else None) or []
    if isinstance(tl, dict): tl = [tl]
    try: tools = [t for t in (K.AF.norm_tool(t) for t in tl) if t]
    except Exception: return None
    tm = train_mask if train_mask is not None else (meta.get("train_turns_mask") if isinstance(meta, dict) else None)
    if not (isinstance(tm, list) and len(tm) == len(msgs)): tm = None
    turns, sys_ = [], []
    for i, m in enumerate(msgs):
        r = m.get("role"); c = m.get("content") or ""
        if isinstance(c, list): c = "".join(z.get("text", "") for z in c if isinstance(z, dict))
        if r == "system": sys_.append(K.clean(c)); continue
        if r == "user": turns.append(dict(role="user", content=K.clean(c))); continue
        if r in ("tool", "tool_response", "function", "ipython"): turns.append(dict(role="tool", content=K.clean(c))); continue
        if r != "assistant": return None
        think = m.get("reasoning_content") or ""
        mm = THINK_RE.match(c)
        if mm: think = think or mm.group(1); c = c[mm.end():]
        if "<think>" in c or "</think>" in c: return None
        cs = [K.AF._oai_call(z) for z in (m.get("tool_calls") or [])]
        if any(z is None for z in cs): return None
        t = dict(role="assistant", content=K.clean(c), think=K.clean(think) or None, calls=cs)
        if tm is not None: t["train"] = bool(tm[i])
        if not t["content"] and not cs: return None
        turns.append(t)
    if not turns or not any(t["role"] == "user" for t in turns): return None
    if tm is not None and not any(t.get("train") for t in turns if t["role"] == "assistant"): return None
    return dict(src=src, id=str(x.get("uuid") or (meta.get("uuid") if isinstance(meta, dict) else None) or x.get("id") or ""), sub=sub, sys="\n".join(s for s in sys_ if s),
                tools=tools, turns=turns, gen=str(x.get("generator") or (meta.get("generation_model") if isinstance(meta, dict) else "") or ""), lic=str(x.get("license") or ""))


def missing_downloads(name):
    """files that sources.lock.json lists for this source and that fetch_sources.py has not written"""
    lock = json.load(open(f"{STAGE}/sources.lock.json")); paths = []
    for e in lock["files"] + lock["ranges"]:
        if name not in e["sources"].split("+"): continue
        files = [f["path"] for f in e["files"]] if "files" in e else [e["local_name"].format(j=p["part"]) for p in e["parts"]]
        paths += [f"{SRC}/{e['layout']}/{e['repo'].replace('/', '__')}/{f}" for f in files]
    if not paths: sys.exit(f"{name}: sources.lock.json lists no file for this source")
    return [p for p in paths if not os.path.isfile(p)]


def jl(paths):
    for p in paths:
        with open(p) as fh:
            for l in fh:
                if not l.strip(): continue
                try: x = json.loads(l)
                except ValueError: UNREADABLE[p] += 1; continue
                yield p, x


def pq_rows(paths, cols=None):
    import pyarrow.parquet as pq
    for p in paths:
        for b in pq.ParquetFile(p).iter_batches(batch_size=1024, columns=cols):
            for x in b.to_pylist(): yield p, x


# ------------------------------------------------------------------------------------------------ source registry
def g(pat): return sorted(glob.glob(pat))


def math_rows(subset):
    for p, x in pq_rows(g(f"{AD}/nvidia__Nemotron-SFT-Math-v4/data/*.parquet")):
        if x.get("subset") != subset: continue
        if subset == "tir" and not any((m or {}).get("tool_calls") for m in (x.get("messages") or [])): continue
        yield p, x


def openthink_rows():
    strict = {}
    for p, x in jl([f"{KD}/FloorIsAwake__OpenThink-v1.1/data/openthink_strict.jsonl"]): strict[x["question"]] = x
    for p, x in jl([f"{KD}/FloorIsAwake__OpenThink-v1.1/data/openthink_hybrid.jsonl"]):
        s = strict.get(x["question"]); yield p, dict(s or x, _sub="strict" if s else "hybrid")


def ot_rec(x):
    tr = (x.get("trace") or "").strip(); m = re.search(r"\n*Final answer:\s*(.+)\s*$", tr, re.S)
    fin = ("Final answer: " + m.group(1).strip()) if m else ("Final answer: " + str(x.get("answer")))
    think = tr[:m.start()].strip() if m else tr
    return dict(src="openthink", id=str(x.get("source_row")), sub=x["_sub"], sys="", tools=[], turns=[dict(role="user", content=K.clean(x["question"])),
                dict(role="assistant", content=K.clean(fin), think=K.clean(think) or None)], gen=x.get("solver") or "mimo-v2.6-flash", lic="Apache-2.0")


def lm_rec(x):
    return dict(src="libremath", id=K.AF.h64(x["problem"]), sub=x.get("topic") or "", sys="", tools=[], turns=[dict(role="user", content=K.clean(x["problem"])),
                dict(role="assistant", content=f"The answer is {x['answer']}.", think=K.clean(x["solution"]))], gen="K2-Horizon-375B", lic="Apache-2.0")


def ukisai_rows():
    """python-repr conversations; one row per (trial, episode) prefix -> keep the LAST episode of each trial (the full trajectory)"""
    best = {}
    for p, x in pq_rows(g(f"{AD}/ukisai__Qwen3.8-27B-multi-turn-agent-sft/*.parquet")):
        k = int(str(x.get("episode", "episode-0")).split("-")[-1]); t = x.get("trial_name") or x.get("run_id")
        if t not in best or k > best[t][0]: best[t] = (k, x, p)
    for t, (k, x, p) in best.items():
        try: ms = ast.literal_eval(x["conversations"]) if isinstance(x["conversations"], str) else x["conversations"]
        except (ValueError, SyntaxError): UNREADABLE[p] += 1; continue
        yield p, dict(messages=ms, uuid=f"{t}|episode-{k}", generator=x.get("model"))


S = {   # name -> dict(rows, rec, part, rl, used, subset, cap (tokens), maxlen, multi, era, gen, lic, repo)
    "math_v4_cot": dict(rows=lambda: math_rows("cot"), rec=lambda x: oai(x, "math_v4_cot", "cot"), part="nvidia/Nemotron-SFT-Math-v4", rl="nvidia/Nemotron-SFT-Math-v4",
                        cap=CAP["math_v4_cot"], repo="nvidia/Nemotron-SFT-Math-v4", gen="DeepSeek-V4-Pro (2026-04)", era=2026, lic="CC-BY-4.0 / CC-BY-SA-4.0 (per row)"),
    "math_v4_tir": dict(rows=lambda: math_rows("tir"), rec=lambda x: oai(x, "math_v4_tir", "tir"), part="nvidia/Nemotron-SFT-Math-v4", rl="nvidia/Nemotron-SFT-Math-v4",
                        used="nemotron_math_v4_tir", cap=CAP["math_v4_tir"], repo="nvidia/Nemotron-SFT-Math-v4", gen="DeepSeek-V4-Pro (2026-04)", era=2026, lic="CC-BY-4.0 / CC-BY-SA-4.0 (per row)"),
    "sci_vendor": dict(rows=lambda: jl(g(f"{KD}/nvidia__Nemotron-SFT-Science-v2/vendor.jsonl.part*")), rec=lambda x: oai(x, "sci_vendor", "vendor"),
                       part="nvidia/Nemotron-SFT-Science-v2:vendor", cap=CAP["sci_vendor"], repo="nvidia/Nemotron-SFT-Science-v2", gen="DeepSeek-V4-Pro (2026-04)", era=2026, lic="CC-BY-SA-4.0"),
    "sci_so": dict(rows=lambda: jl(g(f"{KD}/nvidia__Nemotron-SFT-Science-v2/so.jsonl.part*")), rec=lambda x: oai(x, "sci_so", "so"),
                   cap=CAP["sci_so"], repo="nvidia/Nemotron-SFT-Science-v2", gen="DeepSeek-V3.2 (metadata.generation_model; 2025)", era=2025, lic="CC-BY-SA-4.0"),
    "openthink": dict(rows=openthink_rows, rec=ot_rec, part="FloorIsAwake/OpenThink-v1.1", rl="OpenThink-v1.1", subset=lambda r: r["sub"], cap=CAP["openthink"],
                      repo="FloorIsAwake/OpenThink-v1.1", gen="MiMo-v2.6-flash (2026-11)", era=2026, lic="Apache-2.0"),
    "libremath": dict(rows=lambda: jl([f"{KD}/opencerebral__LibreMath-v1/data/train.jsonl"]), rec=lm_rec, part="opencerebral/LibreMath-v1", rl="LibreMath-v1", cap=CAP["libremath"],
                      repo="opencerebral/LibreMath-v1", gen="K2-Horizon-375B (2026-11)", era=2026, lic="Apache-2.0"),
    "compprog": dict(rows=lambda: jl(g(f"{KD}/nvidia__Nemotron-SFT-Competitive-Programming-v2/*.part*")), rec=lambda x: oai(x, "compprog"), cap=CAP["compprog"], maxlen=RECIPE["sources"]["compprog"]["max_tokens"],
                     repo="nvidia/Nemotron-SFT-Competitive-Programming-v2", gen="DeepSeek-R1-0528 (2025)", era=2025, lic="CC-BY-4.0"),
    "agentic_v4": dict(rows=lambda: jl(g(f"{AD}/nvidia__Nemotron-SFT-Agentic-v4/data/*.jsonl")), rec=lambda x: oai(x, "agentic_v4"), part="nvidia/Nemotron-SFT-Agentic-v4",
                       rl="nvidia/Nemotron-SFT-Agentic-v4", used="nemotron_agentic_v4", cap=CAP["agentic_v4"], repo="nvidia/Nemotron-SFT-Agentic-v4",
                       gen="Qwen3.5-397B-A17B (2026-02) / GLM-5.2 (2026-06)", era=2026, lic="OpenMDW-1.1"),
    "if_chat_v4": dict(rows=lambda: jl([f"{AD}/nvidia__Nemotron-SFT-Instruction-Following-Chat-v4/data/{f}.jsonl" for f in ("multi_turn_instruction_following", "instruction_following_for_response_length_control")]),
                       rec=lambda x: oai(x, "if_chat_v4"), part="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", used="nemotron_if_chat_v4", cap=CAP["if_chat_v4"],
                       repo="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", gen="Kimi-K2.6 (2026-04) / Gemma4-E4B-it (2026-03) / Qwen3.5-397B-A17B (2026-02)", era=2026,
                       lic="OpenMDW-1.1 (prompts WildChat ODC-BY / LMArena CC-BY-4.0)"),
    "chat_v4": dict(rows=lambda: jl(g(f"{KD}/nvidia__Nemotron-SFT-Instruction-Following-Chat-v4/data__chat.jsonl.part*")), rec=lambda x: oai(x, "chat_v4", "chat"),
                    part="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", used="nemotron_if_chat_v4", cap=CAP["chat_v4"], repo="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4",
                    gen="Kimi-K2.6 / Gemma4-E4B-it / Qwen3.5-397B-A17B (2026)", era=2026, lic="OpenMDW-1.1 (prompts WildChat ODC-BY / LMArena CC-BY-4.0)"),
    "ukisai": dict(rows=ukisai_rows, rec=lambda x: oai(x, "ukisai"), used="ukisai_qwen38_agent", cap=CAP["ukisai"], repo="ukisai/Qwen3.8-27B-multi-turn-agent-sft", gen="Qwen3.8-27B (2026-08)", era=2026, lic="Apache-2.0"),
    "finance": dict(rows=lambda: jl([f"{KD}/nvidia__Nemotron-SFT-Agentic-Finance-v1/data/train.jsonl"]), rec=lambda x: oai(x, "finance"), cap=CAP["finance"],
                    repo="nvidia/Nemotron-SFT-Agentic-Finance-v1", gen="Nemotron-3-Ultra / DeepSeek-V4 / Qwen3.5 (card; no per-row field)", era=2026, lic="OpenMDW-1.1"),
    "bluenimbus": dict(rows=lambda: pq_rows(g(f"{KD}/BlueDoorSoftwareGroup__bluenimbus-code-sft-verified-150k/data/*.parquet")), rec=lambda x: bn_rec(x), cap=CAP["bluenimbus"],
                       repo="BlueDoorSoftwareGroup/bluenimbus-code-sft-verified-150k", gen="Qwen3.8 (teacher 'qwen-3.8' rev 017b9c7; 2026-10), template tasks, sandbox-verified",
                       era=2026, lic="Apache-2.0"),
    "qcn_code": dict(rows=lambda: pq_rows(g(f"{KD}/zake7749__Qwen3-Coder-Next-Open-Code-SFT/data/*.parquet")), rec=lambda x: qcn_rec(x), cap=CAP["qcn_code"],
                     repo="zake7749/Qwen3-Coder-Next-Open-Code-SFT", gen="Qwen3-Coder-Next (2026-02), rejection-sampled, 100% tests passed", era=2026,
                     lic="CC-BY-4.0 (problems: DeepCoder MIT / open-r1 codeforces CC-BY-4.0)"),
    "glm52_code": dict(rows=lambda: glm_rows(False), rec=lambda x: glm_rec(x, "glm52_code"), cap=CAP["glm52_code"],
                       repo="JessieWei/GLM-5.2-FP8-nemotron-codealpaca (domain=code)", gen="GLM-5.2-FP8 (2026-06, MIT), non-thinking; prompts Nemotron-Post-Training-v2 code",
                       era=2026, lic="CC-BY-4.0 (prompts CC-BY-4.0)"),
    "glm52_think": dict(rows=lambda: glm_rows(True), rec=lambda x: glm_rec(x, "glm52_think"), cap=CAP["glm52_think"],
                        repo="JessieWei/GLM-5.2-FP8-nemotron-codealpaca-thinking (code prompts only)", gen="GLM-5.2-FP8 (2026-06, MIT), thinking; prompts Nemotron-Post-Training-v2 code + CodeAlpaca-20k",
                        era=2026, lic="CC-BY-4.0 (prompts CC-BY-4.0)"),
    "minimax_code": dict(rows=lambda: pq_rows(g(f"{KD}/Madras1__minimax-m2.5-code-distilled-14k/data/*.parquet")), rec=lambda x: mm_rec(x), cap=CAP["minimax_code"],
                         repo="Madras1/minimax-m2.5-code-distilled-14k", gen="MiniMax-M2.5 (2026-02, modified-MIT), test-verified", era=2026, lic="Apache-2.0"),
    # human-written code
    "so_human": dict(rows=lambda: pq_rows(g(f"{KD}/HuggingFaceH4__stack-exchange-preferences/data/Stackoverflow.com/*.parquet")), rec=lambda x: so_rec(x), cap=CAP["so_human"], maxlen=RECIPE["sources"]["so_human"]["max_tokens"],
                     repo="HuggingFaceH4/stack-exchange-preferences (Stackoverflow.com, 60/335 shards)", gen="human (StackOverflow posts 2008-2023; accepted answer, score >= 3, with code)",
                     era="human", lic="CC-BY-SA-4.0"),
    "cc_human": dict(rows=lambda: pq_rows(g(f"{KD}/deepmind__code_contests/data/train-*.parquet"), cols=["name", "description", "solutions", "source", "difficulty"]),
                     rec=None, multi=lambda x: cc_recs(x), cap=CAP["cc_human"], maxlen=RECIPE["sources"]["cc_human"]["max_tokens"],
                     repo="deepmind/code_contests (train)", gen="human (contest submissions marked correct; Codeforces/CodeChef/HackerEarth/AtCoder/Aizu)", era="human", lic="CC-BY-4.0"),
}


_PRE = re.compile(r"<pre[^>]*>\s*<code[^>]*>(.*?)</code>\s*</pre>", re.S)
_TAGS = [(re.compile(r"<code>(.*?)</code>", re.S), r"`\1`"), (re.compile(r"</?(?:strong|b)>"), "**"), (re.compile(r"</?(?:em|i)>"), "*"),
         (re.compile(r"<li>\s*"), "- "), (re.compile(r"<h[1-6][^>]*>(.*?)</h[1-6]>", re.S), r"### \1\n"), (re.compile(r'<a [^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S), r"\2 (\1)"),
         (re.compile(r"<blockquote>\s*"), "> "), (re.compile(r"<br\s*/?>"), "\n"), (re.compile(r"</p>|</li>|</blockquote>|</ul>|</ol>"), "\n"), (re.compile(r"<[^>]+>"), "")]


def html2md(h):
    blocks = []
    def keep(m): blocks.append(_html.unescape(m.group(1)).rstrip()); return f"\x00{len(blocks) - 1}\x00"
    t = _PRE.sub(keep, h)
    for rx, rp in _TAGS: t = rx.sub(rp, t)
    t = _html.unescape(t); t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"\x00(\d+)\x00", lambda m: "\n```\n" + blocks[int(m.group(1))] + "\n```\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def so_rec(x):
    """question -> accepted answer (pm_score >= 3) that contains a code block; drop images, very short / very long posts."""
    q = x.get("question") or ""; acc = [a for a in (x.get("answers") or []) if a.get("selected") and (a.get("pm_score") or 0) >= 3]
    if not acc or "<img" in q: return None
    a = acc[0]["text"] or ""
    if "<pre" not in a or "<img" in a: return None
    qm, am = html2md(q), html2md(a)
    if not (120 <= len(qm) <= 4000 and 80 <= len(am) <= 6000): return None
    return dict(src="so_human", id=str(x["qid"]), sub=str(x.get("date") or "")[:4], sys="", tools=[],
                turns=[dict(role="user", content=K.clean(qm)), dict(role="assistant", content=K.clean(am), think=None, calls=[])], gen="human", lic="CC-BY-SA-4.0")


CC_LANG = {3: "python", 2: "cpp", 4: "java"}


def cc_recs(x):
    """problem statement -> the median-length correct human submission per language (Python 3, C++, Java) with >= 3 lines and <= 6k chars."""
    d = (x.get("description") or "").strip(); S = x.get("solutions") or {}; out = []
    if len(d) < 100: return out
    by = collections.defaultdict(list)
    for lang, code in zip(S.get("language") or [], S.get("solution") or []):
        if lang in CC_LANG and code and code.count("\n") >= 2 and len(code) <= 6000: by[lang].append(code.strip())
    for lang in (3, 2, 4):
        if not by[lang]: continue
        code = sorted(by[lang], key=len)[len(by[lang]) // 2]
        out.append(dict(src="cc_human", id=f"{x['name']}|{CC_LANG[lang]}", sub=str(x.get("source")), sys="", tools=[],
                        turns=[dict(role="user", content=K.clean(d)), dict(role="assistant", content=K.clean(f"```{CC_LANG[lang]}\n{code}\n```"), think=None, calls=[])],
                        gen="human", lic="CC-BY-4.0"))
    return out


GLM_CODE_KEYS = None


def glm_rows(thinking):
    """non-thinking set: domain == code rows from nemotron-pt-v2 (its CodeAlpaca rows are skipped: 10,258 of them lost their `input` field).
    thinking set: rows whose first user turn equals a code prompt of the non-thinking set, plus every CodeAlpaca row (input included)."""
    global GLM_CODE_KEYS
    nt = g(f"{KD}/JessieWei__GLM-5.2-FP8-nemotron-codealpaca/data/*.jsonl")
    if not thinking:
        for p, x in jl(nt):
            if x.get("domain") == "code" and x.get("source") == "nemotron-pt-v2": yield p, x
        return
    if GLM_CODE_KEYS is None:
        GLM_CODE_KEYS = set()
        for p, x in jl(nt):
            if x.get("domain") == "code" and x.get("source") == "nemotron-pt-v2":
                u = next((m["content"] for m in x["conversations"] if m["role"] == "user"), ""); GLM_CODE_KEYS.add(RL.ukey(K.clean(u)))
    for p, x in jl(g(f"{KD}/JessieWei__GLM-5.2-FP8-nemotron-codealpaca-thinking/data/*.jsonl")):
        if x.get("status") != "success": continue
        u = next((m["content"] for m in x["conversations"] if m["role"] == "user"), "")
        if x.get("source_dataset") == "sahil2801/CodeAlpaca-20k" or RL.ukey(K.clean(u)) in GLM_CODE_KEYS: yield p, x


def glm_rec(x, src):
    if x.get("status") != "success": return None
    r = oai(dict(messages=x["conversations"], uuid=x.get("id")), src, x.get("source_dataset") or x.get("source") or "")
    if r is None or len(r["turns"]) != 2: return None
    if src == "glm52_think" and not r["turns"][1].get("think"): return None
    r["gen"] = "GLM-5.2-FP8"; r["lic"] = "CC-BY-4.0"; return r


def mm_rec(x):
    code = (x.get("code") or "").strip(); th = (x.get("reasoning") or "").strip()
    if not code or not (x.get("problem") or "").strip(): return None
    return dict(src="minimax_code", id=str(x["id"]), sub=str(x.get("function_name") or ""), sys="", tools=[],
                turns=[dict(role="user", content=K.clean(x["problem"])), dict(role="assistant", content=K.clean("```python\n" + code + "\n```"), think=K.clean(th) or None, calls=[])],
                gen=str(x.get("model") or "MiniMax-M2.5"), lic="Apache-2.0")


def bn_rec(x):
    ms = x["messages"]; ms = ast.literal_eval(ms) if isinstance(ms, str) else ms
    if [m["role"] for m in ms] != ["user", "assistant"] or not (ms[1]["content"] or "").strip(): return None
    if "<think>" in ms[1]["content"] or "</think>" in ms[1]["content"]: return None
    return dict(src="bluenimbus", id=str(x["id"]), sub=f"{x['capability']}/{x['shape']}", sys="", tools=[],
                turns=[dict(role="user", content=K.clean(ms[0]["content"])), dict(role="assistant", content=K.clean(ms[1]["content"]), think=None, calls=[])],
                gen=f"qwen-3.8@{x.get('teacher_revision', '')[:7]}", lic="Apache-2.0")


def qcn_rec(x):
    if str(x.get("test_pass_rate")) not in ("1.0", "1"): return None
    a = x.get("response") or ""
    if not a.strip() or "<think>" in a or "</think>" in a: return None
    return dict(src="qcn_code", id=str(x["id"]), sub=str(x.get("source") or ""), sys="", tools=[],
                turns=[dict(role="user", content=K.clean(x["problem"])), dict(role="assistant", content=K.clean(a), think=None, calls=[])],
                gen="Qwen3-Coder-Next", lic="CC-BY-4.0")


def process(r, s, C):
    """all row filters + meta for one parsed record; -> record | None"""
    fu = K.first_user(r)
    if s.get("rl") and RL.is_rl_holdout(s["rl"], fu): C["drop_rl_holdout"] += 1; return None
    if RL.ukey(fu) in RL.rl_ukeys(): C["drop_rl_keys"] += 1; return None
    if s.get("used") and r["id"] in used().get(s["used"], ()): C["drop_midtrain1_used"] += 1; return None
    if s.get("part"):
        o = PT.owner(s["part"], fu, r["id"], s["subset"](r) if s.get("subset") else None)
        if o != "sft": C["drop_partition_" + str(o)] += 1; return None
    if not K.scrub(r, C): return None
    th = K.has_think(r)
    S_on = K.segments(r, "on", "on") if th else None; S_off = K.segments(r, "off", "off")
    if S_off is None: C["drop_render"] += 1; return None
    try: enc = K.encode_many([z for z in (S_on, S_off) if z is not None])
    except ValueError: C["drop_special_in_text"] += 1; return None
    n_on = len(enc[0][0]) if th else 0; n_off = len(enc[-1][0])
    if max(n_on, n_off) > s.get("maxlen", K.MAXLEN): C["drop_len"] += 1; return None
    r["meta"] = dict(ukey=str(RL.ukey(fu)), n32_on=n_on, n32_off=n_off, think=th, ntools=len(r["tools"]),
                     nturns=sum(t["role"] == "assistant" for t in r["turns"]))
    C["kept"] += 1; C["kept_tok_on"] += n_on; C["kept_tok_off"] += n_off
    return r


def work(args):
    name, rows = args; s = S[name]; C = collections.Counter(); out = []
    for x in rows:
        C["rows"] += 1
        try: rs = s["multi"](x) if s.get("multi") else [s["rec"](x)]
        except Exception: rs = [None]
        if not rs or all(r is None for r in rs): C["drop_format"] += 1; continue
        for r in rs:
            if r is None: continue
            r = process(r, s, C)
            if r is not None: out.append(r)
    return out, C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--nproc", type=int, default=workers()); a = ap.parse_args()
    K.check_rl_keys(RL)
    if miss := missing_downloads(a.name): sys.exit(f"{a.name}: run fetch_sources.py first, missing downloads: {len(miss)} (the first is {miss[0]})")
    from multiprocessing import Pool
    s = S[a.name]; od = f"{RECS}/{a.name}"; os.makedirs(od, exist_ok=True)
    for f in glob.glob(f"{od}/p*.jsonl"): os.remove(f)
    t0 = time.time(); C = collections.Counter(); budget = s["cap"]; tok = 0; k = 0; fo = open(f"{od}/p{k:03d}.jsonl", "w"); nw = 0; checked = False

    def batches():
        b = []
        for _, x in s["rows"]():
            b.append(x)
            if len(b) >= 256: yield (a.name, b); b = []
        if b: yield (a.name, b)
    with Pool(a.nproc) as pool:
        for out, c in pool.imap(work, batches(), chunksize=1):
            C.update(c)
            if not checked and out:
                bad = K.check_roundtrip([K.segments(r, "off", "off") for r in out[:50]]); assert bad == 0, f"roundtrip mismatch {bad}"; checked = True
            for r in out:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n"); nw += 1; tok += max(r["meta"]["n32_on"], r["meta"]["n32_off"])
                if nw % 50000 == 0: fo.close(); k += 1; fo = open(f"{od}/p{k:03d}.jsonl", "w")
            if C["rows"] % 51200 < 256: print(f"[{a.name}] rows {C['rows']:,} kept {C['kept']:,} tok {tok/1e9:.3f}B {time.time()-t0:.0f}s", flush=True)
            if tok >= budget: C["stopped_at_cap"] = 1; pool.terminate(); break
    fo.close()
    if UNREADABLE: C["unreadable_rows"] = sum(UNREADABLE.values()); print(f"[{a.name}] WARNING: rows that could not be read: {dict(UNREADABLE)}", flush=True)
    st = dict(name=a.name, **{k_: v for k_, v in s.items() if k_ in ("repo", "gen", "era", "lic", "part", "rl", "used", "cap", "maxlen")}, counts=dict(C), tok_max_mode=tok, wall_s=round(time.time() - t0))
    json.dump(st, open(f"{od}/stats.json", "w"), indent=1); print("DONE", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
