#!/usr/bin/env python3
"""Step 3 of the first pool build: compare the prompts with the evaluation sets and list the items to remove.
usage: decon.py [source ...] -> $RL_WORK/stage/decon/<source>.json = {removed_ids: {rid: [[rule, evidence], ...]}, counts}

Evaluation items: bench_math.pkl (GSM8K, MATH, MATH-500, HumanEval, MBPP, MultiPL-E) and agentic/ (BFCL v3 and v4, tau2-bench, IFEval, IFBench)
from stage 08, plus GSM-Symbolic, Multi-IF and ArithMark-3.

Rules. Text = all system and user turns. Words are lowercase, and numbers are masked to 0 in 13gram and 8gram.
  13gram: a 13-gram of an evaluation item with at least 13 words
  8gram: an 8-gram of an evaluation item with 8 to 12 words
       ignored: grams in more than max(2, 1%) of one benchmark's items, and grams with fewer than 5 distinct words
  exact: the prompt equals an evaluation item (numbers not masked), or contains one of at least 8 words
  bfcl_tool: (agentic) 2 distinct tools match BFCL function signatures, or an expected call uses a matching tool
  tau2_tool: (agentic) the same for tau2 tool signatures. transfer_to_human_agent(s) never counts in bfcl_tool and tau2_tool
  tau2_keyword: (agentic) tau2 domain keywords in a tool text, or at least 2 in the conversation
  if_template: an IFBench test constraint template in a user turn"""
import collections, csv, glob, json, os, pickle, re, sys, time
from common import BENCH, DL, STAGE, WORK, jdump, jl_read, run_jobs
os.environ.setdefault("AGENTIC_WORK", WORK)     # stage 02's module reads this name when it is imported. Nothing here uses the folder.
import decon_agentic as DA                      # stage 02: SigIndex (bfcl_tool, tau2_tool), KW and kw_hits (tau2_keyword), tmpl_regex (if_template)

WORD = re.compile(r"[a-z0-9]+")
BENCH_TEXT = ("gsm8k", "math", "math500", "humaneval", "mbpp", "multiple")
IF_BENCH = ("ifeval", "ifbench", "ifbench_mt", "multi_if")
BENCH_AG = ("bfcl_nonlive", "bfcl_live", "bfcl_multiturn", "bfcl_agentic", "tau2_airline", "tau2_retail", "tau2_telecom", "ifeval", "ifbench", "ifbench_mt")


def words(s, mask=True):
    w = WORD.findall(str(s).lower())
    return ["0" if mask and x.isdigit() else x for x in w]


def load_eval():
    E = collections.defaultdict(list)    # bench -> [(nid, text)]
    for p, tasks in ((f"{BENCH}/bench_math.pkl", BENCH_TEXT), (f"{BENCH}/agentic/bench_agentic.pkl", BENCH_AG)):
        B = pickle.load(open(p, "rb"))
        for t in tasks:
            for it in B["items"][t]: E[t].append((it["nid"], it["q"]))
        del B
    for sub in ("main", "p1", "p2"):
        for r in jl_read(f"{DL}/apple__GSM-Symbolic/{sub}/test.jsonl"): E["gsm_symbolic"].append((f"{sub}/{r['id']}/{r['instance']}", r["question"]))
    csv.field_size_limit(10 ** 9)
    for r in csv.DictReader(open(f"{DL}/facebook__Multi-IF/multiIF_20241018.csv")):
        for k in ("turn_1_prompt", "turn_2_prompt", "turn_3_prompt"):
            v = r.get(k) or ""
            if not v: continue
            try: v = json.loads(v)["content"]
            except Exception: pass   # not a JSON message: compare with the cell as it is
            E["multi_if"].append((f"{r['key']}/{k}", v))
    for r in jl_read(f"{DL}/AxiomicLabs__Arithmark-3.0/arithmark-3.jsonl"):
        E["arithmark3"].append((r["source_id"], r["ctx"]))
    return E


def build_index(E):
    I = {13: {}, 8: {}}; X = {}; SUB = []; stats = {}
    # IF benchmarks share constraint phrasings (IFEval types are allowed in training): a gram in >= 3 items of the IF union is a template
    ifdf = collections.Counter()
    for b in IF_BENCH:
        for nid, txt in E.get(b, []):
            w = words(txt)
            for n in (13, 8): ifdf.update({tuple(w[i:i + n]) for i in range(len(w) - n + 1)})
    for b, items in E.items():
        per = []
        for nid, txt in items:
            w = words(txt); n = 13 if len(w) >= 13 else (8 if len(w) >= 8 else 0)
            g = {tuple(w[i:i + n]) for i in range(len(w) - n + 1)} if n else set()
            per.append((nid, n, g))
            nx = " ".join(words(txt, mask=False))
            if nx: X.setdefault(nx, (b, nid))
            if len(nx.split()) >= 8: SUB.append((nx, b, nid))
        df = collections.Counter(x for _, _, g in per for x in g); cap = max(2, int(0.01 * len(items)))
        kept = 0
        for nid, n, g in per:
            for x in g:
                if df[x] > cap or len(set(x)) < 5 or ifdf.get(x, 0) >= 3: continue
                I[n].setdefault(x, (b, nid)); kept += 1
        stats[b] = dict(items=len(items), grams_kept=kept, short_unchecked_by_ngram=sum(1 for _, n, _ in per if n == 0))
    return I, X, SUB, stats


def prompt_text_for_decon(it):
    return "\n".join(m.get("content") or "" for m in it["messages"] if m["role"] in ("system", "user"))


G = {}


def process(s):
    I, X, SUBK, IB, IT, ifb = G["I"], G["X"], G["SUBK"], G["IB"], G["IT"], G["ifb"]
    STRIP = {}
    if s == "if_multi":
        import pyarrow.parquet as pq
        t = pq.read_table(f"{DL}/allenai__IF_multi_constraints_upto5/data/train-00000-of-00001.parquet", columns=["key", "constraint"])
        STRIP = {k: [c.strip() for c in (v or "").split("\t") if c.strip()] for k, v in zip(t.column(0).to_pylist(), t.column(1).to_pylist())}
    rem = {}; cnt = collections.Counter(); bench_cnt = collections.Counter(); n = 0
    for it in jl_read(f"{STAGE}/{s}.prep.jsonl"):
        n += 1; hits = []; txt = prompt_text_for_decon(it)
        for ctext in STRIP.get(it["rid"], ()):     # IF_multi: n-gram/exact checks on the base prompt, without the appended constraint sentences
            txt = txt.replace(ctext, " ")
        w = words(txt)
        for k in (13, 8):
            D = I[k]
            for i in range(len(w) - k + 1):
                h = D.get(tuple(w[i:i + k]))
                if h: hits.append((f"{k}gram", f"{h[0]}:{h[1]}")); break
        utxt = "\n".join(m["content"] for m in it["messages"] if m["role"] == "user")
        for ctext in STRIP.get(it["rid"], ()): utxt = utxt.replace(ctext, " ")
        nx = " ".join(words(txt, mask=False)); ux = " ".join(words(utxt, mask=False))
        for cand in (nx, ux):
            if cand in X: hits.append(("exact", f"{X[cand][0]}:{X[cand][1]}")); break
        else:
            ws = ux.split(); pad = " " + ux + " "; found = False
            for i in range(len(ws) - 2):
                for sx, b, nid in SUBK.get(" ".join(ws[i:i + 3]), ()):
                    if pad.find(" " + sx + " ") >= 0: hits.append(("exact", f"{b}:{nid}:substr")); found = True; break
                if found: break
        if it["domain"] == "agentic":
            # Looser than the single-hit rule of midtrain-1: >= 2 DISTINCT tools of the item match BFCL (bfcl_tool) / tau2 (tau2_tool)
            # signatures, or the item's EXPECTED call uses a matching tool. The tool transfer_to_human_agent(s) never counts, because almost every
            # domain of the Conversational-Tool-Use source has it.
            for rule, IX in (("bfcl_tool", IB), ("tau2_tool", IT)):
                ev = []; called = {c["name"] for st_ in it["expected"]["steps"] for c in st_.get("calls", [])}; hit_called = False
                for t in it.get("tools") or []:
                    if DA.nname(t["name"]).startswith("transfer_to_human"): continue
                    ps = list(((t.get("parameters") or {}).get("properties") or {})) if isinstance(t.get("parameters"), dict) else []
                    h = IX.hit(t["name"], ps)
                    if h:
                        ev.append(f"{t['name']}~{h[1]['name']}" + (f"({h[1]['domain']})" if rule == "tau2_tool" else "")); hit_called |= t["name"] in called
                if len(set(ev)) >= 2 or hit_called: hits.append((rule, ";".join(sorted(set(ev))[:3])))
            tooltxt = " ".join(f"{t['name']} {t.get('description') or ''}" for t in it.get("tools") or [])
            conv = "\n".join(str(m.get("content") or "") for m in it["messages"])
            kt, kc = DA.kw_hits(tooltxt), DA.kw_hits(conv)
            for dom in DA.KW:
                if kt[dom] or len(kc[dom]) >= 2: hits.append(("tau2_keyword", f"{dom}:{(kt[dom] or kc[dom])[:2]}")); break
        users = re.sub(r"\s+", " ", "\n".join(m["content"] for m in it["messages"] if m["role"] == "user"))
        for p, rx in ifb:
            if rx.search(users): hits.append(("if_template", p[:60])); break
        if hits:
            rem[it["rid"]] = hits
            for r_ in sorted({h[0] for h in hits}): cnt[r_] += 1
            for r_ in sorted({(h[0], h[1].split(":")[0]) if h[0] in ("13gram", "8gram", "exact") else (h[0], {"bfcl_tool": "bfcl_signature", "tau2_tool": "tau2_domain", "tau2_keyword": "tau2_domain", "if_template": "ifbench_template"}[h[0]]) for h in hits}):
                bench_cnt[r_[1]] += 1
    res = dict(source=s, items=n, removed=len(rem), by_rule=dict(cnt), by_benchmark=dict(bench_cnt), removed_ids=rem)
    jdump(res, f"{STAGE}/decon/{s}.json"); out = {k: v for k, v in res.items() if k != "removed_ids"}
    print(s, json.dumps(out), flush=True); return s, out


def main():
    t0 = time.time(); os.makedirs(f"{STAGE}/decon", exist_ok=True)
    E = load_eval(); I, X, SUB, bstats = build_index(E); print("index", {k: len(v) for k, v in I.items()}, len(X), f"{time.time()-t0:.0f}s", flush=True)
    SUBK = collections.defaultdict(list)
    for nx, b, nid in SUB: SUBK[" ".join(nx.split()[:3])].append((nx, b, nid))
    S = json.load(open(f"{BENCH}/agentic/sigs.json"))
    TPL = json.load(open(f"{BENCH}/agentic/if_templates.json")); ifb = [(p, DA.tmpl_regex(p)) for p in TPL["ifbench"]["patterns"]]
    G.update(I=I, X=X, SUBK=dict(SUBK), IB=DA.SigIndex(S["bfcl"]), IT=DA.SigIndex(S["tau2"]), ifb=[(p, r) for p, r in ifb if r])
    srcs = sys.argv[1:] or sorted(os.path.basename(p)[:-len(".prep.jsonl")] for p in glob.glob(f"{STAGE}/*.prep.jsonl"))
    summary = dict(run_jobs(process, [(s,) for s in srcs]))
    jdump(dict(bench=bstats, sources=summary), f"{STAGE}/decon/_summary.json")


if __name__ == "__main__":
    main()
