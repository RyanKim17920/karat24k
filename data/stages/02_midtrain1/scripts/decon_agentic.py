#!/usr/bin/env python
"""Agentic pool decontamination, rules on top of those of decon_rules.py:
  document rules: decon_rules.py with bench_math.pkl (decon.py pool <name>) -> contam/<name>/remove.npz
  task_format_tools: the rule task_format with bench_agentic.pkl (BFCL v3/v4, tau2, IFEval, IFBench)   -> contam/<name>_agentic/remove.npz
  tool_ngram: ANY verified 13-gram (8-gram for 8-12-token items) hit on a BFCL/tau2 item (template/degenerate grams excluded)
  short_query: exact normalized user turn == a <8-token benchmark query (unchecked by n-grams)
  bfcl_tool: tool signature vs BFCL v3/v4 functions: exact name (>=2 name tokens), or param-name Jaccard >= 0.8 with name edit distance <= 3
         (one-token names: exact name AND Jaccard >= 0.8)
  tau2 domains: tau2_tool = the bfcl_tool test against tau2 airline/retail/telecom tool signatures; tau2_keyword = domain keywords (any in tool names/descriptions,
         >= 2 distinct in the conversation); embedding = MiniLM-L6 cosine >= 0.80 of [system tool names + first user turn] vs tau2 tasks/policy chunks and
         BFCL multi-turn class docs. The model must be in the local Hugging Face cache
  IFEval/IFBench(+multi-turn): if_prompt = exact normalized prompt; if_ngram = ANY verified non-template 8-gram of a test prompt; if_template = an IFBench test
         constraint description template (58 types) instantiated in the doc. IFEval constraint TYPES are allowed and only counted.
Usage: python decon_agentic.py <raw pool name> <clean pool name>"""
import collections, json, os, pickle, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
from settings import GPT2_EOS as EOS, workers
from apply_decisions import write_clean

R = os.environ["AGENTIC_WORK"]; BD = os.environ.get("AGENTIC_BENCH", f"{R}/bench")


def nname(s):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(s)); s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_"); return s


def lev(a, b, cap=3):
    if abs(len(a) - len(b)) > cap: return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b); m = cur[0]
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)); m = min(m, cur[j])
        if m > cap: return cap + 1
        prev = cur
    return prev[-1]


class SigIndex:
    def __init__(s, sigs):
        s.by_name = collections.defaultdict(list); s.by_param = collections.defaultdict(set); s.S = []
        for k, g in enumerate(sigs):
            nm = nname(g["name"]); ps = frozenset(nname(p) for p in g["params"]); s.S.append((nm, ps, g)); s.by_name[nm].append(k)
            for p in ps: s.by_param[p].add(k)

    def hit(s, name, params):
        nm = nname(name); ps = frozenset(nname(p) for p in params); ntok = len([x for x in nm.split("_") if x])
        for k in s.by_name.get(nm, []):
            if ntok >= 2: return ("exact_name", s.S[k][2])
            ps2 = s.S[k][1]
            if ps and ps2 and len(ps & ps2) / len(ps | ps2) >= 0.8: return ("one_token_name+params", s.S[k][2])
        if not ps: return None
        cand = set().union(*(s.by_param.get(p, set()) for p in ps))
        for k in cand:
            nm2, ps2, g = s.S[k]
            if not ps2 or len(ps & ps2) / len(ps | ps2) < 0.8: continue
            if len([x for x in nm.split("_") if x]) < 2 and nm != nm2: continue
            if lev(nm, nm2) <= 3: return ("params_jaccard+name_edit", g)
        return None


KW = {
    "airline": [r"\bairlines?\b", r"\bflight (reservation|booking)s?\b", r"\bbook(ing)? (a |the |my )?flights?\b", r"\b(cancel|change|modify) (my |the |a )?(flight|reservation)s?\b",
                r"\bbaggage\b", r"\bchecked bags?\b", r"\bcabin class\b", r"\bbasic economy\b", r"\bboarding pass\b", r"\blayovers?\b", r"\btravel insurance\b", r"\bpassengers?\b.*\bflights?\b"],
    "retail": [r"\breturn(ing)? (an? |the |my |these )?(items?|orders?|products?|purchases?)\b", r"\bexchange (an? |the |my )?(items?|orders?|products?)\b", r"\bpending orders?\b",
               r"\bdelivered orders?\b", r"\b(modify|cancel) (my |the |an? )?orders?\b", r"\border (status|details|#)", r"\bgift card balance\b", r"\brefund (to|for) (my |the )?(order|item|gift card|credit card)"],
    "telecom": [r"\bmobile data\b", r"\bdata plan\b", r"\broaming\b", r"\bsim card\b", r"\bapn( settings?)?\b", r"\bairplane mode\b", r"\bsignal strength\b", r"\bcellular\b",
                r"\bphone line\b", r"\bdata usage\b", r"\bdata refuel\b", r"\bmobile plan\b", r"\bnetwork mode\b", r"\bwi-?fi calling\b", r"\bbilling cycle\b", r"\boverdue bills?\b"],
}
KWC = {d: [re.compile(p, re.I) for p in v] for d, v in KW.items()}


def kw_hits(text): return {d: sorted({p.pattern for p in v if p.search(text)}) for d, v in KWC.items()}


def tmpl_regex(p):
    lit = re.sub(r"\{[^}]*\}", " ", p); words = re.findall(r"[A-Za-z]{2,}", lit)
    if len(words) < 4: return None
    rx = re.escape(re.sub(r"\s+", " ", p.strip())); rx = re.sub(r"\\\{[^}]*\\\}", r".{1,80}?", rx); rx = rx.replace(r"\ ", r"\s+")
    return re.compile(rx, re.I | re.S)


def roll(t, n, P):
    L = len(t) - n + 1
    if L <= 0: return np.zeros(0, np.uint64)
    h = np.zeros(L, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n): h *= P; h += t[j:j + L]
    return h


def any_hits(pool, ends, B, task_filter, ns=(13, 8), item_ok=None):
    """strict: docs with >= 1 verified gram hit on items of the selected tasks -> {doc: (task, nid, gram text)}; degenerate grams dropped (decon_rules)."""
    P = np.uint64(B["P"]); TASKS = B["tasks"]; ITEMS = B["items"]; t = pool.astype(np.uint64) + np.uint64(1); out = {}
    for n in ns:
        A = B["grams"].get(n)
        if A is None: continue
        A = A[np.isin(A[:, 1], [i for i, tn in enumerate(TASKS) if task_filter(tn)]) & (A[:, 3] == 0)]
        uh, uc = np.unique(A[:, 0], return_counts=True); A = A[~np.isin(A[:, 0], uh[uc > 20])]
        GT = np.array([ITEMS[TASKS[int(r[1])]][int(r[2])]["qt"][int(r[4]):int(r[4]) + n] for r in A], np.int64) if len(A) else np.zeros((0, n), np.int64)
        div = np.array([len(set(g.tolist())) for g in GT]); A = A[div >= 5]; GT = GT[div >= 5]
        if not len(A): continue
        o = np.argsort(A[:, 0]); A = A[o]; GT = GT[o]; h = roll(t, n, P)
        pos = np.flatnonzero(np.isin(h, A[:, 0]))
        for p_ in pos:
            k0, k1 = np.searchsorted(A[:, 0], h[p_], "left"), np.searchsorted(A[:, 0], h[p_], "right")
            seg = pool[p_:p_ + n].astype(np.int64)
            for k in range(k0, k1):
                if np.array_equal(seg, GT[k]):
                    d = int(np.searchsorted(ends, p_, "right")); r = A[k]
                    out.setdefault(d, (TASKS[int(r[1])], ITEMS[TASKS[int(r[1])]][int(r[2])]["nid"], n)); break
    return out


def main():
    raw, clean = sys.argv[1], sys.argv[2]; t0 = time.time(); od = f"{R}/pools/{raw}"
    recs = [json.loads(l) for l in open(f"{od}/records.jsonl")]; N = len(recs)
    pool = np.fromfile(f"{od}/pool.bin", np.uint16); I = np.load(f"{od}/index.npz"); st, nt, n32 = I["start"], I["ntok"], I["n32"]; ends = st + nt   # exclusive
    assert len(st) == N and pool[ends[-1] - 1] == EOS
    rem = collections.defaultdict(list)   # doc -> [(rule, evidence)]
    # ---- decon_rules results (all with bench_math, task_format with bench_agentic)
    for nm, tag in ((raw, "text"), (raw + "_agentic", "ag")):
        Z = np.load(f"{R}/contam/{nm}/remove.npz"); rows = {}
        for l in open(f"{R}/contam/{nm}/removed.jsonl"): x = json.loads(l); rows.setdefault(x["doc"], f"{x['rule']}:{x['benchmark']}:{x['item']}")
        for d in Z["doc"].tolist(): rem[d].append((rows[d].split(":")[0] + ("" if tag == "text" else "_tools"), rows[d]))
    # ---- tool_ngram + if_ngram (IF 8-grams)
    B = pickle.load(open(f"{BD}/bench_agentic.pkl", "rb"))
    for d, (tn, nid, n) in any_hits(pool, ends, B, lambda tn: tn.startswith(("bfcl", "tau2"))).items(): rem[d].append(("tool_ngram", f"{tn}:{nid}:{n}gram"))
    # if_ngram: 8-grams of every IF prompt (any length), template filter >1% of the benchmark's items, degenerate dropped
    from build_bench import ngram_hashes
    B8 = dict(P=B["P"], tasks=B["tasks"], items=B["items"], grams={})
    rows8 = []
    for ti, tn in enumerate(B["tasks"]):
        if not tn.startswith("if"): continue
        its = B["items"][tn]; per = []
        for it in its:
            if len(it["qt"]) >= 8:
                h = ngram_hashes(it["qt"], 8); per.append(np.stack([h, np.full(len(h), ti, np.uint64), np.full(len(h), it["id"], np.uint64), np.zeros(len(h), np.uint64), np.arange(len(h), dtype=np.uint64)], 1))
        A = np.concatenate(per); ui = np.unique(A[:, [0, 2]], axis=0); hh, cnt = np.unique(ui[:, 0], return_counts=True)
        rows8.append(A[~np.isin(A[:, 0], hh[cnt > max(2, int(np.ceil(0.01 * len(its))))])])
    B8["grams"][8] = np.concatenate(rows8)
    for d, (tn, nid, n) in any_hits(pool, ends, B8, lambda tn: tn.startswith("if"), ns=(8,)).items(): rem[d].append(("if_ngram", f"{tn}:{nid}"))
    print(f"n-gram rules done {time.time()-t0:.0f}s", flush=True)
    # ---- short_query / if_prompt exact
    short = json.load(open(f"{BD}/short_exact.json"))
    ifx = {}
    for tn in ("ifeval", "ifbench", "ifbench_mt"):
        for it in B["items"].get(tn, []): ifx[re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", it["q"].lower())).strip()] = it["nid"]
    nrm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()
    # ---- bfcl_tool / tau2_tool
    S = json.load(open(f"{BD}/sigs.json")); IB = SigIndex(S["bfcl"]); IT = SigIndex(S["tau2"])
    TPL = json.load(open(f"{BD}/if_templates.json")); ifb_rx = [(p, tmpl_regex(p)) for p in TPL.get("ifbench", {}).get("patterns", [])]
    ifb_used = [(p, r) for p, r in ifb_rx if r is not None]; ife_rx = [(p, tmpl_regex(p)) for p in TPL.get("ifeval", {}).get("patterns", [])]; ife_rx = [(p, r) for p, r in ife_rx if r]
    ifeval_type_docs = collections.Counter(); emb_txt = []
    for d, r in enumerate(recs):
        users = [t["content"] for t in r["turns"] if t["role"] == "user"]
        for u in users:
            k = nrm(u)
            if k in short: rem[d].append(("short_query", f"short_exact:{short[k][0]}"))
            if k in ifx: rem[d].append(("if_prompt", f"exact:{ifx[k]}"))
        for t in r.get("tools") or []:
            ps = [p["name"] for p in t["params"]]
            h = IB.hit(t["name"], ps)
            if h: rem[d].append(("bfcl_tool", f"{h[0]}:{t['name']}~{h[1]['name']}"))
            h = IT.hit(t["name"], ps)
            if h: rem[d].append(("tau2_tool", f"{h[0]}:{t['name']}~{h[1]['name']}({h[1]['domain']})"))
        tooltxt = " ".join(f"{t['name']} {t['desc']}" for t in r.get("tools") or [])
        conv = (r.get("sys") or "") + "\n" + "\n".join(t["content"] for t in r["turns"])
        kt, kc = kw_hits(tooltxt), kw_hits(conv)
        for dom in KW:
            if kt[dom] or len(kc[dom]) >= 2: rem[d].append(("tau2_keyword", f"{dom}:{(kt[dom] or kc[dom])[:3]}"))
        full = re.sub(r"\s+", " ", "\n".join(users))
        for p, rx in ifb_used:
            if rx.search(full): rem[d].append(("if_template", f"ifbench_template:{p[:80]}")); break
        for p, rx in ife_rx:
            if rx.search(full): ifeval_type_docs[r["src"]] += 1; break
        emb_txt.append((" ".join(t["name"] for t in r.get("tools") or []) + " | " + (users[0] if users else ""))[:1500])
    print(f"short_query/bfcl_tool/tau2_tool/tau2_keyword/if_prompt/if_template done {time.time()-t0:.0f}s", flush=True)
    # ---- embedding (MiniLM-L6, mean pooled, cosine >= 0.80)
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(workers("DEFAULT_WORKERS_DECON"))
    mid = "sentence-transformers/all-MiniLM-L6-v2"; tk = AutoTokenizer.from_pretrained(mid); md = AutoModel.from_pretrained(mid).eval()

    def emb(xs):
        out = []
        with torch.inference_mode():
            for i in range(0, len(xs), 256):
                b = tk(xs[i:i + 256], padding=True, truncation=True, max_length=256, return_tensors="pt"); o = md(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float(); v = (o * m).sum(1) / m.sum(1); out.append(torch.nn.functional.normalize(v, dim=-1))
        return torch.cat(out)
    refs = json.load(open(f"{BD}/ref_texts.json")); RE_ = emb([x["text"] for x in refs]); DE = emb(emb_txt)
    for i in range(0, len(DE), 8192):
        sim = DE[i:i + 8192] @ RE_.T; mx, am = sim.max(1)
        for j in torch.nonzero(mx >= 0.80).flatten().tolist(): rem[i + j].append(("embedding", f"cos {float(mx[j]):.3f} vs {refs[int(am[j])]['kind']}"))
    emb_note = f"MiniLM-L6 refs {len(refs)} docs {len(DE)}"
    print(emb_note, f"{time.time()-t0:.0f}s", flush=True)
    # ---- tables + clean pool
    rules = ["task_format", "quiz_page", "code_benchmark", "code_source", "math_benchmark", "task_format_tools", "tool_ngram", "short_query", "bfcl_tool", "tau2_tool", "tau2_keyword", "embedding", "if_prompt", "if_ngram", "if_template"]
    by_rule = {k: collections.Counter() for k in rules}; by_rule_tok = collections.Counter(); first = collections.Counter(); per_src = collections.defaultdict(collections.Counter)
    for d, L_ in rem.items():
        rs = sorted({x[0] for x in L_}, key=rules.index)
        for x in rs: by_rule[x][recs[d]["src"]] += 1; by_rule_tok[x] += int(n32[d])
        first[rs[0]] += 1; per_src[recs[d]["src"]]["removed"] += 1; per_src[recs[d]["src"]]["removed_tok32k"] += int(n32[d])
    keep = np.array([d not in rem for d in range(N)])
    for d, r in enumerate(recs): per_src[r["src"]]["docs"] += 1; per_src[r["src"]]["tok32k"] += int(n32[d]); per_src[r["src"]]["kept"] += int(keep[d]); per_src[r["src"]]["kept_tok32k"] += int(n32[d]) * int(keep[d])
    with open(f"{R}/contam/{raw}_removed_agentic.jsonl", "w") as f:
        for d in sorted(rem): f.write(json.dumps(dict(doc=d, src=recs[d]["src"], id=recs[d]["id"], n_tok32k=int(n32[d]), rules=sorted({x[0] for x in rem[d]}), evidence=[x[1] for x in rem[d]][:6]), ensure_ascii=False) + "\n")
    J = dict(pool=raw, docs=N, removed_docs=int((~keep).sum()), removed_tok32k=int(n32[~keep].sum()), kept_docs=int(keep.sum()), kept_tok32k=int(n32[keep].sum()),
             removed_docs_by_rule_independent={k: dict(v, total=sum(v.values())) for k, v in by_rule.items()}, removed_tok32k_by_rule_independent=dict(by_rule_tok),
             removed_docs_by_first_rule=dict(first), per_source={k: dict(v) for k, v in per_src.items()}, ifeval_constraint_type_docs_kept_counted_only=dict(ifeval_type_docs),
             ifbench_templates_used=len(ifb_used), ifbench_templates_total=len(ifb_rx), ifeval_templates=len(ife_rx), embedding_rule=emb_note, wall_s=round(time.time() - t0))
    json.dump(J, open(f"{R}/contam/{raw}_decide_agentic.json", "w"), indent=1)
    write_clean(raw, clean, rem)
    print(json.dumps(J, indent=1), flush=True)


if __name__ == "__main__":
    main()
