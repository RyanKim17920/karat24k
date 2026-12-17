#!/usr/bin/env python3
"""Steps 2 and 4 of the first pool build.
  finalize.py prep [source ...]   render prompt_text, tokenize, drop prompts over 3,072 tokens and agentic episodes over 4,096 tokens
                                  -> $RL_WORK/stage/<source>.prep.jsonl
  finalize.py final               apply decon.py's list, drop duplicates across sources, apply the caps, split off a panel of 500 per domain
                                  -> $RL_WORK/first/<domain>/{train,panel}.jsonl and $RL_OUT/rl_ukeys.pre_backfill.npy
Every order and every choice comes from blake2b hashes, so the result is deterministic."""
import collections, glob, json, math, sys
from common import DL, DOMAINS, FIRST, MAX_PROMPT_TOK, PANEL_N, RECIPE, STAGE, UKEYS_FIRST, T, chunks, h64, jdump, jl_read, jl_write, norm_text, run_jobs, save_ukeys, validate_call

EPISODE_TOK = 4096; TURN_TOK = 256
# per-domain source priority (dedup keeps the first) and short names used in item ids
ORDER = {
    "math": ["rl_math_v2", "math_v4", "openthink", "libremath", "gsm8k"],
    "code": ["oci", "dolci_code"],
    "if": ["if_multi", "so_v2", "freeform", "citation", "calendar"],
    "agentic": ["agentic_v4", "ctu_pivot", "fc_pivot", "toolace", "when2call"],
}
CAP = RECIPE["first"]["cap"]                           # train+panel cap per source (deterministic hash order), None = no cap
NO_CALL_MAX = RECIPE["first"]["no_call_max_share"]     # agentic: largest share of no_call items in each source
LICENSE = dict(   # written to meta.license of every item, so the text is part of the output bytes
    rl_math_v2="cc-by-4.0",
    openthink="apache-2.0",
    libremath="apache-2.0",
    gsm8k="mit",
    oci="cc-by-4.0",
    dolci_code="odc-by",
    if_multi="odc-by",
    so_v2="cc-by-4.0",
    freeform="cc-by-4.0",
    citation="cc-by-4.0",
    calendar="cc-by-4.0",
    agentic_v4="openmdw-1.1",
    ctu_pivot="cc-by-4.0",
    fc_pivot="cc-by-4.0",
    toolace="apache-2.0",
    when2call="cc-by-4.0",
)     # math_v4: the license column of each row


def payload_keys(it):
    return [k for k in ("answer", "tests", "constraints", "tools", "expected") if k in it]


# ------------------------------------------------------------------------------------------------ prep
def prep_rows(rows, st):
    texts = [T.render_prompt(r["messages"], r.get("tools"), r["reasoning"]) for r in rows]
    for r, txt, tk in zip(rows, texts, T.encode_batch(texts)):
        st["in"] += 1; n = len(tk)
        # marker hygiene: exactly the template's own control ids
        n_asst = sum(1 for m in r["messages"] if m["role"] == "assistant") + 1
        exp_think = n_asst if r["reasoning"] == "off" else n_asst - 1
        if tk.count(T.ASSISTANT_ID) != n_asst or tk.count(T.THINK_ID) != exp_think or tk.count(T.ENDTHINK_ID) != exp_think or tk.count(T.EOS_ID) or tk.count(T.SYSTEM_ID) > 1:
            st["drop_marker_mismatch"] += 1; continue
        if n > MAX_PROMPT_TOK: st["drop_prompt_gt_3072"] += 1; continue
        r["prompt_text"] = txt; r.setdefault("meta", {})["n_prompt_tokens"] = n
        if r["domain"] == "agentic":
            steps = r["expected"]["steps"]; obs = 0; act = 0
            for s in steps:
                if "calls" in s:
                    act += min(TURN_TOK, len(T.encode(T.assistant_text("", s["calls"]))) + 8)
                    if s.get("outputs"): obs += len(T.encode("\n" + "".join(T.tool_response_turn(o) for o in s["outputs"]) + T.gen_prompt(r["reasoning"])))
                else: act += 64
            r["meta"]["episode_tokens_est"] = n + obs + act
            if n + obs + act > EPISODE_TOK: st["drop_episode_gt_4096"] += 1; continue
        yield r


def prep_one(src, stage=STAGE):
    st = collections.Counter()
    st["kept"] = jl_write(f"{stage}/{src}.prep.jsonl", (r for rows in chunks(jl_read(f"{stage}/{src}.jsonl")) for r in prep_rows(rows, st)))
    jdump(dict(st), f"{stage}/{src}.prep.stats.json"); print(src, json.dumps(st), flush=True)


# ------------------------------------------------------------------------------------------------ final
def dedup_key(it):
    parts = [m.get("content") or "" for m in it["messages"] if m["role"] != "system"]
    if it["domain"] == "agentic" or len([m for m in it["messages"] if m["role"] == "user"]) > 1:
        parts += [json.dumps(it.get("expected", {}).get("steps", [{}])[0], sort_keys=True)]     # same context, different target = different item
    return h64(norm_text("\n".join(parts)))


def alloc(sizes, total):
    """panel quota per source ~ sqrt(size), >= min(20, size), sums to total."""
    w = {s: math.sqrt(n) for s, n in sizes.items() if n}
    q = {s: max(min(20, sizes[s]), int(total * w[s] / sum(w.values()))) for s in w}
    while sum(q.values()) > total: s = max(q, key=lambda k: q[k]); q[s] -= 1
    i = 0; keys = sorted(w, key=lambda k: -w[k])
    while sum(q.values()) < total and any(q[k] < sizes[k] for k in keys):
        k = keys[i % len(keys)]
        if q[k] < sizes[k]: q[k] += 1
        i += 1
    return q


def math_v4_licenses():
    import pyarrow.parquet as pq
    lic = {}
    for p in glob.glob(f"{DL}/nvidia__Nemotron-SFT-Math-v4/data/*.parquet"):
        t = pq.read_table(p, columns=["uuid", "license"]); lic.update(zip(t.column(0).to_pylist(), t.column(1).to_pylist()))
    return lic


def final():
    MV4 = math_v4_licenses(); counts = {}; seen_text = set(); seen_ukey = set(); allkeys = set()
    for dom in DOMAINS:
        pool = []
        for src in ORDER[dom]:
            rem = json.load(open(f"{STAGE}/decon/{src}.json"))["removed_ids"]
            items = [it for it in jl_read(f"{STAGE}/{src}.prep.jsonl") if it["rid"] not in rem]
            c = collections.Counter(); kept = []
            if dom == "agentic":      # the recorded expert calls must pass the schema check of the environment, else the item cannot be solved
                ok = []
                for it in items:
                    tb = {t["name"]: t for t in it["tools"]}
                    if not any(validate_call(cl, tb) for st_ in it["expected"]["steps"] for cl in st_.get("calls", [])): ok.append(it)
                    else: c["expected_schema_invalid"] += 1
                items = ok
            for it in sorted(items, key=lambda x: h64(f"{src}|{x['rid']}")):
                k = dedup_key(it); single = it["domain"] != "agentic" and sum(m["role"] == "user" for m in it["messages"]) == 1
                if k in seen_text: c["dup_text"] += 1; continue
                if single and it["ukey"] in seen_ukey: c["dup_ukey"] += 1; continue
                seen_text.add(k)
                if single: seen_ukey.add(it["ukey"])
                kept.append(it)
            if dom == "agentic":
                nc = [x for x in kept if x["expected"]["kind"] == "no_call"]; ch = [x for x in kept if x["expected"]["kind"] != "no_call"]
                lim = int(NO_CALL_MAX / (1 - NO_CALL_MAX) * len(ch)); c["cap_no_call"] = max(0, len(nc) - lim); kept = ch + nc[:lim]
                kept.sort(key=lambda x: h64(f"{src}|{x['rid']}"))
            if CAP[src] is not None and len(kept) > CAP[src]: c["cap_source"] = len(kept) - CAP[src]; kept = kept[:CAP[src]]
            for it in kept: it["meta"]["license"] = MV4.get(it["rid"], "unknown") if src == "math_v4" else LICENSE[src]
            counts[src] = dict(c, final=len(kept)); pool += kept
        # panel: one item per ukey group. The other items of that group are dropped, so train and panel share no ukey.
        by_src = collections.defaultdict(list)
        for it in pool: by_src[it["src"]].append(it)
        sizes = {s: len({x["ukey"] for x in v}) for s, v in by_src.items()}; q = alloc(sizes, PANEL_N)
        panel, panel_u = [], set()
        for s, v in by_src.items():
            us = set(sorted({x["ukey"] for x in v}, key=lambda u: h64(f"panel|{u}"))[:q.get(s, 0)]); seen_p = set()
            for x in sorted(v, key=lambda x: h64(f"pick|{x['rid']}")):
                if x["ukey"] in us and x["ukey"] not in seen_p: panel.append(x); seen_p.add(x["ukey"])
            panel_u |= us
        train = [x for x in pool if x["ukey"] not in panel_u]
        for split, rows in (("train", train), ("panel", panel)):
            rows = sorted(rows, key=lambda x: h64(f"order|{x['src']}|{x['rid']}"))
            counts[f"{dom}/{split}"] = jl_write(f"{FIRST}/{dom}/{split}.jsonl", (final_item(x) for x in rows))
            for x in rows: allkeys.add(x["ukey"]); allkeys.update(x.get("alt_ukeys") or [])
        print(dom, counts[f"{dom}/train"], counts[f"{dom}/panel"], flush=True)
    save_ukeys(allkeys, UKEYS_FIRST); jdump(counts, f"{FIRST}/counts.json"); print("rl_ukeys", len(allkeys), flush=True)


def final_item(x):
    meta = dict(x.get("meta") or {}); meta["reasoning"] = x["reasoning"]; meta["alt_ukeys"] = x.get("alt_ukeys") or []; meta["source_row"] = x["rid"]
    o = dict(id=f"{x['domain']}/{x['src']}/{x['rid']}", ukey=x["ukey"], domain=x["domain"], source=x["src"], messages=x["messages"], prompt_text=x["prompt_text"])
    for k in payload_keys(x): o[k] = x[k]
    o["ref_solution"] = x.get("ref_solution"); o["meta"] = meta
    return o


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        srcs = sys.argv[2:] or [s for d in DOMAINS for s in ORDER[d]]
        for _ in run_jobs(prep_one, [(s,) for s in srcs]): pass
    elif cmd == "final": final()
    else: sys.exit(f"unknown command {cmd}")
