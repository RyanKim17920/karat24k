#!/usr/bin/env python
"""SFT data prep with an assistant-only loss mask.

Tokens: GPT-2 BPE (tiktoken "gpt2", encode_ordinary), flat uint16, no header, EOS 50256 after every example (= decay/ format).
Mask:   uint8, SAME length as the tokens. mask[i]=1 <=> token i is an assistant-response token (assistant content, its trailing
        "\\n", and the example's closing EOS), i.e. the loss is computed when PREDICTING token i. 0 = system/user/template tokens.
Template (identical to prep_decay.chat_text):
    <|system|>\\n{system}\\n       (if present; mask 0)
    <|user|>\\n{user}\\n           (mask 0)
    <|assistant|>\\n               (mask 0)   {assistant}\\n  (mask 1)       ... every turn, every assistant turn masked in
    <|endoftext|> 50256            (mask 1)
Trailing non-assistant turns are trimmed so every example ends on an assistant turn. Segments are tokenized separately; every
segment boundary falls between "\\n" and a non-space char, where GPT-2 pre-tokenization always splits, so the ids equal
encode_ordinary(whole text) (asserted on the first batch of every source; re-checked in verify_hq_sft.py).

All sources run sequentially in ONE process (priority order below) so exact-duplicate prompts can be removed ACROSS sources:
key = blake2b(mode + user turns), mode = think/no_think (so a think and a no_think answer to the same prompt both survive);
an example is dropped if its key was seen in an EARLIER source (within-source repeats, e.g. OMI2's several solutions per
problem, are kept). Val: examples whose key%100==0 go to the per-source val (until --val_tokens), and later train examples with a
val key are dropped (no prompt leak). Train examples go to a uniformly random bucket _src/<src>/b{k}.{bin,mask}; mix.py shuffles.
Usage: python prep_sft.py [--only src1,src2]
"""
import argparse, hashlib, json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, recipe, workers
import numpy as np
import pyarrow.parquet as pq

OUT = f"{GOLDEN_DATA}/base_build/sft"
DL = f"{GOLDEN_DATA}/base_build/_dl"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_decay import THINK_EMPTY, ROLE
from prep_hq import ukey, download, ST2_NO_THINK   # the same prompt hash that prep_hq.py uses for the midtrain/SFT partition

# ---------------------------------------------------------------- example construction


def segments(turns):
    """turns: iterable of dicts with role/from + content/value -> ([(text, m)], key) or None"""
    segs, users, think = [], [], False
    for t in turns:
        r = ROLE.get(t.get("role") or t.get("from"))
        c = t.get("content") if t.get("content") is not None else t.get("value")
        if r is None or c is None: continue
        c = THINK_EMPTY.sub("", c).strip()
        if not c: continue
        if r == "assistant":
            segs += [("<|assistant|>\n", 0), (c + "\n", 1)]; think |= "<think>" in c
        else:
            segs.append((f"<|{r}|>\n{c}\n", 0))
            if r == "user": users.append(c)
    last = max((i for i, (_, m) in enumerate(segs) if m), default=-1)
    if last < 0 or not users: return None
    key = int.from_bytes(hashlib.blake2b((("T" if think else "N") + "\x1f".join(users)).encode("utf-8", "replace"), digest_size=8).digest(), "little")
    return segs[:last + 1], key


def oneturn(u, a): return [dict(role="user", content=u), dict(role="assistant", content=a)]

# ---------------------------------------------------------------- sources


def hf_list(repo):
    from huggingface_hub import HfApi
    return sorted(s.rfilename for s in HfApi().dataset_info(repo).siblings)


ST2_THINK = ["multi_turn_reasoning_if_think", "smoltalk_everyday_convs_reasoning_Qwen3_32B_think", "smoltalk_systemchats_Qwen3_32B_think",
             "table_gpt_Qwen3_32B_think", "s1k_1.1_think", "OpenThoughts3_1.2M_think"]
# left out: the multilingual subsets, the 64k-token LongAlign subsets and the tool-call traces (the template has no tool role)
RECIPE = recipe(os.path.dirname(os.path.abspath(__file__))); BUDGET = RECIPE["sft_budget"]; ST2_CAP = RECIPE["sft_subset_cap"]


def st2_items(subs):
    sub = lambda f: re.sub(r"-\d{5}-of-\d{5}\.parquet$", "", f[4:])
    fs = [f for f in hf_list("HuggingFaceTB/smoltalk2") if f.startswith("SFT/") and f.endswith(".parquet")]
    out = []
    for s in subs:
        g = sorted(f for f in fs if sub(f) == s)
        if s == "OpenThoughts3_1.2M_think": g = [g[i] for k in range(5) for i in range(k, len(g), 5)]
        out += [(f, s) for f in g]
    return out


def st2_instruct_turns(r):   # key%4 != 0 (prep_hq st2_mt took key%4 == 0 into midtrain/)
    us = [m["content"] for m in r["messages"] if m.get("role") == "user"]
    return r["messages"] if us and ukey("\x1f".join(us)) % 4 != 0 else None


def short(t, n=24_576):   # cheap char prefilter before tokenizing (4096-token cap x ~6 chars/token)
    return t if t is not None and sum(len(x.get("content") or x.get("value") or "") for x in t) <= n else None


def omi_items(): return [(f"data/train-{i:05d}-of-00032.parquet", "omi2") for i in list(range(2, 32, 4)) + list(range(1, 32, 2)) + list(range(12, 32, 4))]
def oci_items(): return [(f"data/train-{i:05d}-of-00050.parquet", "oci") for k in range(5) for i in range(k, 50, 5)]


def first_user(t):
    for x in t:
        if ROLE.get(x.get("role") or x.get("from")) == "user": return (x.get("content") if x.get("content") is not None else x.get("value")) or ""
    return ""


def omr_items(): return [(f, "cot") for f in (lambda fs: [fs[i] for k in range(8) for i in range(k, len(fs), 8)])(
    [f for f in hf_list("nvidia/OpenMathReasoning") if f.startswith("data/cot-") and f.endswith(".parquet")])][::-1]   # back-to-front


SOURCES = {   # priority order = dict order (earlier source wins a duplicate prompt).
    "st2_instruct": dict(repo="HuggingFaceTB/smoltalk2", items=lambda: st2_items(ST2_NO_THINK), cols=["messages"], turns=st2_instruct_turns, budget=BUDGET["st2_instruct"],
                         licence="Apache-2.0 (per-subset upstream licences apply)",
                         note="SmolTalk2 SFT English no_think subsets (" + ", ".join(ST2_NO_THINK) + "), prompt-hash 3/4 (key%4!=0; the other 1/4 is in midtrain/)"),
    "dolci": dict(repo="allenai/Dolci-Instruct-SFT", items=lambda: [(f"data/train-{i:05d}-of-00015.parquet", "all") for i in range(15)], cols=["messages"],
                  turns=lambda r: short(r["messages"]), budget=BUDGET["dolci"], licence="ODC-BY 1.0 (mixture; per-subset upstream licences)",
                  note="Dolci-Instruct-SFT (OLMo 3 instruct SFT mix), all rows <= 4096 tokens"),
    "tulu3": dict(repo="allenai/tulu-3-sft-mixture", items=lambda: [(f"data/train-{i:05d}-of-00006.parquet", "all") for i in range(6)], cols=["messages"],
                  turns=lambda r: short(r["messages"]), budget=BUDGET["tulu3"], licence="ODC-BY 1.0 (mixture; some subsets carry their own, incl. non-commercial, licences)",
                  note="Tulu 3 SFT mixture, all rows (overlap with Dolci removed by prompt dedup)"),
    "smolsmol": dict(repo="HuggingFaceTB/smol-smoltalk", items=lambda: [(f"data/train-{i:05d}-of-00004.parquet", "all") for i in range(4)], cols=["messages"],
                     turns=lambda r: short(r["messages"]), budget=BUDGET["smolsmol"], licence="Apache-2.0", note="smol-smoltalk train split (SmolTalk subset for small models)"),
    "omi2": dict(repo="nvidia/OpenMathInstruct-2", items=omi_items, cols=["problem", "generated_solution"],
                 turns=lambda r: oneturn(r["problem"], r["generated_solution"]), budget=BUDGET["omi2"], licence="CC-BY-4.0",
                 note="OpenMathInstruct-2 train, 1-turn chat, capped 0.5B (several solutions per problem kept)"),
    "oci": dict(repo="nvidia/OpenCodeInstruct", items=oci_items, cols=["input", "output", "average_test_score"],
                turns=lambda r: short(oneturn(r["input"], r["output"])) if (r["average_test_score"] or 0) >= 0.9 else None, budget=BUDGET["oci"],
                licence="CC-BY-4.0", note="OpenCodeInstruct, average_test_score>=0.9, 1-turn chat, capped 0.5B"),
    "st2_think": dict(repo="HuggingFaceTB/smoltalk2", items=lambda: st2_items(ST2_THINK), cols=["messages"], turns=lambda r: short(r["messages"]), budget=BUDGET["st2_think"],
                      licence="Apache-2.0 (per-subset upstream licences apply)",
                      note="SmolTalk2 SFT English short think subsets (" + ", ".join(ST2_THINK) + "), <= 4096 tokens; OpenThoughts3_1.2M_think capped 0.15B"),
    "numina_sft": dict(repo="project-numina/NuminaMath-1.5", items=lambda: [(f"data/train-{i:05d}-of-00003.parquet", "all") for i in range(3)], cols=["problem", "solution"],
                       turns=lambda r: short(oneturn(r["problem"], r["solution"])) if r.get("problem") and r.get("solution") and ukey(r["problem"]) % 2 == 1 else None,
                       budget=BUDGET["numina_sft"], licence="Apache-2.0", note="NuminaMath-1.5, prompt-hash half key%2==1 (other half in midtrain/), <= 4096 tokens"),
    "omr_sft": dict(repo="nvidia/OpenMathReasoning", items=omr_items, cols=["problem", "generated_solution"],
                    turns=lambda r: short(oneturn(r["problem"], r["generated_solution"]), 14_000) if r.get("generated_solution") and ukey(r["problem"]) % 2 == 1 else None,
                    budget=BUDGET["omr_sft"], licence="CC-BY-4.0", note="OpenMathReasoning cot (R1 traces, <think> kept), prompt-hash half key%2==1 (other half in midtrain/), <= 4096 tokens, capped 0.35B"),
}

# ---------------------------------------------------------------- tokenization
_enc = None


def _enc_get():
    global _enc
    if _enc is None:
        import tiktoken; _enc = tiktoken.get_encoding("gpt2")
    return _enc


def _tok(exs):
    """exs: list of segment lists -> list of (ids uint16, mask uint8) incl. trailing EOS (mask 1)"""
    enc = _enc_get(); flat = [s for segs in exs for s, _ in segs]; ids = enc.encode_ordinary_batch(flat); out = []; j = 0
    for segs in exs:
        a, m = [], []
        for _, mm in segs:
            x = ids[j]; j += 1; a += x; m += [mm] * len(x)
        a.append(EOS); m.append(1); out.append((np.asarray(a, np.uint16), np.asarray(m, np.uint8)))
    return out


def rows_of(repo, fn, cols, dd):
    p = download(repo, fn, dd)
    try:
        for rb in pq.ParquetFile(p).iter_batches(batch_size=2048, columns=cols): yield rb.to_pylist()
    finally:
        os.remove(p)


def load_keys(path, script):
    """prompt keys of another part of the build. Without them the same prompts would stay in both parts."""
    if not os.path.exists(path): raise SystemExit(f"missing {path}: run {script} first")
    return set(np.load(path).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--val_tokens", type=int, default=1_000_000)
    ap.add_argument("--max_doc_tokens", type=int, default=4096)
    ap.add_argument("--buckets", type=int, default=16)
    ap.add_argument("--nproc", type=int, default=workers())
    a = ap.parse_args(); K = a.buckets
    from multiprocessing import Pool
    names = list(SOURCES) if not a.only else [s for s in SOURCES if s in a.only.split(",")]
    prev = set(); summary = {}
    midtrain_keys = load_keys(f"{GOLDEN_DATA}/base_build/midtrain/prompt_keys.npy", "mt_keys.py")   # first user turns of the chat-formatted midtrain docs
    print(f"midtrain prompt keys: {len(midtrain_keys)}", flush=True)
    if a.only:   # resuming a subset: earlier sources' keys come from their saved key files
        for s in SOURCES:
            if s in names: break
            prev |= load_keys(f"{OUT}/{s}/keys.npy", f"prep_sft.py --only {s}"); print(f"loaded {s} keys", flush=True)
    T0 = time.time()
    with Pool(a.nproc) as pool:
        for src in names:
            S = SOURCES[src]; od, bd, dd = f"{OUT}/{src}", f"{OUT}/_src/{src}", f"{DL}/sft_{src}"
            for d in (od, bd, dd): os.makedirs(d, exist_ok=True)
            for f in os.listdir(bd): os.remove(f"{bd}/{f}")
            rng = np.random.default_rng(sum(map(ord, src)) * 104729)
            fb = [(open(f"{bd}/b{k:03d}.bin", "wb"), open(f"{bd}/b{k:03d}.mask", "wb")) for k in range(K)]
            fv, fvm = open(f"{od}/val.bin.part", "wb"), open(f"{od}/val_mask.bin.part", "wb")
            cur, valkeys = set(), set(); checked = False
            st = dict(source=src, repo=S["repo"], licence=S["licence"], note=S["note"], budget=S["budget"], max_doc_tokens=a.max_doc_tokens,
                      files=[], rows_seen=0, ex_kept=0, drop_format=0, drop_dup_xsource=0, drop_dup_midtrain=0, drop_val_prompt=0, drop_len=0, train_tokens=0,
                      train_masked=0, val_tokens=0, val_masked=0, subsets={})
            t0 = time.time(); items = S["items"](); print(f"[{src}] {len(items)} files", flush=True)
            for fn, subset in items:
                if S["budget"] and st["train_tokens"] >= S["budget"]: break
                ss = st["subsets"].setdefault(subset, dict(train_tokens=0, examples=0))
                cap = ST2_CAP.get(subset) if src.startswith("st2") else None
                if cap and ss["train_tokens"] >= cap: continue
                ntok_file = 0
                for rows in rows_of(S["repo"], fn, S["cols"], dd):
                    st["rows_seen"] += len(rows); exs = []
                    for r in rows:
                        tt = S["turns"](r); e = segments(tt) if tt else None
                        if e is None: st["drop_format"] += 1; continue
                        if e[1] in prev: st["drop_dup_xsource"] += 1; continue
                        if ukey(first_user(tt)) in midtrain_keys: st["drop_dup_midtrain"] += 1; continue
                        exs.append(e)
                    if not exs: continue
                    chunks = [exs[i::a.nproc] for i in range(a.nproc)]
                    parts = pool.map(_tok, [[s for s, _ in c] for c in chunks if c])
                    res = [(x, e[1], e[0]) for c, part in zip([c for c in chunks if c], parts) for x, e in zip(part, c)]
                    if not checked:   # BPE boundary invariant: segment-wise == whole-text tokenization
                        enc = _enc_get()
                        for (ids, m), _, segs in res[:200]:
                            whole = enc.encode_ordinary("".join(s for s, _ in segs)) + [EOS]
                            assert ids.tolist() == whole, f"segment tokenization != whole-text tokenization in {src}"
                        checked = True; print(f"  [{src}] segment-vs-whole tokenization check OK on {min(200, len(res))} examples", flush=True)
                    vb, vm, bb = [], [], [[] for _ in range(K)]
                    for (ids, m), key, _ in res:
                        n = len(ids)
                        if n > a.max_doc_tokens: st["drop_len"] += 1; continue
                        if key in valkeys or (key % 100 == 0 and st["val_tokens"] < a.val_tokens):   # val prompt
                            if st["val_tokens"] < a.val_tokens:
                                vb.append(ids); vm.append(m); valkeys.add(key); cur.add(key); st["val_tokens"] += n; st["val_masked"] += int(m.sum())
                            else: st["drop_val_prompt"] += 1   # same prompt as a val example: never in train
                            continue
                        k = int(rng.integers(0, K)); bb[k].append((ids, m)); cur.add(key)
                        st["ex_kept"] += 1; st["train_tokens"] += n; st["train_masked"] += int(m.sum()); ss["train_tokens"] += n; ss["examples"] += 1; ntok_file += n
                    for k in range(K):
                        if bb[k]:
                            np.concatenate([x for x, _ in bb[k]]).tofile(fb[k][0]); np.concatenate([y for _, y in bb[k]]).tofile(fb[k][1])
                    if vb: np.concatenate(vb).tofile(fv); np.concatenate(vm).tofile(fvm)
                    if (S["budget"] and st["train_tokens"] >= S["budget"]) or (cap and ss["train_tokens"] >= cap): break
                st["files"].append(dict(file=fn, subset=subset, train_tokens=ntok_file))
                print(f"[{src}] {fn} +{ntok_file/1e6:.1f}M; total {st['train_tokens']/1e9:.3f}B kept {st['ex_kept']} dup {st['drop_dup_xsource']} "
                      f"fmt {st['drop_format']} len {st['drop_len']}; {time.time()-t0:.0f}s", flush=True)
            for f, g in fb: f.close(); g.close()
            fv.close(); fvm.close(); os.replace(f"{od}/val.bin.part", f"{od}/val.bin"); os.replace(f"{od}/val_mask.bin.part", f"{od}/val_mask.bin")
            np.save(f"{od}/keys.npy", np.fromiter(cur, np.uint64, len(cur)))
            prev |= cur; st["unique_prompt_keys"] = len(cur); st["wall_s"] = round(time.time() - t0)
            st["mask_frac_train"] = st["train_masked"] / max(1, st["train_tokens"])
            json.dump(st, open(f"{od}/stats.json", "w"), indent=1); summary[src] = st["train_tokens"]
            print("DONE", json.dumps({k: v for k, v in st.items() if k not in ("files",)}), flush=True)
    print(f"ALL DONE {json.dumps(summary)} total {sum(summary.values())/1e9:.3f}B in {time.time()-T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
