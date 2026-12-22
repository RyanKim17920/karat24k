#!/usr/bin/env python
"""Pool step 1: per-source DOC POOL (tokenizer-independent: GPT-2 ids, losslessly decodable).

  python pool.py <stage> <source> [--budget N] [--nproc 32] [--fresh]
Output: $GOLDEN_DATA/pool_build/pools/<stage>/_src/<source>/b{000..31}.bin (+ .meta: per doc blake2b hash of its GPT-2 ids+EOS, rank = position
in the source's read order, tag = sub-source id e.g. code language) and pools/<stage>/<source>/stats.json. Every doc goes to a uniformly random
bucket (merge.py shuffles bucket by bucket).
Same download / filter / formatting / tokenisation as the prep of the base build and its extension (data/base/prep_hq.py SOURCES: repo, cols, fmt).
File order = the files the base build read, then the files its extension read, then the rest of the source's canonical (strided) list, so the docs
they used are re-extracted first and the pool continues past them; files read by the MIDTRAIN sibling (synth_mt / finephrase_mt) are skipped.
Exact within-source dedup (doc hash) here; forbid (extended_build midtrain/sft train + all val docs) and cross-source dedup are applied in merge.py.
Resumable: state.json after every file (bucket sizes + rng state); a restart truncates to it and skips finished files.
"""
import argparse, json, os, re, sys, time
import numpy as np
import pyarrow.parquet as pq, pyarrow.compute as pc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import prep_hq as P

STACK_FRAC = RECIPE["code_language_share"]
LANGS = list(STACK_FRAC)
FP_SUBS = ["faq", "tutorial", "math", "table"]

# stage -> source -> config (the budgets come from recipe.json).  base = prep_hq SOURCES key (repo/cols/fmt/files);  filt = arrow pre-filter (col, min) before to_pylist
CFG = {
    "pretrain": {
        "fwedu4": dict(base="fwedu4", filt=("int_score", 4)),
        "dclm": dict(base="dclm", filt=("fasttext_score", P.DCLM_THR)),
        "finepdfs": dict(base="finepdfs"),
        "stackv2": dict(base="stackv2", groups=STACK_FRAC),
        "finephrase": dict(base="finephrase"),
        "synth": dict(base="synth"),
        "finemath4": dict(base="finemath4"),
        "cosmo2": dict(base="cosmo2"),
    },
}
# ---------------- MIDTRAIN (mostly the Olmo 3 Dolmino mix allenai/dolma3_dolmino_mix-100B-1025, ODC-BY) ----------------
D25 = "allenai/dolma3_dolmino_mix-100B-1025"
FIM_LANG = {"Python": "Python", "Cpp": "C++", "Java": "Java", "JavaScript": "JavaScript", "TypeScript": "TypeScript", "C": "C", "Go": "Go", "Rust": "Rust",
            "CSharp": "C#", "Shell": "Shell"}


def d25(comp, step=1):
    return [(f, None) for f in P.strided(sorted(f for f in P.hf_list(D25, f"data/{comp}/") if f.endswith(".zst")), step)]


def fim_files():   # top edu vigintile first (19, 17, 16, 15), language = group (caps STACK_FRAC)
    allf = [f for f in P.hf_list(D25, "data/stack_edu-fim_vigintile_") if f.endswith(".zst")]; out = []
    for v in ("19", "17", "16", "15"):
        for dl, lang in FIM_LANG.items():
            out += [(f, lang) for f in sorted(allf) if f.split("/")[1] == f"stack_edu-fim_vigintile_{v}_{dl}"]
    return out


CODE_RE = re.compile(r"```(?:python|py|cpp|c\+\+|java|javascript|js|go|rust|c|csharp)?\s*\n[\s\S]*?(?:def |#include|public |class |func |fn |function |import |using )")


def ot2_code(r):   # OpenThoughts2 traces whose solution is a program (code-fenced block with code keywords) -> code reasoning
    t = r.get("text") or ""
    return t if CODE_RE.search(t) else None


def synth_ex(keep):   # PleIAs/SYNTH rows filtered by the `exercise` field (English only, same rendering as synth_fmt in prep_hq.py)
    def f(r):
        if r.get("exercise") not in keep: return None
        return P.synth_fmt(r)
    return f


SYNTH_QA = {"mcq", "math mcq", "math exercise", "rag"}
SYNTH_GEN = {"memorization", "constrained writing", "creative writing", "editing", "cooking"}
SYNTH_COLS = ["language", "exercise", "query", "synthetic_reasoning", "synthetic_answer"]


def omr4k(r):   # OpenMathReasoning cot, prompt-hash half key%2==0 (as omr_mt in prep_hq.py); char prefilter 15000 for the 4096-token cap
    if not r.get("generated_solution") or len(r["generated_solution"]) + len(r["problem"]) > 15000 or P.ukey(r["problem"]) % 2 != 0: return None
    return P.one(r["problem"], r["generated_solution"])


def nemo_on4k(r):
    if r.get("reasoning") != "on" or not r.get("output") or len(r["output"]) > 15000: return None
    x = r.get("input")
    if isinstance(x, str):
        import ast
        try: x = json.loads(x)
        except Exception:
            try: x = ast.literal_eval(x)
            except Exception: x = [dict(role="user", content=x)]
    turns = [t for t in (x or []) if isinstance(t, dict)]
    return P.chat_text(turns + [dict(role="assistant", content=r["output"])])


TXT = lambda r: r.get("text") or None
NQA = lambda r: r["text"] if r.get("text") and "Answer" in r["text"] else None   # diverse-QA docs end in Question/Answer pairs
L4K = 4096   # reasoning-trace cap (GPT-2 tokens incl. EOS; the 32k tokenizer gives ~0.95-0.97x as many tokens, so <= ~4,000 of ours)


def dsrc(comp, note, fmt=TXT, step=1, files=None):
    return dict(repo=D25, files=files or (lambda: d25(comp, step)), cols=None, fmt=fmt, licence="ODC-BY 1.0", note=f"Dolmino mix 100B-1025 data/{comp}: {note}")


P.SOURCES.update({
    "d_math_meta": dsrc("math-meta-reasoning", "math meta-reasoning"), "d_code_meta": dsrc("code-meta-reasoning", "code meta-reasoning"),
    "d_progverif": dsrc("program_verifiable", "program-verifiable traces (GPT-4.1/o4-mini, verified)"),
    "d_omr_full": dsrc("omr-rewrite-fullthoughts", "OMR rewrite full-thoughts"),
    "d_ot2_code": dsrc("openthoughts2-reasoning-traces", "OpenThoughts2 traces, code-solution subset", fmt=ot2_code),
    "d_cranecode": dsrc("cranecode", "CraneCode (Python, SwallowCode-style rewrite)", step=7),
    "d_cranemath": dsrc("cranemath", "CraneMath", step=7),
    "d_tinymath": dict(repo=D25, files=lambda: [x for pair in zip(d25("tinymath-mind", 10), d25("tinymath-pot", 1) + [None] * 400) for x in pair if x],
                       cols=None, fmt=TXT, licence="ODC-BY 1.0", note="Dolmino mix 100B-1025 TinyMATH Mind + PoT"),
    "d_math": dsrc("dolmino-math", "Dolmino math (OLMo 2 Dolmino math, decontaminated by AI2)", step=37),
    "d_megamatt": dsrc("megamatt", "MegaMatt (Qwen3 rewrite of MegaMath-Web-Pro)", step=7),
    "d_nemo_qa": dsrc("nemotron-synth-qa", "Nemotron-CC synthetic diverse-QA pairs (docs containing 'Answer')", fmt=NQA, step=31),
    "d_flashcards": dsrc("reddit_to_flashcards", "Reddit-to-Flashcards MCQ", step=41),
    "d_rcqa": dict(repo=D25, files=lambda: [x for t in zip(d25("wiki_to_rcqa-part1", 47), d25("wiki_to_rcqa-part2", 47), d25("wiki_to_rcqa-part3", 47)) for x in t],
                   cols=None, fmt=TXT, licence="ODC-BY 1.0", note="Dolmino mix 100B-1025 Wiki-to-RCQA parts 1-3"),
    "d_flan": dsrc("dolmino_1-flan", "Dolmino-1 FLAN", step=7),
    "d_fim": dict(repo=D25, files=fim_files, cols=None, fmt=TXT, licence="ODC-BY 1.0 (Stack-Edu: per-file licences)",
                  note="Dolmino mix 100B-1025 Stack-Edu FIM (vigintiles 19,17,16,15; 50% of docs FIM-rearranged with <|fim_suffix|>/<|fim_prefix|>/<|fim_middle|> strings, kept as text)"),
    "synth_qa": dict(P.SOURCES["synth_mt"], cols=SYNTH_COLS, fmt=synth_ex(SYNTH_QA), note="PleIAs/SYNTH English, exercise in mcq/math mcq/math exercise/rag, back files"),
    "synth_gen": dict(P.SOURCES["synth_mt"], cols=SYNTH_COLS, fmt=synth_ex(SYNTH_GEN), note="PleIAs/SYNTH English, exercise in memorization/constrained writing/creative writing/editing/cooking, back files"),
    "omr4k": dict(P.SOURCES["omr_mt"], fmt=omr4k, note="OpenMathReasoning cot, prompt-hash half key%2==0, <= 4096 GPT-2 tokens"),
    "nemo_on4k": dict(P.SOURCES["nemo_on_mt"], fmt=nemo_on4k, note="Llama-Nemotron-Post-Training SFT chat+safety+science reasoning=on, <= 4096 GPT-2 tokens, chat text"),
})
CHAT_SFT_FILTER = {"numina_mt", "tinygsm", "st2_mt", "omr4k", "nemo_on4k", "synth_qa", "synth_gen"}
CFG["midtrain"] = {
    "d_math_meta": dict(base="d_math_meta", max_doc_tokens=L4K), "d_progverif": dict(base="d_progverif", max_doc_tokens=L4K),
    "d_omr_full": dict(base="d_omr_full", max_doc_tokens=L4K), "omr4k": dict(base="omr4k", max_doc_tokens=L4K, mt_base="omr_mt"),
    "d_tinymath": dict(base="d_tinymath"), "d_cranemath": dict(base="d_cranemath"),
    "d_code_meta": dict(base="d_code_meta", max_doc_tokens=L4K), "d_ot2_code": dict(base="d_ot2_code", max_doc_tokens=L4K),
    "d_cranecode": dict(base="d_cranecode"),
    "synth_qa": dict(base="synth_qa", max_doc_tokens=L4K, mt_base="synth_mt"), "d_nemo_qa": dict(base="d_nemo_qa"),
    "d_math": dict(base="d_math"), "d_megamatt": dict(base="d_megamatt"),
    "numina_mt": dict(base="numina_mt"), "tinygsm": dict(base="tinygsm"),
    "d_fim": dict(base="d_fim", groups={FIM_LANG[k]: STACK_FRAC[FIM_LANG[k]] for k in FIM_LANG}),
    "d_flashcards": dict(base="d_flashcards"), "d_rcqa": dict(base="d_rcqa"), "d_flan": dict(base="d_flan"),
    "st2_mt": dict(base="st2_mt"), "nemo_on4k": dict(base="nemo_on4k", max_doc_tokens=L4K, mt_base="nemo_on_mt"),
    "synth_gen": dict(base="synth_gen", max_doc_tokens=L4K, mt_base="synth_mt"),
    "finephrase_mt": dict(base="finephrase_mt"),
}
# more code for pretrain (14% in 32k-tokenizer units) -> extra Stack-v2-edu pool from files the first pool did not read
CFG["pretrain_code_extra"] = {"stackv2": dict(base="stackv2", groups=STACK_FRAC, skip_pools=["pretrain/stackv2"])}
# letter-format multiple choice block (midtrain): reformat items that already have options (mcfmt.py), new files only
import mcfmt
P.SOURCES.update({
    "mc_flash": dict(repo=D25, files=lambda: d25("reddit_to_flashcards", 41), cols=None, fmt=mcfmt.flash, licence="ODC-BY 1.0",
                     note="Dolmino Reddit-to-Flashcards MCQ re-rendered as letter MC (shuffled answer position, varied labels/templates)"),
    "mc_synth": dict(P.SOURCES["synth_mt"], cols=["language", "exercise", "query", "synthetic_answer"], fmt=mcfmt.synth,
                     note="PleIAs/SYNTH exercise mcq / math mcq (options + answer letter parsed) re-rendered as letter MC; reasoning dropped"),
})
CFG["midtrain_mc"] = {
    "mc_flash": dict(base="mc_flash", skip_pools=["midtrain/d_flashcards"]),
    "mc_synth": dict(base="mc_synth", mt_base="synth_mt", skip_pools=["pretrain/synth", "midtrain/synth_qa", "midtrain/synth_gen"]),
}
for _stage, _budgets in RECIPE["pool_budget"].items():
    for _source, _budget in _budgets.items(): CFG[_stage][_source]["budget"] = _budget
MT_SIB = {"synth": "synth_mt", "finephrase": "finephrase_mt", "synth_mt": "synth", "finephrase_mt": "finephrase"}


# folder of the base build -> its sources in the base build, and in the extension
BASE_LISTS = {"hq_pretrain": ("pretrain", "pretrain"), "midtrain": ("midtrain", "midtrain_extension")}


def used_files(base, folders):
    """the files that the base build and its extension read for this source. A source that is new in the pools has no list."""
    out = []; mix = P.RECIPE["mix_sources"]
    for d in folders:
        in_base, in_ext = BASE_LISTS[d]
        for p in [f"{G}/{d}/{base}/stats.json"] * (base in mix[in_base]) + [f"{G}/{d}_ext/stats_ext_{base}.json"] * (base in mix[in_ext]):
            out += [(f["file"], f.get("group")) for f in json.load(open(p))["files"]]
    return out


def ordered_files(stage, src, C):
    base = C["base"]; S = P.SOURCES[base]
    canon = [f if isinstance(f, tuple) else (f, None) for f in S["files"]()]
    if base == "fwedu4": canon += [(f, None) for f in P.hf_list("HuggingFaceFW/fineweb-edu", "sample/350BT/") if f.endswith(".parquet")]
    vb = C.get("mt_base", base)
    first = used_files(vb, ["hq_pretrain" if stage.startswith("pretrain") else "midtrain"])
    sib = {f for f, _ in used_files(MT_SIB[vb], ["midtrain", "hq_pretrain"])} if vb in MT_SIB else set()
    if stage == "midtrain" and vb in MT_SIB:   # + files the PRETRAIN pool of the sibling read (stage file-disjointness)
        sp = f"{POOLS}/pretrain/{MT_SIB[vb]}/stats.json"
        assert os.path.exists(sp), f"run the pretrain pool for {MT_SIB[vb]} first"
        sib |= {f["file"] for f in json.load(open(sp))["files"]}
    for sp in C.get("skip_pools", ()):   # files the first pool already read are skipped (new files only)
        sib |= {f["file"] for f in json.load(open(f"{POOLS}/{sp}/stats.json"))["files"]}
    seen, out = set(), []
    for f, g in first + canon:
        if f in seen or f in sib: continue
        seen.add(f); out.append((f, g))
    return out, len(first), len(sib)


def tag_of(src, grp):
    if grp is None: return 0
    if grp in LANGS: return LANGS.index(grp)
    if grp in FP_SUBS: return FP_SUBS.index(grp)
    return 0


def read_batches(path, cols, filt):
    if path.endswith(".parquet"):
        for rb in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=cols):
            n0 = rb.num_rows
            if filt: rb = rb.filter(pc.greater_equal(rb.column(filt[0]), filt[1]))
            yield n0, rb.to_pylist()
    else:
        for rows in P.batches(path, cols): yield len(rows), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage"); ap.add_argument("source")
    ap.add_argument("--budget", type=float, default=None); ap.add_argument("--buckets", type=int, default=32)
    ap.add_argument("--nproc", type=int, default=32,
                    help="keep 32: documents are interleaved over the workers, so this number fixes the document order")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    C = CFG[a.stage][a.source]; S = P.SOURCES[C["base"]]
    budget = int(a.budget or C["budget"]); K = a.buckets; maxdoc = C.get("max_doc_tokens", S.get("max_doc_tokens"))
    gb = {g: int(f * budget) for g, f in C.get("groups", {}).items()}
    od, bd, dd = f"{POOLS}/{a.stage}/{a.source}", f"{POOLS}/{a.stage}/_src/{a.source}", f"{DL}/{a.stage}_{a.source}"
    for d in (od, bd, dd): os.makedirs(d, exist_ok=True)
    stp = f"{od}/state.json"
    files, nfirst, nsib = ordered_files(a.stage, a.source, C)
    st = dict(stage=a.stage, source=a.source, base=C["base"], repo=S["repo"], licence=S["licence"], note=S["note"], budget=budget, buckets=K,
              files_reused_first=nfirst, sibling_files_skipped=nsib, candidate_files=len(files), files=[], rows_seen=0, docs_kept=0,
              docs_dropped_filter=0, docs_dropped_len=0, docs_dropped_dup=0, max_doc_tokens=maxdoc, train_tokens=0, groups={}, tags={},
              bucket_tokens=[0] * K, bucket_docs=[0] * K)
    rng = np.random.default_rng((STAGE_SEED[a.stage] + sum(map(ord, a.source))) * 7919 + 3)
    seen = set(); sftk = np.load(f"{G}/ext_work/sft_keys.npy") if a.source in CHAT_SFT_FILTER else None
    if os.path.exists(stp) and not a.fresh:   # resume
        st = json.load(open(stp)); rng.bit_generator.state = st.pop("rng")
        for k in range(K):
            os.truncate(f"{bd}/b{k:03d}.bin", st["bucket_tokens"][k] * 2); os.truncate(f"{bd}/b{k:03d}.meta", st["bucket_docs"][k] * META.itemsize)
            seen.update(np.fromfile(f"{bd}/b{k:03d}.meta", dtype=META)["h"].tolist())
        print(f"[{a.source}] RESUME after {len(st['files'])} files, {st['train_tokens']/1e9:.3f}B, {len(seen):,} hashes", flush=True)
    else:
        for f in os.listdir(bd): os.remove(f"{bd}/{f}")
        for k in range(K): open(f"{bd}/b{k:03d}.bin", "wb").close(); open(f"{bd}/b{k:03d}.meta", "wb").close()
    done = {f["file"] for f in st["files"]}
    fb = [open(f"{bd}/b{k:03d}.bin", "ab") for k in range(K)]; fm = [open(f"{bd}/b{k:03d}.meta", "ab") for k in range(K)]
    from multiprocessing import Pool
    t0 = time.time(); print(f"[{a.source}] {len(files)} candidate files ({nfirst} reused-first, {nsib} sibling skipped), budget {budget/1e9:.2f}B", flush=True)
    with Pool(a.nproc) as pool:
        for fn, grp in files:
            if st["train_tokens"] >= budget: break
            if fn in done or (grp in gb and st["groups"].get(grp, 0) >= gb[grp]): continue
            if gb and grp not in gb: continue
            tf = time.time()
            p = P.download(S["repo"], fn, dd, attempts=6)
            dlt = time.time() - tf; size = os.path.getsize(p); ntok_file = 0; tag = tag_of(a.source, grp)
            for n0, rows in read_batches(p, S["cols"], C.get("filt")):
                st["rows_seen"] += n0; st["docs_dropped_filter"] += n0 - len(rows)
                texts = [S["fmt"](r) for r in rows]
                st["docs_dropped_filter"] += sum(t is None for t in texts); texts = [t for t in texts if t]
                if sftk is not None and texts:   # midtrain chat docs whose first user turn is an SFT prompt are dropped (prompt-disjoint from sft/, as in the extension)
                    ms = [P.USER_RE.search(t) for t in texts]
                    kk = np.array([P.ukey(m.group(1)) if m else 0 for m in ms], np.uint64)
                    bad = P.in_sorted(kk, sftk) & np.array([m is not None for m in ms])
                    st["docs_dropped_sft_prompt"] = st.get("docs_dropped_sft_prompt", 0) + int(bad.sum()); texts = [t for t, b in zip(texts, bad) if not b]
                if not texts: continue
                chunks = [texts[i::a.nproc] for i in range(a.nproc)]
                toks = [x for part in pool.map(P._tok, [c for c in chunks if c]) for x in part]
                buf_b = [[] for _ in range(K)]; buf_m = [[] for _ in range(K)]; nb = 0
                ks = rng.integers(0, K, len(toks))
                for ids, k in zip(toks, ks):
                    ids.append(EOS); n = len(ids)
                    if maxdoc and n > maxdoc: st["docs_dropped_len"] += 1; continue
                    h = doc_hash(ids)
                    if h in seen: st["docs_dropped_dup"] += 1; continue
                    seen.add(h); buf_b[k].append(ids); buf_m[k].append((h, st["docs_kept"], tag)); st["docs_kept"] += 1; nb += n
                    st["bucket_tokens"][k] += n; st["bucket_docs"][k] += 1
                for k in range(K):
                    if buf_b[k]:
                        np.concatenate([np.asarray(x, np.uint16) for x in buf_b[k]]).tofile(fb[k]); np.array(buf_m[k], META).tofile(fm[k])
                st["train_tokens"] += nb; ntok_file += nb
                if grp is not None: st["groups"][grp] = st["groups"].get(grp, 0) + nb
                st["tags"][str(tag)] = st["tags"].get(str(tag), 0) + nb
                if st["train_tokens"] >= budget or (grp in gb and st["groups"][grp] >= gb[grp]): break
            os.remove(p)
            for f in fb + fm: f.flush()
            st["files"].append(dict(file=fn, group=grp, bytes=size, dl_s=round(dlt, 1), train_tokens=ntok_file))
            jdump(dict(st, rng=rng.bit_generator.state), stp)
            print(f"[{a.source}] {fn.rsplit('/', 2)[-1]}{' ' + grp if grp else ''} {size/1e9:.2f}GB dl {dlt:.0f}s +{ntok_file/1e6:.1f}M; total "
                  f"{st['train_tokens']/1e9:.3f}B/{budget/1e9:.2f}B kept {st['docs_kept']:,} dup {st['docs_dropped_dup']:,}; {time.time()-t0:.0f}s", flush=True)
    for f in fb + fm: f.close()
    st["budget_met"] = st["train_tokens"] >= 0.995 * budget; st["exhausted"] = not st["budget_met"]; st["wall_s"] = round(time.time() - t0)
    jdump(dict(st, rng=rng.bit_generator.state), stp); jdump(st, f"{od}/stats.json")
    status(f"pool {a.stage}/{a.source}: {st['train_tokens']/1e9:.3f}B GPT-2 tokens, {st['docs_kept']:,} docs, budget met {st['budget_met']}")
    print("DONE", json.dumps({k: v for k, v in st.items() if k not in ("files", "bucket_tokens", "bucket_docs")}), flush=True)


if __name__ == "__main__":
    main()
