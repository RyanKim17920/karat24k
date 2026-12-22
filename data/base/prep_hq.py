#!/usr/bin/env python
"""HIGH-QUALITY pretraining data prep (hq_pretrain). Same token format as prep_decay.py / fineweb-edu-100bt:
GPT-2 BPE (tiktoken "gpt2", encode_ordinary), EOS 50256 after every document, flat uint16, no header.

Usage:  python prep_hq.py <source> [--budget TOKENS] [--val_tokens N] [--ext]
Output: $GOLDEN_DATA/base_build/hq_pretrain/_src/<source>/b{000..K-1}.bin   (train docs, each doc sent to a uniformly random bucket)
        $GOLDEN_DATA/base_build/hq_pretrain/<source>/{val.bin,stats.json}     (val = first --val_tokens of whole docs, never in train)
trim.py then cuts every bucket to the same token fraction (-> exact mix shares), and mix.py
shuffles each bucket's docs across sources into hq_pretrain/train.bin (= a uniform document-level shuffle; every prefix has the mix).
Per-source train bins are not kept. stats.json keeps the counts and files.
Each download goes to $GOLDEN_DATA/base_build/_dl/hq_<source>/ and is deleted after processing.
"""
import argparse, gzip, hashlib, json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, recipe, workers
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_decay import chat_text   # the chat template as plain text (midtrain = plain LM loss)

OUT = f"{GOLDEN_DATA}/base_build/hq_pretrain"
DL = f"{GOLDEN_DATA}/base_build/_dl"
DECAY = f"{GOLDEN_DATA}/base_build/decay"


def decay_used(src):
    try: return {f["file"] for f in json.load(open(f"{DECAY}/{src}/stats.json"))["files"]}
    except Exception: return set()


def download(repo, fn, folder, attempts=5):
    """Path of one dataset file. Stops the build if every attempt fails: going on without the file would build other data."""
    from huggingface_hub import hf_hub_download
    for att in range(attempts):
        try: return hf_hub_download(repo, fn, repo_type="dataset", local_dir=folder)
        except Exception as e:
            print(f"  download attempt {att + 1} of {attempts} failed, {fn}: {e}", flush=True); err = e
            if att + 1 < attempts: time.sleep(30 * (att + 1))
    raise RuntimeError(f"{repo}: {fn} could not be downloaded") from err


def hf_list(repo, prefix):
    from huggingface_hub import HfApi
    return sorted(s.rfilename for s in HfApi().dataset_info(repo).siblings if s.rfilename.startswith(prefix))


def fw_files():
    # sample/100BT has 140 shards 000_00000..013_00009. Decay fwedu4 used 006_00000..008_00004 (read from its stats.json): excluded.
    # Order: shards no other set has touched first (008_00005..013_*), then 004_*/005_*, then 000-003 (main phase,
    # all-score docs; only the int_score>=4 subset is taken here).
    used = decay_used("fwedu4"); assert used, "decay fwedu4 stats.json missing"
    allf = [f"sample/100BT/{a:03d}_{b:05d}.parquet" for a in range(14) for b in range(10)]
    pri = lambda f: (0 if f >= "sample/100BT/008_00005" else 1 if f >= "sample/100BT/004" else 2, f)
    return sorted((f for f in allf if f not in used), key=pri)


def cosmo_files():
    used = decay_used("cosmo2"); assert used, "decay cosmo2 stats.json missing"
    order = [i for k in range(7) for i in range(k, 104, 7)]   # strided across the 104 shards
    return [f for f in (f"cosmopedia-v2/train-{i:05d}-of-00104.parquet" for i in order) if f not in used]


def finemath_files():
    order = [i for k in range(4) for i in range(k, 64, 4)]
    return [f"finemath-4plus/train-{i:05d}-of-00064.parquet" for i in order]


DCLM_THR = 0.188   # fasttext_score >= 0.188 = top ~20% of DCLM-baseline (itself the top ~10% of DCLM-pool); measured on shard 05/3/100


def dclm_files():
    pre = "filtered/OH_eli5_vs_rw_v2_bigram_200k_train/fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/"
    sib = [f for f in hf_list("mlfoundations/dclm-baseline-1.0-parquet", pre) if f.endswith(".parquet")]
    by = {}
    for f in sib: by.setdefault(f.rsplit("/", 1)[0], []).append(f)   # 100 global/local shard dirs
    keys = sorted(by); out = []
    for j in range(max(len(v) for v in by.values())):   # round-robin across all 100 dirs -> spans every global shard
        for k in keys:
            if j < len(by[k]): out.append(by[k][j])
    return out


def strided(fs, step):
    return [fs[i] for k in range(step) for i in range(k, len(fs), step)]


def finepdfs_files():   # 100 eng_Latn shards (~3 GB each, long docs): strided
    return strided([f for f in hf_list("HuggingFaceFW/finepdfs-edu", "data/eng_Latn/train/") if f.endswith(".parquet")], 10)


RECIPE = recipe(os.path.dirname(os.path.abspath(__file__))); BUDGET = RECIPE["prep_budget"]
# stackv2_edu_filtered: 95 json.gz files grouped by language
STACK_FILES = {"Python": range(73, 85), "C++": range(20, 28), "Java": range(38, 50), "JavaScript": range(50, 65), "TypeScript": range(91, 95),
               "C": range(18, 20), "Go": range(34, 38), "Rust": range(86, 87), "C#": range(28, 34), "Shell": range(87, 89)}   # Markdown/PHP/Ruby/Swift skipped
STACK_LANG = {k: (files, RECIPE["code_language_share"][k]) for k, files in STACK_FILES.items()}


def stack_files():
    out = []
    for lang, (rg, _) in STACK_LANG.items():
        out += [(f"stack-edu-{i:04d}.json.gz", lang) for i in strided(list(rg), 3)]
    return out


def ukey(u):   # prompt hash -- the SAME function prep_sft.py uses for its midtrain/SFT partition (pkey)
    return int.from_bytes(hashlib.blake2b(u.strip().encode("utf-8", "replace"), digest_size=8).digest(), "little")


def one(u, a): return chat_text([dict(role="user", content=u), dict(role="assistant", content=a)])


def synth_fmt(r):   # PleIAs/SYNTH, English rows: query + reasoning (as <think>) + answer, chat template as plain text
    if r.get("language") != "en" or not r.get("query") or not r.get("synthetic_answer"): return None
    a = (f"<think>\n{r['synthetic_reasoning'].strip()}\n</think>\n" if (r.get("synthetic_reasoning") or "").strip() else "") + r["synthetic_answer"].strip()
    return one(r["query"], a)


def synth_files(desc):
    fs = [f for f in hf_list("PleIAs/SYNTH", "synth_") if f.endswith(".parquet")]
    return fs[::-1] if desc else fs   # pretrain from the front, midtrain from the back (disjoint)


def finephrase_files(subs, rev):   # pretrain: faq/tutorial/math from the front of each strided list; midtrain: math/tutorial from the back
    per = {x: strided([f for f in hf_list("HuggingFaceFW/finephrase", x + "/") if f.endswith(".parquet")], 97) for x in subs}
    if rev: per = {k: v[::-1] for k, v in per.items()}
    n = min(len(v) for v in per.values())
    return [(per[x][j], x) for j in range(n) for x in subs]


DOLMINO = "allenai/dolma3_dolmino_mix-100B-1125"


def dolmino_files(subs, step=1):
    out = {x: strided([f for f in hf_list(DOLMINO, f"data/ingredient1-{x}/") if f.endswith(".zst")], step) for x in subs}
    n = max(len(v) for v in out.values())
    return [(out[x][j], x) for j in range(n) for x in subs if j < len(out[x])]


def nemo_files():   # Llama-Nemotron post-training SFT: chat + safety + science jsonl (code/math are 48-75 GB single files: skipped)
    return ["SFT/chat/chat.jsonl", "SFT/safety/safety.jsonl", "SFT/science/science.jsonl"]


def nemo_fmt(r):
    if r.get("reasoning") != "off": return None
    x = r.get("input")
    if isinstance(x, str):
        import ast
        try: x = json.loads(x)
        except Exception:
            try: x = ast.literal_eval(x)
            except Exception: x = [dict(role="user", content=x)]
    turns = [t for t in (x or []) if isinstance(t, dict)]
    if r.get("system_prompt") and "thinking off" not in r["system_prompt"]: turns = [dict(role="system", content=r["system_prompt"])] + turns
    return chat_text(turns + [dict(role="assistant", content=r["output"])])


ST2_NO_THINK = ["smoltalk_smollm3_smol_magpie_ultra_no_think", "smoltalk_smollm3_systemchats_30k_no_think", "smoltalk_smollm3_everyday_conversations_no_think",
                "smoltalk_smollm3_explore_instruct_rewriting_no_think", "smoltalk_smollm3_smol_rewrite_no_think", "smoltalk_smollm3_smol_summarize_no_think",
                "tulu_3_sft_personas_instruction_following_no_think", "table_gpt_no_think", "hermes_function_calling_v1_no_think",
                "OpenHermes_2.5_no_think", "Mixture_of_Thoughts_science_no_think", "OpenThoughts3_1.2M_no_think_no_think"]


def st2_nt_files():
    fs = [f for f in hf_list("HuggingFaceTB/smoltalk2", "SFT/") if f.endswith(".parquet")]
    sub = lambda f: re.sub(r"-\d{5}-of-\d{5}\.parquet$", "", f[4:])
    return [(f, sub(f)) for f in fs if sub(f) in ST2_NO_THINK]


def st2_mt_fmt(r):   # midtrain gets the prompts with key%4==0; prep_sft's st2_instruct takes key%4!=0 (disjoint)
    us = [m["content"] for m in r["messages"] if m.get("role") == "user"]
    if not us or ukey("\x1f".join(us)) % 4 != 0: return None
    return chat_text(r["messages"])


def numina_mt_fmt(r):   # key%2==0 -> midtrain, key%2==1 -> SFT
    if not r.get("problem") or not r.get("solution") or ukey(r["problem"]) % 2 != 0: return None
    return one(r["problem"], r["solution"])


def omr_mt_fmt(r):   # OpenMathReasoning cot, traces < 2k tokens (char prefilter 7000 + exact token cut via max_doc_tokens), key%2==0
    if not r.get("generated_solution") or len(r["generated_solution"]) + len(r["problem"]) > 7000 or ukey(r["problem"]) % 2 != 0: return None
    return one(r["problem"], r["generated_solution"])


def omr_files(): return strided([f for f in hf_list("nvidia/OpenMathReasoning", "data/cot-") if f.endswith(".parquet")], 8)


MT = f"{GOLDEN_DATA}/base_build/midtrain"
SOURCES = {
    "fwedu4": dict(repo="HuggingFaceFW/fineweb-edu", files=fw_files, cols=["text", "int_score"],
                   fmt=lambda r: r["text"] if r["int_score"] >= 4 else None, budget=BUDGET["fwedu4"], licence="ODC-BY 1.0",
                   note="FineWeb-Edu sample/100BT (rev 87f0914), int_score>=4, shards disjoint from decay/fwedu4 (006_00000-008_00004 excluded)"),
    "finemath4": dict(repo="HuggingFaceTB/finemath", files=finemath_files, cols=["text"], fmt=lambda r: r["text"],
                      budget=BUDGET["finemath4"], licence="ODC-BY 1.0", note="FineMath finemath-4plus, strided shards"),
    "cosmo2": dict(repo="HuggingFaceTB/smollm-corpus", files=cosmo_files, cols=["text"], fmt=lambda r: r["text"],
                   budget=BUDGET["cosmo2"], licence="ODC-BY 1.0",
                   note="smollm-corpus cosmopedia-v2, text field, strided shards disjoint from decay/cosmo2"),
    "dclm": dict(repo="mlfoundations/dclm-baseline-1.0-parquet", files=dclm_files, cols=["text", "fasttext_score"],
                 fmt=lambda r: r["text"] if r["fasttext_score"] >= DCLM_THR else None, budget=BUDGET["dclm"], licence="CC-BY-4.0",
                 note=f"DCLM-baseline-1.0 (parquet mirror), fasttext_score>={DCLM_THR} (~top 20% of baseline), files round-robin over all 100 shard dirs"),
    "finepdfs": dict(repo="HuggingFaceFW/finepdfs-edu", files=finepdfs_files, cols=["text"], fmt=lambda r: r["text"],
                     budget=BUDGET["finepdfs"], licence="ODC-BY 1.0", note="FinePDFs-Edu eng_Latn train, strided shards"),
    "finephrase": dict(repo="HuggingFaceFW/finephrase", files=lambda: finephrase_files(("faq", "tutorial", "math"), False), cols=["text"],
                       fmt=lambda r: r["text"], budget=BUDGET["finephrase"], licence="ODC-BY 1.0",
                       note="FinePhrase faq + tutorial + math configs (round-robin thirds), strided shards from the front"),
    "synth": dict(repo="PleIAs/SYNTH", files=lambda: synth_files(False), cols=["language", "query", "synthetic_reasoning", "synthetic_answer"],
                  fmt=synth_fmt, budget=BUDGET["synth"], licence="CC-BY-4.0 (seed texts: per-row seed_license, Wikipedia CC-BY-SA)",
                  note="PleIAs/SYNTH English rows (query + <think>reasoning</think> + answer in the chat template, plain text), shards from the front"),
    # ---------------- MIDTRAIN (written under midtrain/ with --out midtrain) ----------------
    "synth_mt": dict(repo="PleIAs/SYNTH", files=lambda: synth_files(True), cols=["language", "query", "synthetic_reasoning", "synthetic_answer"],
                     fmt=synth_fmt, budget=BUDGET["synth_mt"], out=MT, licence="CC-BY-4.0 (seed texts: per-row seed_license)",
                     note="PleIAs/SYNTH English rows, shards from the back (disjoint from hq_pretrain/synth)"),
    "finephrase_mt": dict(repo="HuggingFaceFW/finephrase", files=lambda: finephrase_files(("math", "tutorial"), True), cols=["text"],
                          fmt=lambda r: r["text"], budget=BUDGET["finephrase_mt"], out=MT, licence="ODC-BY 1.0",
                          note="FinePhrase math + tutorial configs, strided shards from the back (disjoint from hq_pretrain/finephrase)"),
    "tinymath": dict(repo=DOLMINO, files=lambda: dolmino_files(("tinymath-mind", "tinymath-pot")), cols=None, fmt=lambda r: r["text"],
                     budget=BUDGET["tinymath"], out=MT, licence="ODC-BY 1.0", note="Dolmino-mix-100B-1125 TinyMATH Mind + PoT"),
    "cranemath": dict(repo=DOLMINO, files=lambda: dolmino_files(("cranemath",), 7), cols=None, fmt=lambda r: r["text"],
                      budget=BUDGET["cranemath"], out=MT, licence="ODC-BY 1.0", note="Dolmino-mix-100B-1125 CraneMath, strided shards"),
    "rcqa": dict(repo=DOLMINO, files=lambda: dolmino_files(("wiki_to_rcqa-part1", "wiki_to_rcqa-part2"), 23), cols=None, fmt=lambda r: r["text"],
                 budget=BUDGET["rcqa"], out=MT, licence="ODC-BY 1.0", note="Dolmino-mix-100B-1125 Wiki-to-RCQA (part1+part2), strided shards"),
    "flan": dict(repo=DOLMINO, files=lambda: dolmino_files(("dolmino_1-flan",), 11), cols=None, fmt=lambda r: r["text"],
                 budget=BUDGET["flan"], out=MT, licence="ODC-BY 1.0 (FLAN collection; per-task upstream licences)", note="Dolmino-mix-100B-1125 Flan, strided shards"),
    "numina_mt": dict(repo="project-numina/NuminaMath-1.5", files=lambda: [f"data/train-{i:05d}-of-00003.parquet" for i in range(3)], cols=["problem", "solution"],
                      fmt=numina_mt_fmt, budget=BUDGET["numina_mt"], out=MT, licence="Apache-2.0",
                      note="NuminaMath-1.5 problem/solution as 1-turn chat text, prompt-hash half (key%2==0; the other half is in sft/)"),
    "tinygsm": dict(repo="TinyGSM/TinyGSM", files=lambda: [f"data/train-{i:05d}-of-00017.parquet" for i in range(0, 17, 2)], cols=["question", "code"],
                    fmt=lambda r: one(r["question"], "```python\n" + r["code"].strip() + "\n```"), budget=BUDGET["tinygsm"], out=MT, licence="MIT",
                    note="TinyGSM question + Python solution as 1-turn chat text"),
    "nemo_off": dict(repo="nvidia/Llama-Nemotron-Post-Training-Dataset", files=nemo_files, cols=None, fmt=nemo_fmt, budget=BUDGET["nemo_off"], out=MT,
                     licence="CC-BY-4.0", note="Llama-Nemotron-Post-Training SFT chat+safety+science, reasoning=off rows only, chat text"),
    "st2_mt": dict(repo="HuggingFaceTB/smoltalk2", files=st2_nt_files, cols=["messages"], fmt=st2_mt_fmt, budget=BUDGET["st2_mt"], out=MT,
                   licence="Apache-2.0 (per-subset upstream licences)", note="SmolTalk2 SFT English no_think subsets, prompt-hash quarter (key%4==0; the rest is in sft/)"),
    "omr_mt": dict(repo="nvidia/OpenMathReasoning", files=omr_files, cols=["problem", "generated_solution"], fmt=omr_mt_fmt, budget=BUDGET["omr_mt"], out=MT,
                   max_doc_tokens=2048, licence="CC-BY-4.0", note="OpenMathReasoning cot split, traces < 2048 tokens, prompt-hash half (key%2==0)"),
    "stackv2": dict(repo="common-pile/stackv2_edu_filtered", files=stack_files, cols=None, fmt=lambda r: r["text"],
                    budget=BUDGET["stackv2"], group_frac={k: v[1] for k, v in STACK_LANG.items()},
                    licence="openly licensed code only (per-file Blue-Oak-certified licences in metadata; Common Pile; no repo-level tag)",
                    note="Stack-v2-Edu (Common Pile filtered), per-language caps " + ", ".join(f"{k} {v[1]:.0%}" for k, v in STACK_LANG.items())),
}


# ---------------- extension of hq_pretrain / midtrain with NEW docs only (python prep_hq.py <src> --ext) ----------------
def nemo_on_fmt(r):   # Llama-Nemotron reasoning=on rows (short traces, cut via max_doc_tokens) -> short-reasoning filler (nemo_off is exhausted)
    if r.get("reasoning") != "on": return None
    x = r.get("input")
    if isinstance(x, str):
        import ast
        try: x = json.loads(x)
        except Exception:
            try: x = ast.literal_eval(x)
            except Exception: x = [dict(role="user", content=x)]
    turns = [t for t in (x or []) if isinstance(t, dict)]
    if not r.get("output") or len(r["output"]) > 7000: return None
    return chat_text(turns + [dict(role="assistant", content=r["output"])])


def omr_tir_fmt(r):   # OpenMathReasoning tir split, same prompt-hash half as omr_mt (key%2==0; SFT omr_sft = cot key%2==1)
    if not r.get("generated_solution") or len(r["generated_solution"]) + len(r["problem"]) > 7000 or ukey(r["problem"]) % 2 != 0: return None
    return one(r["problem"], r["generated_solution"])


SOURCES.update({
    "nemo_on_mt": dict(repo="nvidia/Llama-Nemotron-Post-Training-Dataset", files=nemo_files, cols=None, fmt=nemo_on_fmt, budget=BUDGET["nemo_on_mt"], out=MT,
                       max_doc_tokens=2048, licence="CC-BY-4.0", note="Llama-Nemotron-Post-Training SFT chat+safety+science, reasoning=on rows < 2048 tokens, chat text (short-reasoning filler)"),
    "omr_tir_mt": dict(repo="nvidia/OpenMathReasoning", files=lambda: strided([f for f in hf_list("nvidia/OpenMathReasoning", "data/tir-") if f.endswith(".parquet")], 8),
                       cols=["problem", "generated_solution"], fmt=omr_tir_fmt, budget=BUDGET["omr_tir_mt"], out=MT, max_doc_tokens=2048, licence="CC-BY-4.0",
                       note="OpenMathReasoning tir split, traces < 2048 tokens, prompt-hash half (key%2==0) (short-reasoning filler; omr cot is exhausted)"),
})
EXT_W = f"{GOLDEN_DATA}/base_build/ext_work"
EXT_SIBLING = {"synth": "synth_mt", "synth_mt": "synth", "finephrase": "finephrase_mt", "finephrase_mt": "finephrase"}
EXT_CHAT_MT = {"numina_mt", "tinygsm", "nemo_off", "nemo_on_mt", "st2_mt", "omr_mt", "omr_tir_mt", "synth_mt"}   # SFT-prompt filter applies
EXT_FILES = {"tinygsm": lambda: [f"data/train-{i:05d}-of-00017.parquet" for i in list(range(0, 17, 2)) + list(range(1, 17, 2))]}
USER_RE = re.compile(r"<\|user\|>\n(.*?)\n<\|assistant\|>", re.S)


def base_touched(src):   # files that the base build read. Sources that only the extension has were not read
    out = set()
    for stage, folder in (("pretrain", "hq_pretrain"), ("midtrain", "midtrain")):
        if src in RECIPE["mix_sources"][stage]: out |= {f["file"] for f in json.load(open(f"{GOLDEN_DATA}/base_build/{folder}/{src}/stats.json"))["files"]}
    return out


def ext_files(src, files):
    """Extension file order: files the base build never opened first, then files it opened (their docs not in the base are still new; exact doc-hash dedup drops the rest).
    Files the sibling stage (synth<->synth_mt, finephrase<->finephrase_mt) opened in the base build are excluded (stages stay file-disjoint).
    fwedu4: sample/350BT shards appended as a last tier (only reached if sample/100BT runs out)."""
    mine = base_touched(src); sib = base_touched(EXT_SIBLING[src]) if src in EXT_SIBLING else set()
    files = [x for x in files if x[0] not in sib]
    files = [x for x in files if x[0] not in mine] + [x for x in files if x[0] in mine]
    if src == "fwedu4": files += [(f, None) for f in hf_list("HuggingFaceFW/fineweb-edu", "sample/350BT/") if f.endswith(".parquet")]
    return files


def doc_hash(ids):   # ids INCLUDING the trailing EOS
    return int.from_bytes(hashlib.blake2b(np.asarray(ids, np.uint16).tobytes(), digest_size=8).digest(), "little")


def in_sorted(x, s):
    if len(s) == 0 or len(x) == 0: return np.zeros(len(x), bool)
    i = np.searchsorted(s, x); i[i == len(s)] = 0
    return s[i] == x

_enc = None


def _tok(texts):
    global _enc
    if _enc is None:
        import tiktoken; _enc = tiktoken.get_encoding("gpt2")
    return _enc.encode_ordinary_batch(texts)


def batches(path, cols):
    if path.endswith((".jsonl", ".jsonl.zst")):
        import io, zstandard
        fh = open(path, "rb")
        r = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8") if path.endswith(".zst") else io.TextIOWrapper(fh, encoding="utf-8")
        buf = []
        for line in r:
            if line.strip(): buf.append(json.loads(line))
            if len(buf) == 8192: yield buf; buf = []
        if buf: yield buf
        fh.close()
    elif path.endswith(".json.gz"):
        buf = []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                buf.append(json.loads(line))
                if len(buf) == 8192: yield buf; buf = []
        if buf: yield buf
    else:
        for rb in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=cols): yield rb.to_pylist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=sorted(SOURCES))
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--val_tokens", type=int, default=2_500_000)
    ap.add_argument("--buckets", type=int, default=32)
    ap.add_argument("--nproc", type=int, default=workers())
    ap.add_argument("--ext", action="store_true", help="extension build: ext_work/{hq,mt}, its own file order, exact doc-hash dedup vs ext_work/forbid.npy")
    a = ap.parse_args()
    S = SOURCES[a.source]; budget = a.budget or S["budget"]; K = a.buckets
    gb = {g: int(f * budget) for g, f in S.get("group_frac", {}).items()}
    R = S.get("out", OUT); maxdoc = S.get("max_doc_tokens")
    od, bd, dd = f"{R}/{a.source}", f"{R}/_src/{a.source}", f"{DL}/hq_{a.source}"
    forbid = sftk = None; seen = set()
    if a.ext:
        R = f"{EXT_W}/{'mt' if S.get('out') == MT else 'hq'}"
        od, bd, dd = f"{R}/{a.source}", f"{R}/_src/{a.source}", f"{DL}/ext_{a.source}"
        forbid = np.load(f"{EXT_W}/forbid.npy")
        if a.source in EXT_CHAT_MT: sftk = np.load(f"{EXT_W}/sft_keys.npy")
        print(f"[{a.source}] extension: forbid {len(forbid):,} doc hashes, sft prompt keys {0 if sftk is None else len(sftk):,}", flush=True)
    for d in (od, bd, dd): os.makedirs(d, exist_ok=True)
    for f in os.listdir(bd): os.remove(f"{bd}/{f}")   # restart = rewrite from scratch
    from multiprocessing import Pool
    rng = np.random.default_rng(sum(map(ord, a.source)) * 7919 + (104729 if a.ext else 0))   # deterministic per source
    fb = [open(f"{bd}/b{k:03d}.bin", "wb") for k in range(K)]; fva = open(f"{od}/val.bin.part", "wb")
    st = dict(source=a.source, repo=S["repo"], licence=S["licence"], note=S["note"], budget=budget, buckets=K, files=[], rows_seen=0,
              docs_kept=0, docs_dropped_filter=0, docs_dropped_len=0, max_doc_tokens=maxdoc, train_tokens=0, val_tokens=0, bucket_tokens=[0] * K, groups={})
    if a.ext: st.update(extension=True, docs_dropped_dup=0, docs_dropped_sft_prompt=0)
    t0 = time.time(); files = [f if isinstance(f, tuple) else (f, None) for f in (EXT_FILES.get(a.source, S["files"]) if a.ext else S["files"])()]
    if a.ext: files = ext_files(a.source, files)
    print(f"[{a.source}] {len(files)} candidate files, budget {budget/1e9:.2f}B", flush=True)
    with Pool(a.nproc) as pool:
        for fn, grp in files:
            if st["train_tokens"] >= budget: break
            if grp in gb and st["groups"].get(grp, 0) >= gb[grp]: continue
            tf = time.time()
            p = download(S["repo"], fn, dd)
            dlt = time.time() - tf; size = os.path.getsize(p); ntok_file = 0
            for rows in batches(p, S["cols"]):
                st["rows_seen"] += len(rows)
                texts = [S["fmt"](r) for r in rows]
                st["docs_dropped_filter"] += sum(t is None for t in texts)
                texts = [t for t in texts if t]
                if sftk is not None and texts:   # extension: drop midtrain chat docs whose first user turn is an SFT prompt (prompt-disjoint from sft/)
                    ms = [USER_RE.search(t) for t in texts]
                    kk = np.array([ukey(m.group(1)) if m else 0 for m in ms], np.uint64)
                    bad = in_sorted(kk, sftk) & np.array([m is not None for m in ms])
                    st["docs_dropped_sft_prompt"] += int(bad.sum()); texts = [t for t, b in zip(texts, bad) if not b]
                if not texts: continue
                chunks = [texts[i::a.nproc] for i in range(a.nproc)]
                toks = [x for part in pool.map(_tok, [c for c in chunks if c]) for x in part]
                if forbid is not None:   # extension: exact doc-level dedup vs the base train/val bins (+ every doc this job already kept)
                    for ids in toks: ids.append(EOS)
                    hs = np.array([doc_hash(ids) for ids in toks], np.uint64); dup = in_sorted(hs, forbid)
                    keep = []
                    for ids, h, d in zip(toks, hs.tolist(), dup):
                        if d or h in seen: st["docs_dropped_dup"] += 1; continue
                        seen.add(h); ids.pop(); keep.append(ids)
                    toks = keep
                buf_va, buf_b = [], [[] for _ in range(K)]
                ks = rng.integers(0, K, len(toks)); nb = 0
                for ids, k in zip(toks, ks):
                    ids.append(EOS); n = len(ids)
                    if maxdoc and n > maxdoc: st["docs_dropped_len"] += 1; continue
                    st["docs_kept"] += 1; nb += n
                    if st["val_tokens"] < a.val_tokens: buf_va.append(ids); st["val_tokens"] += n
                    else: buf_b[k].append(ids); st["train_tokens"] += n; st["bucket_tokens"][k] += n; ntok_file += n
                for k in range(K):
                    if buf_b[k]: np.concatenate([np.asarray(x, np.uint16) for x in buf_b[k]]).tofile(fb[k])
                if buf_va: np.concatenate([np.asarray(x, np.uint16) for x in buf_va]).tofile(fva)
                if grp is not None: st["groups"][grp] = st["groups"].get(grp, 0) + nb
                if st["train_tokens"] >= budget or (grp in gb and st["groups"][grp] >= gb[grp]): break
            os.remove(p)
            st["files"].append(dict(file=fn, group=grp, bytes=size, dl_s=round(dlt, 1), train_tokens=ntok_file))
            print(f"[{a.source}] {fn.rsplit('/',2)[-1]}{' ' + grp if grp else ''} {size/1e9:.2f}GB dl {dlt:.0f}s +{ntok_file/1e6:.1f}M tok; total "
                  f"{st['train_tokens']/1e9:.3f}B / {budget/1e9:.2f}B; kept {st['docs_kept']} drop_f {st['docs_dropped_filter']}; {time.time()-t0:.0f}s", flush=True)
    for f in fb: f.close()
    fva.close(); os.replace(f"{od}/val.bin.part", f"{od}/val.bin")
    st["wall_s"] = round(time.time() - t0); st["budget_met"] = st["train_tokens"] >= budget
    json.dump(st, open(f"{od}/stats.json", "w"), indent=1)
    print("DONE", json.dumps({k: v for k, v in st.items() if k not in ("files", "bucket_tokens")}), flush=True)


if __name__ == "__main__":
    main()
