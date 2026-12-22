#!/usr/bin/env python
"""Decay-phase data prep: download HF parquet shards one at a time, filter/format, tokenize with the
GPT-2 BPE (tiktoken "gpt2", encode_ordinary), append EOS (50256) after every document/example, write flat uint16
.bin files with NO header -- byte-identical format to $GOLDEN_DATA/fineweb-edu-100bt/train.bin,
which train.py reads with np.fromfile(TRAIN_BIN, dtype=np.uint16) / np.memmap(VAL_BIN, dtype=np.uint16).

Usage:  python prep_decay.py <source> [--budget TOKENS]      (sources: see SOURCES below)
Output: $GOLDEN_DATA/base_build/decay/<source>/{train.bin,val.bin,stats.json}
  val.bin = the first --val_tokens tokens worth of whole documents (held out, never in train.bin).
Each parquet is downloaded into $GOLDEN_DATA/base_build/_dl/<source>/ and DELETED after processing (peak disk = 1 shard).

Chat template (all SFT / reasoning sources; plain text, special-looking markers are ordinary GPT-2 tokens):
    <|system|>\n{system}\n      (only if a system turn exists)
    <|user|>\n{user}\n<|assistant|>\n{assistant}\n   (repeated for every turn)
followed by EOS 50256. Roles mapped: human/user -> user, gpt/assistant -> assistant, system -> system; others dropped.
"""
import argparse, json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, recipe, workers
import numpy as np
import pyarrow.parquet as pq

OUT = f"{GOLDEN_DATA}/base_build/decay"
DL = f"{GOLDEN_DATA}/base_build/_dl"
THINK_EMPTY = re.compile(r"<think>\s*</think>\s*")

# ---------------------------------------------------------------- formatting
ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}


def chat_text(turns):
    out = []
    for t in turns:
        r = ROLE.get(t.get("role") or t.get("from"))
        c = t.get("content") if t.get("content") is not None else t.get("value")
        if r is None or c is None: continue
        c = THINK_EMPTY.sub("", c).strip()
        if not c: continue
        out.append(f"<|{r}|>\n{c}\n")
    if not any(s.startswith("<|assistant|>") for s in out): return None
    return "".join(out)


# ---------------------------------------------------------------- sources
def fw_files():   # shards 006 to 013: fineweb-edu-100bt uses shards 000 to 003
    return [f"sample/100BT/{a:03d}_{b:05d}.parquet" for a in range(6, 14) for b in range(10)]


def omi_files():   # stride through the 32 shards so the subset spans problem sources
    order = list(range(0, 32, 4)) + list(range(2, 32, 4)) + list(range(1, 32, 2))
    return [f"data/train-{i:05d}-of-00032.parquet" for i in order]


ST2_SFT = ["Mixture_of_Thoughts_science_no_think", "OpenHermes_2.5_no_think", "OpenThoughts3_1.2M_no_think_no_think",
           "hermes_function_calling_v1_no_think", "smoltalk_smollm3_everyday_conversations_no_think",
           "smoltalk_smollm3_explore_instruct_rewriting_no_think", "smoltalk_smollm3_smol_magpie_ultra_no_think",
           "smoltalk_smollm3_smol_rewrite_no_think", "smoltalk_smollm3_smol_summarize_no_think",
           "smoltalk_smollm3_systemchats_30k_no_think", "table_gpt_no_think",
           "tulu_3_sft_personas_instruction_following_no_think"]


def st2_files():
    from huggingface_hub import HfApi
    sib = [s.rfilename for s in HfApi().dataset_info("HuggingFaceTB/smoltalk2").siblings]
    return sorted(f for f in sib if f.startswith("SFT/") and re.sub(r"-\d{5}-of-\d{5}\.parquet$", "", f[4:]) in ST2_SFT)


BUDGET = recipe(os.path.dirname(os.path.abspath(__file__)))["decay_budget"]
SOURCES = {
    # name: repo, file-list fn, columns, row->text fn (None = drop), default budget (tokens), max files, licence
    "fwedu4": dict(repo="HuggingFaceFW/fineweb-edu", files=fw_files, cols=["text", "int_score"],
                   fmt=lambda r: r["text"] if r["int_score"] >= 4 else None, budget=BUDGET["fwedu4"], max_files=40,
                   licence="ODC-BY 1.0", note="FineWeb-Edu sample/100BT shards 006_*..013_* (disjoint from main-phase shards), int_score>=4"),
    "cosmo2": dict(repo="HuggingFaceTB/smollm-corpus", files=lambda: [f"cosmopedia-v2/train-{i:05d}-of-00104.parquet" for i in range(0, 104, 13)] + [f"cosmopedia-v2/train-{i:05d}-of-00104.parquet" for i in range(1, 104, 13)],
                   cols=["text"], fmt=lambda r: r["text"], budget=BUDGET["cosmo2"], max_files=16,
                   licence="ODC-BY 1.0", note="smollm-corpus cosmopedia-v2, text field only, strided shards"),
    "omi2": dict(repo="nvidia/OpenMathInstruct-2", files=omi_files, cols=["problem", "generated_solution"],
                 fmt=lambda r: f"<|user|>\n{r['problem'].strip()}\n<|assistant|>\n{r['generated_solution'].strip()}\n",
                 budget=BUDGET["omi2"], max_files=32, licence="CC-BY-4.0", note="OpenMathInstruct-2 train, strided shards, problem/generated_solution as 1-turn chat"),
    "smoltalk2": dict(repo="HuggingFaceTB/smoltalk2", files=st2_files, cols=["messages"], fmt=lambda r: chat_text(r["messages"]),
                      budget=BUDGET["smoltalk2"], max_files=99, licence="Apache-2.0 (per-subset upstream licences apply)",
                      note="SmolTalk2 SFT, English no_think subsets only: " + ",".join(ST2_SFT)),
    "tulu3": dict(repo="allenai/tulu-3-sft-mixture", files=lambda: [f"data/train-{i:05d}-of-00006.parquet" for i in range(6)],
                  cols=["messages"], fmt=lambda r: chat_text(r["messages"]), budget=BUDGET["tulu3"], max_files=6,
                  licence="ODC-BY 1.0 (mixture; per-subset licences incl. some non-commercial)", note="Tulu 3 SFT mixture, all rows"),
    "ot3": dict(repo="open-thoughts/OpenThoughts3-1.2M", files=lambda: [f"data/train-{i:05d}-of-00120.parquet" for i in range(0, 120, 3)],
                cols=["conversations"], fmt=lambda r: chat_text(r["conversations"]), budget=BUDGET["ot3"], max_files=20,
                licence="Apache-2.0", note="OpenThoughts3 reasoning traces (<think> kept), samples > --max_doc_tokens dropped"),
}

_enc = None


def _tok(texts):
    global _enc
    if _enc is None:
        import tiktoken; _enc = tiktoken.get_encoding("gpt2")
    return _enc.encode_ordinary_batch(texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=sorted(SOURCES))
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--val_tokens", type=int, default=2_000_000)
    ap.add_argument("--max_doc_tokens", type=int, default=None, help="drop docs longer than this (ot3 default 16384: OT3 traces are long -- only ~0.4% are <=4096 tokens; kept traces are packed whole with EOS, not cut)")
    ap.add_argument("--max_files", type=int, default=None)
    ap.add_argument("--nproc", type=int, default=workers())
    a = ap.parse_args()
    S = SOURCES[a.source]; budget = a.budget or S["budget"]; max_files = a.max_files or S["max_files"]
    maxdoc = a.max_doc_tokens or (16384 if a.source == "ot3" else None)
    od, dd = f"{OUT}/{a.source}", f"{DL}/{a.source}"; os.makedirs(od, exist_ok=True); os.makedirs(dd, exist_ok=True)
    from huggingface_hub import hf_hub_download
    from multiprocessing import Pool
    ftr, fva = open(f"{od}/train.bin.part", "wb"), open(f"{od}/val.bin.part", "wb")
    st = dict(source=a.source, repo=S["repo"], licence=S["licence"], note=S["note"], budget=budget, max_doc_tokens=maxdoc,
              files=[], rows_seen=0, docs_kept=0, docs_dropped_filter=0, docs_dropped_len=0, train_tokens=0, val_tokens=0,
              doclen_hist={})
    t0 = time.time(); files = S["files"]()[:max_files]
    with Pool(a.nproc) as pool:
        for fn in files:
            if st["train_tokens"] >= budget: break
            tf = time.time()
            p = hf_hub_download(S["repo"], fn, repo_type="dataset", local_dir=dd)
            dlt = time.time() - tf; size = os.path.getsize(p)
            pf = pq.ParquetFile(p); ntok_file = 0
            for rb in pf.iter_batches(batch_size=4096, columns=S["cols"]):
                rows = rb.to_pylist(); st["rows_seen"] += len(rows)
                texts = [S["fmt"](r) for r in rows]
                st["docs_dropped_filter"] += sum(t is None for t in texts)
                texts = [t for t in texts if t]
                if not texts: continue
                chunks = [texts[i::a.nproc] for i in range(a.nproc)]
                toks = [x for part in pool.map(_tok, [c for c in chunks if c]) for x in part]
                buf_tr, buf_va = [], []
                for ids in toks:
                    n = len(ids) + 1
                    b = str(min(int(np.log2(max(n, 1))), 20)); st["doclen_hist"][b] = st["doclen_hist"].get(b, 0) + 1
                    if maxdoc and n > maxdoc: st["docs_dropped_len"] += 1; continue
                    ids.append(EOS); st["docs_kept"] += 1
                    if st["val_tokens"] < a.val_tokens: buf_va.append(ids); st["val_tokens"] += n
                    else: buf_tr.append(ids); st["train_tokens"] += n; ntok_file += n
                if buf_tr: np.concatenate([np.asarray(x, np.uint16) for x in buf_tr]).tofile(ftr)
                if buf_va: np.concatenate([np.asarray(x, np.uint16) for x in buf_va]).tofile(fva)
                if st["train_tokens"] >= budget: break
            os.remove(p)
            st["files"].append(dict(file=fn, bytes=size, dl_s=round(dlt, 1), train_tokens=ntok_file))
            print(f"[{a.source}] {fn} {size/1e9:.2f}GB dl {dlt:.0f}s ({size/1e6/max(dlt,1e-3):.0f} MB/s) +{ntok_file/1e6:.1f}M tok; "
                  f"total {st['train_tokens']/1e9:.3f}B / {budget/1e9:.2f}B; kept {st['docs_kept']} drop_f {st['docs_dropped_filter']} "
                  f"drop_len {st['docs_dropped_len']}; {time.time()-t0:.0f}s", flush=True)
    ftr.close(); fva.close()
    os.replace(f"{od}/train.bin.part", f"{od}/train.bin"); os.replace(f"{od}/val.bin.part", f"{od}/val.bin")
    st["wall_s"] = round(time.time() - t0); st["budget_met"] = st["train_tokens"] >= budget
    json.dump(st, open(f"{od}/stats.json", "w"), indent=1)
    print("DONE", json.dumps({k: v for k, v in st.items() if k not in ("files", "doclen_hist")}), flush=True)


if __name__ == "__main__":
    main()
