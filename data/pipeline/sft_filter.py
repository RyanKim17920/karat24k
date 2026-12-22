#!/usr/bin/env python
"""Published SFT set: copy of $GOLDEN_DATA/extended_tokens/sft (32k tokenizer; doc i == doc i of the GPT-2 extended_build/sft) minus the docs that
decon on the GPT-2 SFT train.bin (bench_math: + GSM8K / MATH / MATH-500 + code benchmarks; contam/sft_decon/remove.npz) removes.
train.bin + train_mask.bin filtered doc-wise, instruct->reasoning group boundary moved, mix.json regenerated; val/val_mask copied unchanged.
Verification: lengths equal, EOS count = docs, every EOS has mask 1, group boundary on a doc boundary, 3000 random kept docs byte-equal
(tokens + mask) to their source doc, sha256.  Usage: python sft_filter.py -> $GOLDEN_DATA/final_build/sft/{...,verify.json}"""
import hashlib, json, os, shutil, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from settings import EOS as EOSN
SRC = f"{GOLDEN_DATA}/extended_tokens/sft"; OUT = f"{GOLDEN_DATA}/final_build/sft"


def bounds(a):
    e = []
    for lo in range(0, len(a), 1 << 28): e.append(np.flatnonzero(np.asarray(a[lo:lo + (1 << 28)]) == EOSN) + lo + 1)
    e = np.concatenate(e); return np.r_[0, e[:-1]], e


def main():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    a = np.memmap(f"{SRC}/train.bin", dtype=np.uint16, mode="r"); m = np.memmap(f"{SRC}/train_mask.bin", dtype=np.uint8, mode="r")
    s, e = bounds(a); g2s, g2e = doc_bounds(f"{EXT_BUILD}/sft/train.bin"); assert len(s) == len(g2s), (len(s), len(g2s))
    rd = np.load(f"{POOL_BUILD}/contam/sft_decon/remove.npz")["doc"]; keep = np.ones(len(s), bool); keep[rd] = False
    MJ = json.load(open(f"{SRC}/mix.json")); gb = [g["start_token"] for g in MJ["groups"]]; gdoc = [int(np.searchsorted(s, x)) for x in gb]
    assert all(s[d] == x for d, x in zip(gdoc, gb))
    H, Hm = hashlib.sha256(), hashlib.sha256(); w = 0
    with open(f"{OUT}/train.bin.part", "wb") as fo, open(f"{OUT}/train_mask.bin.part", "wb") as fm:
        ks = np.flatnonzero(keep)
        for i in range(0, len(ks), 200000):
            blk = ks[i:i + 200000]
            idx = np.concatenate([np.arange(s[d], e[d]) for d in blk]); x = np.asarray(a[idx]); y = np.asarray(m[idx])
            fo.write(x.tobytes()); fm.write(y.tobytes()); H.update(x.tobytes()); Hm.update(y.tobytes()); w += len(x)
    os.replace(f"{OUT}/train.bin.part", f"{OUT}/train.bin"); os.replace(f"{OUT}/train_mask.bin.part", f"{OUT}/train_mask.bin")
    ln = (e - s) * keep; cum = np.r_[0, np.cumsum(ln)]; ng = [int(cum[d]) for d in gdoc]
    for f in ("val.bin", "val_mask.bin"): shutil.copyfile(f"{SRC}/{f}", f"{OUT}/{f}")
    # verify
    A = np.memmap(f"{OUT}/train.bin", dtype=np.uint16, mode="r"); M = np.memmap(f"{OUT}/train_mask.bin", dtype=np.uint8, mode="r"); S2, E2 = bounds(A)
    ok = dict(len_equal=len(A) == len(M) == w, docs=int(len(S2)) == int(keep.sum()), eos_mask_all_1=bool((np.asarray(M[E2 - 1]) == 1).all()),
              groups_on_doc_boundary=all(x == 0 or A[x - 1] == EOSN for x in ng), last_eos=bool(A[-1] == EOSN))
    rng = np.random.default_rng(3); kd = np.flatnonzero(keep); pick = np.sort(rng.choice(len(kd), 3000, replace=False)); bad = 0
    for j in pick:
        d = kd[j]; bad += not (np.array_equal(A[S2[j]:E2[j]], a[s[d]:e[d]]) and np.array_equal(M[S2[j]:E2[j]], m[s[d]:e[d]]))
    ok["sample_docs_exact"] = f"{3000 - bad}/3000"
    # byte counts from the vocab (token bytes; EOS counts 0) -> text_bytes / bytes_per_token, checked against the source mix.json
    from tokenizers import Tokenizer
    from assemble import bytes_unicode
    T = Tokenizer.from_file(MJ["tokenizer"]); inv = {c: b for b, c in bytes_unicode().items()}; added = {t.content for t in T.get_added_tokens_decoder().values()}
    blen = np.zeros(T.get_vocab_size(), np.int64)
    for tok, i in T.get_vocab().items(): blen[i] = len(tok.encode()) if tok in added else len(tok)
    blen[EOSN] = 0
    nbytes = lambda arr: sum(int(blen[np.asarray(arr[i:i + (1 << 27)])].sum()) for i in range(0, len(arr), 1 << 27))
    src_bytes = nbytes(a); ok["text_bytes_formula_matches_source"] = src_bytes == MJ["text_bytes"]; tb = nbytes(A)
    g2len = (g2e - g2s) * keep; g2cum = np.r_[0, np.cumsum(g2len)]; g2w = int(g2cum[-1]); ng2 = [int(g2cum[d]) for d in gdoc]
    masked = int(sum(int(np.asarray(M[i:i + (1 << 28)]).sum(dtype=np.int64)) for i in range(0, w, 1 << 28)))
    groups = [dict(group=g["group"], sources=g["sources"], start_token=ng[i], end_token=ng[i + 1] if i + 1 < len(ng) else w,
                   gpt2_start_token=ng2[i], gpt2_end_token=ng2[i + 1] if i + 1 < len(ng2) else g2w) for i, g in enumerate(MJ["groups"])]
    ep = MJ["epoch_plan"]["phase_tokens_planned"] / w
    J = dict(MJ)
    J.update(which="final_build/sft", written=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), train_tokens=w, train_docs=int(keep.sum()),
             bytes_per_token=tb / w, text_bytes=tb, sha256=dict(MJ["sha256"], **{"train.bin": H.hexdigest(), "train_mask.bin": Hm.hexdigest()}),
             note=("extended_tokens/sft minus the docs removed by the decontamination (bench_math: + GSM8K / MATH / MATH-500 + HumanEval / MBPP / MultiPL-E; "
                   "math_benchmark/code_benchmark = doc covers >= 50% of a test item); kept docs are byte-identical and in the same order"),
             train_masked=masked, mask_frac=masked / w, groups=groups,
             epoch_plan=dict(phase_tokens_planned=MJ["epoch_plan"]["phase_tokens_planned"], pool_tokens=w, epochs=round(ep, 3),
                             note=f"recomputed for the filtered pool; pool < planned phase: the run repeats the pool ~{ep:.2f}x",
                             reasoning_share=round((groups[-1]["end_token"] - groups[-1]["start_token"]) / w, 4)),
             decontam_release=dict(removed_docs=int(len(rd)), removed_tokens=int(((e - s)[rd]).sum()), removed_gpt2_tokens=int(((g2e - g2s)[rd]).sum()),
                                   gpt2_train_tokens_after=g2w))
    ok["groups_instruct_then_reasoning"] = [g["group"] for g in groups] == ["instruct", "reasoning"] and groups[0]["end_token"] == groups[1]["start_token"]
    ok["schema_keys_match_source"] = set(MJ) <= set(J)
    ok["all_pass"] = all(v is True for k, v in ok.items() if k not in ("sample_docs_exact", "all_pass", "text_bytes_formula_matches_source")) and bad == 0
    jdump(J, f"{OUT}/mix.json"); jdump(dict(ok, wall_s=round(time.time() - t0)), f"{OUT}/verify.json")
    status(f"sft_filter: {OUT} {w:,} tokens, {int(keep.sum()):,} docs, removed {len(rd):,}; verify {ok}"); print(json.dumps(ok), flush=True)
    if not ok["all_pass"]: raise SystemExit(f"sft_filter: a check failed, see {OUT}/verify.json")


if __name__ == "__main__":
    main()
