"""Write $GOLDEN_DATA/extended_tokens/{stage}/mix.json from the retok stats (data/pipeline/sft_filter.py reads the SFT one).
Then print a pass or fail line per file from verify.json, and exit 1 if a check failed."""
import hashlib, json, time
from common import EOS, EXT_BUILD, GOLDEN_DATA, VOCAB
OUT = f"{GOLDEN_DATA}/extended_tokens"
V = json.load(open(f"{OUT}/verify.json"))
S = {f"{st}/{sp}": json.load(open(f"{OUT}/{st}/{sp}_stats.json")) for st in ["pretrain", "midtrain", "sft"] for sp in ["train", "val"]}
tsha = hashlib.sha256(open(f"{OUT}/tokenizer/tokenizer.json", "rb").read()).hexdigest()
for st in ["pretrain", "midtrain", "sft"]:
    old = json.load(open(f"{EXT_BUILD}/{st}/mix.json")); t = S[f"{st}/train"]; v = S[f"{st}/val"]
    mix = dict(which=f"extended_tokens/{st}", written=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
               tokenizer=f"{OUT}/tokenizer/tokenizer.json", tokenizer_sha256=tsha, vocab_size=VOCAB, eos_id=EOS,
               train_tokens=t["new_tokens"], train_docs=t["docs"], val_tokens=v["new_tokens"], val_docs=v["docs"],
               bytes_per_token=t["bytes_per_token"], text_bytes=t["bytes"],
               sha256={"train.bin": t["sha256"], "val.bin": v["sha256"]},
               source=dict(gpt2_train_tokens=t["source_tokens"], gpt2_val_tokens=v["source_tokens"],
                           gpt2_bytes_per_token=t["gpt2_bytes_per_token"], gpt2_mix_json=old),
               note="same docs in the same order as the GPT-2 bins (doc i here = doc i there); only the token ids changed")
    if st == "sft":
        mix["sha256"].update({"train_mask.bin": t["mask_sha256"], "val_mask.bin": v["mask_sha256"]})
        mix["train_masked"] = t["masked"]; mix["mask_frac"] = t["masked"] / t["new_tokens"]
        groups = []; gs = old["groups"]
        for k, g in enumerate(gs):
            s = 0 if g["start_token"] == 0 else t["forced_boundaries"][str(g["start_token"])]
            e = t["new_tokens"] if k == len(gs) - 1 else t["forced_boundaries"][str(gs[k + 1]["start_token"])]
            groups.append(dict(group=g["group"], sources=g["sources"], start_token=s, end_token=e,
                               gpt2_start_token=g["start_token"], gpt2_end_token=g["end_token"]))
        mix["groups"] = groups
        ep = dict(old["epoch_plan"]); ep["pool_tokens"] = t["new_tokens"]; ep["epochs"] = round(ep["phase_tokens_planned"] / t["new_tokens"], 3)
        ep["reasoning_share"] = round((groups[-1]["end_token"] - groups[-1]["start_token"]) / t["new_tokens"], 3)
        ep["note"] = "recomputed for the new token counts; " + old["epoch_plan"].get("note", "")
        mix["epoch_plan"] = ep
    json.dump(mix, open(f"{OUT}/{st}/mix.json", "w"), indent=1)

ok = True
for k, r in V.items():
    good = r["docs_equal"] and r["last_is_eos"] and r["roundtrip_bad"] == 0 and r["max_id"] < VOCAB
    if "mask_sha256" in r: good = good and r["mask_len_equal"] and r["eos_unmasked"] == 0 and r["byte_mask_mismatch"] == 0
    print(k, "PASS" if good else "FAIL", json.dumps(r)); ok &= bool(good)
print("ALL", ok)
raise SystemExit(0 if ok else 1)
