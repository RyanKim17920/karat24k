"""Compare a rebuilt tokenizer with the released one. usage: python compare.py <OUT> <expected.json> [released tokenizer.json]
Prints JSON and exits 2 on a mismatch. With the third argument it also diffs the merge lists."""
import hashlib, json, sys
out, exp = sys.argv[1], json.load(open(sys.argv[2]))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
raw = f"{out}/gd/extended_tokens/_work/bpe/raw.json"; tok = f"{out}/tokenizer.json"
r = {"raw_json_sha256": sha(raw), "tokenizer_json_sha256": sha(tok),
     "train_stats": json.load(open(f"{out}/gd/extended_tokens/_work/bpe/train_stats.json"))}
r["raw_json_match"] = r["raw_json_sha256"] == exp["outputs"]["raw.json"]["sha256"]
r["tokenizer_json_match"] = r["tokenizer_json_sha256"] == exp["outputs"]["tokenizer.json"]["sha256"]
ref = sys.argv[3] if len(sys.argv) > 3 else None
if ref:  # merge-level diff against the released tokenizer.json
    a = json.load(open(tok))["model"]; b = json.load(open(ref))["model"]
    ma, mb = [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in a["merges"]], \
             [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in b["merges"]]
    first = next((i for i, (x, y) in enumerate(zip(ma, mb)) if x != y), None)
    r["merges"] = {"rebuilt": len(ma), "reference": len(mb), "first_diff_index": first,
                   "set_overlap": len(set(ma) & set(mb)), "vocab_equal": a["vocab"] == b["vocab"]}
for k in ("docs", "bytes", "bad_utf8", "vocab"):
    r.setdefault("stats_match", {})[k] = r["train_stats"].get(k) == exp["outputs"]["train_stats.json"][k]
r["status"] = "REPRODUCED-EXACT" if r["raw_json_match"] and r["tokenizer_json_match"] else "MISMATCH"
print(json.dumps(r, indent=1))
sys.exit(0 if r["status"] == "REPRODUCED-EXACT" else 2)
