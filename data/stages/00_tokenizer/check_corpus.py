"""Check that the BPE training corpus (GPT-2 train bins of the extended build) is byte-identical to the one the tokenizer was trained on.
usage: python check_corpus.py <extended_build dir> <expected.json>"""
import hashlib, json, os, sys
root, exp = sys.argv[1], json.load(open(sys.argv[2]))
ok = True
for rel, e in exp["corpus"].items():
    p = os.path.join(root, rel)
    n = os.path.getsize(p)
    if n != e["bytes"]:
        print(f"CORPUS FAIL {rel}: bytes {n} != {e['bytes']}"); ok = False; continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 26), b""): h.update(b)
    s = h.hexdigest(); good = s == e["sha256"]; ok &= good
    print(f"corpus {rel}: sha256 {s} {'OK' if good else 'MISMATCH (expected ' + e['sha256'] + ')'}", flush=True)
sys.exit(0 if ok else 2)
