#!/usr/bin/env python3
"""Compare files with ../expected.json.
  check.py input <name> <path> : a file from another stage, name as in "inputs". Stops with a message if it is missing or differs.
  check.py outputs <DATA_DIR> <prefix> ... : the outputs whose path starts with one of the prefixes. Exits 2 if one is missing or differs.
data/check_outputs.py compares all outputs at once."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../../.."))
from check_outputs import check, file_hash

E = json.load(open(os.path.join(HERE, "../expected.json")))
if sys.argv[1] == "input":
    name, path = sys.argv[2:]; want = E["inputs"][name]
    if not os.path.isfile(path): sys.exit(f"missing input {name}: {path or '(not set)'}. README.md names the stage that writes it.")
    if os.path.getsize(path) != want["bytes"] or file_hash(path) != want["sha256"]:
        print(f"input {name}: {path} is not the file of the released build (sha256 {want['sha256']})", file=sys.stderr); sys.exit(2)
    print("ok", name, path)
elif sys.argv[1] == "outputs":
    chosen = {k: v for k, v in E["outputs"].items() if k.startswith(tuple(sys.argv[3:]))}
    if not chosen: sys.exit("no expected output starts with " + " ".join(sys.argv[3:]))
    res = check(sys.argv[2], chosen); print(json.dumps(res, indent=1)); sys.exit(0 if res["all_match"] else 2)
else: sys.exit(__doc__)
