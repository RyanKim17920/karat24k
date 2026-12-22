#!/usr/bin/env python
"""Compare rebuilt pools with the sha256 values in expected.json. Files whose entry has a note are reported but do not fail the check.
A file without a recorded hash only has to exist and is reported too.
  python check_pools.py <expected.json> <AGENTIC_WORK>/pools <source name> ...  [--merged]     (--merged also checks agentic_all)"""
import hashlib, json, os, sys
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main():
    args = [a for a in sys.argv[1:] if a != "--merged"]; E = json.load(open(args[0]))["intermediates"]; pools = args[1]; bad = 0
    todo = [(f"{p}_{n}", f"src_{n}{s}") for n in args[2:] for p, s in (("raw", ""), ("clean_dec", "_clean"))] + ([("agentic_all", "agentic_all")] if "--merged" in sys.argv else [])
    for key, d in todo:
        for f, w in E[key].items():
            p = f"{pools}/{d}/{f}"; hashed = "sha256" in w or "docs" in w
            if f == "index.npz": ok = len(np.load(p)["ntok"]) == w["docs"]
            else: ok = os.path.exists(p) and (not hashed or sha(p) == w["sha256"])
            state = "BAD " if not ok and (not hashed or "note" not in w) else "OK  " if ok and hashed else "NOTE"
            bad += state == "BAD "; print(state, d, f, "" if state == "OK  " else w.get("note", ""), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
