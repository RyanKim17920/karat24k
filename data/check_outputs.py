#!/usr/bin/env python3
"""Compare rebuilt files with an expected.json: {"outputs": {relative path: {"bytes": n, "sha256": hex}}}.
usage: check_outputs.py <dir> <expected.json> [<section> [<file> ...]]      prints JSON, exits 2 if a file is missing or differs
The section is "outputs" unless it is given. The section of a sources.lock.json has "files", a list of {"path", "bytes", "sha256"}.
An entry without sha256 has no recorded hash. Its file must exist with the recorded size, if there is one, and the
result and stderr say that its content was not checked."""
import hashlib
import json
import os
import sys


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 26), b""): h.update(b)
    return h.hexdigest()


def check(root, outputs):
    res, unchecked = {}, []
    for rel, e in outputs.items():
        p = os.path.join(root, rel)
        if not os.path.exists(p): res[rel] = "MISSING"; continue
        n, sha = os.path.getsize(p), file_hash(p)
        if not e.get("sha256"): res[rel] = dict(bytes=n, sha256=sha, match=n == e.get("bytes", n)); unchecked.append(rel); continue
        res[rel] = dict(bytes=n, sha256=sha, match=n == e.get("bytes", n) and sha == e["sha256"])
    res["all_match"] = all(isinstance(v, dict) and v["match"] for v in res.values())
    if unchecked: res["no_recorded_hash"] = unchecked
    return res


def entries(path, section="outputs", *names):
    """{relative path: entry} of a section, or only of the named files"""
    e = json.load(open(path))[section]
    if isinstance(e.get("files"), list): e = {f["path"]: f for f in e["files"]}
    return {n: e[n] for n in names or e}


if __name__ == "__main__":
    result = check(sys.argv[1], entries(*sys.argv[2:]))
    print(json.dumps(result, indent=1))
    for rel in result.get("no_recorded_hash", []): print(f"{rel}: no recorded hash, content not checked", file=sys.stderr)
    sys.exit(0 if result["all_match"] else 2)
