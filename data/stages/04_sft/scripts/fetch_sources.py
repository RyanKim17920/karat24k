#!/usr/bin/env python3
"""Download the pinned public datasets of sources.lock.json in the layout that parse.py expects.
  full files : <out>/<dl|ad>/<repo with / -> __>/<file>, size and sha256 checked
  ranges     : HTTP range [byte_start, byte_end] at the pinned revision, without the partial first and last lines,
               -> <out>/<dl|ad>/<repo with / -> __>/<local_name>, kept size checked
Usage: fetch_sources.py <out> [source-name ...]   (names as in parse.py, default = all). Exits 1 if a check fails."""
import hashlib
import json
import os
import sys
import time

import requests
from huggingface_hub import get_token, hf_hub_download

L = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sources.lock.json")))
OUT = sys.argv[1]; want = set(sys.argv[2:]); bad = []
TOK = get_token(); H = {"Authorization": f"Bearer {TOK}"} if TOK else {}


def selected(e): return not want or any(n in want for n in e["sources"].split("+"))


def folder(e): return f"{OUT}/{e['layout']}/{e['repo'].replace('/', '__')}"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def retry(what, fn):
    for att in range(6):
        try: return fn()
        except Exception as ex: print("retry", what, ex, flush=True); time.sleep(30 * (att + 1))
    sys.exit(f"download failed: {what}")


def get_range(url, s, e):
    r = requests.get(url, headers=dict(H, Range=f"bytes={s}-{e}"), timeout=900); r.raise_for_status()
    assert len(r.content) == e - s + 1, (len(r.content), e - s + 1)
    return r.content


def report(ok, what):
    print("ok" if ok else "MISMATCH", what, flush=True)
    if not ok: bad.append(what)


for e in filter(selected, L["files"]):
    for f in e["files"]:
        what = f"{e['repo']}/{f['path']}"
        p = retry(what, lambda: hf_hub_download(e["repo"], f["path"], repo_type="dataset", revision=e["revision"], local_dir=folder(e)))
        report(os.path.getsize(p) == f["size"] and sha256(p) == f["sha256"], what)
for e in filter(selected, L["ranges"]):
    url = f"https://huggingface.co/datasets/{e['repo']}/resolve/{e['revision']}/{e['file']}"
    for pt in e["parts"]:
        out = f"{folder(e)}/{e['local_name'].format(j=pt['part'])}"; os.makedirs(os.path.dirname(out), exist_ok=True)
        if not (os.path.exists(out) and os.path.getsize(out) == pt["kept_bytes"]):
            s, en = pt["byte_start"], pt["byte_end"]; buf = retry(out, lambda: get_range(url, s, en))
            a = 0 if s == 0 else buf.find(b"\n") + 1; b = len(buf) if en == e["file_size"] - 1 else buf.rfind(b"\n") + 1
            with open(out + ".tmp", "wb") as f: f.write(buf[a:b])
            os.replace(out + ".tmp", out)
        report(os.path.getsize(out) == pt["kept_bytes"], out)
if bad: sys.exit(f"{len(bad)} files do not match: {bad}")
print("all files match")
