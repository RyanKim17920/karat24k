#!/usr/bin/env python
"""Pinned download of the midtrain-1 agentic sources. Every file is fetched at the commit sha in sources.lock.json and sha256-checked.
  python download_pinned.py <lock.json> <out_hf_dir> [<source name> ...]      (default: all sources in the lock)
Layout: <out>/<repo with / -> __>/<path>  (what sources.ddir / build_pool.py expect; set AGENTIC_DOWNLOADS=<out>).
Ranged file (nemotron_if_chat_v4 multi_turn_instruction_following.jsonl): bytes [0, range_bytes) of the pinned revision, then truncated
after the last newline inside the final 1 MiB (result: 7,999,995,866 bytes)."""
import hashlib, json, os, sys


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def ranged(repo, rev, path, nb, out):
    import requests
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"; head = {"Range": f"bytes=0-{nb - 1}", "Accept-Encoding": "identity"}
    tok = os.environ.get("HF_TOKEN") or (open(os.path.expanduser("~/.cache/huggingface/token")).read().strip() if os.path.exists(os.path.expanduser("~/.cache/huggingface/token")) else None)
    if tok: head["Authorization"] = f"Bearer {tok}"     # requests drops this header when a redirect leaves the host, urllib would not
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with requests.get(url, headers=head, stream=True, timeout=900) as r, open(out + ".part", "wb") as f:
        r.raise_for_status()
        for b in r.iter_content(1 << 24): f.write(b)
    with open(out + ".part", "rb+") as fh:
        fh.seek(0, 2); sz = fh.tell(); assert sz == nb, (sz, nb); fh.seek(max(0, sz - (1 << 20))); tail = fh.read(); fh.truncate(sz - len(tail) + tail.rfind(b"\n") + 1)
    os.replace(out + ".part", out)


def main():
    lock = json.load(open(sys.argv[1])); out = sys.argv[2]; want = set(sys.argv[3:])
    from huggingface_hub import hf_hub_download
    bad = 0
    for name, s in lock["sources"].items():
        if want and name not in want: continue
        d = f"{out}/{s['repo'].replace('/', '__')}"
        for f in s["files"]:
            p = f"{d}/{f['path']}"
            if f.get("range_bytes"):
                if not (os.path.exists(p) and os.path.getsize(p) == f["bytes"]): ranged(s["repo"], s["revision"], f["path"], f["range_bytes"], p)
            else:
                hf_hub_download(repo_id=s["repo"], repo_type="dataset", filename=f["path"], revision=s["revision"], local_dir=d)
            got = sha256(p); ok = got == f["sha256"] and os.path.getsize(p) == f["bytes"]; bad += not ok
            print("OK " if ok else "BAD", name, f["path"], os.path.getsize(p), got, flush=True)
        json.dump(dict(name=name, repo=s["repo"], sha=s["revision"]), open(f"{d}/DOWNLOADED_{name}.json", "w"))
    if bad: raise SystemExit(f"{bad} files failed the sha256 check")


if __name__ == "__main__":
    main()
