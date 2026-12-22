#!/usr/bin/env python3
"""Download the public sources at the revisions in sources.lock.json and check size and hash of every file.
usage: fetch_sources.py <lock.json> <out dir> [source or build ...]     (default: everything. Builds: first, backfill)
Layout: <out dir>/<org>__<name>/<path>. Files that are already there are checked and not downloaded again."""
import hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor


def matches(path, f):
    """size plus sha256, or the git blob sha1 for the small files that the Hub stores without a sha256."""
    if not os.path.exists(path) or os.path.getsize(path) != f["bytes"]: return False
    h = hashlib.sha256() if "sha256" in f else hashlib.sha1(b"blob %d\0" % f["bytes"])
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    return h.hexdigest() == f.get("sha256", f.get("git_sha1"))


def fetch(job):
    repo, f, out = job; path = f"{out}/{repo['repo'].replace('/', '__')}/{f['path']}"
    if matches(path, f): return None
    from huggingface_hub import hf_hub_download
    for wait in (60, 120, 240, None):     # the Hub limits the requests of one address in five minutes
        try: hf_hub_download(repo["repo"], f["path"], repo_type="dataset", revision=repo["revision"], local_dir=os.path.dirname(path[:-len(f["path"])])); break
        except OSError as e:
            if wait is None: raise
            print("retry in", wait, "s:", repo["repo"], f["path"], type(e).__name__, flush=True); time.sleep(wait)
    ok = matches(path, f); print("OK " if ok else "BAD", repo["repo"], f["path"], f["bytes"], flush=True)
    return None if ok else path


def main():
    lock = json.load(open(sys.argv[1]))["repos"]; out = sys.argv[2]; want = set(sys.argv[3:])
    unknown = want - {r[k] for r in lock for k in ("source", "build")}
    if unknown: sys.exit(f"not in the lock: {sorted(unknown)}")
    repos = [r for r in lock if not want or {r["source"], r["build"]} & want]; jobs = [(r, f, out) for r in repos for f in r["files"]]
    print(f"{len(jobs)} files, {sum(f['bytes'] for _, f, _ in jobs) / 1e9:.1f} GB", flush=True)
    with ThreadPoolExecutor(4) as ex: bad = [p for p in ex.map(fetch, jobs) if p]
    if bad: sys.exit(f"{len(bad)} files differ from the lock: {bad[:5]}")


if __name__ == "__main__":
    main()
