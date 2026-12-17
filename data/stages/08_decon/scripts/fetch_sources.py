#!/usr/bin/env python
"""Download every pinned public upstream into $DECON_SRC (fresh, no other cache is read).
  hf raw files   -> $DECON_SRC/hf/<org>__<name>/<file>  (LiveCodeBench test*.jsonl: only problem fields kept -> problems.jsonl, raw deleted)
  git sources    -> $DECON_SRC/git/<dir>                 (shallow fetch of the pinned commit, sparse paths)
  HF datasets    -> loaded lazily by the build scripts via pins.load() into HF_DATASETS_CACHE (set by build.sh)
Writes $DECON_SRC/FETCHED.json (sha256 + size of every raw file, git HEADs). Usage: fetch_sources.py [--skip-lcb]"""
import hashlib, json, os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pins import FILES, GITS, GIT, SRC, LCB_KEEP, hfdir
from huggingface_hub import hf_hub_download


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def git(*a, cwd=None): return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def fetch_git(d, url, ref, paths):
    out = f"{GIT}/{d}"
    if os.path.exists(f"{out}/.fetched"): return open(f"{out}/.fetched").read().strip()
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    if ref.endswith("^"):   # tree of the parent commit, path-filtered files only (BFCL v3)
        tmp = f"{GIT}/_{d}_repo"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
        git("init", "-q", cwd=tmp); git("remote", "add", "origin", url, cwd=tmp)
        git("fetch", "-q", "--depth", "2", "--filter=blob:none", "origin", ref[:-1], cwd=tmp)
        parent = git("rev-parse", ref[:-1] + "^", cwd=tmp); n = 0
        for f in git("ls-tree", "-r", "--name-only", parent, "--", *paths, cwd=tmp).splitlines():
            if not any(k in f for k in ("BFCL_v3", "multi_turn_func_doc", "possible_answer")): continue
            os.makedirs(os.path.dirname(f"{out}/{f}"), exist_ok=True)
            with open(f"{out}/{f}", "wb") as fo: fo.write(subprocess.run(["git", "show", f"{parent}:{f}"], cwd=tmp, check=True, capture_output=True).stdout)
            n += 1
        shutil.rmtree(tmp); head = parent; print("git", d, "parent", parent, "files", n, flush=True)
    else:
        git("init", "-q", cwd=out); git("remote", "add", "origin", url, cwd=out)
        if paths: git("sparse-checkout", "set", "--no-cone", *[p + "/" for p in paths], cwd=out)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", ref, cwd=out); git("checkout", "-q", "FETCH_HEAD", cwd=out)
        head = git("rev-parse", "HEAD", cwd=out); assert head == ref, (d, head, ref); print("git", d, head, flush=True)
    open(f"{out}/.fetched", "w").write(head); return head


def main():
    skip_lcb = "--skip-lcb" in sys.argv; rec = dict(hf={}, git={})
    for repo, (rev, fs) in FILES.items():
        od = hfdir(repo)
        if repo == "livecodebench/code_generation_lite":
            if skip_lcb: continue
            pj = f"{od}/problems.jsonl"
            if not os.path.exists(pj):
                os.makedirs(od, exist_ok=True)
                with open(pj + ".tmp", "w") as fo:
                    for fn in fs:
                        p = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=f"{od}/raw"); k = 0
                        rec["hf"][f"{repo}/{fn}"] = dict(revision=rev, bytes=os.path.getsize(p), sha256=sha(p))
                        for l in open(p):
                            if l.strip(): x = json.loads(l); fo.write(json.dumps(dict({a: x.get(a) for a in LCB_KEEP}, file=fn), ensure_ascii=False) + "\n"); k += 1
                        os.remove(p); print("lcb", fn, k, flush=True)
                os.replace(pj + ".tmp", pj)
            rec["hf"][f"{repo}/problems.jsonl(derived)"] = dict(revision=rev, bytes=os.path.getsize(pj), sha256=sha(pj)); continue
        for fn in fs:
            p = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=od)
            rec["hf"][f"{repo}/{fn}"] = dict(revision=rev, bytes=os.path.getsize(p), sha256=sha(p)); print("hf", repo, fn, os.path.getsize(p), flush=True)
    for d, (url, ref, paths) in GITS.items(): rec["git"][d] = dict(url=url, ref=ref, head=fetch_git(d, url, ref, paths))
    json.dump(rec, open(f"{SRC}/FETCHED.json", "w"), indent=1, sort_keys=True); print("FETCH DONE", flush=True)


if __name__ == "__main__":
    main()
