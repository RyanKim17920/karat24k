"""Pin every Hugging Face access of the data builders to the commits in sources.lock.json.
Put this directory first on PYTHONPATH (build.sh does) and every python process of data/run_all.sh / pool.py picks it up:
  hf_hub_download(repo, file)          -> revision = lock hf_revisions[repo]; file sha256 checked against the lock (LFS etag) when listed
  HfApi().dataset_info(repo)           -> revision = lock hf_revisions[repo]   (file listings, e.g. prep_hq.hf_list)
  datasets.load_dataset(repo, ...)     -> revision = lock hf_revisions[repo]   (benchmark tables for decontamination), if listed
The released build passed no revision (= branch head at build time); the lock records the commits they actually resolved."""
import hashlib, json, os
_LOCK = os.environ.get("SOURCES_LOCK") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sources.lock.json")
try:
    _L = json.load(open(_LOCK))
except (OSError, ValueError) as e:   # SystemExit, because Python only prints other errors of this file and would go on without the pins
    raise SystemExit(f"cannot read the lock file {_LOCK}, so the downloads are not pinned: {e}")
REV = dict(_L.get("hf_revisions", {}))
REV.update(_L.get("hf_revisions_aux", {}))
SHA = {(s["repo"], f["file"]): f["sha256"] for s in _L.get("pool_sources", {}).values() for f in s.get("files", []) if f.get("sha256")}
try:
    import huggingface_hub as _H
    _dl, _info = _H.hf_hub_download, _H.HfApi.dataset_info

    def hf_hub_download(repo_id, filename, *a, revision=None, **k):
        rev = revision or REV.get(repo_id)
        p = _dl(repo_id, filename, *a, revision=rev, **k)
        want = SHA.get((repo_id, filename))
        if want:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
            if h.hexdigest() != want:
                raise RuntimeError(f"sha256 mismatch for {repo_id}:{filename}@{rev}: {h.hexdigest()} != {want}")
        return p

    def dataset_info(self, repo_id, *a, revision=None, **k):
        return _info(self, repo_id, *a, revision=revision or REV.get(repo_id), **k)

    _H.hf_hub_download = hf_hub_download; _H.HfApi.dataset_info = dataset_info
    import huggingface_hub.file_download as _fd; _fd.hf_hub_download = hf_hub_download
except ImportError:
    pass
try:
    import datasets as _D
    _ld = _D.load_dataset

    def load_dataset(path, *a, revision=None, **k):
        return _ld(path, *a, revision=revision or REV.get(path), **k)
    _D.load_dataset = load_dataset
except ImportError:
    pass
