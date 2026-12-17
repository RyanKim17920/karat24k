"""A build step stops with an error when one of its inputs is missing. Going on would build other data without a sign of it."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow"); pytest.importorskip("huggingface_hub")
DATA = Path(__file__).resolve().parents[2] / "data"
EOS = 50256


@pytest.fixture
def python(tmp_path, monkeypatch):
    """runs code in its own process, because the scripts read their folders when they are imported"""
    def run(code, **variables):
        for k, v in {"GOLDEN_DATA": tmp_path, "GOLDEN_REPO": DATA.parent, **variables}.items(): monkeypatch.setenv(k, str(v))
        paths = f"import sys; sys.path[:0] = ['{DATA}/pipeline', '{DATA}/base']\n"
        return subprocess.run([sys.executable, "-B", "-c", paths + code], capture_output=True, text=True)
    monkeypatch.delenv("POOL_ROOT", raising=False)
    return run


NO_DOWNLOAD = """
import huggingface_hub, time, prep_hq
def fail(*a, **k): raise OSError("no connection")
huggingface_hub.hf_hub_download = fail; time.sleep = lambda s: None
"""


@pytest.mark.parametrize("call", ["prep_hq.download('org/set', 'part-0.parquet', 'x')",
                                  "import prep_sft; list(prep_sft.rows_of('org/set', 'part-0.parquet', None, 'x'))"])
def test_a_failed_download_stops_the_build(python, call):
    r = python(NO_DOWNLOAD + call)
    assert r.returncode and "org/set: part-0.parquet could not be downloaded" in r.stderr and r.stdout.count("download attempt") == 5


def test_a_download_is_tried_again(python):
    r = python(NO_DOWNLOAD + """
left = [1, 1]
def third(*a, **k):
    if left: left.pop(); raise OSError("busy")
    return "the path"
huggingface_hub.hf_hub_download = third; print(prep_hq.download("org/set", "f", "x"))""")
    assert not r.returncode and r.stdout.endswith("the path\n")


def test_prep_sft_needs_the_midtrain_prompts(python):
    r = python("import prep_sft; sys.argv = ['prep_sft.py']; prep_sft.main()")
    assert r.returncode == 1 and "prompt_keys.npy: run mt_keys.py first" in r.stderr


def test_prep_sft_needs_the_prompts_of_earlier_sources(python, tmp_path):
    d = tmp_path / "base_build/midtrain"; d.mkdir(parents=True); np.save(d / "prompt_keys.npy", np.zeros(1, np.uint64))
    r = python("import prep_sft; sys.argv = ['prep_sft.py', '--only', 'dolci']; prep_sft.main()")
    assert r.returncode == 1 and "run prep_sft.py --only st2_instruct first" in r.stderr


@pytest.mark.parametrize("step", ["forbid", "forbid_mt"])
def test_the_forbid_set_needs_every_file(python, tmp_path, step):
    r = python("import aux_pools as A, pathlib\n"
               "for p in A.HASH_BINS[:-1]: q = pathlib.Path(p); q.parent.mkdir(parents=True, exist_ok=True); q.touch()\n"
               f"if __name__ == '__main__': A.{step}()")
    assert r.returncode == 1 and f"missing input of the forbid set: {tmp_path}/fineweb-edu-100bt/val.bin" in r.stderr


def test_select_mix_needs_the_decontamination(python, tmp_path):
    pool = tmp_path / "pool_build/pools/p"; pool.mkdir(parents=True); np.savez(pool / "index.npz", h=np.arange(3)); (pool / "merge.json").write_text("{}")
    code = "import select_mix; print(select_mix.load_pool('p')[2].tolist())"
    r = python(code); assert r.returncode == 1 and "pool p is not decontaminated" in r.stderr
    out = tmp_path / "pool_build/contam/p"; out.mkdir(parents=True); np.savez(out / "remove.npz", doc=np.array([1]))
    assert python(code).stdout == "[False, True, False]\n"


@pytest.mark.parametrize("good", [True, False])
def test_verify_stage_exit_code(python, tmp_path, good):
    """a stage of two documents, with a tokenizer that decodes an id to the byte of the same value"""
    build = tmp_path / "pool_build"; pool = build / "pools/p"; out = tmp_path / "out"
    for d in (build / "plans", pool, out): d.mkdir(parents=True)
    ids = np.array([1, 2, EOS, 3, EOS], np.uint16); ids.tofile(pool / "pool.bin"); np.savez(pool / "index.npz", start=np.array([0, 3]))
    for f in ("train", "val"): ids.tofile(out / f"{f}.bin")
    np.save(out / "train_docsrc.npy", np.zeros(2, np.uint8))
    np.savez(build / "plans/s.npz", stream=np.zeros(2, np.uint8), doc=np.arange(2), ntok=np.array([3, 2]))
    (build / "plans/s.json").write_text(json.dumps(dict(streams=["p"], src_names=["a"], val=[str(out / "val.bin")])))
    part = dict(sha256=hashlib.sha256(ids.tobytes()).hexdigest(), tokens=5)
    (out / "mix.json").write_text(json.dumps(dict(dtype="uint16", eos_id=EOS, stage="s", tokenizer="gpt2", train=part if good else dict(part, sha256="0"),
                                                  val=part, per_source=dict(a=dict(tokens=5)))))
    r = python("import runpy, types; sys.modules['tiktoken'] = types.SimpleNamespace(get_encoding=lambda n: types.SimpleNamespace(decode_bytes=bytes))\n"
               f"sys.argv = ['verify_stage.py', '{out}']; runpy.run_path('{DATA}/pipeline/verify_stage.py', run_name='__main__')")
    assert r.stdout, r.stderr
    assert (r.returncode, r.stdout.split()[-1]) == ((0, "PASS") if good else (1, "FAIL"))


def test_the_recorded_file_lists_give_the_recorded_order(python, tmp_path):
    """stage 01 rebuilds the pool cosmo2 from file_lists/, which must hold every list that the order depends on"""
    r = python("import json, pool; print(json.dumps([f for f, _ in pool.ordered_files('pretrain', 'cosmo2', pool.CFG['pretrain']['cosmo2'])[0]]))",
               GOLDEN_DATA=DATA / "stages/01_pretrain/file_lists", POOL_ROOT=tmp_path)
    assert not r.returncode, r.stderr
    used = [f["file"] for f in json.loads((DATA / "stages/01_pretrain/sources.lock.json").read_text())["pool_sources"]["pretrain/cosmo2"]["files"]]
    assert json.loads(r.stdout)[:len(used)] == used


@pytest.mark.parametrize("code, path", [
    ("import pool; pool.used_files('cosmo2', ['hq_pretrain'])", "hq_pretrain/cosmo2/stats.json"),
    ("import prep_hq; prep_hq.base_touched('synth_mt')", "midtrain/synth_mt/stats.json")])
def test_the_file_order_needs_the_lists_of_the_base_build(python, tmp_path, code, path):
    """the pools read the files of the base build first, so a missing list would change them"""
    r = python("import common; " + code)
    assert r.returncode == 1 and f"No such file or directory: '{tmp_path}/base_build/{path}'" in r.stderr
    r = python("import pool, prep_hq; print(pool.used_files('d_math', ['midtrain']), prep_hq.base_touched('nemo_on_mt'))")   # new sources have no list
    assert r.stdout == "[] set()\n", r.stderr


def test_final_midtrain_needs_the_removals_of_the_first_selection(python, tmp_path):
    r = python("import select_mix as S; S.release_stages = lambda: {'midtrain_release': dict(inherit_extra=['midtrain'])}; S.main('midtrain_release')")
    assert r.returncode == 1 and f"missing {tmp_path}/pool_build/contam/midtrain_extra.npz" in r.stderr


@pytest.mark.parametrize("stage, extra", [("pretrain_release", []), ("midtrain_release", ["--special-map", "fim"])])
def test_final_assembly_uses_the_chosen_tokenizer(python, tmp_path, stage, extra):
    r = python(f"import common as C; C.subprocess.run = lambda a, **k: None; C.assemble_final({stage!r})", TOK="/t/tokenizer.json")
    out = f"{tmp_path}/final_build/{stage.split('_')[0]}"
    assert r.stdout.splitlines() == [" ".join(["RUN assemble.py", stage, "/t/tokenizer.json", out, *extra]), f"RUN verify_stage.py {out}"], r.stderr


LOG_OF_REMOVALS = """
import json, os, pickle, sys, types
import numpy as np
EOS = 50256; P = 1000003
text = dict(winogrande="The trophy does not fit in the brown suitcase because the trophy is too large.",
            humaneval="def add_two(x, y): return x + y + 2  # the sum of both numbers and two",
            boolq="is the tallest mountain of the world on the border of nepal and china")
tasks = [t for t in text if t in TASKS]
ids = lambda s: np.frombuffer(s.encode(), np.uint8).astype(np.uint16)
grams = []
with np.errstate(over="ignore"):
    for ti, t in enumerate(tasks):
        q = ids(text[t]).astype(np.uint64) + np.uint64(1)
        for g in range(len(q) - 12):
            h = np.uint64(0)
            for x in q[g:g + 13]: h = h * np.uint64(P) + x
            grams.append((h, ti, 0, 0, g))
items = {t: [dict(q=text[t], qt=ids(text[t]).tolist(), qn=13, ct=[], nid=t + "-0")] for t in tasks}
pickle.dump(dict(P=P, tasks=tasks, items=items, grams={13: np.array(grams, np.uint64)}), open(BENCH, "wb"))
docs = ["nothing to see here"] + ["some words first. " + text[t] for t in tasks] + ["<|user|>" + text[tasks[0]]]
np.concatenate([np.r_[ids(d), np.uint16(EOS)] for d in docs]).tofile("docs.bin"); np.save("docsrc.npy", np.array([0] + [3 * (t == "boolq") for t in tasks] + [0]))
sys.modules["tiktoken"] = types.SimpleNamespace(get_encoding=lambda n: types.SimpleNamespace(decode=lambda x: bytes(x).decode()))
class Pool:
    "runs the jobs in this process, so that the byte tokenizer above is used"
    def __init__(self, n, initializer=None, initargs=()): initializer and initializer(*initargs)
    def map(self, f, jobs, chunksize=1): return [f(j) for j in jobs]
    def imap_unordered(self, f, jobs): return map(f, jobs)
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def close(self): pass
    join = close
D = __import__(MODULE); D.Pool = Pool; D.load_choices = lambda: dict.fromkeys(tasks); D._init_scan = lambda: None
D.SETS = {13: np.unique(D.B["grams"][13][:, 0])}
class All(dict):
    "a prefilter that lets every hash through"
    def __missing__(self, n): return type("Bits", (), {"__getitem__": lambda s, i: np.full(len(i), 255, np.uint8)})()
D.BM = All()
D.scan("t", "docs.bin", 1); D.decide("t", "docs.bin")
"""


@pytest.mark.parametrize("module, rules", [
    ("decon_rules", [("quiz_page", "quiz_page"), ("code_benchmark", "code_benchmark"), ("code_source", "code_source")]),
    ("stage0_contam", [("quiz_page", "quiz_page")])])
def test_every_removal_is_logged(python, tmp_path, monkeypatch, module, rules):
    """also the removals by a rule that records no label of the document"""
    monkeypatch.chdir(tmp_path); repo = tmp_path / "repo/data"; (repo / "contam/out").mkdir(parents=True)
    (repo / "contam/analyze.py").write_text((DATA / "contam/analyze.py").read_text())
    bench = repo / "contam/out/bench.pkl"; tasks = ["winogrande", "humaneval", "boolq"][:len(rules)]
    r = python(f"MODULE, TASKS, BENCH = {module!r}, {tasks}, {str(bench)!r}\n" + LOG_OF_REMOVALS, GOLDEN_REPO=repo.parent, BENCH=bench,
               DECON_ROOT=tmp_path, DOCSRC=tmp_path / "docsrc.npy", CODE_SRC_IDS=3)
    assert not r.returncode, r.stderr
    log = [json.loads(line) for line in (tmp_path / "contam/t/removed.jsonl").read_text().splitlines()]
    label = "chat:other(numina/nemo/st2/sft)"
    assert [(x["doc"], x["rule"], x["source_guess"]) for x in log] == [(i + 1, *r) for i, r in enumerate(rules)] + [(len(rules) + 1, "task_format", label)]


def test_merge_needs_every_bucket(python, tmp_path):
    """merge.py deletes the bucket files that it has used, so after an interruption some are missing"""
    pools = tmp_path / "pool_build/pools"; R = pools / "pretrain_code_extra"; bucket = R / "_src/stackv2"
    (R / "stackv2").mkdir(parents=True)
    def build():
        bucket.mkdir(parents=True, exist_ok=True)
        for k in range(2):
            np.array([k + 1, EOS], np.uint16).tofile(bucket / f"b{k:03d}.bin")
            np.array([(k + 1, k, 0)], [("h", "<u8"), ("rank", "<u4"), ("tag", "u1")]).tofile(bucket / f"b{k:03d}.meta")
    np.save(pools / "forbid.npy", np.zeros(0, np.uint64)); (R / "stackv2/stats.json").write_text('{"buckets": 2}')
    build(); code = "import merge; merge.main('pretrain_code_extra')"
    assert not python(code).returncode; pool = (R / "pool.bin").read_bytes(); assert len(pool) == 8
    build(); (bucket / "b000.bin").unlink(); (bucket / "b000.meta").unlink()
    r = python(code); assert r.returncode == 1 and "already used bucket files of stackv2" in r.stderr and (bucket / "b001.bin").exists()
    build(); assert not python(code).returncode and (R / "pool.bin").read_bytes() == pool


@pytest.mark.parametrize("lock, good", [('{"hf_revisions": {}}', True), ("{", False), (None, False)])
def test_the_pins_need_the_lock_file(tmp_path, monkeypatch, lock, good):
    """a build without the lock file would download the newest upstream data"""
    path = tmp_path / "lock.json"; lock is None or path.write_text(lock)
    monkeypatch.setenv("PYTHONPATH", str(DATA / "stages/01_pretrain/pin")); monkeypatch.setenv("SOURCES_LOCK", str(path))
    r = subprocess.run([sys.executable, "-B", "-c", "print('ran')"], capture_output=True, text=True)
    assert (r.stdout == "ran\n", not r.returncode) == (good, good) and (good or f"cannot read the lock file {path}" in r.stderr)
