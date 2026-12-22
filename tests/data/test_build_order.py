"""Run build_stage0.sh and run_all.sh with stubbed commands, then replay the recorded steps against a table of the files each step reads and
writes. A step whose input no earlier step made fails the test. Nothing is downloaded and no real build step runs."""
import json
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
G, EXT_BUILD, POOL_BUILD, TOK2, REL = "base_build", "extended_build", "pool_build", "extended_tokens", "final_build"
POOLS, BENCH = f"{POOL_BUILD}/pools", "repo:bench.pkl"
STAGES = ("pretrain", "midtrain", "sft")
PROGRAMS = {   # the stubs. `python -c` and json_value.py run for real, because build_stage0.sh reads its source lists and pins that way
    "python": """import json, os, sys
if sys.argv[1] == "-c" or sys.argv[1].endswith("json_value.py"): os.execv(sys.executable, [sys.executable] + sys.argv[1:])
open(os.environ["STEP_LOG"], "a").write(json.dumps([os.path.basename(sys.argv[1])] + sys.argv[2:]) + "\\n")
""",
    "hf": """import json, os, sys
a = sys.argv[1:]; open(os.environ["STEP_LOG"], "a").write(json.dumps(["hf"] + a) + "\\n")
"""}


def run_script(tmp, script, *stages, **env):
    """-> (exit code, recorded steps, output)"""
    bin_ = tmp / "bin"; bin_.mkdir(exist_ok=True); log = tmp / "steps.jsonl"; log.write_text("")
    for name, src in PROGRAMS.items(): (bin_ / name).write_text(f"#!{sys.executable}\n{src}"); (bin_ / name).chmod(0o755)
    fake = tmp / "fake" / "pyarrow"; fake.mkdir(parents=True, exist_ok=True)   # the source tables import pyarrow but do not use it
    for f in ("__init__.py", "parquet.py"): (fake / f).write_text("")
    e = {k: v for k, v in os.environ.items() if k not in ("TOK", "HF_HOME", "NPROC", "GOLDEN_REPO", "TIKTOKEN_CACHE_DIR")}
    e.update(dict(PATH=f"{bin_}:{e['PATH']}", PY=str(bin_ / "python"), STEP_LOG=str(log), GOLDEN_DATA=str(tmp / "gd"), PYTHONPATH=str(fake.parent),
                  PYTHONDONTWRITEBYTECODE="1"), **env)
    r = subprocess.run(["bash", f"{REPO}/data/{script}", *stages], env=e, capture_output=True, text=True, cwd=tmp, timeout=120)
    return r.returncode, [json.loads(x) for x in log.read_text().splitlines()], r.stdout + r.stderr


def bins(d, mask=False): return [f"{d}/{s}{m}.bin" for m in (("", "_mask") if mask else ("",)) for s in ("train", "val")]
def stats(root, names): return [f"{root}/{x}/stats.json" for x in names]


HQ = ["fwedu4", "dclm", "finepdfs", "stackv2", "finephrase", "synth", "finemath4", "cosmo2"]
REPLAY = [f"replay_{x}" for x in HQ[:4]]
MT_BOTH = ["synth_mt", "finephrase_mt", "tinymath", "cranemath", "rcqa", "flan", "numina_mt", "tinygsm", "st2_mt", "omr_mt"]
MT1, MT2 = MT_BOTH + ["nemo_off"], MT_BOTH + ["nemo_on_mt", "omr_tir_mt"]


def stage0_io(s, a):
    """(files read, files written) of step `s` with arguments `a` in build_stage0.sh"""
    W, w = f"{G}/ext_work", f"{EXT_BUILD}/_work"; ext = [f"{G}/hq_pretrain_ext/mix.json", f"{G}/midtrain_ext/mix.json"]
    ext_bins = [x for st in STAGES for x in bins(f"{EXT_BUILD}/{st}", st == "sft")]; tok_bins = [x.replace(EXT_BUILD, TOK2, 1) for x in ext_bins]
    if s == "hf": return [], [f"hub:{a[1]}"]
    if s == "build_bench.py": return [], [BENCH]   # also fills the dataset cache that the fiction and decontamination steps read offline
    if s == "prep_decay.py": return [], stats(f"{G}/decay", a[:1])
    if s == "build_manifest.py": return stats(f"{G}/decay", ["fwedu4", "cosmo2", "smoltalk2", "tulu3", "omi2", "ot3"]), bins(f"{G}/decay")   # leaves out a missing MAIN_VAL
    if s == "prep_hq.py":
        if "--ext" in a: return [f"{W}/forbid.npy", f"{W}/sft_keys.npy"], stats(f"{W}/{'hq' if a[0] in HQ else 'mt'}", a[:1])
        return stats(f"{G}/decay", [x for x in a[:1] if x in ("cosmo2", "fwedu4")]), stats(f"{G}/{'hq_pretrain' if a[0] in HQ else 'midtrain'}", a[:1])
    if s == "mt_keys.py": return stats(f"{G}/midtrain", ["numina_mt", "st2_mt", "omr_mt"]), [f"{G}/midtrain/prompt_keys.npy"]
    if s == "prep_sft.py": return [f"{G}/midtrain/prompt_keys.npy"], [f"{G}/sft/sources"]
    if s == "trim.py": return (stats(f"{G}/hq_pretrain", HQ), stats(f"{G}/midtrain", REPLAY)) if a[0] == "hq" else (stats(f"{G}/midtrain", MT1), [])
    if s == "mix.py":
        need = {"hq": stats(f"{G}/hq_pretrain", HQ), "midtrain": stats(f"{G}/midtrain", MT1 + REPLAY), "sft": [f"{G}/sft/sources"]}[a[0]]
        d = f"{G}/{'hq_pretrain' if a[0] == 'hq' else a[0]}"; return need, bins(d, a[0] == "sft") + [f"{d}/mix.json"]
    if s == "verify_hq_sft.py": return [f"{G}/{d}/mix.json" for d in ("hq_pretrain", "midtrain", "sft")], []
    if s == "ext_forbid.py":
        return [x for d in ("hq_pretrain", "midtrain", "sft") for x in bins(f"{G}/{d}")] + [f"{G}/decay/val.bin", "fineweb-edu-100bt/val.bin"], [f"{W}/forbid.npy", f"{W}/sft_keys.npy"]
    if s == "ext_build.py" and a[0] == "trim": return stats(f"{W}/hq", HQ) + stats(f"{W}/mt", MT2), stats(f"{W}/mt", REPLAY) + [f"{W}/trim_plan.json"]
    if s == "ext_build.py":
        d, src = ("hq_pretrain", stats(f"{W}/hq", HQ)) if a[1] == "hq" else ("midtrain", stats(f"{W}/mt", MT2 + REPLAY))
        return [f"{W}/trim_plan.json"] + bins(f"{G}/{d}") + src, bins(f"{G}/{d}_ext") + [f"{G}/{d}_ext/mix.json"]
    if s == "ext_xdedup.py": return ext, ["xdedup"]
    if s == "ext_verify.py": return ext + ["xdedup", f"{W}/forbid.npy", f"{G}/sft/train_mask.bin"], []
    if s == "stage0_fiction.py": return ["hub:emozilla/pg19", BENCH], [f"{w}/fiction/{x}.bin" for x in ("pt", "mt", "val_pt", "val_mt")]
    if s == "stage0_contam.py":
        d = f"{w}/contam/{a[1]}"; return (["xdedup", BENCH, a[2]], [f"{d}/hits.npz"]) if a[0] == "scan" else ([BENCH, a[2], f"{d}/hits.npz"], [f"{d}/remove.npz"])
    if s == "stage0_assemble.py":
        src, fic = {"pretrain": ("hq_pretrain_ext", ["pt", "val_pt"]), "midtrain": ("midtrain_ext", ["mt", "val_mt"]), "sft": ("sft", [])}[a[0]]
        rm = {"sft": "sft"}.get(a[0], f"{a[0]}_ext")
        return bins(f"{G}/{src}", a[0] == "sft") + [f"{w}/contam/{rm}/remove.npz"] + [f"{w}/fiction/{x}.bin" for x in fic], bins(f"{EXT_BUILD}/{a[0]}", a[0] == "sft") + [f"{EXT_BUILD}/{a[0]}/mix.json"]
    if s == "stage0_verify.py": return ext_bins, []
    if s == "retok.py": return ext_bins + [f"{EXT_BUILD}/sft/mix.json", f"{TOK2}/tokenizer/tokenizer.json"], tok_bins + [f"{TOK2}/{x}_stats.json" for x in a]
    if s == "verify_tok.py": return tok_bins, [f"{TOK2}/verify.json"]
    if s == "verify_badutf8.py": return tok_bins, []
    if s == "manifest_tok.py": return [f"{TOK2}/verify.json"] + [f"{TOK2}/{x}/{y}_stats.json" for x in STAGES for y in ("train", "val")], [f"{TOK2}/{x}/mix.json" for x in STAGES]
    raise AssertionError(f"no entry for step {s} {a}")


CHAT = {"numina_mt", "tinygsm", "st2_mt", "omr4k", "nemo_on4k", "synth_qa", "synth_gen"}   # filtered against the SFT prompts
NEW_FILES_ONLY = {"midtrain/finephrase_mt": ["pretrain/finephrase"], "midtrain/synth_qa": ["pretrain/synth"], "midtrain/synth_gen": ["pretrain/synth"],
                  "pretrain_code_extra/stackv2": ["pretrain/stackv2"], "midtrain_mc/mc_flash": ["midtrain/d_flashcards"],
                  "midtrain_mc/mc_synth": ["pretrain/synth", "midtrain/synth_qa", "midtrain/synth_gen"]}   # pools that skip the files other pools read
SOURCES = {"pretrain": HQ + ["fiction"], "pretrain_code_extra": ["stackv2"], "midtrain_mc": ["mc_flash", "mc_synth"],
           "midtrain": ("d_cranemath d_math_meta d_progverif d_omr_full omr4k d_tinymath d_cranecode d_code_meta d_ot2_code d_nemo_qa synth_qa d_math d_megamatt "
                        "numina_mt tinygsm d_fim d_flashcards d_rcqa d_flan st2_mt nemo_on4k synth_gen finephrase_mt fiction_mt").split()}
STREAMS = {"pretrain": ["pretrain"], "midtrain": ["midtrain", "pretrain"], "pretrain_release": ["pretrain", "pretrain_code_extra"], "midtrain_release": ["midtrain", "pretrain", "midtrain_mc"]}


def run_all_io(s, a):
    """the same for run_all.sh. A leading '-' on a written path means that the step deletes it"""
    C = f"{POOL_BUILD}/contam"; b_code, b_math = f"{C}/bench_code.pkl", f"{C}/bench_math.pkl"
    plan = lambda st: f"{POOL_BUILD}/plans/{st}.npz"
    pool = lambda p: f"{POOLS}/{p}/pool.bin"
    if s == "aux_pools.py":
        forbid = [f"{EXT_BUILD}/sft/train.bin", "fineweb-edu-100bt/val.bin", f"{G}/decay/val.bin"] + [f"{EXT_BUILD}/{x}/val.bin" for x in STAGES]; r, w = [], []
        for c in a:
            if c == "forbid": r += forbid + [f"{EXT_BUILD}/midtrain/train.bin"]; w += [f"{POOLS}/forbid.npy"]
            elif c == "forbid_mt": r += forbid + [plan("pretrain"), pool("pretrain")]; w += [f"{POOLS}/forbid_mt.npy"]
            else: st = "midtrain" if c == "fiction_mt" else "pretrain"; r += [f"{EXT_BUILD}/{st}/train.bin", f"{EXT_BUILD}/{st}/mix.json"]; w += [f"{POOLS}/{st}/{c}/stats.json"]
        return r, w
    if s == "pool.py": return stats(POOLS, NEW_FILES_ONLY.get(f"{a[0]}/{a[1]}", [])) + ([f"{G}/ext_work/sft_keys.npy"] if a[1] in CHAT else []), [f"{POOLS}/{a[0]}/{a[1]}/stats.json"]
    if s == "merge.py": return stats(f"{POOLS}/{a[0]}", SOURCES[a[0]]) + [f"{POOLS}/{'forbid' if a[0].startswith('pretrain') else 'forbid_mt'}.npy"], [pool(a[0])]
    if s == "bench_code.py": return [BENCH], [b_code]
    if s == "bench_math.py": return [b_code], [b_math]
    if s == "decon_test.py": return [b_code] + bins(f"{EXT_BUILD}/pretrain"), []
    if s == "decon.py":
        table = [([x[6:] for x in a if x.startswith("bench=")] or [b_code])[0]]
        if a[0] == "pool": return table + [pool(a[1])], [f"{C}/{a[1]}/remove.npz"]
        if a[0] == "sft": return table + [a[1]], [f"{C}/{a[2]}/remove.npz"]
        return table + [f"{a[1]}/train.bin"], [f"{C}/{a[2]}/{'decide_dry.json' if a[0] == 'rescan' else 'remove.npz'}"]
    if s == "select_mix.py":
        r = [x for p in STREAMS[a[0]] for x in (pool(p), f"{C}/{p}/remove.npz")]
        if a[0].startswith("midtrain"): r += [plan(a[0].replace("midtrain", "pretrain"))]   # midtrain repeats no pretrain document
        if a[0].endswith("_release"): r += [f"first_selection/{x}/mix.json" for x in ("pretrain", "midtrain")]
        return r, [plan(a[0])]
    if s == "assemble.py":
        return [plan(a[0]), f"{EXT_BUILD}/{a[0].replace('_release', '')}/val.bin"] + [pool(p) for p in STREAMS[a[0]]] + ([] if a[1] == "gpt2" else [a[1]]), bins(a[2]) + [f"{a[2]}/mix.json"]
    if s == "verify_stage.py": return bins(a[0]) + [f"{a[0]}/mix.json"], [f"{a[0]}/verify.json"]
    if s == "fix_extra.py": return [plan(a[0]), f"{C}/{a[0]}_sel/remove.npz"], []
    if s == "cleanup_gpt2.py": return [f"{C}/{a[0]}_final/decide_dry.json"], ["-" + x for x in bins(f"{POOL_BUILD}/gpt2/{a[0]}")]
    if s == "mc_scan.py": return [plan(a[0])] + [pool(p) for p in STREAMS[a[0]]], []
    if s in ("math_fix.py", "iterate_fix.py"):   # both call assemble, decon, fix_extra and select themselves
        out = f"{REL}/{a[0].replace('_release', '')}"; r = [plan(a[0]), b_math, f"{TOK2}/tokenizer/tokenizer.json"] + [pool(p) for p in STREAMS[a[0]]]
        if s == "math_fix.py": return r, [f"{C}/{a[0]}_mathfix.json"] + bins(out) + [f"{out}/mix.json", f"{out}/verify.json"]
        return r + [f"{C}/{a[0]}_mathfix.json"], [f"clean:{a[0]}"]
    if s == "sft_filter.py": return [f"{C}/sft_decon/remove.npz", f"{TOK2}/sft/mix.json"] + bins(f"{TOK2}/sft", True), bins(f"{REL}/sft", True) + [f"{REL}/sft/verify.json"]
    if s == "sft_rescan.py": return [b_math, f"{EXT_BUILD}/sft/train.bin", f"{C}/sft_decon/remove.npz"], [f"{C}/sft_residual/decide_dry.json"]
    if s == "val_docsrc.py": return [f"{G}/{d}/mix.json" for d in ("hq_pretrain", "midtrain")] + [f"{REL}/{st}/{x}" for st in ("pretrain", "midtrain") for x in ("mix.json", "val.bin")], []
    if s == "ready.py": return [f"{REL}/{st}/verify.json" for st in STAGES] + ["clean:pretrain_release", "clean:midtrain_release", f"{C}/sft_residual/decide_dry.json"], ["ready"]
    raise AssertionError(f"no entry for step {s} {a}")


def replay(steps, io, have, root):
    have = set(have)
    for n, st in enumerate(steps):
        r, w = io(st[0], [x.replace(f"{root}/", "") for x in st[1:]]); missing = [x for x in r if x not in have]
        assert not missing, f"step {n} ({' '.join(st)}) reads {missing}, which no earlier step wrote"
        have |= {x for x in w if x[0] != "-"}; have -= {x[1:] for x in w if x[0] == "-"}
    return have


def make_prereq(tmp):
    """the files that run_all.sh checks for before it starts"""
    repo, gd = tmp / "repo", tmp / "gd"
    for p in [repo / "data/contam/out/bench.pkl", repo / "tokenizer/tokenizer.json", gd / "fineweb-edu-100bt/val.bin", gd / G / "decay/val.bin", gd / G / "ext_work/sft_keys.npy",
              gd / G / "hq_pretrain/mix.json", gd / G / "midtrain/mix.json", gd / TOK2 / "tokenizer/tokenizer.json", gd / TOK2 / "sft/train.bin", gd / TOK2 / "sft/mix.json",
              *(gd / x for st in STAGES for x in bins(f"{EXT_BUILD}/{st}"))]:
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text("")
    return repo


MAIN_VAL = "fineweb-edu-100bt/val.bin"   # not published, so the user has to have it
GIVEN = {f"{TOK2}/tokenizer/tokenizer.json", MAIN_VAL}   # build_stage0.sh copies the released tokenizer here itself


@pytest.fixture(scope="module")
def stage0(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("stage0"); val = tmp / "gd" / MAIN_VAL; val.parent.mkdir(parents=True); val.write_text("")
    rc, steps, out = run_script(tmp, "build_stage0.sh"); assert rc == 0, out
    assert ["hf", "download", "emozilla/pg19", "--repo-type", "dataset", "--revision", "c021754c8e01c5b1cc83a1f549c1f97fbbb756b8", "--include", "data/*"] in steps
    assert (tmp / "gd" / TOK2 / "tokenizer/tokenizer.json").exists()
    return tmp / "gd", steps


def test_stage0_then_run_all(stage0, tmp_path):
    """the whole data build, starting from nothing"""
    have = replay(stage0[1], stage0_io, GIVEN, stage0[0]); repo = make_prereq(tmp_path); tok = str(repo / "tokenizer/tokenizer.json")
    rc, steps, out = run_script(tmp_path, "run_all.sh", GOLDEN_REPO=str(repo)); assert rc == 0, out
    assert "ready" in replay(steps, run_all_io, have | {tok}, tmp_path / "gd")


@pytest.mark.parametrize("args, code, text", [(["--help"], 0, "usage: bash data/build_stage0.sh"), (["-h"], 0, "steps:"),
                                              (["main", "nope"], 2, "unknown step: nope")])
def test_stage0_arguments_are_checked_first(tmp_path, args, code, text):
    rc, steps, out = run_script(tmp_path, "build_stage0.sh", *args)
    assert rc == code and text in out and steps == [] and not (tmp_path / "gd").exists()


def test_stage0_stops_without_the_unpublished_file(tmp_path):
    rc, steps, out = run_script(tmp_path, "build_stage0.sh")
    assert rc == 3 and steps == [] and MAIN_VAL in out and "not published" in out


def test_the_base_build_runs_without_the_unpublished_file(tmp_path):
    """the README names this command for PREP_SFT"""
    rc, steps, out = run_script(tmp_path, "build_stage0.sh", "base"); assert rc == 0, out
    assert f"{G}/sft/sources" in replay(steps, stage0_io, set(), tmp_path / "gd")


def test_replay_notices_a_late_step(stage0):
    root, steps = stage0; bench = [s for s in steps if s[0] == "build_bench.py"]; assert len(bench) == 1
    with pytest.raises(AssertionError, match="no earlier step wrote"): replay([s for s in steps if s not in bench] + bench, stage0_io, GIVEN, root)


def test_stage0_sources(stage0):
    hq = [s for s in stage0[1] if s[0] == "prep_hq.py"]; base = [s[1] for s in hq if "--ext" not in s]; ext = [s[1] for s in hq if "--ext" in s]
    assert sorted(base) == sorted(HQ + MT1)   # any other base source would leave a stats.json that changes the file order of the extension
    assert sorted(ext) == sorted(HQ + MT2) and all(s[-2:] == ["--val_tokens", "0"] for s in hq if "--ext" in s)


def test_pools_always_use_32_workers(tmp_path):
    rc, steps, out = run_script(tmp_path, "run_all.sh", "pools", "code_mc", GOLDEN_REPO=str(make_prereq(tmp_path)), NPROC="5"); assert rc == 0, out
    p = [s for s in steps if s[0] == "pool.py"]; assert len(p) == 34 and all(s[3:] == ["--nproc", "32"] for s in p)


@pytest.mark.parametrize("missing", ["base_build/decay/val.bin", "extended_build/sft/val.bin", "fineweb-edu-100bt/val.bin"])
def test_prereq_stops_on_a_missing_forbid_file(tmp_path, missing):
    repo = make_prereq(tmp_path); (tmp_path / "gd" / missing).unlink()
    rc, steps, out = run_script(tmp_path, "run_all.sh", GOLDEN_REPO=str(repo))
    assert rc == 3 and steps == [] and missing in out


def test_every_script_is_used():
    """each script in data/base, data/pipeline and data/contam is called by a build script or imported by another script"""
    src = {f"{d}/{f}": open(f"{REPO}/data/{d}/{f}").read() for d in ("base", "pipeline", "contam") for f in os.listdir(f"{REPO}/data/{d}") if f.endswith(".py")}
    shell = "".join(open(f"{REPO}/data/{f}").read() for f in ("run_all.sh", "build_stage0.sh"))
    for k in src:
        name = os.path.basename(k)
        assert name in shell or any(o != k and re.search(rf"\b(from|import) {name[:-3]}\b", s) for o, s in src.items()), k
