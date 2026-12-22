#!/usr/bin/env python
"""Decontamination of the document pools (data/base/stage0_contam.py plus the rules for code and math items) = n-gram matching against the benchmark items of data/contam/, applied per DOCUMENT.

Items + n-gram tables: contam/out/bench.pkl, unchanged (lm-eval 0.4.9.1 splits; query = question + gold answer, context = SciQ
support / BoolQ passage; GPT-2 tokens with a leading space; 13-grams, 8-gram fallback for 8-12 token queries, <8 unchecked; template
filter = gram in >1% of a benchmark's items dropped; degenerate filter = <5 distinct tokens or hash repeated >20x in the table dropped).
Scan (subcommand `scan`): 64-bit polynomial rolling hash, bitmap prefilter, exact searchsorted, then every
hit is re-verified token by token (`decide`).

Per stage (one train.bin):
  item union coverage  = fraction of the item's query tokens covered by verified hit grams anywhere in the bin ("dirty" >= 0.5)
  doc coverage         = the same, counting only the grams inside one doc
  doc label            = contam/analyze.py classify() on the doc's first 600 tokens (rcqa, tinymath, cranemath?, chat:*, flan-like, web/other)
REMOVE a doc (the "dirty_benchmark_formatted" category) if, for some benchmark item that is dirty in this stage:
  task_format: the doc's label is NOT web/other (chat / FLAN-NIv2 task template / QA template / rcqa / tinymath) and the doc has >= 1 verified
     query hit for the item  (this is exactly what makes analyze.py count the item as benchmark-formatted), or
  quiz_page: the doc is web/other but is a QUIZ/EXAM PAGE for the item: doc coverage >= 0.5 AND the item's wrong answer options appear
     verbatim (case-insensitive) within +-1500 chars of the match (>= 2 distractors of >= 3 chars, or all of them if fewer exist;
     PIQA: the other solution; WinoGrande: any web doc with doc coverage >= 0.5 - its sentences are crowd-written, not web prose).
     BoolQ and LAMBADA have no answer options -> task_format only.
  code_benchmark, math_benchmark: the item is a code or math problem and doc coverage >= 0.5, whatever the label of the doc is, or
  code_source: the doc is from a code source (DOCSRC, CODE_SRC_IDS) and doc coverage >= 0.5.
Plain-prose overlaps (web/other docs that are not quiz pages, SciQ support / BoolQ passage context hits) are NOT removed, only counted.
Outputs (<W>/contam/<name>/): hits.npz, decide.json (per-benchmark tables), remove.npz (doc start/end token offsets, sorted),
removed.jsonl (one line per removed doc x item: stage, doc, label = source guess, benchmark, item, coverage, rule, matched span).
Usage: python decon_rules.py scan <name> <bin> | decide <name> <bin> [--dry]
"""
import collections, json, os, pickle, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GOLDEN_REPO, GPT2_EOS as EOS, workers
import numpy as np
from multiprocessing import Pool

CONTAM = f"{GOLDEN_REPO}/data/contam"
sys.path.insert(0, CONTAM)
W = os.environ.get("DECON_ROOT", f"{GOLDEN_DATA}/pool_build")
# item set = bench.pkl + HumanEval / MBPP / MultiPL-E (bench_code.py)
B = pickle.load(open(os.environ.get("BENCH", f"{GOLDEN_DATA}/pool_build/contam/bench_code.pkl"), "rb")); PH = np.uint64(B["P"]); TASKS = B["tasks"]; ITEMS = B["items"]
CH = 64 << 20
SETS = BM = None


def _init_scan():
    global SETS, BM
    SETS = {n: np.unique(A[:, 0]) for n, A in B["grams"].items()}; BM = {}
    for n, S in SETS.items():
        bm = np.zeros(1 << 29, np.uint8); idx = (S >> np.uint64(32)).astype(np.int64)
        np.bitwise_or.at(bm, idx >> 3, (1 << (idx & 7)).astype(np.uint8)); BM[n] = bm


def hashes(t, n):
    L = len(t) - n + 1; h = np.zeros(L, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n): h *= PH; h += t[j:j + L]
    return h


def scan_work(args):
    path, s, e = args
    a = np.memmap(path, dtype=np.uint16, mode="r")
    t = np.asarray(a[s:min(e + 12, len(a))]).astype(np.uint64); t += np.uint64(1)
    res = []
    for n in (13, 8):
        if n not in SETS: continue
        h = hashes(t, n)[: e - s]
        top = (h >> np.uint64(32)).astype(np.int64)
        c = np.flatnonzero((BM[n][top >> 3] >> (top & 7).astype(np.uint8)) & 1)
        hc = h[c]; S = SETS[n]; k = np.searchsorted(S, hc); k[k >= len(S)] = 0
        m = S[k] == hc
        res.append((c[m].astype(np.int64) + s, np.full(m.sum(), n, np.uint8), hc[m]))
    return res


def scan(name, path, workers):
    _init_scan(); od = f"{W}/contam/{name}"; os.makedirs(od, exist_ok=True)
    N = len(np.memmap(path, dtype=np.uint16, mode="r")); jobs = [(path, s, min(s + CH, N)) for s in range(0, N, CH)]
    t0 = time.time(); out = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(scan_work, jobs)):
            out.extend(r)
            if i % 100 == 0: print(f"[scan {name}] {i+1}/{len(jobs)} {time.time()-t0:.0f}s hits {sum(len(x[0]) for x in out):,}", flush=True)
    pos = np.concatenate([x[0] for x in out]) if out else np.zeros(0, np.int64)
    nn = np.concatenate([x[1] for x in out]) if out else np.zeros(0, np.uint8)
    hh = np.concatenate([x[2] for x in out]) if out else np.zeros(0, np.uint64)
    o = np.argsort(pos, kind="stable"); np.savez(f"{od}/hits.npz", pos=pos[o], n=nn[o], h=hh[o], N=N)
    print(f"[scan {name}] DONE tokens {N:,} hits {len(pos):,} {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------- decide
def eos_job(args):
    p, s, e = args; a = np.memmap(p, dtype=np.uint16, mode="r"); return np.flatnonzero(np.asarray(a[s:e]) == EOS).astype(np.int64) + s


def doc_ends(p, pool):
    N = len(np.memmap(p, dtype=np.uint16, mode="r")); step = 1 << 28
    return np.concatenate(pool.map(eos_job, [(p, s, min(s + step, N)) for s in range(0, N, step)]))


def load_choices():
    """wrong-answer options per (task, item id), same datasets/order as contam/build_bench.py."""
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1"); import datasets
    from build_bench import hs_pre
    L = lambda *a, **k: datasets.load_dataset(*a, **k); C = {}
    d = L("sciq", split="test"); C["sciq"] = [[x["distractor1"], x["distractor2"], x["distractor3"]] for x in d]
    for tn, cfg in [("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")]:
        d = L("allenai/ai2_arc", cfg, split="test")
        C[tn] = [[t for t, l in zip(x["choices"]["text"], x["choices"]["label"]) if l != x["answerKey"]] for x in d]
    d = L("openbookqa", "main", split="test")
    C["openbookqa"] = [[t for t, l in zip(x["choices"]["text"], x["choices"]["label"]) if l != x["answerKey"].lstrip()] for x in d]
    d = L("baber/piqa", split="validation"); C["piqa"] = [[[x["sol1"], x["sol2"]][1 - int(x["label"])]] for x in d]
    d = L("Rowan/hellaswag", split="validation"); C["hellaswag"] = [[hs_pre(e) for j, e in enumerate(x["endings"]) if j != int(x["label"])] for x in d]
    C["winogrande"] = None; C["boolq"] = None; C["lambada_openai"] = None
    mm = []
    root = os.path.join(os.environ["HF_HOME"], "datasets", "cais___mmlu")
    cfgs = [c for c in sorted(os.listdir(root)) if c not in ("all", "auxiliary_train")]
    for s in cfgs:
        d = L("cais/mmlu", s, split="test")
        for x in d: mm.append([c for j, c in enumerate(x["choices"]) if j != int(x["answer"])])
    C["mmlu"] = mm
    for t in TASKS: C.setdefault(t, None)   # code benchmarks have no answer options (code_benchmark and code_source instead of quiz_page)
    for t in C:
        if C[t] is not None: assert len(C[t]) == len(ITEMS[t]), (t, len(C[t]), len(ITEMS[t]))
    return C


_a = None; _enc = None; _ends = None; _starts = None
OPT_RE = re.compile(r"(?:^|[\s(\[])([a-d1-4])(?:\)|\.|:|\])\s", re.M)


def _init_dec(path, starts, ends):
    global _a, _enc, _ends, _starts
    import tiktoken; _enc = tiktoken.get_encoding("gpt2"); _a = np.memmap(path, dtype=np.uint16, mode="r"); _starts = starts; _ends = ends


from analyze import classify   # data/contam/analyze.py heuristic source label


def label_job(docs):
    out = []
    for d in docs:
        s, e = int(_starts[d]), int(_ends[d]); out.append(classify(_enc.decode(np.asarray(_a[s:min(e, s + 600)]).tolist())))
    return out


def text_job(args):   # (doc, lo, hi) -> decoded text window
    d, lo, hi = args; s, e = int(_starts[d]), int(_ends[d])
    return _enc.decode(np.asarray(_a[max(s, lo):min(e, hi)]).tolist())


def cover(keys, nvec):
    """keys sorted unique uint64 = (group << 20) | gram_pos ; nvec = gram length per row ; returns (groups, covered tokens)"""
    g = keys >> np.uint64(20); gp = (keys & np.uint64((1 << 20) - 1)).astype(np.int64)
    same = np.r_[g[1:] == g[:-1], False]
    nxt = np.r_[gp[1:], 0]
    contrib = np.where(same, np.minimum(nvec, nxt - gp), nvec)
    ug, st = np.unique(g, return_index=True)
    return ug, np.add.reduceat(contrib, st) if len(st) else np.zeros(0, np.int64)


CODE_TASKS = {"humaneval", "mbpp", "multiple"}
MATH_TASKS = {"gsm8k", "math", "math500"}   # math_benchmark: any doc covering >= 50% of a math TEST item (problem + answer / GSM8K solution) is removed
CODEDOC = None


def decide(name, path, dry=False):
    global CODEDOC
    if os.environ.get("DOCSRC"):   # per-doc source ids (uint8, doc order of <path>) + the ids that are code sources
        CODEDOC = np.isin(np.load(os.environ["DOCSRC"]), [int(x) for x in os.environ["CODE_SRC_IDS"].split(",") if x != ""])
    t0 = time.time(); od = f"{W}/contam/{name}"; Z = np.load(f"{od}/hits.npz"); a = np.memmap(path, dtype=np.uint16, mode="r")
    QL = {ti: np.array([len(it["qt"]) for it in ITEMS[tn]]) for ti, tn in enumerate(TASKS)}
    OFF = np.cumsum([0] + [len(ITEMS[tn]) for tn in TASKS]); QLall = np.concatenate([QL[ti] for ti in range(len(TASKS))])
    QN = {ti: np.array([it["qn"] for it in ITEMS[tn]]) for ti, tn in enumerate(TASKS)}
    CL = {ti: np.array([len(it["ct"]) for it in ITEMS[tn]]) for ti, tn in enumerate(TASKS)}
    pool = Pool(workers("DEFAULT_WORKERS_DECON"))
    ends = doc_ends(path, pool); starts = np.r_[0, ends[:-1] + 1]; ndoc = len(ends)
    assert ndoc < (1 << 26) and a[-1] == EOS
    assert CODEDOC is None or len(CODEDOC) == ndoc, (len(CODEDOC), ndoc)
    print(f"[{name}] docs {ndoc:,} hits {len(Z['pos']):,} {time.time()-t0:.0f}s", flush=True)
    QK, CK = [], []; nver = nbad = 0
    for n, A in B["grams"].items():
        sel = Z["n"] == n; pos = Z["pos"][sel]; hh = Z["h"][sel]
        if not len(pos): continue
        o = np.argsort(A[:, 0], kind="stable"); A = A[o]
        uh, uc = np.unique(A[:, 0], return_counts=True); A = A[~np.isin(A[:, 0], uh[uc > 20])]
        GT = np.array([(ITEMS[TASKS[int(r[1])]][int(r[2])]["qt"] if r[3] == 0 else ITEMS[TASKS[int(r[1])]][int(r[2])]["ct"])[int(r[4]):int(r[4]) + n] for r in A], np.int64)
        div = np.array([len(set(g.tolist())) for g in GT]); A = A[div >= 5]; GT = GT[div >= 5]
        for c0 in range(0, len(pos), 5_000_000):
            pc = pos[c0:c0 + 5_000_000]; hc = hh[c0:c0 + 5_000_000]
            lo = np.searchsorted(A[:, 0], hc, "left"); hi = np.searchsorted(A[:, 0], hc, "right")
            cnt = hi - lo; rep = np.repeat(np.arange(len(pc)), cnt)
            ridx = np.repeat(lo, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            hp = pc[rep]; ok = np.ones(len(hp), bool)
            for j in range(n): ok &= np.asarray(a[hp + j]).astype(np.int64) == GT[ridx, j]
            nver += int(ok.sum()); nbad += int((~ok).sum())
            R = A[ridx[ok]].astype(np.int64); tp = hp[ok]; d = np.searchsorted(ends, tp)   # doc index (gram never contains EOS)
            ti, ii, f, gp = R[:, 1], R[:, 2], R[:, 3], R[:, 4]
            key = (d.astype(np.uint64) << np.uint64(38)) | (ti.astype(np.uint64) << np.uint64(34)) | (ii.astype(np.uint64) << np.uint64(20)) | gp.astype(np.uint64)
            QK.append(np.unique(key[f == 0])); CK.append(np.unique(key[f == 1]))
    QK = np.unique(np.concatenate(QK)) if QK else np.zeros(0, np.uint64); CK = np.unique(np.concatenate(CK)) if CK else np.zeros(0, np.uint64)
    print(f"[{name}] verified {nver:,} rejected {nbad:,}; unique (doc,item,gram) query {len(QK):,} ctx {len(CK):,} {time.time()-t0:.0f}s", flush=True)
    M20 = np.uint64((1 << 20) - 1); M14 = np.uint64((1 << 14) - 1)
    tio = lambda g: ((g >> np.uint64(14)) & np.uint64(15)).astype(np.int64)
    iio = lambda g: (g & M14).astype(np.int64)

    def nv(keys):   # gram length per row
        g = keys >> np.uint64(20); t = tio(g); i = iio(g); out = np.zeros(len(keys), np.int64)
        for ti in np.unique(t): s = t == ti; out[s] = QN[ti][i[s]]
        return out
    # item-level union coverage (across docs)
    IK = np.unique(QK & ((np.uint64(1 << 18) - np.uint64(1)) << np.uint64(20) | M20))   # drop doc bits -> (ti,ii,gp)
    ig, icov = cover(IK, nv(IK)); it_t, it_i = tio(ig), iio(ig)
    iL = QLall[OFF[it_t] + it_i]
    ifrac = icov / np.maximum(iL, 1)
    dirty = {(int(t), int(i)) for t, i, fr in zip(it_t, it_i, ifrac) if fr >= 0.5}
    DM = np.zeros(OFF[-1], bool); DM[(OFF[it_t] + it_i)[ifrac >= 0.5]] = True
    anyhit = collections.Counter(int(t) for t in it_t)
    dirty80 = collections.Counter(int(t) for t, fr in zip(it_t, ifrac) if fr >= 0.8)
    # context coverage (report only)
    CKi = np.unique(CK & ((np.uint64(1 << 18) - np.uint64(1)) << np.uint64(20) | M20)); cg, ccov = cover(CKi, np.full(len(CKi), 13))
    c_any = collections.Counter(); c_dirty = collections.Counter()
    for g, c in zip(cg, ccov):
        t, i = int(tio(np.array([g]))[0]), int(iio(np.array([g]))[0]); c_any[t] += 1; c_dirty[t] += c / max(CL[t][i], 1) >= 0.5
    # doc-level coverage
    dg, dcov = cover(QK, nv(QK)); dd = (dg >> np.uint64(18)).astype(np.int64); dt = tio(dg); di = iio(dg)
    dL = QLall[OFF[dt] + di]; dfrac = dcov / np.maximum(dL, 1)
    isd = DM[OFF[dt] + di]
    cand = np.flatnonzero(isd)
    print(f"[{name}] items with hits {len(ig):,} dirty {len(dirty):,}; (doc,item) pairs {len(dg):,}, on dirty items {len(cand):,} {time.time()-t0:.0f}s", flush=True)
    udocs = np.unique(dd[cand]); pool.close(); pool.join()
    pool = Pool(workers("DEFAULT_WORKERS_DECON"), initializer=_init_dec, initargs=(path, starts, ends))
    labs = [x for part in pool.map(label_job, [udocs[i:i + 2000] for i in range(0, len(udocs), 2000)]) for x in part]
    LAB = dict(zip(udocs.tolist(), labs)); print(f"[{name}] labelled {len(udocs):,} docs {time.time()-t0:.0f}s", flush=True)
    CHO = load_choices()
    # "cranemath?" (= doc starts with a blank line) is a format cue only where CraneMath exists (midtrain); elsewhere it is web text
    isfmt = lambda lab: not (lab.startswith("web/") or (lab == "cranemath?" and not name.startswith("midtrain")))
    rem = {}; quiz_checks = []
    # code rules: code_benchmark = any doc covering >= 50% of a CODE benchmark item (prompt + canonical solution) is removed whatever its label (a code
    # file reproducing a HumanEval/MBPP solution is a leak, not prose); code_source = a doc from a CODE source (stackv2 / cranecode / stack-edu FIM / code
    # traces; DOCSRC) covering >= 50% of any dirty item (e.g. MMLU/ARC questions embedded in comments, docstrings, string literals) is removed.
    for j in cand:
        d, t, i, fr = int(dd[j]), int(dt[j]), int(di[j]), float(dfrac[j]); lab = LAB[d]
        if TASKS[t] in CODE_TASKS | MATH_TASKS:   # long code/math items are "dirty" via generic grams; a doc must itself cover >= 50%
            if fr >= 0.5: rem.setdefault(d, []).append((t, i, fr, ("code_benchmark" if TASKS[t] in CODE_TASKS else "math_benchmark") + (":" + lab if isfmt(lab) else "")))
            continue
        if isfmt(lab): rem.setdefault(d, []).append((t, i, fr, "task_format:" + lab))
        elif TASKS[t] in CODE_TASKS and fr >= 0.5: rem.setdefault(d, []).append((t, i, fr, "code_benchmark"))
        elif TASKS[t] in MATH_TASKS and fr >= 0.5: rem.setdefault(d, []).append((t, i, fr, "math_benchmark"))   # test-problem look-alike
        elif CODEDOC is not None and CODEDOC[d] and fr >= 0.5: rem.setdefault(d, []).append((t, i, fr, "code_source"))
        elif fr >= 0.5: quiz_checks.append((d, t, i, fr))
    # quiz pages: look for the wrong options near the item text in the doc
    if quiz_checks:
        wins = []
        for d, t, i, fr in quiz_checks:
            s, e = int(starts[d]), int(ends[d]); wins.append((d, s, min(e, s + 60000)))
        texts = pool.map(text_job, wins, chunksize=64)
        for (d, t, i, fr), tx in zip(quiz_checks, texts):
            tn = TASKS[t]; low = tx.lower(); q = ITEMS[tn][i]["q"]
            # locate the question in the doc (first 40 chars of the question stem)
            stem = q.strip()[:40].lower(); p0 = low.find(stem); p0 = p0 if p0 >= 0 else 0
            win = low[max(0, p0 - 1500):p0 + len(q) + 1500]
            if tn == "winogrande": quiz = True
            elif CHO.get(tn) is None: quiz = False
            else:
                ds = [x.strip().lower() for x in CHO[tn][i] if len(x.strip()) >= 3]
                need = 1 if tn == "piqa" else len(ds) if tn == "sciq" else min(2, len(CHO[tn][i]))
                labels = len(OPT_RE.findall(win)) >= 2 or tn in ("hellaswag", "piqa")   # options rendered as a), B., (c), 4: ...
                quiz = need > 0 and len(ds) >= need and sum(x in win for x in ds) >= need and labels
            if quiz: rem.setdefault(d, []).append((t, i, fr, "quiz_page"))
    # plain-prose accounting (kept)
    prose_docs = collections.Counter(); prose_items = collections.defaultdict(set)
    for j in cand:
        d, t, i = int(dd[j]), int(dt[j]), int(di[j])
        if d not in rem and not isfmt(LAB[d]): prose_docs[t] += 1; prose_items[t].add(i)
    # per-benchmark table
    removed_items = collections.defaultdict(set); removed_docs = collections.Counter(); rule_docs = collections.Counter(); lab_docs = collections.Counter()
    for d, L_ in rem.items():
        for t in {x[0] for x in L_}: removed_docs[TASKS[t]] += 1
        for t, i, fr, r in L_: removed_items[TASKS[t]].add(i)
        rule_docs[L_[0][3].split(":")[0]] += 1; lab_docs[L_[0][3]] += 1
    fmt_items = collections.Counter()   # analyze.py metric: dirty item with >=1 non-web hit doc
    for j in cand:   # for code/math items only a doc covering >= 50% counts as a formatted leak
        if isfmt(LAB[int(dd[j])]) and (TASKS[int(dt[j])] not in CODE_TASKS | MATH_TASKS or dfrac[j] >= 0.5): fmt_items[(int(dt[j]), int(di[j]))] = 1
    tab = {}
    for ti, tn in enumerate(TASKS):
        N = len(ITEMS[tn]); nd = sum(1 for (t, i) in dirty if t == ti); nf = sum(1 for (t, i) in fmt_items if t == ti)
        tab[tn] = dict(n_items=N, q_any=anyhit[ti], q_any_pct=100 * anyhit[ti] / N, q_dirty=nd, q_dirty_pct=100 * nd / N, q_dirty80_pct=100 * dirty80[ti] / N,
                       q_dirty_fmt=nf, q_dirty_fmt_pct=100 * nf / N, c_any_pct=100 * c_any[ti] / N, c_dirty_pct=100 * c_dirty[ti] / N,
                       removed_docs=removed_docs[tn], removed_items=len(removed_items[tn]),
                       prose_kept_docs=prose_docs[ti], prose_dirty_items=len(prose_items[ti]))
        print(f"[{name}] {tn:15s} any {tab[tn]['q_any_pct']:6.2f}% dirty {tab[tn]['q_dirty_pct']:6.2f}% fmt {tab[tn]['q_dirty_fmt_pct']:6.2f}% | remove docs "
              f"{removed_docs[tn]:6d} items {len(removed_items[tn]):5d} | prose kept docs {prose_docs[ti]:7d} items {len(prose_items[ti]):5d} | ctx dirty {tab[tn]['c_dirty_pct']:.2f}%", flush=True)
    rd = np.array(sorted(rem), np.int64)
    J = dict(name=name, path=path, tokens=int(len(a)), docs=int(ndoc), verified_hits=nver, hash_collisions_rejected=nbad, tables=tab,
             removed_docs=int(len(rd)), removed_tokens=int((ends[rd] - starts[rd] + 1).sum()) if len(rd) else 0,
             removed_by_rule=dict(rule_docs), removed_by_label=dict(lab_docs.most_common()), wall_s=round(time.time() - t0))
    if not dry:
        np.savez(f"{od}/remove.npz", doc=rd, start=starts[rd] if len(rd) else rd, end=(ends[rd] + 1) if len(rd) else rd)
        # removal log with matched span
        texts = pool.map(text_job, [(int(d), int(starts[d]), int(ends[d])) for d in rd], chunksize=32) if len(rd) else []
        with open(f"{od}/removed.jsonl", "w") as f:
            for d, tx in zip(rd.tolist(), texts):
                for t, i, fr, r in rem[d]:
                    it = ITEMS[TASKS[t]][i]; q = it["q"].strip(); low = tx.lower(); p0 = low.find(q[:40].lower())
                    span = tx[max(0, p0 - 80):p0 + len(q) + 120] if p0 >= 0 else tx[:400]
                    f.write(json.dumps(dict(stage=name, doc=d, doc_start_token=int(starts[d]), doc_tokens=int(ends[d] - starts[d] + 1), source_guess=r.split(":", 1)[-1],
                                            rule=r.split(":")[0], benchmark=TASKS[t], item=it["nid"], item_index=i, doc_coverage=round(fr, 3),
                                            test_item=q[:400], matched_span=span[:900])) + "\n")
    json.dump(J, open(f"{od}/decide{'_dry' if dry else ''}.json", "w"), indent=1)
    print(f"[{name}] DECIDE DONE removed docs {len(rd):,} tokens {J['removed_tokens']:,} by rule {dict(rule_docs)} {time.time()-t0:.0f}s", flush=True)
    pool.close()


if __name__ == "__main__":   # python decon_rules.py scan|decide|both NAME BIN [NAME BIN ...] [--dry]
    cmd = sys.argv[1]; args = [x for x in sys.argv[2:] if x != "--dry"]; dry = "--dry" in sys.argv
    for name, path in zip(args[::2], args[1::2]):
        if cmd in ("scan", "both"): scan(name, path, workers("DEFAULT_WORKERS_SCAN") - 2)
        if cmd in ("decide", "both"): decide(name, path, dry=dry)
    print("ALLDONE", flush=True)
