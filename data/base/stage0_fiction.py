#!/usr/bin/env python
"""Extended build (extended_build) step 1: public-domain FICTION for pretrain (~7%) and midtrain (~5%).

Sources (priority order):
  1. PG-19 (deepmind/pg19, Apache-2.0 dataset licence; books = Project Gutenberg, published before 1919, public domain in the US).
     Read from the parquet mirror emozilla/pg19 (deepmind/pg19 is a loading-script repo that downloads from GCS; the mirror has the
     identical train split: 28,602 books). Only the TRAIN split is used; PG-19 validation/test book ids are excluded everywhere.
  2. Supplement: sedthh/gutenberg_english (MIT dataset licence; 48,284 English PG ebooks, PG header/licence stripped, books with a
     copyright header skipped by the crawler). Used (a) as the catalogue METADATA (LoC subjects / LoCC / bookshelves) to decide which
     PG-19 books are fiction (PG-19 itself has only title/url/date), and (b) for extra fiction books not in PG-19, taken only after
     PG-19 fiction runs out.
Fiction = LoC subject heading ending in Fiction / stories / tales / Novels, or a "-- Fiction" subdivision, or LoCC PZ, or a
"... Fiction" bookshelf; books *about* fiction ("Fiction -- History and criticism") are not fiction.
Cleaning: drop PG credit lines ("Produced by ...", transcriber notes) at the start and any PG licence tail, drop [Illustration] lines,
unwrap hard-wrapped prose paragraphs (PG wraps at ~70 chars), collapse 3+ newlines.  Books < 500 tokens dropped.
Dedup: PG ebook id, normalised title+author, and blake2b of the first 4096 tokens.  Supplement books with "Copyright 19xx/20xx"
in the first 5,000 chars are skipped.
LAMBADA: every lambada_openai test passage -> all its 13-grams (GPT-2 tokens, leading space = mid-document form, contam degenerate
filter). A book whose verified hits cover >= 25% of any one passage is EXCLUDED (logged with items + span). Books whose only hits are
isolated generic dialogue grams (e.g. '.”\n“I don’t know,” said'; curly quotes cost 2-3 tokens each) are kept and counted.
Chunking: the base pipeline never splits docs; its longest kept docs are 16,384 tokens (decay/ot3 --max_doc_tokens). A book is
cut at paragraph boundaries (GPT-2 token 628 = "\\n\\n") into near-equal chunks of <= 16,384 tokens; each chunk is a doc (+EOS).
Stages are BOOK-disjoint: books are streamed (PG-19 shuffled first, then the supplement shuffled) and each accepted book goes to the
stage with the largest remaining fraction of its target (val_pt 2.5M, val_mt 0.5M first, then pt / mt). Chunk order is then shuffled
within each stage. Output: $GOLDEN_DATA/extended_build/_work/fiction/{pt,mt,val_pt,val_mt}.bin + books.jsonl + lambada_excluded.jsonl + stats.json
Usage: python stage0_fiction.py     (token targets and seed: recipe.json)
"""
import argparse, collections, glob, hashlib, json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, recipe, workers
import numpy as np
import pyarrow.parquet as pq
from multiprocessing import Pool

NN = 628; MAXDOC = 16384
LAMBADA_COV = 0.25   # exclude a book if its verified 13-gram hits cover >= 25% of one LAMBADA passage (contam "dirty" bar is 50%)
W = f"{GOLDEN_DATA}/extended_build/_work"; FO = f"{W}/fiction"; DL = f"{W}/dl/sedthh"
PG19 = glob.glob(f"{os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface'))}/hub/datasets--emozilla--pg19/snapshots/*/data")[0]
P = np.uint64(0x9E3779B97F4A7C15)   # same polynomial hash as data/contam/build_bench.py

_enc = None


def enc():
    global _enc
    if _enc is None:
        import tiktoken; _enc = tiktoken.get_encoding("gpt2")
    return _enc


# ------------------------------------------------------------------ metadata / fiction test
FIC_END = re.compile(r"(fiction|stories|tales|novels?|romances?)\s*$", re.I)
FIC_SUB = re.compile(r"--\s*(juvenile\s+)?fiction\b", re.I)


def is_fiction(md):
    segs = [x.strip() for x in (md.get("subjects") or "").split(";") if x.strip()]
    for s in segs:
        if re.match(r"^fiction\s*--", s, re.I) and not FIC_SUB.search(s): continue   # "Fiction -- History and criticism" = about fiction
        if FIC_END.search(s) or FIC_SUB.search(s): return True
    if any(x.strip().startswith("PZ") for x in (md.get("locc") or "").split(";")): return True
    if re.search(r"fiction", md.get("bookshelves") or "", re.I): return True
    return False


def pg_id(url):
    m = re.search(r"/ebooks/(\d+)", url or ""); return int(m.group(1)) if m else None


def norm_title(t, a):
    t = (t or "").split("\n")[0].lower(); t = re.sub(r"[^a-z0-9 ]", "", t); t = re.sub(r"\s+", " ", t).strip()
    a = re.sub(r"[^a-z]", "", (a or "").split(",")[0].lower())
    return f"{t}|{a}"


# ------------------------------------------------------------------ cleaning
HEAD_RE = re.compile(r"^\s*(produced by|e-?text prepared by|etext prepared by|transcribed (from|by)|transcriber'?s? note|this (e-?text|e-?book|etext)|"
                     r"prepared by|scanned by|html version|\[?illustration|note:|proofread)", re.I)
TAIL_RE = re.compile(r"(\*\*\*\s*end of (the|this) project gutenberg|end of (the )?project gutenberg|end of this project gutenberg|\*\*\*end of the project)", re.I)
ILL_RE = re.compile(r"^\s*\[(illustration|transcriber)[^\]]*\]\s*$", re.I | re.M)


def clean(text):
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    m = TAIL_RE.search(t)
    if m and m.start() > 0.5 * len(t): t = t[:m.start()]
    t = ILL_RE.sub("", t)
    paras = [p for p in re.split(r"\n[ \t]*\n", t)]
    # drop credit/transcriber paragraphs among the first 12 non-empty paragraphs
    out, seen = [], 0
    for p in paras:
        if not p.strip(): continue
        seen += 1
        if seen <= 12 and HEAD_RE.match(p): continue
        lines = [l.rstrip() for l in p.split("\n")]
        L = [len(l.strip()) for l in lines if l.strip()]
        if len(L) >= 2 and np.median(L) >= 45 and not any(l.startswith(("    ", "\t")) for l in lines[1:]):   # hard-wrapped prose -> one line
            p = " ".join(l.strip() for l in lines if l.strip())
        else:
            p = "\n".join(lines).strip("\n")
        out.append(p)
    t = "\n\n".join(out)
    t = re.sub(r"[ \t]+\n", "\n", t); t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def tok_book(args):
    text = clean(args); return enc().encode_ordinary(text)


# ------------------------------------------------------------------ LAMBADA 13-grams
def gram_hash(t, n=13):
    t = np.asarray(t, np.uint64) + np.uint64(1); L = len(t) - n + 1
    if L <= 0: return np.zeros(0, np.uint64)
    h = np.zeros(L, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n): h = h * P + t[j:j + L]
    return h


def lambada_table():
    import datasets
    d = datasets.load_dataset("EleutherAI/lambada_openai", "default", split="test")
    H, IT, POS, TOKS = [], [], [], []
    for i, x in enumerate(d):
        tk = enc().encode_ordinary(" " + x["text"].strip()); TOKS.append(tk)
        h = gram_hash(tk); H.append(h); IT.append(np.full(len(h), i)); POS.append(np.arange(len(h)))
    H, IT, POS = np.concatenate(H), np.concatenate(IT), np.concatenate(POS)
    # contam degenerate filter: drop grams with < 5 distinct tokens (whitespace / punctuation runs) or hashes repeated > 20x
    div = np.array([len(set(TOKS[i][p:p + 13])) for i, p in zip(IT, POS)]); uh, uc = np.unique(H, return_counts=True)
    keep = (div >= 5) & ~np.isin(H, uh[uc > 20]); print(f"lambada grams dropped by degenerate filter: {(~keep).sum():,}", flush=True)
    H, IT, POS = H[keep], IT[keep], POS[keep]; o = np.argsort(H, kind="stable")
    return H[o], IT[o], POS[o], TOKS, [x["text"] for x in d]


def lambada_hits(toks, T):
    H, IT, POS, TOKS, _ = T; h = gram_hash(toks)
    if not len(h): return []
    k = np.searchsorted(H, h); k[k >= len(H)] = 0; c = np.flatnonzero(H[k] == h); out = []
    for i in c:
        it, ps = int(IT[k[i]]), int(POS[k[i]])
        if list(toks[i:i + 13]) == TOKS[it][ps:ps + 13]: out.append((int(i), it, ps))
    return out


# ------------------------------------------------------------------ chunking
def chunks(toks):
    L = len(toks)
    if L <= MAXDOC: return [toks]
    a = np.asarray(toks); bnd = np.flatnonzero(a == NN) + 1; out = []; s = 0
    while L - s > MAXDOC:
        k = int(np.ceil((L - s) / MAXDOC)); tgt = s + int(np.ceil((L - s) / k))
        lo = np.searchsorted(bnd, s + 1); hi = np.searchsorted(bnd, s + MAXDOC, "right")
        cand = bnd[lo:hi]
        cut = int(cand[np.argmin(np.abs(cand - tgt))]) if len(cand) else s + MAXDOC
        out.append(toks[s:cut]); s = cut
    out.append(toks[s:])
    return [c for c in out if len(c)]


# ------------------------------------------------------------------ main
def download_sedthh():
    from huggingface_hub import HfApi, hf_hub_download
    fs = sorted(s.rfilename for s in HfApi().dataset_info("sedthh/gutenberg_english").siblings if s.rfilename.endswith(".parquet"))
    out = []
    for f in fs:
        for att in range(6):
            try: out.append(hf_hub_download("sedthh/gutenberg_english", f, repo_type="dataset", local_dir=DL)); break
            except Exception as e: print("retry", f, e, flush=True); time.sleep(30 * (att + 1))
        else: raise SystemExit(f"download failed {f}")
    return out


def main():
    RECIPE = recipe(os.path.dirname(os.path.abspath(__file__))); N = RECIPE["fiction_tokens"]; ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=workers("DEFAULT_WORKERS_DECON"))
    a = ap.parse_args(); t0 = time.time(); os.makedirs(FO, exist_ok=True); os.makedirs(DL, exist_ok=True)
    TGT = {"val_pt": N["val_pretrain"], "val_mt": N["val_midtrain"], "pt": N["pretrain"], "mt": N["midtrain"]}
    sfiles = sorted(glob.glob(f"{DL}/data/*.parquet")) if len(glob.glob(f"{DL}/data/*.parquet")) == 37 else download_sedthh(); print(f"sedthh: {len(sfiles)} files {time.time()-t0:.0f}s", flush=True)
    META = {}
    for f in sfiles:
        for r in pq.read_table(f, columns=["METADATA"]).column("METADATA").to_pylist():
            m = json.loads(r); META[int(m["text_id"])] = m
    print(f"catalogue rows {len(META):,}", flush=True)
    pg_heldout = set()
    for sp in ("validation", "test"):
        for f in glob.glob(f"{PG19}/{sp}-*.parquet"): pg_heldout |= {pg_id(u) for u in pq.read_table(f, columns=["url"]).column("url").to_pylist()}
    T = lambada_table(); print(f"lambada grams {len(T[0]):,} from {len(T[3])} passages", flush=True)

    st = dict(pg19=dict(books=0, no_metadata=0, not_fiction=0, fiction=0), sup=dict(books=0, in_pg19=0, not_fiction=0, not_en=0, copyright=0, fiction=0),
              dup_id=0, dup_title=0, dup_text=0, too_short=0, lambada_excluded=0, accepted={k: 0 for k in TGT}, tokens={k: 0 for k in TGT},
              chunks={k: 0 for k in TGT}, src_tokens={k: {"pg19": 0, "sup": 0} for k in TGT}, targets=TGT)
    fo = {k: open(f"{FO}/{k}.bin.part", "wb") for k in TGT}; fbooks = open(f"{FO}/books.jsonl", "w"); flam = open(f"{FO}/lambada_excluded.jsonl", "w")
    seen_id, seen_title, seen_text = set(), set(), set(); rng = np.random.default_rng(RECIPE["fiction_seed"]); pg19_ids = set()

    def full():
        return all(st["tokens"][k] >= TGT[k] for k in TGT)

    # Practical shuffled streaming: shuffle file order, then rows within each file (a full cross-file shuffle would re-read
    # 23 x 0.5 GB files many times). Book-to-stage assignment is proportional, so every stage gets PG-19 books from all files.
    def stream_pg19():
        trs = sorted(glob.glob(f"{PG19}/train-*.parquet"))
        for f in trs:
            for u in pq.read_table(f, columns=["url"]).column("url").to_pylist(): pg19_ids.add(pg_id(u))
        for f in [trs[i] for i in rng.permutation(len(trs))]:
            tb = pq.read_table(f).to_pylist()
            for i in rng.permutation(len(tb)):
                r = tb[i]; st["pg19"]["books"] += 1; bid = pg_id(r["url"]); md = META.get(bid)
                if md is None: st["pg19"]["no_metadata"] += 1; continue
                if not is_fiction(md): st["pg19"]["not_fiction"] += 1; continue
                st["pg19"]["fiction"] += 1
                yield dict(src="pg19", id=bid, title=r["short_book_title"], author=md.get("authors"), date=r["publication_date"],
                           subjects=md.get("subjects"), text=r["text"])

    def stream_sup():
        for f in [sfiles[i] for i in rng.permutation(len(sfiles))]:
            tb = pq.read_table(f).to_pylist()
            for i in rng.permutation(len(tb)):
                r = tb[i]; md = json.loads(r["METADATA"]); bid = int(md["text_id"]); st["sup"]["books"] += 1
                if bid in pg19_ids or bid in pg_heldout: st["sup"]["in_pg19"] += 1; continue
                if md.get("language") not in ("en", None): st["sup"]["not_en"] += 1; continue
                if not is_fiction(md): st["sup"]["not_fiction"] += 1; continue
                if re.search(r"copyright\s*(\(c\)|©)?\s*(19|20)\d\d", r["TEXT"][:5000], re.I): st["sup"]["copyright"] += 1; continue
                st["sup"]["fiction"] += 1
                yield dict(src="sup", id=bid, title=md.get("title"), author=md.get("authors"), date=(md.get("issued") or "")[:10],
                           subjects=md.get("subjects"), text=r["TEXT"])

    def batched(gen, n):
        b = []
        for x in gen:
            b.append(x)
            if len(b) == n: yield b; b = []
        if b: yield b

    with Pool(a.nproc) as pool:
        for gen in (stream_pg19, stream_sup):
            if full(): break
            for B in batched(gen(), 4 * a.nproc):
                if full(): break
                B = [b for b in B if b["id"] not in pg_heldout]
                toks = pool.map(tok_book, [b["text"] for b in B], chunksize=1)
                for b, tk in zip(B, toks):
                    if full(): break
                    if b["id"] in seen_id: st["dup_id"] += 1; continue
                    nt = norm_title(b["title"], b["author"])
                    if nt in seen_title: st["dup_title"] += 1; continue
                    if len(tk) < 500: st["too_short"] += 1; continue
                    th = hashlib.blake2b(np.asarray(tk[:4096], np.uint16).tobytes(), digest_size=8).hexdigest()
                    if th in seen_text: st["dup_text"] += 1; continue
                    seen_id.add(b["id"]); seen_title.add(nt); seen_text.add(th)
                    lh = lambada_hits(tk, T); cov = {}
                    for _, it, ps in lh: cov.setdefault(it, set()).update(range(ps, ps + 13))
                    cov = {it: len(v) / len(T[3][it]) for it, v in cov.items()}; mc = max(cov.values()) if cov else 0.0
                    if lh and mc < LAMBADA_COV:   # generic dialogue 13-grams only (e.g. '.”\n“I don’t know,” said'): kept, counted
                        st["lambada_generic_hit_books_kept"] = st.get("lambada_generic_hit_books_kept", 0) + 1
                        st.setdefault("lambada_generic_max_cov_hist", collections.Counter())[f"{int(mc * 20) * 5}%"] += 1
                    if lh and mc >= LAMBADA_COV:
                        st["lambada_excluded"] += 1
                        i0, it, ps = lh[0]
                        flam.write(json.dumps(dict(src=b["src"], id=b["id"], title=b["title"], n_hits=len(lh), max_passage_coverage=round(mc, 3), items=sorted({x[1] for x in lh}),
                                                   span=enc().decode(tk[max(0, i0 - 10):i0 + 30]), lambada_passage=T[4][it][:300])) + "\n"); continue
                    # stage = largest remaining fraction of target (val first)
                    if st["tokens"]["val_pt"] < TGT["val_pt"]: k = "val_pt"
                    elif st["tokens"]["val_mt"] < TGT["val_mt"]: k = "val_mt"
                    else:
                        rem = {s: (TGT[s] - st["tokens"][s]) / TGT[s] for s in ("pt", "mt") if TGT[s] > 0}
                        k = max(rem, key=rem.get)
                    cs = chunks(tk)
                    buf = np.concatenate([np.append(np.asarray(c, np.uint16), np.uint16(EOS)) for c in cs]); buf.tofile(fo[k])
                    n = len(buf); st["tokens"][k] += n; st["chunks"][k] += len(cs); st["accepted"][k] += 1; st["src_tokens"][k][b["src"]] += n
                    fbooks.write(json.dumps(dict(stage=k, src=b["src"], id=b["id"], title=(b["title"] or "")[:200], author=(b["author"] or "")[:120],
                                                 date=b["date"], tokens=n, chunks=len(cs))) + "\n")
                print(f"[{gen.__name__}] tokens {json.dumps(st['tokens'])} lambada_excl {st['lambada_excluded']} {time.time()-t0:.0f}s", flush=True)
    for f in fo.values(): f.close()
    fbooks.close(); flam.close()
    # shuffle chunk (doc) order within each stage
    for k in TGT:
        x = np.fromfile(f"{FO}/{k}.bin.part", dtype=np.uint16); e = np.flatnonzero(x == EOS) + 1; s = np.r_[0, e[:-1]]
        perm = np.random.default_rng(7 + len(k)).permutation(len(e))
        y = np.concatenate([x[s[i]:e[i]] for i in perm]) if len(e) else x
        assert len(y) == len(x) and (len(y) == 0 or y[-1] == EOS)
        y.tofile(f"{FO}/{k}.bin"); os.remove(f"{FO}/{k}.bin.part"); st.setdefault("docs", {})[k] = int(len(e))
        L = np.diff(np.r_[0, e]); st.setdefault("doc_len", {})[k] = dict(mean=float(L.mean()) if len(L) else 0, p50=float(np.median(L)) if len(L) else 0, max=int(L.max()) if len(L) else 0)
    st["wall_s"] = round(time.time() - t0); st["full"] = full()
    st["sample"] = enc().decode(np.fromfile(f"{FO}/pt.bin", dtype=np.uint16, count=400).tolist())
    json.dump(st, open(f"{FO}/stats.json", "w"), indent=1); print("FICTION DONE", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
