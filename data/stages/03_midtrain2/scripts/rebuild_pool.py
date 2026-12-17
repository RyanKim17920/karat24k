#!/usr/bin/env python
"""Rebuild three of the source pools: pool.bin, index.npz and stats.json (block, tags and key_kind, the fields assemble.py reads).

    rebuild_pool.py r_libremath   --out DIR     from opencerebral/LibreMath-v1       (downloads 28 MB)
    rebuild_pool.py r_math_v4     --out DIR     from nvidia/Nemotron-SFT-Math-v4     (downloads 5.5 GB)
    rebuild_pool.py p_pretrain_chunks --out DIR --pools DIR     from the pool p_pretrain: its prose documents above 4096 tokens, cut into chunks

Writes to DIR/<pool>. Document and token counts must equal the recorded ones in sources.lock.json. The other pools are not rebuilt (README.md),
and neither are the removals/ lists of these three.

A pool holds GPT-2 ids (EOS 50256 after every document). index.npz has start, ntok, n32 (length in our tokenizer, EOS included), key, tag."""
import argparse, hashlib, json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; DATA = HERE.parents[2]; INPUTS = HERE.parent / "inputs"; sys.path[:0] = [str(HERE), str(DATA / "common")]
from assemble import pool_removals  # noqa: E402
from rl_holdout import ukey  # noqa: E402
from settings import GPT2_EOS, WINDOW  # noqa: E402

LOCK = json.load(open(HERE.parent / "sources.lock.json"))["pools"]
TOKENIZER = str(DATA.parent / "tokenizer/tokenizer.json")
SPACES = str.maketrans({"\u2011": "-", "\u202f": " ", "\u2010": "-", "\u00a0": " ", "\u2009": " ", "\u200b": ""})   # typographic hyphens and spaces
BOILER = re.compile(r"\s*(Please reason step by step,? and put your final answer within \\boxed\{\}\.?|Solve the following math problem.*?\\boxed\{\}\.?)\s*$", re.S)


def rkey(s): return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=8).digest(), "little")


def clean_text(s): return re.sub(r"[ \t]+\n", "\n", s.translate(SPACES).replace("\x00", "").replace("\r\n", "\n")).strip()


def tokenizer():
    from tokenizers import Tokenizer
    T = Tokenizer.from_file(TOKENIZER); T.encode_special_tokens = True; T.no_padding(); T.no_truncation()
    return T


def write_pool(out, docs, tags, key_kind, maxlen=WINDOW, batch=2048):
    """docs = iterable of (text, key, tag id). Documents above maxlen tokens are dropped."""
    import tiktoken
    G, T = tiktoken.get_encoding("gpt2"), tokenizer(); out.mkdir(parents=True, exist_ok=True); rows = []; pos = 0; buf = []

    def flush(f):
        nonlocal pos
        texts = [d[0] for d in buf]
        for (_, key, tag), g, e in zip(buf, G.encode_ordinary_batch(texts), T.encode_batch_fast(texts, add_special_tokens=False)):
            if len(e.ids) + 1 > maxlen: continue
            f.write(np.asarray(g + [GPT2_EOS], np.uint16).tobytes()); rows.append((pos, len(g) + 1, len(e.ids) + 1, key, tag)); pos += len(g) + 1
        buf.clear()
    with open(out / "pool.bin", "wb") as f:
        for d in docs:
            if d[0].strip(): buf.append(d)
            if len(buf) >= batch: flush(f)
        flush(f)
    cols = list(zip(*rows)); types = dict(start=np.int64, ntok=np.int64, n32=np.int32, key=np.uint64, tag=np.uint8)
    np.savez(out / "index.npz", **{k: np.asarray(c, t) for (k, t), c in zip(types.items(), cols)})
    with open(out / "stats.json", "w") as f: json.dump(dict(block=LOCK[out.name]["block"], tags=tags, key_kind=key_kind), f, indent=1)
    return dict(docs=len(rows), tok32k=int(sum(cols[2])))


def download(name, out):
    """files of the pool's upstream, at the recorded revision and with the recorded sha256"""
    from huggingface_hub import hf_hub_download
    u = LOCK[name]["upstream"][0]; paths = []
    for f, want in u["sha256"].items():
        p = hf_hub_download(u["repo"], f, repo_type="dataset", revision=u["revision"], local_dir=out / "_src" / name); h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
        assert h.hexdigest() == want, f"sha256 mismatch for {p}"
        paths.append(p)
    return paths


def r_libremath(paths, rl):
    """Split on the hash of the problem: key % 5 == 0 or an RL prompt -> RL, else even keys -> this pool, odd keys -> SFT."""
    rows = [json.loads(x) for x in open(paths[0], encoding="utf-8") if x.strip()]
    rows = [x for x in rows if (k := ukey(x["problem"])) % 5 and k not in rl and k % 2 == 0]
    tags = sorted({x.get("topic", "") for x in rows}); docs = {}
    for x in rows:
        text = f"Question: {x['problem'].strip()}\n\nReasoning:\n{x['solution'].strip()}\n\nFinal answer: {str(x['answer']).strip()}"
        docs.setdefault(ukey(x["problem"]), (clean_text(text), ukey(x["problem"]), tags.index(x.get("topic", ""))))
    return docs.values(), tags


def r_math_v4(paths, rl):
    """Split on the hash of the first user turn: key % 50 == 0, an RL prompt, or a problem that has such a row -> RL, else key % 4 == 0 -> midtrain.
    Rows with tool calls belong to the pool a_math_v4_tir."""
    import pyarrow.parquet as pq
    tags = {"cot": 0, "tir": 1}; rl = np.fromiter(rl, np.uint64)

    def rows(cols):
        for p in paths:
            for b in pq.ParquetFile(p).iter_batches(batch_size=1024, columns=cols): yield from b.to_pylist()

    def first_user(m): return next((x.get("content") or "" for x in m if x.get("role") == "user"), "")

    def render(x):
        turns = [m for m in x["messages"] if m.get("role") == "assistant"]
        if not turns: return ""
        reason, answer = ("\n\n".join(t for m in turns if (t := (m.get(k) or "").strip())) for k in ("reasoning_content", "content"))
        answer = re.sub(r"</?think>", "", answer).strip(); expected = (x.get("expected_answer") or "").strip()
        text = f"Question: {BOILER.sub('', first_user(x['messages'])).strip()}\n\n" + (f"Reasoning:\n{reason}\n\n" if reason else "") + f"Answer:\n{answer}"
        return clean_text(text + (f"\n\nFinal answer: {expected}" if expected and "\\boxed" not in answer else ""))
    uid, problem, prompt, calls = [], [], [], []
    for x in rows(["uuid", "problem", "messages"]):
        u = first_user(x["messages"]); uid.append(x["uuid"]); problem.append(ukey(x["problem"] or u)); prompt.append(ukey(u))
        calls.append(any(m.get("tool_calls") for m in x["messages"]))
    problem, prompt = np.array(problem, np.uint64), np.array(prompt, np.uint64)
    is_rl = (prompt % np.uint64(50) == 0) | np.isin(prompt, rl) | np.isin(problem, rl); is_rl = np.isin(problem, problem[is_rl])
    mid = ~is_rl & (prompt % np.uint64(4) == 0); uid = np.array(uid); keep = set(uid[mid].tolist()) - set(uid[mid & np.array(calls)].tolist())
    docs = ((render(x), ukey(first_user(x["messages"])), tags.get(x["subset"], 2))
            for x in rows(["uuid", "expected_answer", "subset", "messages"]) if x["uuid"] in keep)
    return docs, list(tags)


# ------------------------------------------------------------------------------------------------ p_pretrain_chunks
PROSE = {"fwedu4", "dclm", "finepdfs", "finephrase", "finemath4", "fiction", "synth", "cosmo2"}   # code is never cut
LIM = 3800


def split_doc(text, T):
    """Chunks of whole lines, up to LIM tokens. A longer line is cut at spaces. A last chunk under 256 tokens joins the one before if it fits."""
    lines = [x for x in re.split(r"(?<=\n)", text) if x]; out, cur, n = [], [], 0
    for line, e in zip(lines, T.encode_batch_fast(lines, add_special_tokens=False)):
        c = len(e.ids)
        if cur and n + c > LIM: out.append("".join(cur)); cur, n = [], 0
        if c <= LIM: cur.append(line); n += c; continue
        step = int(LIM * max(len(line) / c, 1.0) * 0.95); s = 0
        while s < len(line):
            end = min(s + step, len(line))
            if end < len(line) and (sp := line.rfind(" ", s + step // 2, end)) > s: end = sp + 1
            out.append(line[s:end]); s = end
    if cur:
        tail = "".join(cur)
        if out and n < 256 and len(T.encode(out[-1] + tail, add_special_tokens=False).ids) <= LIM + 200: out[-1] += tail
        else: out.append(tail)
    return [x.strip("\n") for x in out if x.strip()]


def _init(d):
    global _G, _T, _ids, _I
    import tiktoken
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _G, _T = tiktoken.get_encoding("gpt2"), tokenizer(); _ids, _I = np.memmap(d / "pool.bin", np.uint16, "r"), dict(np.load(d / "index.npz"))


def _chunks(i):
    s = _I["start"][i]; text = _G.decode(_ids[s:s + _I["ntok"][i] - 1].tolist())
    return [(x, rkey(f"{int(_I['key'][i])}:c{c}"), int(_I["tag"][i])) for c, x in enumerate(split_doc(text, _T))]


def p_pretrain_chunks(d, nproc):
    """Skips what the filters and the recorded passes removed from p_pretrain, and its validation documents in inputs/holdout_mix_b."""
    from multiprocessing import Pool
    I = np.load(d / "index.npz"); tags = json.load(open(d / "stats.json"))["tags"]; mix = INPUTS / "holdout_mix_b"; Z = np.load(mix / "val_docs.npz")
    ok = (I["n32"] > 4096) & np.isin(I["tag"], [i for i, t in enumerate(tags) if t in PROSE])
    for f in pool_removals(d.parent, d.name) + sorted((mix / "removals").glob("p_pretrain.*.npy")): ok[np.load(f)] = False
    ok[Z["doc"][Z["pid"] == json.load(open(mix / "pools.json")).index("p_pretrain")]] = False

    def docs():
        with Pool(nproc, initializer=_init, initargs=(d,)) as pool:
            for part in pool.imap(_chunks, np.flatnonzero(ok).tolist(), chunksize=16): yield from part
    return docs(), tags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool", choices=["r_libremath", "r_math_v4", "p_pretrain_chunks"]); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pools", type=Path, help="folder with p_pretrain"); ap.add_argument("--nproc", type=int, default=os.cpu_count()); a = ap.parse_args()
    if a.pool == "p_pretrain_chunks":
        if not a.pools: ap.error("p_pretrain_chunks needs --pools")
        docs, tags = p_pretrain_chunks(a.pools / "p_pretrain", a.nproc); got = write_pool(a.out / a.pool, docs, tags, "rkey", maxlen=4096)
    else:
        rl = set(np.load(DATA / "common/rl_ukeys.npy").tolist()); docs, tags = globals()[a.pool](download(a.pool, a.out), rl)
        got = write_pool(a.out / a.pool, docs, tags, "ukey")
    want = {k: LOCK[a.pool][k] for k in got}; print(f"{a.pool}: {got}, recorded {want}"); sys.exit(0 if got == want else 2)


if __name__ == "__main__": main()
