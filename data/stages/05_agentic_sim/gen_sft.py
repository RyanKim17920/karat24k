"""SFT episodes of agentic_sim: generate, pack into 32,768-token windows, and check. No model and no external data.

    python data/stages/05_agentic_sim/gen_sft.py --out $DATA_DIR/agentic_sim/sft [episodes pack check]

episodes  seeds [0, 235000) -> recs/p000..p063.jsonl (train), val_recs.jsonl, episodes_stats.json
          Exact duplicates are dropped. 1% of the ids go to validation, without those whose first user turn also occurs in train.
          Reasoning is on for 15% of the episodes.
pack      -> {train,val}.bin (uint16 ids), {train,val}_mask.bin (uint8 loss mask), {train,val}_docs.npy, pack.json
check     replays the calls of 8 train shards and of the validation set on fresh simulators -> check.json. Fails on any difference.
"""
import argparse, bisect, collections, functools, glob, json, os, random, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[1] / "common")]
from agentic_sim.core import canon_json, h64  # noqa: E402
from agentic_sim.episode_sft import SVC_TITLE, build_sft_sim, make_sft_episode  # noqa: E402
from settings import PAD as PAD_ID, WINDOW as WIN, recipe  # noqa: E402
import sft_format as F  # noqa: E402

RECIPE = recipe(HERE)["sft"]; N_SEEDS, P_REASONING = RECIPE["episodes"], RECIPE["reasoning_share"]
CHUNK, N_SHARDS = 500, 64
DOC = np.dtype([("window", "i8"), ("offset", "i4"), ("len", "i4"), ("src", "u1"), ("mode", "u1"), ("flag", "u1")])


# ------------------------------------------------------------------------------------------------ episodes
@functools.cache
def second_util():
    """seed -> domain of the second question, for the episodes where the released build picked another one than the seed gives (README.md)"""
    return {int(k): v for k, v in json.load(open(HERE / "second_util.json")).items()}


def make_records(lo):
    """-> [dict(id, key, user, rec, meta, first_calls)]. rec = the record as JSON text without its closing brace, key = content hash."""
    out = []
    for s in range(lo, min(lo + CHUNK, N_SEEDS)):
        e = make_sft_episode(s, RECIPE["episode_seed"], RECIPE["id_prefix"], second_util().get(s))
        if e is None: continue
        r = e["record"]; r = dict(r, tools=[F.norm_tool(t) for t in r["tools"]])
        out.append(dict(id=r["id"], key=h64(json.dumps([r["tools"], r["turns"]], sort_keys=True)), user=e["users"][0], meta=e["meta"],
                        rec=json.dumps(r, ensure_ascii=False)[:-1], first_calls=bool(r["turns"][1].get("calls"))))
    return out


def episodes(out, pool):
    os.makedirs(f"{out}/recs", exist_ok=True)
    seen, recs, n, C = set(), [], 0, collections.Counter()
    for part in pool.imap(make_records, range(0, N_SEEDS, CHUNK)):
        for x in part:
            n += 1
            if x["key"] in seen: C["dup_content"] += 1; continue
            seen.add(x["key"]); recs.append(x)
    val, train = [], []
    for x in recs: (val if h64("val|" + x["id"]) % 100 == 0 else train).append(x)
    first = {x["user"] for x in train}; n_val = len(val)
    val = [x for x in val if x["user"] not in first]
    if n_val > len(val): C["val_drop_shared_first"] = n_val - len(val)
    rng = random.Random(RECIPE["reasoning_seed"])
    for x in train + val:
        mode = "on" if rng.random() < P_REASONING else "off"
        x["line"] = f'{x.pop("rec")}, "mode": "{mode}", "meta": {json.dumps(x["meta"], ensure_ascii=False)}}}\n'
    for i in range(N_SHARDS):
        with open(f"{out}/recs/p{i:03d}.jsonl", "w", encoding="utf-8") as f: f.writelines(x["line"] for x in train[i::N_SHARDS])
    with open(f"{out}/val_recs.jsonl", "w", encoding="utf-8") as f: f.writelines(x["line"] for x in val)
    M = [x["meta"] for x in train]; tools = [m["n_tools"] for m in M]
    def count(k, rows=M): return dict(collections.Counter(m[k] for m in rows))
    stats = dict(sft_generated=n, sft_unique=len(recs), sft_train=len(train), sft_val=len(val), **C, kinds=count("kind"), err_styles=count("err_style"),
                 episodes_zero_calls=sum(m["n_calls"] == 0 for m in M), first_user_turn_no_call=sum(not x["first_calls"] for x in train),
                 episodes_with_nocall_turn=sum(m["n_nocall_turns"] > 0 for m in M), episodes_with_fault=sum(m["n_faults"] > 0 for m in M),
                 n_tools=dict(mean=float(np.mean(tools)), p50=float(np.median(tools)), max=max(tools)),
                 calls=dict(sorted(count("n_calls").items())), user_turns=dict(sorted(count("n_user").items())), domains=count("domain"),
                 sig_modes=count("sig_mode", [m for m in M if m["kind"] == "sigfix"]), episodes_with_parallel_step=sum(m["parallel_steps"] > 0 for m in M))
    with open(f"{out}/episodes_stats.json", "w") as f: json.dump(stats, f, indent=1)
    print({k: stats[k] for k in ("sft_generated", "sft_unique", "sft_train", "sft_val", "kinds")}, flush=True)


def rec_files(out): return sorted(glob.glob(f"{out}/recs/p*.jsonl"))


# ------------------------------------------------------------------------------------------------ pack
def encode_file(path):
    """-> ([(ids, mask, mode, kind)], number of round-trip failures)"""
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    segs = [F.segments(r, r["mode"]) for r in recs]
    docs = [(a, F.stop_mask(a, m), r["mode"], r["meta"]["kind"]) for (a, m), r in zip(F.encode_many(segs), recs)]
    return docs, F.check_roundtrip(segs)


def first_fit_decreasing(lens):
    """-> (window index per document, number of windows). Each document goes to the fullest window that still has room."""
    win = np.empty(len(lens), np.int64); free = []; n = 0   # free = sorted [(room, window)]
    for i in np.argsort(-lens, kind="stable"):
        L = int(lens[i]); j = bisect.bisect_left(free, (L, -1))
        room, w = free.pop(j) if j < len(free) else (WIN, n)
        n += w == n; win[i] = w
        if room > L: bisect.insort(free, (room - L, w))
    return win, n


def pack(out, pool):
    parts = pool.map(encode_file, rec_files(out) + [f"{out}/val_recs.jsonl"], chunksize=1)
    train = [d for docs, _ in parts[:-1] for d in docs]; val = parts[-1][0]
    lens = np.array([len(d[0]) for d in train]); assert lens.max() <= WIN
    win, NW = first_fit_decreasing(lens)
    win = np.random.default_rng(RECIPE["window_order_seed"]).permutation(NW)[win]   # shuffled window order
    ids = np.full(NW * WIN, PAD_ID, np.uint16); mask = np.zeros(NW * WIN, np.uint8); fill = np.zeros(NW, np.int64); rows = []
    for d in np.argsort(win, kind="stable"):
        a, m, mode, _ = train[d]; w, o = int(win[d]), int(fill[win[d]]); i = w * WIN + o
        ids[i:i + len(a)] = a; mask[i:i + len(a)] = m; fill[w] += len(a); rows.append((w, o, len(a), 0, mode == "on", mode == "on"))
    ids.tofile(f"{out}/train.bin"); mask.tofile(f"{out}/train_mask.bin"); np.save(f"{out}/train_docs.npy", np.array(rows, DOC))
    np.concatenate([d[0] for d in val]).tofile(f"{out}/val.bin"); np.concatenate([d[1] for d in val]).tofile(f"{out}/val_mask.bin")
    off = np.cumsum([0] + [len(d[0]) for d in val])
    np.save(f"{out}/val_docs.npy", np.array([(0, o, len(a), 0, mode == "on", mode == "on") for o, (a, _, mode, _) in zip(off, val)], DOC))
    by_kind = {k: dict(docs=sum(d[3] == k for d in train), tokens=sum(len(d[0]) for d in train if d[3] == k)) for k in sorted({d[3] for d in train})}
    n_loss = sum(int(d[1].sum()) for d in train)
    stats = dict(windows=NW, train_docs=len(train), train_tokens=int(lens.sum()), fill_rate=float(lens.sum() / (NW * WIN)), loss_tokens=n_loss,
                 loss_frac=n_loss / float(lens.sum()), stop_tokens_supervised=sum(int(((a == F.USER_ID) & (m == 1)).sum()) for a, m, _, _ in train),
                 doc_len=dict(mean=float(lens.mean()), p50=int(np.median(lens)), p99=int(np.percentile(lens, 99)), max=int(lens.max())),
                 val_docs=len(val), val_tokens=int(off[-1]), roundtrip_bad=sum(bad for _, bad in parts), by_kind=by_kind)
    with open(f"{out}/pack.json", "w") as f: json.dump(stats, f, indent=1)
    print({k: stats[k] for k in ("windows", "train_docs", "train_tokens", "loss_tokens", "val_docs", "roundtrip_bad")}, flush=True)
    assert not stats["roundtrip_bad"]


# ------------------------------------------------------------------------------------------------ check
def check_file(path):
    """Replay every call on fresh simulators: same result text, masked calls fail, no supervised call repeats an earlier one while the state
    is unchanged, kinds without calls have none, and every user turn ends in a text answer."""
    from agentic_sim.sft_turns import render_result
    C = collections.Counter()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); meta = r["meta"]; T = r["turns"]; sim = build_sft_sim(meta["doms"]); C["eps"] += 1; last = {}
        for j, t in enumerate(T):
            if t["role"] == "user" and j and (T[j - 1]["role"] != "assistant" or T[j - 1].get("calls")): C["user_turn_not_ended_by_text"] += 1
            for i, c in enumerate(t.get("calls") or [], 1):
                before = sim.version; res, _ = sim.call(c["name"], c["arguments"])
                cls = SVC_TITLE[sim.by_name[c["name"]][0].NAME] if meta["cls_prefix"] and c["name"] in sim.by_name else None
                if render_result(res, meta["err_style"], cls) != T[j + i]["content"]: C["result_mismatch"] += 1
                k = c["name"] + "|" + canon_json(c["arguments"])
                if t.get("train", True) and last.get(k) == before: C["dup_supervised"] += 1
                if not t.get("train", True) and "error" not in res: C["masked_not_error"] += 1
                last[k] = sim.version
        if meta["kind"] == "nocall" and meta["n_calls"]: C["nocall_with_calls"] += 1
        if meta["kind"] == "util" and not meta["n_calls"]: C["util_without_calls"] += 1
        if T[-1]["role"] != "assistant" or T[-1].get("calls"): C["doc_not_ending_in_text"] += 1
    return C


def check(out, pool):
    C = sum(pool.map(check_file, rec_files(out)[:8] + [f"{out}/val_recs.jsonl"], chunksize=1), collections.Counter())
    with open(f"{out}/check.json", "w") as f: json.dump(C, f, indent=1)
    print("check:", dict(C), flush=True); assert set(C) == {"eps"}, C


def main():
    phases = dict(episodes=episodes, pack=pack, check=check)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phases", nargs="*", metavar="phase", help="default: all three"); ap.add_argument("--out", required=True)
    ap.add_argument("--nproc", type=int, default=os.cpu_count()); a = ap.parse_args()
    if set(a.phases) - set(phases): ap.error(f"phases are {', '.join(phases)}")
    with Pool(a.nproc) as pool:   # imap and map keep the job order, so the number of workers does not change the files
        for p in a.phases or phases: t0 = time.time(); phases[p](a.out, pool); print(f"{p}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main()
