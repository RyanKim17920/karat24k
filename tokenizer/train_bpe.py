"""Train byte-level BPE (HF tokenizers) on a sample of the train bins of the extended build (sizes and seed in recipe.json).
It trains more merges than the tokenizer keeps. build_tok.py cuts the list, because BPE training is greedy and a smaller vocabulary is a prefix of it."""
import os, re, time, json, numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, Regex
from common import *

RECIPE = recipe(os.path.dirname(os.path.abspath(__file__)))
GB = RECIPE["sample_bytes"]            # text bytes per stage (~8 GB)
WIN = RECIPE["window"]                 # GPT-2 tokens per window
BPT = RECIPE["bytes_per_gpt2_token"]   # rough, for the window count
MSPLIT = re.compile('|'.join(re.escape(m) for m in CHAT))
VOCAB = RECIPE["raw_vocab"] - len(SPECIALS)   # bytes + merges; specials appended later


def corpus(stats):
    rng = np.random.default_rng(RECIPE["seed"])
    for st in STAGES:
        a = mm(f"{EXT_BUILD}/{st}/train.bin"); L = int(len(a) * RECIPE["train_share"])
        nwin = int(GB[st] / BPT / WIN) + 1
        starts = np.sort(rng.integers(0, L - WIN, nwin))
        for s in starts:
            for d in docs_in(a, int(s), int(s) + WIN):
                t, ok = dec(d); stats["docs"] += 1; stats["bytes"] += len(t.encode()); stats["bad_utf8"] += (not ok)
                for piece in MSPLIT.split(t):   # chat markers become added tokens: keep them out of the merge statistics
                    if piece: yield piece
        print(f"  {st}: {nwin} windows done, total {stats['bytes']/1e9:.2f} GB text, {stats['docs']} docs, bad_utf8 {stats['bad_utf8']}", flush=True)


def main():
    out = f"{WORK}/bpe"; os.makedirs(out, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(PRE_TOKENIZER), behavior="isolated"),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=VOCAB, min_frequency=RECIPE["min_frequency"], show_progress=False, special_tokens=[],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    stats = dict(docs=0, bytes=0, bad_utf8=0); t0 = time.time()
    tok.train_from_iterator(corpus(stats), trainer=tr)
    stats["train_sec"] = time.time() - t0; stats["vocab"] = tok.get_vocab_size(); stats["regex"] = PRE_TOKENIZER
    tok.save(f"{out}/raw.json"); json.dump(stats, open(f"{out}/train_stats.json", "w"), indent=1)
    print(stats, flush=True)


if __name__ == "__main__":
    main()
