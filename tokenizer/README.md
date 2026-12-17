# Tokenizer

`tokenizer.json` is the released tokenizer (sha256 `f302701771ffc9f25899ab0542ccb4301ae42643e7e78ddc9caef79aebd810e3`): byte-level
BPE, 32,768 entries including 16 special or reserved ids at the end, the Llama-3 / GPT-4 pre-tokenization regex with single-digit
splitting, and no normalizer, so it is lossless. Ids: `<|endoftext|>` = 32752 (EOS), then `<|bos|>`, `<|pad|>`, `<|system|>`,
`<|user|>`, `<|assistant|>`, `<think>`, `</think>`, `<|reserved_0|>` to `<|reserved_7|>`. Fill-in-the-middle sentinels use
reserved ids 0 to 2. The five chat markers are non-special added tokens, matched inside text. The others are never matched in text.

`karat_tokenizer.py` loads it with the right settings (`from karat_tokenizer import load`).

## Retrain it

`data/stages/00_tokenizer/build.sh` runs the training and checks the result. The input is the GPT-2-tokenized extended build of Stage 0 under
`$GOLDEN_DATA/extended_build/{pretrain,midtrain,sft}`, which is not published (see that stage's README).

## Re-tokenize the extended build

Needed only for a rebuild of golden-data from scratch. `data/build_stage0.sh retok` runs these steps:

```bash
cd tokenizer
mkdir -p $GOLDEN_DATA/extended_tokens/{tokenizer,_work} && cp tokenizer.json $GOLDEN_DATA/extended_tokens/tokenizer/
F="pretrain/train pretrain/val midtrain/train midtrain/val sft/train sft/val"
python retok.py $F
python verify_tok.py $F
python verify_badutf8.py $F
python manifest_tok.py
```

CPU only. The released run used 32 cores and about 200 GB of RAM.
