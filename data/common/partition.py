"""Split of the shared sources between the SFT data and the second midtrain data. For every row of a shared source:
  1. rl_holdout.is_rl_holdout(source, first_user_turn) -> drop
  2. records already used in midtrain-1 (stage 02, midtrain1_used_ids.json) -> drop
  3. owner(source, first_user_turn, record_id, subset) -> "smid" (second midtrain) | "sft" | None (neither) | "any" (source is not shared)
Keys: ukey = hash of the first user turn (rl_holdout.ukey), rhash = the same hash of the record id."""
import hashlib


def ukey(u): return int.from_bytes(hashlib.blake2b((u or "").strip().encode("utf-8", "replace"), digest_size=8).digest(), "little")


# source -> (key kind, modulus, residues owned by SMID, residues owned by SFT, subset restriction {owner: [subsets]} or None)
RULES = {
    "nvidia/Nemotron-SFT-Math-v4":            ("ukey", 4, {0}, {1, 2, 3}, None),        # SMID rows <=6k plain-text; SFT <=32k chat+think
    "nvidia/Nemotron-SFT-Science-v2:vendor":  ("ukey", 4, {0}, {1, 2, 3}, None),
    "FloorIsAwake/OpenThink-v1.1":            ("ukey", 2, {0}, {1}, {"smid": ["default"], "sft": ["strict", "hybrid"]}),
    "opencerebral/LibreMath-v1":              ("ukey", 2, {0}, {1}, None),
    "Jackrong/GLM-5.1-Reasoning-1M-Cleaned":  ("ukey", 3, {0}, {1, 2}, None),
    "Jackrong/Kimi-K2.5-Reasoning-1M-Cleaned": ("ukey", 3, {0}, {1, 2}, None),
    "nvidia/Nemotron-SFT-Agentic-v4":         ("rhash", 2, {0}, {1}, None),
    "nvidia/Nemotron-SFT-Instruction-Following-Chat-v4": ("rhash", 3, {0}, {1, 2}, None),
    "SWE (task-id hash)":                      ("rhash", 2, {0}, {1}, None),             # 10B SFT variant only
}


def owner(source, first_user_turn, record_id=None, subset=None):
    r = RULES.get(source)
    if r is None: return "any"
    kind, m, smid, sft, sub = r
    k = ukey(first_user_turn) if kind == "ukey" else ukey(str(record_id))
    o = "smid" if k % m in smid else ("sft" if k % m in sft else None)
    if o and sub and subset is not None and subset not in sub[o]: return None
    return o
