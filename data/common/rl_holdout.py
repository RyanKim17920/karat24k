"""Prompts reserved for RL. The SFT and midtrain builds drop every row for which is_rl_holdout(source, first_user_turn) is true, before any
other split. Rows of RL_ONLY sources are never used there.

ukey = 64-bit blake2b hash of the stripped first user turn, read as a little-endian integer.
RL_UKEYS = path of an .npy file with the ukeys of all RL prompts, which also catches copies of a prompt in other sources. When the variable
is empty, only RULES apply."""
import hashlib, os
import numpy as np

def ukey(u):
    return int.from_bytes(hashlib.blake2b(u.strip().encode("utf-8", "replace"), digest_size=8).digest(), "little")

# source name -> (modulus, residue) ; row is RL hold-out iff ukey % modulus == residue
RULES = {
    "nvidia/Nemotron-SFT-Math-v4": (50, 0),            # cot + tir splits, same rule
    "OpenThink-v1.1": (5, 0),                            # rule applied to ALL subsets (strict/default/hybrid) for safety
    "LibreMath-v1": (5, 0),
    "nvidia/Nemotron-SFT-Agentic-v4": (20, 0),         # all subsets (RL uses tool_calling single-call rows)
    "OpenCodeInstruct": (20, 0),                         # OCI; RL keeps the rows with tests
}
# whole datasets reserved for RL: SFT and midtrain must not use ANY row
RL_ONLY = [
    "nvidia/Nemotron-RL-Math-v2",
    "nvidia/Nemotron-RL-Instruction-Following-*",        # MultiTurnChat-v1, Structured-Outputs-v2, Free-Form-Formatting, Citation-Formatting, Calendar-v2
    "nvidia/Nemotron-RL-InverseIFEval-v1",
    "allenai/IF_multi_constraints_upto5",
    "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
    "allenai/Dolci-RL-Zero-Code-7B",
    "gsm8k/train",                                       # all 7,473 rows
    "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1",
    "nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1",
]
_KEYS = None
def rl_ukeys():
    """ukeys in the file that RL_UKEYS names, or an empty set."""
    global _KEYS
    if _KEYS is None:
        p = os.environ.get("RL_UKEYS")
        _KEYS = set(np.load(p).tolist()) if p else set()
    return _KEYS

def is_rl_holdout(source, first_user_turn):
    k = ukey(first_user_turn)
    for name, (m, r) in RULES.items():
        if source == name or source.endswith(name.split("/")[-1]):
            if k % m == r: return True
    return k in rl_ukeys()
