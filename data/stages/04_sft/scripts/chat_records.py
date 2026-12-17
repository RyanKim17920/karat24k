r"""SFT chat format, identity scrub and tokenization.

Record: dict(src, id, sub, sys:str, tools:[tool], turns:[dict(role=user|assistant|tool, content:str, think:str|None, calls:[{name,arguments}],
             train:bool|None)], gen:str, lic:str)
Template (single ids: <|system|> 32755 <|user|> 32756 <|assistant|> 32757 <think> 32758 </think> 32759 EOS 32752):
  <|system|>\n{Reasoning: on|off}\n{tools block}\n{sys}\n                         mask 0   (no system turn if it would be empty)
  <|user|>\n{u}\n                                                               mask 0
  ON , current turn :  <|assistant|>\n | <think>\n{r}\n</think>\n{a}\n            mask 0 | 1
  OFF / history     :  <|assistant|>\n<think></think>\n | {a}\n                   mask 0 | train
  tool result       :  <|user|>\n<tool_response>\n{x}\n</tool_response>\n           mask 0
  ... <|endoftext|>                                                             mask 1
"Current turn" = every assistant message after the LAST user message. Only the current turn keeps its reasoning in ON mode, history turns
show <think></think>. Default of train: OFF -> every assistant turn, ON -> current turns only. A turn["train"] given by the source wins.
Segments are tokenized separately. Every boundary is a special id or falls between "\n" and a non-space character, where the
pre-tokenizer always splits, so the ids equal those of the whole text (check_roundtrip tests this)."""
import hashlib
import os
import re
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../02_midtrain1/scripts"))
import agentic_format as AF  # tool schema rendering (tool_py, call_json, PREAMBLE), the same surface forms as in midtrain1
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
from settings import ASSISTANT as AST, END_THINK as ETH, EOS, PAD, SYSTEM as SYS, THINK as TH, USER as USR, WINDOW as MAXLEN

TOKJ = os.environ.get("TOKJ") or sys.exit("set TOKJ=<tokenizer.json>")
MARKERS = AF.MARKERS


def clean(s): return AF.clean(s)


def ukey(u): return int.from_bytes(hashlib.blake2b((u or "").strip().encode("utf-8", "replace"), digest_size=8).digest(), "little")


def check_rl_keys(rl_holdout):
    """the RL prompt keys in use must be exactly the file $RL_UKEYS, or none when RL_UKEYS is empty: another key set changes the record counts"""
    p = os.environ.get("RL_UKEYS")
    want = set(np.load(p, allow_pickle=False).tolist()) if p else set()
    if set(rl_holdout.rl_ukeys()) != want: sys.exit(f"rl_holdout.rl_ukeys() does not match RL_UKEYS={p!r}")


def first_user(rec): return next((t["content"] for t in rec["turns"] if t["role"] == "user"), "")


def has_think(rec):
    cur = current_idx(rec)
    return any((rec["turns"][i].get("think") or "").strip() for i in cur) and bool((rec["turns"][cur[-1]].get("think") or "").strip()) if cur else False


def current_idx(rec):
    T = rec["turns"]; lu = max((i for i, t in enumerate(T) if t["role"] == "user"), default=-1)
    return [i for i in range(lu + 1, len(T)) if T[i]["role"] == "assistant"]


# ------------------------------------------------------------------------------------------------ rendering
def sys_text(rec, flag):
    lines = []
    if flag in ("on", "off"): lines.append(f"Reasoning: {flag}")
    tools = list(rec.get("tools") or [])
    if tools:
        key = int(AF.h64(rec["src"] + "|" + str(rec["id"])), 16)
        lines += [AF.PREAMBLE[key % len(AF.PREAMBLE)], "<tools>", *[AF.tool_py(t) for t in tools], "</tools>", AF.CALL_JSON]
    if rec.get("sys"): lines.append(rec["sys"])
    return "\n".join(lines)


def asst_text(t):
    c = t.get("content") or ""
    if t.get("calls"): c = (c + "\n" if c else "") + "\n".join(AF.call_json(x) for x in t["calls"])
    return c


def segments(rec, mode, flag):
    """-> [(str | int, mask)] or None. mode on|off. Trailing non-assistant turns are trimmed."""
    T = rec["turns"]
    last = max((i for i, t in enumerate(T) if t["role"] == "assistant"), default=-1)
    if last < 0: return None
    T = T[:last + 1]; cur = set(current_idx(dict(rec, turns=T)))
    S = []; st = sys_text(rec, flag)
    if st: S += [(SYS, 0), ("\n" + st + "\n", 0)]
    any_train = False
    for i, t in enumerate(T):
        if t["role"] == "user": S += [(USR, 0), ("\n" + t["content"] + "\n", 0)]; continue
        if t["role"] == "tool": S += [(USR, 0), ("\n<tool_response>\n" + t["content"] + "\n</tool_response>\n", 0)]; continue
        a = asst_text(t)
        if not a: return None
        if mode == "on" and i in cur:
            tr = True if t.get("train") is None else bool(t["train"])
            r = (t.get("think") or "").strip()
            S += [(AST, 0), ("\n", 0), (TH, int(tr))]
            S += [("\n" + r + "\n", int(tr)), (ETH, int(tr)), ("\n" + a + "\n", int(tr))] if r else [(ETH, int(tr)), ("\n" + a + "\n", int(tr))]
        else:
            tr = (mode == "off" or i in cur) if t.get("train") is None else bool(t["train"])
            S += [(AST, 0), ("\n", 0), (TH, 0), (ETH, 0), ("\n", 0), (a + "\n", int(tr))]
        any_train |= bool(tr)
    if not any_train: return None
    S.append((EOS, 1))
    return S


def text_of(S):
    m = {SYS: "<|system|>", USR: "<|user|>", AST: "<|assistant|>", TH: "<think>", ETH: "</think>", EOS: "<|endoftext|>"}
    return "".join(m[x] if isinstance(x, int) else x for x, _ in S)


_T = None


def tok():
    global _T
    if _T is None:
        from tokenizers import Tokenizer
        _T = Tokenizer.from_file(TOKJ); _T.encode_special_tokens = True; _T.no_padding(); _T.no_truncation()
    return _T


def encode_many(segs_list):
    """[segments] -> [(ids uint16, mask uint8)]. Asserts no role/think id is produced from a text segment."""
    T = tok(); strs = [x for S in segs_list for x, _ in S if isinstance(x, str)]
    enc = T.encode_batch_fast(strs, add_special_tokens=False) if strs else []
    out = []; j = 0
    for S in segs_list:
        ids, mk = [], []
        for x, m in S:
            if isinstance(x, int): ids.append(x); mk.append(m)
            else:
                e = enc[j].ids; j += 1
                if any(z >= EOS for z in e): raise ValueError("special id inside a text segment")
                ids += e; mk += [m] * len(e)
        out.append((np.asarray(ids, np.uint16), np.asarray(mk, np.uint8)))
    return out


def check_roundtrip(segs_list, n=200):
    """segment-wise ids == whole-text tokenization (roles/think matched as added tokens; EOS appended)."""
    T = tok(); bad = 0
    for S, (ids, _) in zip(segs_list[:n], encode_many(segs_list[:n])):
        txt = text_of(S[:-1]); w = T.encode(txt, add_special_tokens=False).ids + [EOS]
        bad += w != ids.tolist()
    return bad


# ------------------------------------------------------------------------------------------------ identity scrub
MODELS = (r"(?:Chat\s?GPT|GPT-?\s?(?:3(?:\.5)?|4(?:\.\d)?(?:o|-?turbo)?|4o|5(?:\.\d)?|oss)\b|Claude|Gemini|Bard|PaLM|LaMDA|Gemma|Qwen[\w.-]*|Tongyi|"
          r"Nemotron[\w.-]*|Llama[\s-]?\d*(?:\.\d)?|LLaMA|Mistral|Mixtral|DeepSeek[\w.-]*|Kimi|GLM[\w.-]*|ChatGLM|MiniMax|Phi-?\d[\w.-]*|OLMo[\w.-]*|"
          r"T[üu]lu[\w.-]*|SmolLM[\w.-]*|Grok|Copilot|Bing Chat|ERNIE|Ernie Bot|InternLM|Baichuan|Vicuna|Command[ -]R|MiMo|Granite|Hunyuan|Doubao|Inkling)")
ORGS = (r"(?:OpenAI|Anthropic|Google(?: DeepMind| AI| Brain)?|DeepMind|Alibaba(?: Cloud| Group)?|Qwen Team|Meta(?: AI)?|Facebook|Mistral(?: AI)?|NVIDIA|Nvidia|"
        r"DeepSeek|Moonshot(?: AI)?|Zhipu(?: AI)?|Z\.ai|Microsoft|Allen Institute(?: for AI)?|AI2|Ai2|Hugging ?Face|xAI|Baidu|Tencent|ByteDance|Cohere|IBM|"
        r"Xiaomi|01\.AI|Shanghai AI Lab(?:oratory)?|MiniMax|Nous Research|Salesforce|Apple)")
AI = r"(?:an? )?(?:AI|A\.I\.|artificial intelligence|(?:large )?language model|LLM|(?:AI |virtual |digital )?assistant|chat ?bot|model|AI language model|AI model)"
VERB = r"(?:developed|created|trained|built|made|designed|programmed|released|fine-?tuned|owned|powered)"
A_PAT = {
    "self_name": re.compile(r"\b(?:I am|I'm|I’m|I was|my name is|this is|you can call me|call me|I go by|known as)\s+(?:an?\s+|the\s+)?(?:version of\s+|model\s+)?" + MODELS + r"\b", re.I),
    "self_made_by": re.compile(r"\bI(?:'m|’m| am| was| have been)\s+(?:" + AI + r"[^.\n]{0,60}?)?\b" + VERB + r"\s+(?:by|at)\s+" + ORGS + r"\b"),
    "as_ai_by": re.compile(r"\b[Aa]s\s+" + AI + r"\s+" + VERB + r"\s+(?:by|at)\s+" + ORGS + r"\b"),
    "as_model": re.compile(r"\b[Aa]s\s+(?:an?\s+)?" + MODELS + r"(?:\s+model)?\s*,"),
    "org_made_me": re.compile(r"\b" + ORGS + r"\s+(?:has\s+)?" + VERB + r"\s+me\b"),
    "my_creator": re.compile(r"\bmy (?:creators?|developers?|makers?|team|company|parent company) (?:at |is |are |was |were |, )?" + ORGS + r"\b", re.I),
    "org_policy": re.compile(r"\b(?:OpenAI|Anthropic)(?:'s|’s)? (?:usage |use[- ]case |content )?(?:polic(?:y|ies)|guidelines)\b"),
    "i_model": re.compile(r"\bI(?:'m|’m| am)\s+(?:a |an )?(?:version of |instance of |based on |built on |powered by )" + MODELS + r"\b", re.I),
}
S_PAT = re.compile(r"[^.\n]*\b(?:(?:You are|You're|You’re|you are|Your name is|your name is|I am|I'm)\s+(?:an?\s+|the\s+)?(?:\w+\s+){0,2}?" + MODELS +
                   r"\b|" + VERB + r"\s+by\s+" + ORGS + r"\b)[^.\n]*[.!]?\s*", re.I)
PERSONA_A = [re.compile(r"\b(?:[Mm]y name is|[Mm]y name's)\s+(?!Karat)[A-Z][a-z]{2,}"),
             re.compile(r"^(?:Ah,?\s+|Oh,?\s+|Well,?\s+|Greetings,?\s+[^.!]*[.!]\s+)?(?:I am|I'm|I’m)\s+(?!Karat|Sorry|Glad|Happy|Here|Not|Unable|Just|Afraid|Really|So|Very|Still|Also)[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?(?:,|\s+and\b|\s+-|—|!)", re.M),
             re.compile(r"(?:^|\s)\*(?:smiles|grins|laughs|nods|sighs|chuckles|winks|leans|looks|blushes|giggles|bows|shrugs|clears (?:his|her|their) throat|adjusts)\b[^*\n]{0,60}\*")]
PERSONA_U = re.compile(r"\b(?:role-?play|roleplay|pretend (?:to be|you are|you're|that you are)|stay in character|in character as|you are now [A-Z]|your name is [A-Z]|"
                       r"act as (?:if you (?:are|were) )?(?:a |an |the )?(?:character|person|human|girl|boy|man|woman|wizard|knight|pirate))", re.I)


def scrub(rec, C):
    """identity scrub + persona rule. Mutates rec (system rewrite); returns False if the row must be dropped. C = Counter for the log."""
    s = rec.get("sys") or ""
    if s and S_PAT.search(s):
        s2 = S_PAT.sub("", s).strip(); C["sys_rewritten_other_model"] += 1; rec["sys"] = s2; s = s2
    for t in rec["turns"]:
        if t["role"] != "assistant": continue
        for txt in (t.get("content") or "", t.get("think") or ""):
            for k, p in A_PAT.items():
                if p.search(txt): C[f"drop_identity:{k}"] += 1; return False
    if not s:
        a0 = next((t.get("content") or "" for t in rec["turns"] if t["role"] == "assistant"), "")
        if any(p.search(a0) for p in PERSONA_A): C["drop_persona_no_system:assistant"] += 1; return False
        if any(PERSONA_U.search(t["content"]) for t in rec["turns"] if t["role"] == "user"): C["drop_persona_no_system:user_setup"] += 1; return False
    elif any(p.search(next((t.get("content") or "" for t in rec["turns"] if t["role"] == "assistant"), "")) for p in PERSONA_A):
        C["kept_persona_with_system"] += 1
    return True
