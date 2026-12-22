"""Letter-format multiple-choice rendering (midtrain block).

Only items that ALREADY have options are used (no generated distractors):
  flashcards : Dolmino Reddit-to-Flashcards docs "Question: ...\\nA. ..\\nB. ..\\nC. ..\\nD. ..\\n\\nAnswer: X"
  synth      : PleIAs/SYNTH exercise in {mcq, math mcq}: options A-D inside `query`, answer letter read from `synthetic_answer`
Per item (deterministic rng seeded by the question text): the options are re-ordered so the correct one lands at a UNIFORMLY random position
(balanced answer letters); 3-option variants drop a random distractor (15%); 5-option variants (5%) add one distractor of a DIFFERENT item
of the same source (a real, human/LLM-written distractor from that source, not generated - an obviously-off option); label style and
prompt template vary (OLMES "Question: ...\\n A. ...\\nAnswer: B", plain/parenthesised/lowercase/numeric labels, "The answer is (B)",
MMLU-style header, and the chat template)."""
import hashlib, random, re

FLASH_RE = re.compile(r"^Question:\s*(.+?)\n((?:[A-E]\.\s.+\n)+)\s*\n?Answer:\s*([A-E])\b", re.S)
OPT_LINE = re.compile(r"^([A-E])\.\s+(.+)$")
SYN_OPT = re.compile(r"\n\s*([A-E])[\.\)]\s+(.+)")
SYN_ANS = [re.compile(p) for p in (r"\*\*\s*(?:Answer|answer)?\s*:?\s*\(?([A-E])\)?[\.\s:*]", r"(?:correct answer|answer) is\s*:?\s*\**\(?([A-E])\b",
                                    r"^\s*\**\(?([A-E])[\.\)]", r"Answer:\s*\**\(?([A-E])\b")]
_pool = {"flash": [], "synth": []}


def _rng(q): return random.Random(int.from_bytes(hashlib.blake2b(q.encode("utf-8", "replace"), digest_size=8).digest(), "little"))


LABELS = [("ABCDE", "{}.", "{}"), ("ABCDE", "({})", "({})"), ("ABCDE", "{})", "{}"), ("abcde", "{})", "{}"), ("abcde", "({})", "({})"), ("12345", "{}.", "{}"), ("12345", "({})", "({})")]
LW = [0.40, 0.18, 0.10, 0.08, 0.08, 0.08, 0.08]


def render(q, opts, ci, rng, src):
    """opts: list of option strings, ci: index of the correct one -> text (or None)"""
    q = q.strip(); opts = [o.strip() for o in opts]
    if len(opts) < 3 or not (0 <= ci < len(opts)) or len(set(o.lower() for o in opts)) < len(opts) or not q: return None
    corr = opts[ci]; dis = [o for i, o in enumerate(opts) if i != ci]
    u = rng.random()
    if u < 0.15 and len(dis) >= 3: dis.pop(rng.randrange(len(dis)))
    elif u < 0.20 and len(dis) == 3 and _pool[src]:
        x = rng.choice(_pool[src])
        if x.lower() not in {o.lower() for o in opts}: dis.append(x)
    if len(_pool[src]) < 5000: _pool[src].append(rng.choice(dis))
    else: _pool[src][rng.randrange(5000)] = rng.choice(dis)
    rng.shuffle(dis); n = len(dis) + 1; pos = rng.randrange(n)   # uniform answer position
    final = dis[:pos] + [corr] + dis[pos:]
    letters, lab, ansfmt = LABELS[rng.choices(range(len(LABELS)), LW)[0]]
    L = [letters[i] for i in range(n)]; A = L[pos]
    t = rng.random(); shown = rng.random() < 0.3
    ans_txt = f" {corr}" if shown else ""
    if t < 0.30:   # OLMES / Olmicro harness
        s = f"Question: {q}\n" + "".join(f" {lab.format(l)} {o}\n" for l, o in zip(L, final)) + f"Answer: {ansfmt.format(A)}{ans_txt}"
    elif t < 0.50:
        s = f"Question: {q}\n" + "".join(f"{lab.format(l)} {o}\n" for l, o in zip(L, final)) + f"Answer: {ansfmt.format(A)}{ans_txt}"
    elif t < 0.62:
        s = f"{q}\n\n" + "".join(f"{lab.format(l)} {o}\n" for l, o in zip(L, final)) + f"\nThe answer is {ansfmt.format(A)}.{ans_txt}"
    elif t < 0.72:
        s = ("The following is a multiple choice question (with answers).\n\n" + f"{q}\n" + "".join(f"{lab.format(l)} {o}\n" for l, o in zip(L, final))
             + f"Answer: {ansfmt.format(A)}{ans_txt}")
    elif t < 0.80:
        s = f"Q: {q}\nOptions:\n" + "".join(f"{lab.format(l)} {o}\n" for l, o in zip(L, final)) + f"Answer: {ansfmt.format(A)}{ans_txt}"
    else:   # chat template
        ins = rng.choice(["Answer with the letter of the correct option.", "Choose the correct answer.", "Select one option.", ""])
        body = f"{q}\n\n" + "".join(f"{lab.format(l)} {o}\n" for l, o in zip(L, final)) + (f"\n{ins}" if ins else "")
        reply = rng.choice([f"{ansfmt.format(A)}", f"The answer is {ansfmt.format(A)}.", f"{ansfmt.format(A)}. {corr}" if lab.endswith(".") else f"{ansfmt.format(A)} {corr}"])
        s = f"<|user|>\n{body.strip()}\n<|assistant|>\n{reply}\n"
    return s


def flash(r):
    t = (r.get("text") or "").strip() + "\n"
    m = FLASH_RE.match(t)
    if not m: return None
    opts = []; labs = []
    for line in m.group(2).strip("\n").split("\n"):
        mm = OPT_LINE.match(line.strip())
        if not mm: return None
        labs.append(mm.group(1)); opts.append(mm.group(2))
    if labs != list("ABCDE"[:len(labs)]) or m.group(3) not in labs: return None
    return render(m.group(1), opts, labs.index(m.group(3)), _rng(m.group(1)), "flash")


def synth(r):
    if r.get("language") != "en" or r.get("exercise") not in ("mcq", "math mcq"): return None
    q = r.get("query") or ""; a = (r.get("synthetic_answer") or "").strip()
    found = SYN_OPT.findall("\n" + q)
    if len(found) < 3: return None
    labs = [x[0] for x in found]
    if labs != list("ABCDE"[:len(labs)]): return None
    stem = re.split(r"\n\s*A[\.\)]\s", "\n" + q, maxsplit=1)[0].strip()
    ans = None
    for p in SYN_ANS:
        m = p.search(a)
        if m and m.group(1) in labs: ans = m.group(1); break
    if ans is None: return None
    return render(stem, [x[1] for x in found], labs.index(ans), _rng(stem), "synth")


OPT_START = re.compile(r"\s{0,4}\(?([A-Da-d])[\.\)]\s+\S")   # anchored per line (re.match), no cross-line backtracking
ANS_LETTER = re.compile(r"(?:Answer|answer is|Answer is|A:)\s{0,3}:?\s{0,3}\**\(?([A-Ea-e1-5])\)?\b")


def is_letter_mc(text, maxchars=40000):
    """heuristic used for the share estimate: 3 consecutive lines labelled A/B/C (A. / (A) / A) / a) ...) in order AND an answer-letter
    statement. Line-based, because one regex over the whole text backtracks on long whitespace runs."""
    t = text[:maxchars]
    if "Answer" not in t and "answer is" not in t and "A:" not in t: return False
    prev = None; run = 0
    for line in t.split("\n"):
        m = OPT_START.match(line)
        if m:
            c = m.group(1).upper()
            run = run + 1 if (prev is not None and ord(c) == ord(prev) + 1) else (1 if c == "A" else 0); prev = c
            if run >= 3: return bool(ANS_LETTER.search(t))
        else: prev = None; run = 0
    return False
