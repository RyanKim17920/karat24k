"""Heuristic source label of a document, used by decontamination rule task_format (data/pipeline/decon_rules.py, data/base/stage0_contam.py)."""


def classify(txt):
    """Heuristic source label from the doc's first ~1500 chars (the mix is doc-shuffled; per-source offsets do not exist)."""
    t = txt.lstrip(" ")
    if t.startswith("Passage:"): return "rcqa"
    if t.startswith("<|user|>") or t.startswith("<|system|>"):
        if "def simple_math_problem" in txt: return "chat:tinygsm"
        if any(c in txt for c in ("Teacher: Now, understand the problem", "Definition:", "Your task is to", "Pick from:", "Options:", "OPTIONS:", "Choose your answer", "Detailed Instructions:", "Given the task definition")): return "chat:task-template(FLAN/NIv2-style)"
        if "<think>\nQuery" in txt or "<think>\n### " in txt or "<think>\n\"" in txt or "→" in txt or "●" in txt: return "chat:synth"
        if "<think>" in txt: return "chat:think(omr/st2think/synth)"
        if "\nA:" in txt and "\nB:" in txt: return "chat:mcq(st2/nemo)"
        return "chat:other(numina/nemo/st2/sft)"
    if t.startswith("**Student") or t.startswith("**Person") or "**Student 1:**" in txt[:300]: return "tinymath"
    if txt.startswith("\n\n"): return "cranemath?"
    flan_cues = ["\nOptions:\n", "Answer:", "\nA:", "Q:", "So what could be the question", "Question:", "Choose your answer", "OPTIONS:",
                 "Pick your answer", "What is the answer", "Answer the following", "Premise:", "Hypothesis:", "\nAnswer:", "Select from"]
    if sum(c in txt[:1500] for c in flan_cues) >= 2: return "flan-like(QA template)"
    return "web/other(finephrase/replay/pretrain)"
