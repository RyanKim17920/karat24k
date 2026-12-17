"""Needle tasks: one 7-digit value hidden in repeated filler text, sized to the model's own tokenizer."""
FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
HEAD = ("Some special magic numbers are hidden within the following text. Make sure to memorize them. "
        "I will quiz you about the numbers afterwards.\n")


def messages(meta, n_units):
    before = int(round(meta["depth"] * n_units))
    text = FILLER * before + f"One of the special magic numbers for {meta['key']} is: {meta['value']}. " + FILLER * (n_units - before)
    question = f"What is the special magic number for {meta['key']} mentioned in the provided text? Answer with the number only."
    return [dict(role="user", content=f"{HEAD}{text.strip()}\n{question}")]


def build(items, count_tokens, max_new):
    """Fill every haystack so that prompt + max_new + 8 fits in the context length of the task. count_tokens(messages) -> int."""
    first = items[0]["meta"]
    budget = first["ctx"] - max_new - 8
    base = count_tokens(messages(dict(first, depth=0.0), 0))
    per_unit = (count_tokens(messages(dict(first, depth=0.0), 200)) - base) / 200
    for it in items:
        n = int((budget - base) / per_unit)
        for _ in range(8):
            length = count_tokens(messages(it["meta"], n))
            if length <= budget:
                break
            n -= int((length - budget) / per_unit) + 1
        it["messages"] = messages(it["meta"], n)
        it["meta"]["units"] = n
    return items
