#!/usr/bin/env python
"""Smoke test of the decontam path (decon_rules.py via the same calls decon.py makes).
Test bin = first ~300M tokens of extended_build/pretrain/train.bin (real data, known plain-prose overlap) + injected docs:
  A  5 HumanEval items (prompt + canonical solution) as plain code, labelled CODE source       -> expect code_benchmark removal
  B  5 MBPP items (text as comment + code)          labelled non-code source                  -> expect code_benchmark removal
  C  a code-source doc with an MMLU question+answer inside a docstring (item made dirty by D) -> expect code_source removal
  D  a chat-formatted doc with the same MMLU item                                             -> expect task_format removal
  E  a code-source doc of ordinary code                                                       -> expect kept
Writes <root>/contam/dtest/{decide.json,removed.jsonl}; prints PASS/FAIL per expectation and exits with 1 on a FAIL."""
import json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ROOT = f"{POOL_BUILD}/_dtest"; os.makedirs(ROOT, exist_ok=True)
os.environ["DECON_ROOT"] = ROOT
import tiktoken
enc = tiktoken.get_encoding("gpt2")
B = pickle.load(open(f"{POOL_BUILD}/contam/bench_code.pkl", "rb")); IT = B["items"]


def main():
    a = mm(f"{EXT_BUILD}/pretrain/val.bin"); src = mm(f"{EXT_BUILD}/pretrain/train.bin"); n0 = 300_000_000
    cut = n0 + int(np.flatnonzero(np.asarray(src[n0:n0 + 200000]) == EOS)[0]) + 1
    base = np.asarray(src[:cut]); nb = int((base == EOS).sum())
    he = IT["humaneval"][:5]; mb = IT["mbpp"][:5]
    mm_it = IT["mmlu"][123]; q = mm_it["q"]
    docs, lab = [], []
    for it in he: docs.append("import math\n\n" + it["q"] + "\n\nprint('done')\n"); lab.append(("A", 3))
    for it in mb: docs.append("# " + it["q"].replace("\n", "\n# ", 1) + "\n"); lab.append(("B", 0))
    docs.append(f'def quiz():\n    """Practice question.\n    {q}\n    """\n    return None\n' * 2); lab.append(("C", 3))
    docs.append(f"<|user|>\n{q.rsplit(' ', 3)[0]}\n<|assistant|>\n{q}\n"); lab.append(("D", 0))
    docs.append("def add(a, b):\n    return a + b\n\nclass Stack:\n    def __init__(self):\n        self.items = []\n"); lab.append(("E", 3))
    inj = [np.array(enc.encode_ordinary(t) + [EOS], np.uint16) for t in docs]
    allt = np.concatenate([base] + inj); path = f"{ROOT}/test.bin"; allt.tofile(path)
    dsrc = np.concatenate([np.zeros(nb, np.uint8), np.array([l[1] for l in lab], np.uint8)]); np.save(f"{ROOT}/docsrc.npy", dsrc)
    os.environ["DOCSRC"] = f"{ROOT}/docsrc.npy"; os.environ["CODE_SRC_IDS"] = "3"
    import decon_rules
    decon_rules.scan("dtest", path, workers("DEFAULT_WORKERS_SCAN") - 2)
    decon_rules.decide("dtest", path)
    rm = set(np.load(f"{ROOT}/contam/dtest/remove.npz")["doc"].tolist()); rules = {}
    for l in open(f"{ROOT}/contam/dtest/removed.jsonl"): x = json.loads(l); rules.setdefault(x["doc"], set()).add(x["rule"])
    ok = True
    for i, (k, _) in enumerate(lab):
        d = nb + i; want = k != "E"; got = d in rm; ok &= want == got
        print(f"injected {k} doc {d}: removed {got} rules {sorted(rules.get(d, []))} expect {'removed' if want else 'kept'} -> {'PASS' if want == got else 'FAIL'}", flush=True)
    J = json.load(open(f"{ROOT}/contam/dtest/decide.json"))
    print("base docs removed:", len([d for d in rm if d < nb]), "by rule", J["removed_by_rule"], flush=True)
    print("DTEST", "PASS" if ok else "FAIL", flush=True)
    status(f"decontam smoke test (decon_test.py): {'PASS' if ok else 'FAIL'}; rules {J['removed_by_rule']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
