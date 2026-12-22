#!/usr/bin/env python3
"""Write the handwritten identity set (ident.py) as parsed records: $SFT_RECS/karat_identity/p000.jsonl.
Mode and flag are fixed per conversation by ident.build() (meta.mode and meta.flag, policy "given" in build.py).
Usage: SFT_RECS=<dir> TOKJ=<tokenizer.json> make_ident.py"""
import collections
import json
import os

import ident
import chat_records as K  # puts data/common on the path
from settings import recipe

od = f"{os.environ['SFT_RECS']}/karat_identity"; os.makedirs(od, exist_ok=True); C = collections.Counter(); n = 0
R = recipe(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))["identity"]; rows = ident.build(R["conversations"], R["seed"])
with open(f"{od}/p000.jsonl", "w") as f:
    for r, m, fl in rows:
        assert K.scrub(r, C)
        S = K.segments(r, m, fl); ids, _ = K.encode_many([S])[0]
        r["meta"] = dict(ukey=str(K.ukey(K.first_user(r))), n32_on=len(ids) if m == "on" else 0, n32_off=len(ids) if m == "off" else 0, think=m == "on",
                         mode=m, flag=fl, ntools=0, nturns=sum(t["role"] == "assistant" for t in r["turns"]))
        f.write(json.dumps(r) + "\n"); n += len(ids)
json.dump(dict(name="karat_identity", repo="handwritten (scripts/ident.py)", gen="handwritten templates, no LLM", era=2026, lic="release licence",
               creator=ident.CREATOR, counts=dict(C), tokens=n, convs=len(rows)), open(f"{od}/stats.json", "w"), indent=1)
print("identity tokens", n)
