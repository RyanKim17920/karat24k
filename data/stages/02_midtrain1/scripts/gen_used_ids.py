#!/usr/bin/env python
"""Write midtrain1_used_ids.json = {agentic_format source name: sorted unique record ids} of every agentic/IF record inserted into midtrain1
(later stages exclude these records), with sources in first-appearance order of the inserted-doc list and json.dumps defaults (no indent).
Input: docs.jsonl of the inserted docs (plan.py <out>/docs.jsonl).
The output had the hash of expected.json on 2026-12-12.
  python gen_used_ids.py <docs.jsonl> <out.json>"""
import json, sys


def main():
    D = {}
    for l in open(sys.argv[1]):
        x = json.loads(l); D.setdefault(x["src"], set()).add(x["id"])
    json.dump({k: sorted(v) for k, v in D.items()}, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
