#!/usr/bin/env python
"""decon_rules (unchanged scan/decide = task_format for chat docs) with the agentic item set. decon_rules.load_choices loads the lm-eval option lists for quiz_page; the
agentic benchmarks have no answer options (task_format only), so it is replaced by an all-None table.  Usage: BENCH=<bench_agentic.pkl> DECON_ROOT=<root>
python scan_agentic.py <name> <gpt2 bin>"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../pipeline"))
assert os.environ.get("BENCH", "").endswith("bench_agentic.pkl") and os.environ.get("DECON_ROOT")
import decon_rules
from settings import workers
decon_rules.load_choices = lambda: {t: None for t in decon_rules.TASKS}
name, path = sys.argv[1], sys.argv[2]
decon_rules.scan(name, path, workers("DEFAULT_WORKERS_SCAN") - 2)
decon_rules.decide(name, path)
