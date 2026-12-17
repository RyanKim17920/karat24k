#!/usr/bin/env python3
"""Download the pretraining window that build_rebalanced.py replays: 4 * need uint16 tokens of the public golden-data
pretrain/train.bin at the pinned revision, with need = int(replay share * windows * 32768 * overfill) and the start from recipe.json.
Only the length is checked. The recorded sha256 is for the whole file, none exists for this window.
Usage: fetch_replay.py <out_file>"""
import os
import sys
import time

import requests
from huggingface_hub import get_token

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
from golden_data import REPO, REVISION
from settings import WINDOW, recipe

out = sys.argv[1]; R = recipe(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))["rebalance"]
need = int(R["shares"]["replay"] * (R["windows"] * WINDOW * R["overfill"])); s = 2 * R["replay_start_token"]; e = s + 2 * 4 * need - 1
tok = get_token(); H = {"Authorization": f"Bearer {tok}"} if tok else {}
url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/pretrain/train.bin"
for att in range(6):
    try:
        r = requests.get(url, headers=dict(H, Range=f"bytes={s}-{e}"), timeout=900); r.raise_for_status(); buf = r.content; assert len(buf) == e - s + 1; break
    except Exception as ex: print("retry", ex, flush=True); time.sleep(30 * (att + 1))
else: sys.exit("download failed")
with open(out + ".tmp", "wb") as f: f.write(buf)
os.replace(out + ".tmp", out); print("ok", out, len(buf), "bytes", f"[{s},{e}]")
