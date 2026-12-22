#!/usr/bin/env python3
"""The published data, Hugging Face dataset ryankim17920/golden-data, at the one commit that every script here downloads.
usage: golden_data.py <local dir> <file in the dataset>...      each file lands at <local dir>/<file>"""
import sys

REPO = "ryankim17920/golden-data"
REVISION = "2cb91c73ac94f78dd5a2ccf48ec5a912b4afac41"


def download(local_dir, files):
    from huggingface_hub import hf_hub_download
    return [hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION, local_dir=local_dir) for f in files]


if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    download(sys.argv[1], sys.argv[2:])
