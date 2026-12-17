"""Downloads the workplace_assistant tools, tables and verifier of NVIDIA NeMo-Gym (Apache-2.0) at a pinned commit.

    python -m eval.workplace        -> $EVAL_DATA/workplace_assistant

The files are checked against the hashes in eval/sources.lock.json. They are not stored in this repository.
"""
import argparse
import hashlib
import importlib
import sys
import urllib.request

from eval.data import LOCK, data_dir

COMMIT = LOCK["workplace_assistant"]["commit"]
FILES = LOCK["workplace_assistant"]["files"]  # {name: sha256}
URL = f"https://raw.githubusercontent.com/NVIDIA-NeMo/Gym/{COMMIT}/resources_servers/workplace_assistant/"
PACKAGE = "workplace_assistant"


def fetch():
    root = data_dir() / PACKAGE
    for name, sha256 in FILES.items():
        with urllib.request.urlopen(URL + name, timeout=60) as r:
            content = r.read()
        if hashlib.sha256(content).hexdigest() != sha256:
            raise RuntimeError(f"{name} does not match its pinned hash")
        if name == "utils.py":  # the only change: imports relative to this folder
            content = content.replace(b"from resources_servers.workplace_assistant.", b"from .")
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    for folder in (root, root / "workplace_assistant_tools"):
        (folder / "__init__.py").touch()
    print(f"workplace_assistant: {len(FILES)} files -> {root}")


def load():
    """-> the utils module with get_tools(toolkits) and is_correct(calls, ground_truth, error)."""
    if not (data_dir() / PACKAGE / "utils.py").exists():
        raise FileNotFoundError("run `python -m eval.workplace` first")
    if str(data_dir()) not in sys.path:
        sys.path.append(str(data_dir()))
    return importlib.import_module(f"{PACKAGE}.utils")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    fetch()
