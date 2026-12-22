"""Settings and token ids that the data scripts share. The default values are in settings.sh, which the shell scripts source."""
import json
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent
DEFAULTS = dict(line.split("#")[0].strip().split("=", 1) for line in (_HERE / "settings.sh").read_text().splitlines() if line and line[0] != "#")

GOLDEN_REPO = os.environ.get("GOLDEN_REPO", str(_HERE.parents[1]))                    # this repository
GOLDEN_DATA = os.environ.get("GOLDEN_DATA", DEFAULTS["DEFAULT_GOLDEN_DATA"])          # data root of Stage 0 and the document pools


def workers(default="DEFAULT_WORKERS"):
    """number of worker processes: $NPROC, or the value that settings.sh gives for `default`"""
    return int(os.environ.get("NPROC", DEFAULTS[default]))


def recipe(folder):
    """recipe.json of a build folder: the budgets, shares and seeds of that stage. Another value gives other data."""
    return json.loads(Path(folder, "recipe.json").read_text())


GPT2_EOS = 50256                                                                      # <|endoftext|> of GPT-2, ends every pool document
# Special tokens of tokenizer/tokenizer.json. Every id from EOS on is a special token.
EOS, BOS, PAD, SYSTEM, USER, ASSISTANT, THINK, END_THINK = range(32752, 32760)
VOCAB = 32768
WINDOW = 32768                                                                        # longest training row, in tokens
