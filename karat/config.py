"""Architecture of Karat-24K, the ids of its special tokens and the default data folder. The defaults describe the released model, as does
configs/model.json."""

import dataclasses
import json

# Special tokens of tokenizer/tokenizer.json. data/common/settings.py has its own copy, because the data scripts run without this package.
END_OF_TEXT, BOS, PAD, SYSTEM, USER, ASSISTANT, THINK, END_THINK = range(32752, 32760)
DEFAULT_DATA_DIR = "data_out"  # used when DATA_DIR is not set


@dataclasses.dataclass(frozen=True)
class KaratConfig:
    vocab_size: int = 32768
    dim: int = 768
    doc_end_id: int = END_OF_TEXT  # <|endoftext|>, opens every document
    copy_id: int = 32767  # output row that holds the probability of copying, never a token in the data
    mlp_widths: tuple = (6166, 4598, 3062, 2550, 2016, 2038, 2006, 1824, 1846, 1846, 1760, 1846,
                         1782, 1664, 1878, 1974, 2016, 2262, 2422, 2432, 2646, 2934, 5046, 7158)

    # Softmax attention in these blocks (counted from 0), Kimi Delta Attention in all others
    softmax_layers: tuple = (4, 7, 10, 13, 16, 19)
    heads: int = 12
    head_dim: int = 64
    rope_dims: int = 32  # rotated part of every head
    rope_scale: float = 32.0  # NTK scale s: the lowest RoPE frequency is divided by s. 1 is plain RoPE
    ssmax_pos: str = "doc"  # the n of SSMax's log n: position in the "row" or in the document ("doc")
    kda_heads: int = 6
    kda_head_dim: int = 128

    value_embed_dim: int = 128
    value_embed_layers: tuple = (1, 4, 7, 10, 13, 16, 19, 22)

    ngram_heads: int = 2
    ngram_head_dim: int = 32
    ngram_rows: int = 724992
    ngram_decoder_dim: int = 768
    ngram_block: int = 1  # injected into the input of this block
    ngram_scale_init: float = 0.1

    copy_dim: int = 64

    read_rank: int = 32  # depth reads, see karat/depth_reads.py
    read_groups: int = 12
    read_window: int = 3
    read_chunks: tuple = ((1, 4), (5, 14), (15, 24))

    loop: bool = True  # run blocks loop_first..loop_last a second time
    loop_first: int = 10
    loop_last: int = 17

    context_len: int = 32768  # longest training context of the released model

    def __post_init__(self):
        if self.ssmax_pos not in ("row", "doc"):
            raise ValueError(f"ssmax_pos must be 'row' or 'doc', not {self.ssmax_pos!r}")
        if self.kda_heads * self.kda_head_dim != self.heads * self.head_dim:
            raise ValueError("both attention types must have the same total value width, they share the value embedding")

    @property
    def n_layers(self):
        return len(self.mlp_widths)

    @classmethod
    def from_json(cls, path):
        """Read a JSON file of KaratConfig fields, such as the model_config.json of a checkpoint. Missing fields keep their default."""
        with open(path) as f:
            raw = json.load(f)
        unknown = set(raw) - {field.name for field in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"{path}: unknown fields {sorted(unknown)}")
        return cls(**{name: _tuples(value) for name, value in raw.items()})


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value
