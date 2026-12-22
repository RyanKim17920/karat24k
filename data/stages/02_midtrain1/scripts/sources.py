"""Registry of the agentic and instruction-following sources of midtrain 1.
Fields: repo (HF dataset) | license | generator | gen_dates | parser (agentic_format function name) | args (globs relative to the download dir)
| prio (dedup priority, lower wins). build_pool.py records license, generator and gen_dates in stats.json.
The license field is the label recorded when the data was built. data/LICENSES.md has the terms read from the live cards.
docsrc ids are the index in ORDER, so ORDER keeps the names of 12 other sources that this build does not use."""
import os
ORDER = ["xlam", "toolace", "hermes_fc", "hermes_json", "glaive_v2", "hermes_glaive", "when2call", "tulu_if", "toucan_sft", "nemotron_v1_tool", "toucan_full",
         "nemotron_agentic_v4", "nemotron_if_chat_v2", "nemotron_if_chat_v4",
         "nemotron_math_v4_tir", "ukisai_qwen38_agent", "nemotron_terminal_pivot"]

REG = {
    "nemotron_agentic_v4": dict(repo="nvidia/Nemotron-SFT-Agentic-v4", license="OpenMDW-1.1", parser="src_openai_msgs", args=["data/*.jsonl"], prio=11,
                              generator="Qwen3.5-397B-A17B / GLM-5.2 (card)", gen_dates="Qwen3.5-397B-A17B 2026-02-16, GLM-5.2 2026-06-16 (HF createdAt)"),
    "nemotron_if_chat_v4": dict(repo="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", license="OpenMDW-1.1 (prompts from WildChat ODC-BY / LMArena CC-BY-4.0)", parser="src_openai_msgs", args=["data/instruction_following_for_response_length_control.jsonl", "data/multi_turn_instruction_following.jsonl"], prio=13,
                              generator="Kimi-K2.6 / Gemma4-E4B-it / Qwen3.5-397B-A17B (card)", gen_dates="Kimi-K2.6 2026-04-14, gemma-4-E4B-it 2026-03-02, Qwen3.5-397B-A17B 2026-02-16 (HF createdAt)"),
    "nemotron_math_v4_tir": dict(repo="nvidia/Nemotron-SFT-Math-v4", license="CC-BY-4.0 / CC-BY-SA-4.0 (per row)", parser="src_openai_msgs", args=["data/*.parquet"], prio=14,
                               generator="DeepSeek-V4-Pro high", gen_dates="DeepSeek-V4-Pro 2026-04-22 (HF createdAt)", row_filter="tir_with_calls", keep_reasoning=True),
    "ukisai_qwen38_agent": dict(repo="ukisai/Qwen3.8-27B-multi-turn-agent-sft", license="Apache-2.0", parser="src_openai_msgs", args=["*.parquet"], prio=15,
                              generator="Qwen3.8-27B (model field)", gen_dates="Qwen3.8-27B 2026-08-05 (HF createdAt)"),
    "nemotron_terminal_pivot": dict(repo="nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1", license="CC-BY-4.0", parser="src_terminal_pivot", args=["*.jsonl"], prio=16,
                                  generator="GLM-5.1", gen_dates="GLM-5.1 2026-04-03 (HF createdAt)"),
}
DL = os.environ["AGENTIC_DOWNLOADS"]


def ddir(name): return f"{DL}/{REG[name]['repo'].replace('/', '__')}"
