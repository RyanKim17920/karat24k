"""Model handler that plugs the harness into the official bfcl_eval package (BFCL v4).

bfcl_eval drives the conversations (multi-turn state execution, memory prerequisite chains, step limit) and scores them. This class only
supplies the model side. Prompts go to the Broker of eval/bfcl_v4.py, which renders them with the same tool format as the other BFCL tasks.
Replies are parsed by scoring/bfcl_ast.py, the same parser for every model.

bfcl_eval runs the calls of the multi-turn and memory categories with Python's eval, in its own process and without a sandbox. call_string
therefore writes only documented functions of the test entry with plain values. The functions themselves still run with arguments that the model
chose, so use a machine without credentials.

Set BFCL_PROJECT_ROOT before importing this module, because bfcl_eval reads it at import time.
"""
import keyword
import math
import re
import threading
import time

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.base_handler import BaseHandler

from eval.scoring.bfcl_ast import parse_calls


def _parse(result):
    return parse_calls(result if isinstance(result, str) else str(result))[0]


def function_names(test_entry):
    """Names the entry documents, with those that the miss_func category shows in a later turn."""
    later = [f for functions in test_entry.get("missed_function", {}).values() for f in functions]
    return {f["name"] for f in [*test_entry.get("function", []), *later]}


def _plain(value):
    """Only values that JSON can hold (and tuples), whose repr is a literal."""
    if isinstance(value, (list, tuple)):
        return all(_plain(v) for v in value)
    if isinstance(value, dict):
        return all(_plain(k) and _plain(v) for k, v in value.items())
    return value is None or type(value) in (str, int, bool) or (type(value) is float and math.isfinite(value))


def call_string(name, arguments, allowed):
    """The call as Python source for bfcl_eval. A refused call becomes source that only raises, so the model sees an error and the call fails."""
    error = None
    if name not in allowed:
        error = f"name '{name.split('.')[0]}' is not defined"
    elif not all(isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k) for k in arguments):
        error = "invalid syntax"
    elif not all(_plain(v) for v in arguments.values()):
        error = "invalid argument value"
    if error:
        return f"(_ for _ in ()).throw(ValueError({error!r}))"
    return f"{name}({','.join(f'{k}={v!r}' for k, v in arguments.items())})"


class HarnessHandler(BaseHandler):
    broker = None  # set during generation. Scoring only uses the two decode methods.
    _entry = threading.local()  # .names: the functions of the entry that this thread works on

    def decode_ast(self, result, language, has_tool_call_tag):
        if str(getattr(language, "name", language)).lower() not in ("python", "returnformat.python"):
            raise NotImplementedError("the Java and JavaScript categories are not run")
        calls = _parse(result)
        if not calls:
            raise ValueError("no function call parsed from the response")
        # The checker turns '.' into '_' in the documented names (underscore_to_dot below), so both spellings are accepted.
        return [{str(c["name"]).replace(".", "_"): c["arguments"]} for c in calls]

    def set_entry(self, test_entry):
        """Call this before decode_execute."""
        self._entry.names = function_names(test_entry)

    def decode_execute(self, result, has_tool_call_tag):
        return [call_string(str(c["name"]), c["arguments"], self._entry.names) for c in _parse(result)]

    def _pre_query_processing_prompting(self, test_entry):
        return {"message": [], "function": test_entry["function"], "id": test_entry["id"]}

    def add_first_turn_message_prompting(self, inference_data, first_turn_message):
        inference_data["message"].extend(first_turn_message)
        return inference_data

    def _add_next_turn_user_message_prompting(self, inference_data, user_message):
        inference_data["message"].extend(user_message)
        return inference_data

    def _query_prompting(self, inference_data):
        start = time.time()
        reply = self.broker.submit(inference_data["message"], inference_data["function"], inference_data["id"])
        return reply, time.time() - start

    def _parse_query_response_prompting(self, api_response):
        return {"model_responses": api_response["text"], "input_token": api_response["prompt_tokens"], "output_token": api_response["gen_tokens"]}

    def _add_assistant_message_prompting(self, inference_data, model_response_data):
        inference_data["message"].append({"role": "assistant", "content": model_response_data["model_responses"]})
        return inference_data

    def _add_execution_results_prompting(self, inference_data, execution_results, model_response_data):
        """One tool message per executed call, in call order."""
        inference_data["message"].extend({"role": "tool", "content": str(r)} for r in execution_results)
        return inference_data

    def inference(self, test_entry, include_input_log, exclude_state_log):
        self.set_entry(test_entry)
        self.broker.enter()
        try:
            return super().inference(test_entry, include_input_log, exclude_state_log)
        finally:
            self.broker.exit()


def registry_name(model):
    """Model folder or id -> name for bfcl_eval. It must not contain '_' or '/', because the scorer maps '_' back to '/'."""
    return re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-")[-60:].strip("-")


def register(name):
    """Adds the model to bfcl_eval. Generation and scoring both call this first."""
    assert "_" not in name and "/" not in name, name
    MODEL_CONFIG_MAPPING[name] = ModelConfig(
        model_name=name, display_name=name + " (Prompt)", url="", org="local", license="n/a", model_handler=HarnessHandler, input_price=None,
        output_price=None, is_fc_model=False, underscore_to_dot=True)
    return name
