# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MODIFIED: the checks below were rewritten as plain functions for this repository. License text: third_party/NeMo-Gym-LICENSE.
"""Ports of the NVIDIA NeMo-Gym verifiers (https://github.com/NVIDIA-NeMo/Gym, resources_servers/) that the Nemotron-RL items use.

  format_verification/app.py   -> freeform:regex, freeform:inline_prose, citation:string_match
  structured_outputs/app.py    -> structured_output:{json,yaml,xml,toml,csv}
  calendar/utils.py            -> calendar:state
check(constraint id, kwargs, text) -> bool. `text` is the raw final reply, so a structured output must parse as it is, without a code fence.
"""
from __future__ import annotations

import csv
import io
import json
import re
import tomllib


# ----------------------------------------------------------------------------- format_verification
def check_regex(kw: dict, text: str) -> bool:
    pats = [re.compile(p) for p in kw.get("verify_regex", [])]
    need = kw.get("verify_min_matches", 1)
    n = sum(1 for line in text.split("\n") if any(rx.search(line) for rx in pats))
    return n >= need


def check_string_match(kw: dict, text: str) -> bool:
    expected = kw.get("expected_markers", [])
    if any(m not in text for m in expected):
        return False
    exp = set(expected)
    for pat in kw.get("patterns", []):
        for f in re.finditer(pat, text):
            if f.group(0) not in exp:
                return False
    return True


# ----------------------------------------------------------------------------- structured_outputs
def _strictify(schema):
    if isinstance(schema, dict):
        if "properties" in schema:
            schema["required"] = list(schema["properties"])
            schema["additionalProperties"] = False
        for v in schema.values():
            _strictify(v)


def _coerce_xml(data, schema):
    if not isinstance(schema, dict) or "type" not in schema:
        return data
    t = schema["type"]
    if t == "object" and isinstance(data, dict):
        props = schema.get("properties", {})
        return {k: (_coerce_xml(v, props[k]) if k in props else v) for k, v in data.items()}
    if t == "array":
        if isinstance(data, dict) and len(data) == 1:
            data = next(iter(data.values()))
        if not isinstance(data, list):
            data = [data] if data is not None else []
        return [_coerce_xml(i, schema.get("items", {})) for i in data]
    if data is None and t == "string":
        return ""
    if isinstance(data, str):
        try:
            if t == "integer":
                return int(data)
            if t == "number":
                return float(data)
            if t == "boolean":
                lo = data.lower()
                if lo in ("true", "1"):
                    return True
                if lo in ("false", "0"):
                    return False
        except (ValueError, AttributeError):
            pass
    return data


def _csv_scalar(value, target):
    if isinstance(target, list):
        if (value is None or value == "") and "null" in target:
            return None
        for t in target:
            if t == "null":
                continue
            r = _csv_scalar(value, t)
            if not isinstance(r, str) or t == "string":
                return r
        return value
    if value is None or value == "":
        return value
    try:
        if target == "integer":
            return int(value)
        if target == "number":
            return float(value)
        if target == "boolean":
            lo = value.lower()
            if lo in ("true", "1"):
                return True
            if lo in ("false", "0"):
                return False
    except (ValueError, AttributeError):
        pass
    return value


def _coerce_csv(rows, schema):
    props = schema.get("items", schema).get("properties", {})
    return [{k: _csv_scalar(v, props.get(k, {}).get("type", "string")) for k, v in row.items()} for row in rows]


def check_structured(fmt: str, kw: dict, text: str) -> bool:
    if not text or not text.strip():
        return False
    fmt = (kw.get("schema_type") or fmt).lower()
    try:
        schema = json.loads(kw["schema"])
    except Exception:
        return False
    _strictify(schema)
    try:
        if fmt == "json":
            obj = json.loads(text)
        elif fmt == "yaml":
            import yaml
            obj = yaml.safe_load(text)
        elif fmt == "xml":
            import xmltodict
            obj = xmltodict.parse(text)
        elif fmt == "toml":
            obj = tomllib.loads(text)
        elif fmt == "csv":
            obj = list(csv.DictReader(io.StringIO(text)))
        else:
            return False
    except Exception:
        return False
    try:
        from openapi_schema_validator import validate
        if fmt == "xml":
            obj = _coerce_xml(obj, schema)
        if fmt == "csv":
            obj = _coerce_csv(obj, schema)
        validate(obj, schema)
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------- calendar
def _t2m(s: str) -> int:
    s = s.strip()
    if "am" in s or "pm" in s:
        pm = "pm" in s
        core = s.replace("am", "").replace("pm", "")
        if ":" not in core:
            h, m = int(core), 0
        else:
            h, m = map(int, core.split(":"))
        base = (h * 60 if h != 12 else 0) + m
        return base + (12 * 60 if pm else 0)
    h, m = map(int, s.split(":"))
    return h * 60 + m


def _extract_json_list(text):
    pat = r"\[(?:[^\[\]]|\{[^}]*\})*\{(?:[^\[\]]|\{[^}]*\})*\}(?:[^\[\]]|\{[^}]*\})*\]"
    m = re.search(pat, text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _conflict(events, ev):
    s, e = _t2m(ev["start_time"]), _t2m(ev["start_time"]) + ev["duration"]
    for ex in events:
        if ex == ev:
            continue
        es = _t2m(ex["start_time"])
        ee = es + ex["duration"]
        if not (e <= es or s >= ee):
            return True
    return False


def _constraint_ok(ev, exp):
    if ev["duration"] != exp["duration"]:
        return False
    s = _t2m(ev["start_time"])
    e = s + ev["duration"]
    if s < _t2m(exp["min_time"]) or e > _t2m(exp["max_time"]):
        return False
    c = exp["constraint"]
    if c is None:
        return True
    if c.startswith("before "):
        return e <= _t2m(c[len("before "):])
    if c.startswith("after "):
        return s >= _t2m(c[len("after "):])
    if c.startswith("between "):
        parts = c[len("between "):].split(" and ")
        if len(parts) != 2:
            raise ValueError(c)
        return s >= _t2m(parts[0]) and e <= _t2m(parts[1])
    if c.startswith("at "):
        return s == _t2m(c[len("at "):])
    return True


def check_calendar(kw: dict, text: str) -> bool:
    exp = kw.get("exp_cal_state") or {}
    if "<think>" in text:
        return False
    if len(exp) == 0:
        return True
    try:
        cal = _extract_json_list(text)
        if not cal:
            return False
        ev = {}
        for e in cal:
            k = str(e["event_id"])
            if k in ev:
                return False
            ev[k] = e
        if len(ev) != len(exp):
            return False
        for e in cal:
            if _conflict(cal, e):
                return False
        for k in exp:
            if not _constraint_ok(ev[k], exp[k]):
                return False
    except Exception:
        return False
    return True


NEMO_IDS = ("freeform:regex", "freeform:inline_prose", "citation:string_match", "calendar:state",
            "structured_output:json", "structured_output:yaml", "structured_output:xml",
            "structured_output:toml", "structured_output:csv")


def check(cid: str, kw: dict, text: str) -> bool:
    if cid in ("freeform:regex", "freeform:inline_prose"):
        return check_regex(kw, text)
    if cid == "citation:string_match":
        return check_string_match(kw, text)
    if cid.startswith("structured_output:"):
        return check_structured(cid.split(":", 1)[1], kw, text)
    if cid == "calendar:state":
        return check_calendar(kw, text)
    raise ValueError(f"unknown constraint id {cid!r}")
