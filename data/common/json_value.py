#!/usr/bin/env python3
"""Print one value of a JSON file, for the shell scripts.  usage: json_value.py <file> <key> ...      a list is printed with spaces between its items"""
import json
import sys

value = json.load(open(sys.argv[1]))
for key in sys.argv[2:]: value = value[int(key) if isinstance(value, list) else key]
print(*value if isinstance(value, list) else [value])
