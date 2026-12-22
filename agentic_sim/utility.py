"""Stateless utility tool domains for the SFT contrast episodes (own APIs, none of the names is a BFCL multi-turn function name):
calc (arithmetic / percent / gcd / circle / sorting), units (unit conversion with enum unit codes), textkit (letters / reverse / sort words /
weekday offset). Parameter names vary with the episode variant, so the model has to read the signature. canon() = {} (no state).

Every domain exposes args(key, **canonical) -> {exposed parameter name: value} so the question generators (episode_sft.gen_q) can build a
call without knowing the variant's surface.
"""
import math
from .core import Domain, Tool, ToolError, P

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
UNIT_CODES = {"kilometers": "km", "miles": "mi", "kilograms": "kg", "pounds": "lb", "liters": "L", "US gallons": "gal", "inches": "in",
              "centimeters": "cm", "meters": "m", "feet": "ft", "hours": "h", "minutes": "min", "Celsius": "C", "Fahrenheit": "F"}
TO_BASE = {"km": ("len", 1000.0), "mi": ("len", 1609.344), "m": ("len", 1.0), "ft": ("len", 0.3048), "in": ("len", 0.0254), "cm": ("len", 0.01),
           "kg": ("mass", 1.0), "lb": ("mass", 0.45359237), "L": ("vol", 1.0), "gal": ("vol", 3.785411784), "h": ("time", 3600.0), "min": ("time", 60.0)}


def _r(x): return round(float(x), 4)


class UtilDomain(Domain):
    def build(self, rng): self.state = {}

    def canon(self): return {}

    def _names(self, **opts):
        """canonical param -> exposed name (one choice per variant)."""
        self.pn = getattr(self, "pn", {})
        for k, o in opts.items(): self.pn[k] = self.pick(o)

    def args(self, key, **canon): return {self.pn.get(k, k): v for k, v in canon.items()}


class Calc(UtilDomain):
    NAME = "calc"

    def make_tools(self, vr):
        self.pn = {}
        x, y = self.pick([("x", "y"), ("a", "b"), ("left", "right"), ("first", "second"), ("num1", "num2")])
        self.pn.update(x=x, y=y)
        self._names(op=["op", "operation", "operator"], percent=["percent", "pct", "rate"], value=["value", "amount", "base"],
                    n1=["n1", "a", "first"], n2=["n2", "b", "second"], radius=["radius", "r"], quantity=["quantity", "measure", "what"],
                    values=["values", "numbers", "items"], descending=["descending", "reverse", "desc"])
        if self.pn["n1"] == self.pn["n2"]: self.pn["n2"] = "n2"
        p = self.pn
        return [
            Tool("arith", self.pick(["compute", "arithmetic", "calc_op", "evaluate_op", "basic_math"]), "Apply one arithmetic operation to two numbers.",
                 [P(p["op"], "string", "operation to apply", enum=["add", "subtract", "multiply", "divide"]), P(x, "number", "first operand"),
                  P(y, "number", "second operand")], self._arith, False),
            Tool("pct", self.pick(["percent_of", "pct_of", "percentage_value", "portion_of"]), "Compute a percentage of a value.",
                 [P(p["percent"], "number", "the percentage, e.g. 15 for 15%"), P(p["value"], "number", "the value to take the percentage of")], self._pct, False),
            Tool("gcd", self.pick(["greatest_common_divisor", "gcd_of", "common_divisor", "highest_divisor"]), "Greatest common divisor of two whole numbers.",
                 [P(p["n1"], "integer", "first whole number"), P(p["n2"], "integer", "second whole number")], self._gcd, False),
            Tool("circle", self.pick(["circle_metrics", "circle_measure", "circle_calc", "disc_geometry"]), "Area or circumference of a circle from its radius.",
                 [P(p["radius"], "number", "radius of the circle"), P(p["quantity"], "string", "which quantity to return", enum=["area", "circumference"])],
                 self._circle, False),
            Tool("sort", self.pick(["sort_values", "order_numbers", "sort_list", "rank_numbers"]), "Sort a list of numbers.",
                 [P(p["values"], "array", "numbers to sort", items={"type": "number"}), P(p["descending"], "boolean", "largest first when true", required=False)],
                 self._sort, False)]

    def _arith(self, **a):
        op, x, y = a[self.pn["op"]], a[self.pn["x"]], a[self.pn["y"]]
        if op == "divide" and y == 0: raise ToolError("division by zero")
        return {"result": _r({"add": x + y, "subtract": x - y, "multiply": x * y, "divide": x / y if y else 0}[op])}

    def _pct(self, **a): return {"result": _r(a[self.pn["percent"]] * a[self.pn["value"]] / 100)}

    def _gcd(self, **a): return {"result": math.gcd(int(a[self.pn["n1"]]), int(a[self.pn["n2"]]))}

    def _circle(self, **a):
        r, q = a[self.pn["radius"]], a[self.pn["quantity"]]
        if r < 0: raise ToolError("radius must be >= 0")
        return {"quantity": q, "result": _r(math.pi * r * r if q == "area" else 2 * math.pi * r)}

    def _sort(self, **a):
        v = a[self.pn["values"]]
        if not all(isinstance(z, (int, float)) and not isinstance(z, bool) for z in v): raise ToolError("values must all be numbers")
        return {"sorted": sorted(v, reverse=bool(a.get(self.pn["descending"], False)))}


class Units(UtilDomain):
    NAME = "units"

    def make_tools(self, vr):
        self.pn = {}
        self._names(value=["value", "amount", "quantity"], src=["from_unit", "source_unit", "unit_in"], dst=["to_unit", "target_unit", "unit_out"])
        codes = sorted(set(UNIT_CODES.values()))
        p = self.pn
        return [Tool("convert", self.pick(["convert_units", "unit_convert", "measure_convert", "convert_measure"]),
                     "Convert a value between units (length, mass, volume, time, temperature). Units are given as codes.",
                     [P(p["value"], "number", "the value to convert"), P(p["src"], "string", "unit code of the value", enum=codes),
                      P(p["dst"], "string", "unit code to convert to", enum=codes)], self._convert, False)]

    def _convert(self, **a):
        v, s, d = a[self.pn["value"]], a[self.pn["src"]], a[self.pn["dst"]]
        if s in ("C", "F") or d in ("C", "F"):
            if {s, d} != {"C", "F"}: raise ToolError(f"cannot convert {s} to {d}")
            return {"value": _r(v * 9 / 5 + 32 if s == "C" else (v - 32) * 5 / 9), "unit": d}
        (ks, fs), (kd, fd) = TO_BASE[s], TO_BASE[d]
        if ks != kd: raise ToolError(f"cannot convert {s} to {d}: different dimensions")
        return {"value": _r(v * fs / fd), "unit": d}


class TextKit(UtilDomain):
    NAME = "textkit"

    def make_tools(self, vr):
        self.pn = {}
        self._names(text=["text", "word", "string", "input"], words=["words", "items", "terms"], day=["day", "weekday", "start_day"],
                    days=["days", "offset", "n_days"])
        p = self.pn
        return [Tool("letters", self.pick(["count_letters", "char_count", "letters_in", "letter_total"]), "Count the letters in a text.",
                     [P(p["text"], "string", "the text")], lambda **a: {"letters": sum(ch.isalpha() for ch in a[p["text"]])}, False),
                Tool("reverse", self.pick(["reverse_text", "flip_text", "mirror_text", "backwards"]), "Reverse a text character by character.",
                     [P(p["text"], "string", "the text")], lambda **a: {"reversed": a[p["text"]][::-1]}, False),
                Tool("sortw", self.pick(["alphabetize", "sort_words", "order_words", "abc_sort"]), "Sort words alphabetically.",
                     [P(p["words"], "array", "the words", items={"type": "string"})], lambda **a: {"sorted": sorted(a[p["words"]])}, False),
                Tool("weekday", self.pick(["day_after", "weekday_offset", "shift_weekday", "weekday_plus"]), "The weekday a number of days after a given weekday.",
                     [P(p["day"], "string", "starting weekday", enum=DAYS), P(p["days"], "integer", "number of days later")],
                     lambda **a: {"day": DAYS[(DAYS.index(a[p["day"]]) + int(a[p["days"]])) % 7]}, False)]


UTIL_DOMAINS = [Calc, Units, TextKit]
