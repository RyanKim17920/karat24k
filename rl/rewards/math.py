"""Math reward: 1 if the last \\boxed{} (or \\fbox{}) of the reply is equivalent to item["answer"], else 0.

Text outside a box never counts, because a fallback to "the answer is" or to the last number can be exploited.
equivalent(pred, gold) tries, in order: equality after string normalisation, element-wise comparison of tuples, intervals and lists,
numeric comparison with a tolerance, sympy.simplify(a - b) == 0, and math-verify. The last two run under a timeout.

The replies are untrusted, and sympy's parse_expr runs Python's eval. So _to_sympy passes it only numbers, operators, symbols and the functions
in _FUNCTIONS, with a namespace that holds nothing else and no builtins. math-verify reads LaTeX with a grammar, and its own parse_expr
call only gets digits and operators. A timeout cannot stop one long integer operation, so too_big refuses huge powers for both.
"""
from __future__ import annotations

import builtins
import functools
import keyword
import math as _math
import re
import signal
import threading
import time

SYMPY_TIMEOUT_S = 3
MATH_VERIFY_TIMEOUT_S = 6
TOTAL_TIMEOUT_S = 120      # for one call of equivalent with a list of answers, checked between elements
MAX_BITS = 1_000_000       # largest number that an answer may ask for
MAX_EXPAND = 20_000        # largest power of a sum with symbols, because an expansion can fill the memory before the timeout
MAX_DEPTH = 60             # nesting of brackets and exponents


# ----------------------------------------------------------------------------- timeout helper
class _Timeout(BaseException):
    """A BaseException on purpose: sympy and math-verify catch `Exception` internally, which would swallow the timeout and hang."""


def run_with_timeout(fn, secs, default=None):
    """fn(), or `default` when it raises or takes longer than `secs`. Uses SIGALRM, so in other threads than the main one there is no
    time limit."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        try:
            return fn()
        except Exception:
            return default

    live = [True]

    def _h(sig, frm):
        if live[0]:                     # not after fn has returned
            raise _Timeout()

    old = signal.signal(signal.SIGALRM, _h)
    signal.setitimer(signal.ITIMER_REAL, secs, 0.5)   # fires again every 0.5 s, in case fn swallows the first one
    try:
        r = fn()
        live[0] = False
        return r
    except BaseException as e:  # noqa: BLE001
        live[0] = False
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return default
    finally:
        live[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# ----------------------------------------------------------------------------- extraction
def _brace_arg(t: str, start: int):
    """t[start] == '{' -> (content, end_index_after_close) or (None, start)."""
    d = 0
    for k in range(start, len(t)):
        c = t[k]
        if c == "{":
            d += 1
        elif c == "}":
            d -= 1
            if d == 0:
                return t[start + 1:k], k + 1
    return None, start


def last_boxed(t: str):
    best = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", t):
        content, _ = _brace_arg(t, m.end() - 1)
        if content is not None:
            best = content
    return best


# ----------------------------------------------------------------------------- normalization
_UNIT_WORDS = (
    r"degrees?|deg|units?|square units|sq\.? ?units?|cm|mm|km|meters?|metres?|m|kg|g|grams?|lbs?|pounds?|miles?|feet|foot|ft|"
    r"inches|inch|in|seconds?|secs?|s|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|dollars?|cents?|"
    r"mph|km/h|m/s|liters?|litres?|ml|gallons?|people|students|items?|ways|cm\^2|cm\^3|m\^2|m\^3"
)


def _strip_text_cmds(s: str) -> str:
    """\\text{...}, \\mathrm{...} and similar commands become their content."""
    return re.sub(r"\\(text|textbf|textit|mathrm|mathbf|mbox|operatorname|mathit|rm)\s*\{([^{}]*)\}", r" \2 ", s)


def normalize(s: str) -> str:
    """Aggressive-but-safe LaTeX/plain normalization to a comparable string."""
    if s is None:
        return ""
    s = str(s).strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = s.replace("\n", " ").replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", " ")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\displaystyle", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\dots", "...").replace("\\ldots", "...").replace("\\cdots", "...")
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u00d7", "\\times").replace("\u00b7", "\\cdot").replace("\u03c0", "\\pi")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\circ", "").replace("\u00b0", "")
    s = s.replace("\\%", "%").replace("\\$", "").replace("$", "")
    s = s.replace("\\infty", "inf").replace("\\mathbb{R}", "R")
    # "x = 5" / "a_n = 3" -> rhs (only for a single simple lhs symbol)
    m = re.match(r"^\s*[a-zA-Z](?:_\{?\w+\}?)?\s*=\s*(.+)$", s)
    if m and "=" not in m.group(1) and not re.search(r"[<>]", s):
        s = m.group(1)
    # text commands become plain text, then a unit after a number is dropped
    s = _strip_text_cmds(s)
    if re.match(r"^[-+\d.,/\\{}a-z ^()]*\d", s.strip(), re.I):
        s = re.sub(r"\s+(" + _UNIT_WORDS + r")\b\.?\s*$", "", s.strip(), flags=re.I)
    s = re.sub(r"(?<=\d)\s*(?:\\?%)\s*$", "", s)  # percent sign dropped (value compared as given)
    # thousands separators: 1,234 or 1{,}234 -> 1234 (only when pattern is digits,3digits)
    s = s.replace("{,}", ",")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s.strip()):
        s = s.replace(",", "")
    # \frac12 -> \frac{1}{2}; \sqrt3 -> \sqrt{3}
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*(\d)\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\sqrt\s*(\d+)", r"\\sqrt{\1}", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(".").strip()
    s = re.sub(r"^\.(\d)", r"0.\1", s)
    s = re.sub(r"(\d+)\.0+$", r"\1", s)  # 5.0 -> 5
    return s


def _squash(s: str) -> str:
    return re.sub(r"[\s{}]", "", s).lower()


# ----------------------------------------------------------------------------- latex -> python expr
def _latex_to_py(s: str):
    """Convert a normalized LaTeX scalar expression to a sympy-parsable string, or None if that is not possible."""
    t = s
    if re.search(r"\\(text|begin|mathbb|cup|cap|in|le|ge|lt|gt|neq|ne|pm|mp|approx)\b", t):
        return None
    for _ in range(10):  # repeated: nested fracs/sqrt
        new = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", t)
        new = re.sub(r"\\sqrt\s*\[([^{}\]]*)\]\s*\{([^{}]*)\}", r"((\2)**(1/(\1)))", new)
        new = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", new)
        new = re.sub(r"\^\s*\{([^{}]*)\}", r"**(\1)", new)
        new = re.sub(r"_\s*\{([^{}]*)\}", r"_\1", new)
        if new == t:
            break
        t = new
    t = re.sub(r"\^\s*(-?\w)", r"**(\1)", t)
    t = t.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/").replace("\\pi", "pi")
    t = re.sub(r"\\(sin|cos|tan|log|ln|exp|arcsin|arccos|arctan|sec|csc|cot)\b", r"\1", t)
    t = t.replace("\\", " ").replace("{", "(").replace("}", ")")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = t.replace("inf", "oo")
    if re.search(r"[^\w\s+\-*/().,=<>!^|]", t):
        return None
    return t.strip()


# Multi-letter names that sympy or Python define and that are not listed here make an answer unparsable.
_CONSTANTS = ("pi", "oo", "E", "I")
_FUNCTIONS = tuple("""
    sqrt cbrt root exp log ln sin cos tan cot sec csc asin acos atan atan2 acot asec acsc sinh cosh tanh coth sech csch asinh acosh atanh acoth
    Abs sign floor ceiling frac Max Min gcd lcm factorial binomial gamma beta zeta erf erfc Si Ci Ei Li""".split())
_TOKEN = re.compile(r"\s*(?:(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|(?P<name>[^\W\d]\w*)|[-+*/^(),!])")


@functools.lru_cache(maxsize=1)
def _namespace():
    """All names that the generated code can use. Integer to factorial2 are what the sympy transformations write."""
    import sympy

    names = {n: getattr(sympy, n) for n in ("Integer", "Float", "Number", "Rational", "Symbol", "Function", "factorial2", *_CONSTANTS, *_FUNCTIONS)}
    return names | {"abs": sympy.Abs, "max": sympy.Max, "min": sympy.Min, "__builtins__": {}}


def _name_ok(name: str) -> bool:
    """A listed name, or one that is only a symbol (or a product of one-letter symbols, as sympy splits words)."""
    import sympy

    if name in _CONSTANTS or name in _FUNCTIONS or name in ("abs", "max", "min"):
        return True
    if "__" in name or keyword.iskeyword(name) or hasattr(builtins, name) or hasattr(sympy, name):
        return False
    if "_" in name or name.lower() in ("sigma", "omega", "omicron", "upsilon"):   # not split into letters
        return True
    return not set(name) & set("NOQS")                # these four letters are sympy objects, not symbols


def _allowed(py: str) -> bool:
    """Only numbers, brackets, + - * / ^ ! , and allowed names. Attributes, strings, indexing, comparisons and lambda all fail here."""
    i = 0
    while i < len(py):
        m = _TOKEN.match(py, i)
        if not m or (m["name"] and not _name_ok(m["name"])):
            return False
        i = m.end()
    return True


_SIZE_TOKEN = re.compile(r"(?P<number>\d+\.?\d*|\.\d+)(?:[eE](?P<exp>[-+]?\d+))?|\\?(?P<name>[^\W\d]+)|(?P<op>\*\*|!!|[-+^!(){}\[\],;=<>&])")
_GROWS = {"factorial", "gamma", "Gamma", "binomial", "binom", "dbinom", "tbinom", "exp", "sinh", "cosh"}


def too_big(s: str) -> bool:
    """Could evaluating s (LaTeX or Python syntax) need a number above MAX_BITS bits, or is it nested deeper than MAX_DEPTH?

    Computes an upper bound of log2 of the value. Symbols count as 1, a sum as its largest term times the number of terms, and everything
    else next to each other as a product.
    """
    tokens = [m for m in _SIZE_TOKEN.finditer(s)]
    pos = 0

    def op():
        return tokens[pos]["op"] if pos < len(tokens) else None

    def power(base, exponent):        # log2 of (2**base) ** (2**exponent)
        if base == 0:                 # a symbol, 0 or 1
            return 0.0
        if exponent > 64 or base * 2.0 ** exponent > MAX_BITS:
            raise OverflowError
        return base * 2.0 ** exponent

    def atom(depth):
        nonlocal pos
        if depth > MAX_DEPTH:
            raise OverflowError
        t = tokens[pos]
        pos += 1
        if t["number"]:
            digits = t["number"].replace(".", "").lstrip("0")
            exp = abs(int(t["exp"][:12])) if t["exp"] else 0
            size = 3.33 * (len(t["number"]) + exp) if exp or len(digits) > 15 or "." in t["number"] else _math.log2(int(digits or 1))
            return power(size, 0)
        if t["name"]:
            if t["name"] in _GROWS and pos < len(tokens) and op() in ("(", "{"):
                n = atom(depth + 1)
                return power(n + 2, n)
            if t["name"] in ("log", "ln", "log_") and pos < len(tokens):
                n = atom(depth + 1)
                if t["name"] == "log_" and pos < len(tokens):   # that was the base
                    n = atom(depth + 1)
                return _math.log2(n + 1)
            return 0.1 if t["name"] in ("e", "E", "pi") else 0.0    # not an integer, so only a very large power is slow
        if t["op"] in ("(", "{", "["):
            n = total(depth + 1)
            pos += 1                  # the closing bracket
            return n
        return 0.0

    def factor(depth):
        nonlocal pos
        start = pos
        n = atom(depth)
        base = tokens[start:pos]
        if op() in ("!", "!!"):
            pos += 1
            n = power(n, n)
        if op() in ("^", "**"):
            pos += 1
            while op() in ("+", "-"):
                pos += 1
            if pos < len(tokens):
                exponent = factor(depth + 1)
                if exponent > _math.log2(MAX_EXPAND) and any(t["name"] for t in base) and any(t["op"] in ("+", "-") for t in base):
                    raise OverflowError
                n = power(n, exponent)
        return n

    def total(depth):
        nonlocal pos
        terms, new = [], True
        while pos < len(tokens) and op() not in (")", "}", "]"):
            if op() in ("+", "-", ",", ";", "=", "<", ">", "&"):
                pos += 1
                new = True
            else:
                if new:
                    terms.append(0.0)
                    new = False
                terms[-1] += factor(depth)
        return max(terms) + _math.log2(len(terms)) if terms else 0.0

    try:
        while pos < len(tokens):
            if total(0) > MAX_BITS:
                return True
            pos += 1                  # a closing bracket without an opening one
        return False
    except OverflowError:
        return True


def _to_sympy(s: str):
    py = _latex_to_py(s)
    if not py or len(py) > 300 or not _allowed(py) or too_big(py):
        return None
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor

    tr = standard_transformations + (implicit_multiplication_application, convert_xor)
    return parse_expr(py, transformations=tr, evaluate=True, local_dict={}, global_dict=dict(_namespace()))


def _to_float(s: str):
    """Plain numeric (int/decimal/fraction/percent/mixed) -> float or None (also None when not finite, e.g. a 400-digit literal)."""
    v = _to_float_raw(s)
    return v if v is None or _math.isfinite(v) else None


def _to_float_raw(s: str):
    try:
        return _parse_float(s)
    except (ValueError, OverflowError):       # an integer with over 4300 digits, or a quotient outside the float range
        return None


def _parse_float(s: str):
    t = normalize(s).replace(",", "").replace(" ", "")
    if re.fullmatch(r"[-+]?\d+(\.\d+)?", t):
        return float(t)
    m = re.fullmatch(r"([-+]?)(\d+)/(\d+)", t)
    if m and int(m.group(3)):
        return (-1 if m.group(1) == "-" else 1) * int(m.group(2)) / int(m.group(3))
    m = re.fullmatch(r"([-+]?)\\frac\{(\d+)\}\{(\d+)\}", t)
    if m and int(m.group(3)):
        return (-1 if m.group(1) == "-" else 1) * int(m.group(2)) / int(m.group(3))
    m = re.fullmatch(r"([-+]?)(\d+)\\frac\{(\d+)\}\{(\d+)\}", t)  # mixed number 2\frac{1}{2}
    if m and int(m.group(4)):
        v = int(m.group(2)) + int(m.group(3)) / int(m.group(4))
        return -v if m.group(1) == "-" else v
    return None


def _close(a: float, b: float, rel=1e-6, ab=1e-9) -> bool:
    if not (_math.isfinite(a) and _math.isfinite(b)):   # inf <= 1e-6 * inf would accept any value
        return a == b
    return abs(a - b) <= max(ab, rel * max(abs(a), abs(b)))


_INF_RE = re.compile(r"\\infty|\\infinity|∞|\binf(?:inity)?\b|\boo\b", re.I)


def _has_inf(s: str) -> bool:
    return bool(_INF_RE.search(str(s)))


# ----------------------------------------------------------------------------- structure
def _split_top(s: str, seps=","):
    out, d, cur = [], 0, []
    for c in s:
        if c in "([{":
            d += 1
        elif c in ")]}":
            d -= 1
        if c in seps and d == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    out.append("".join(cur))
    return [x.strip() for x in out]


def _strip_outer(s: str):
    """'(a,b]' -> ('(', ']', 'a,b') if bracketed as a whole."""
    s = s.strip()
    if len(s) >= 2 and s[0] in "([" and s[-1] in ")]":
        d = 0
        for i, c in enumerate(s):
            d += c in "([{"
            d -= c in ")]}"
            if d == 0 and i < len(s) - 1:
                return None
        return s[0], s[-1], s[1:-1]
    return None


def _scalar_equal(a: str, b: str) -> bool:
    if _squash(a) == _squash(b):
        return True
    fa, fb = _to_float(a), _to_float(b)
    if fa is not None and fb is not None:
        return _close(fa, fb)

    def run():
        ea, eb = _to_sympy(a), _to_sympy(b)
        if ea is None or eb is None:
            return None
        import sympy
        if isinstance(ea, (sympy.Eq, sympy.core.relational.Relational)) or isinstance(eb, (sympy.core.relational.Relational,)):
            return None
        d = sympy.simplify(ea - eb)
        if d == 0:
            return True
        try:
            ca, cb = complex(sympy.N(ea)), complex(sympy.N(eb))
            # An infinite answer would pass the relative tolerance against any finite gold. Non-finite values only match the identical
            # non-finite value (oo == oo, -oo == -oo), and nan and zoo never match.
            if not all(_math.isfinite(z) for z in (ca.real, ca.imag, cb.real, cb.imag)):
                return bool(ea == eb) and not (ea.has(sympy.nan) or ea.has(sympy.zoo))
            return abs(ca - cb) <= max(1e-9, 1e-6 * max(abs(ca), abs(cb)))
        except Exception:
            return False

    r = run_with_timeout(run, SYMPY_TIMEOUT_S, None)
    return bool(r)


def _decimal_places(s: str):
    m = re.fullmatch(r"[-+]?\d*\.(\d+)", s.strip())
    return len(m.group(1)) if m else None


def equivalent(pred: str, gold: str) -> bool:
    """Is pred mathematically equivalent to gold (both raw answer strings)?"""
    return _equivalent(pred, gold, time.monotonic() + TOTAL_TIMEOUT_S)


def _equivalent(pred: str, gold: str, deadline: float) -> bool:
    if pred is None or gold is None or time.monotonic() > deadline:
        return False
    p, g = normalize(pred), normalize(gold)
    if not p or not g:
        return False
    if _squash(p) == _squash(g):
        return True
    if _has_inf(pred) != _has_inf(gold):   # an infinite answer can only match a gold that has one
        return False
    # relations / non-numeric text answers: only exact (case-insens.) match handled above
    # structured: tuple / interval / list / set
    sp, sg = _strip_outer(p), _strip_outer(g)
    if sp and sg:
        if sp[0] != sg[0] or sp[1] != sg[1]:
            return False
        ap, ag = _split_top(sp[2]), _split_top(sg[2])
        return len(ap) == len(ag) and all(_equivalent(x, y, deadline) for x, y in zip(ap, ag))
    if "," in p or "," in g:
        ap, ag = _split_top(p.strip("{}")), _split_top(g.strip("{}"))
        if len(ap) > 1 or len(ag) > 1:
            if len(ap) != len(ag):
                return False
            if all(_equivalent(x, y, deadline) for x, y in zip(ap, ag)):
                return True
            # unordered lists of solutions ("1, 2" vs "2, 1") are accepted
            used = [False] * len(ag)
            for x in ap:
                for j, y in enumerate(ag):
                    if not used[j] and _equivalent(x, y, deadline):
                        used[j] = True
                        break
                else:
                    return False
            return True
    # strip a single enclosing paren pair on scalars
    if sp and not sg and "," not in sp[2]:
        p = sp[2]
    if sg and not sp and "," not in sg[2]:
        g = sg[2]
    if _scalar_equal(p, g):
        return True
    # gold given as a rounded decimal: accept pred rounded to the same places
    dg = _decimal_places(g)
    fp = _to_float(p)
    fg = _to_float(g)
    if (dg is not None and fp is not None and fg is not None and dg >= 2 and round(fp, dg) == round(fg, dg)
            and abs(fp - fg) <= 0.5 * 10 ** (-dg)):
        return _decimal_places(p) is None or _decimal_places(p) >= dg or _close(fp, fg)
    if too_big(str(pred)):
        return False
    # math-verify as a last resort. Imported here, so a missing package is an error and not a silent "wrong"
    import math_verify

    def run():
        # its own signal.alarm timeouts are off (None): they would cancel the timer above
        gp = math_verify.parse("$" + str(gold).strip().strip("$") + "$", parsing_timeout=None)
        pp = math_verify.parse("$" + str(pred).strip().strip("$") + "$", parsing_timeout=None)
        return bool(gp) and bool(pp) and math_verify.verify(gp, pp, timeout_seconds=None)

    return bool(run_with_timeout(run, MATH_VERIFY_TIMEOUT_S, False))


# ----------------------------------------------------------------------------- reward
def score(item: dict, response: str) -> dict:
    gold = item.get("answer")
    if gold is None:
        raise ValueError("math item needs 'answer'")
    boxed = last_boxed(response or "")
    answer = boxed.strip() if boxed is not None else None
    correct = answer is not None and equivalent(answer, str(gold))
    return {"reward": float(correct), "success": correct, "parts": {"extracted": answer}}
