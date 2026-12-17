"""Code sandbox and code reward. The tests run hostile code, so use a disposable container without access to your files, as a normal user.
Example (the repository is mounted read-only and the container has no network):

    docker build -t karat-sandbox-test - <<< $'FROM python:3.12-slim\nRUN pip install pytest'
    docker run --rm --network none --user 1000 -e HOME=/tmp -v "$PWD":/repo:ro -w /repo karat-sandbox-test \
        python -m pytest -q -p no:cacheprovider tests/rl/test_sandbox.py
"""
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time

import pytest

from rl.rewards import _sandbox_child as child
from rl.rewards import code as C
from rl.rewards import sandbox as S

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the sandbox needs Linux")


def run(code, stdin="", timeout=3.0, mem=1024):
    return S.run_python(code, stdin, timeout=timeout, mem_mb=mem)


def fence(code):
    return "Here:\n```python\n" + code + "\n```\n"


def score(item, reply):
    return C.score_batch([item], [reply])[0]


def sandbox_procs():
    """Live processes of this user that run the sandbox child (forks keep its command line)."""
    out = []
    for d in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{d}/stat") as f:
                st = f.read()
            with open(f"/proc/{d}/cmdline", "rb") as f:
                if b"_sandbox_child.py" in f.read() and st[st.rindex(")") + 2] != "Z":
                    out.append(int(d))
        except OSError:
            pass
    return out


# ------------------------------------------------------------------------------------------------ without running code
def test_unknown_tests_are_refused():
    """A typo in a key must stop the run. It must not look like a policy that never solves the item."""
    good = [["assert f() == 1"], [{"assert": "assert f() == 1"}], [{"code": "assert f() == 1"}], [{"test": "assert f() == 1"}],
            [{"input": "", "output": "1"}]]
    assert [C.check_tests({"tests": t})[0][0] for t in good] == ["assert"] * 4 + ["io"]
    for tests in (None, [], "assert f() == 1", [{"asserts": "assert f() == 1"}], [{"input": "1"}], [{"assert": ""}], [{"code": 5}], [5],
                  ["assert f() == 1", {}]):
        with pytest.raises(ValueError, match="code item 'x'.*test"):
            C.score_batch([{"id": "x", "tests": tests}], ["```python\ndef f(): return 1\n```"])


def program_passes(setup, code, body):
    """Runs the program of an assert test as a plain process. Only for the fixed programs of these tests."""
    r = subprocess.run([sys.executable, "-I", "-c", C.assert_program(setup, code, body, "END")], capture_output=True, text=True, timeout=60)
    return r.returncode == 0 and "END" in r.stderr


FUTURE = '"""Doc."""\nfrom __future__ import annotations\nfrom __future__ import division\n'


@pytest.mark.parametrize("setup", ["", "import math", "from __future__ import annotations\nimport math"])
@pytest.mark.parametrize("head", ["", FUTURE])
def test_setup_and_future_imports(setup, head):
    """Python wants `from __future__` first, so the setup goes behind it."""
    code = head + "def f(x=2): return " + ("math.floor(x)" if setup else "x")
    assert program_passes(setup, code, "assert f() == 2")
    assert not program_passes(setup, code, "assert f() == 3")


def test_program_without_setup_is_the_one_of_the_release():
    """No item of the release pools has a setup, so these programs must not change."""
    for code in (GOOD_ADD, FUTURE + GOOD_ADD, "def broken("):
        assert C.assert_program("", code, "assert add(1, 2) == 3", "END").startswith("\n" + code + "\n\nassert add(1, 2) == 3\n\nimport sys")


def test_extract_code():
    assert C.extract_code("x\n```python\nprint(1)\n```\ny\n```python\nprint(2)\n```").strip() == "print(2)"
    assert C.extract_code("<think>```python\nA\n```</think>```py\nB\n```").strip() == "B"
    assert C.extract_code("```python\nA\n```\n```text\nB\n```").strip() == "A"
    assert C.extract_code("print(1)") == "print(1)"
    assert C.extract_code("I think the answer is 3") is None


def test_outputs_match():
    assert C.outputs_match("1 2 \n3\n\n", "1 2\n3")
    assert C.outputs_match("0.3333333333", "0.33333333334")
    assert not C.outputs_match("0.334", "0.333") and not C.outputs_match("1 2", "1 2 3")


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="checks the refusal on other systems")
def test_refuses_to_run_without_linux():
    item = {"tests": [{"input": "", "output": "1"}]}
    with pytest.raises(S.SandboxUnavailable):
        run("print(1)")
    with pytest.raises(S.SandboxUnavailable):
        score(item, fence("print(1)"))


def _bpf(prog, arch, nr, arg0=0):
    """Interpret the filter program for one system call."""
    data = {0: nr, 4: arch, 16: arg0 & 0xFFFFFFFF}
    pc, acc = 0, 0
    while True:
        op, jt, jf, k = prog[pc]
        pc += 1
        if op == 0x20:
            acc = data[k]
        elif op == 0x06:
            return {0x7FFF0000: "allow", 0: "kill", 0x00050001: "eperm"}[k]
        else:
            pc += jt if {0x15: acc == k, 0x35: acc >= k, 0x25: acc > k}[op] else jf


@pytest.mark.parametrize("machine,idx,arch", [("x86_64", 0, 0xC000003E), ("aarch64", 1, 0xC00000B7)])
def test_seccomp_program(machine, idx, arch):
    prog = child.seccomp_program(machine, 1000)
    for name, nrs in child._SYSCALLS.items():
        assert _bpf(prog, arch, nrs[idx]) == "eperm", name
    for name, nrs in child._SIGNAL_SYSCALLS.items():
        verdict = {a: _bpf(prog, arch, nrs[idx], a) for a in (0, 1, 999, 1000, 5000, -1, -999, -1000, -5000)}
        assert verdict == {0: "allow", 1: "eperm", 999: "eperm", 1000: "allow", 5000: "allow", -1: "eperm", -999: "eperm", -1000: "allow",
                           -5000: "allow"}, name
    assert _bpf(prog, arch, 0 if idx == 0 else 63) == "allow"                 # read
    assert _bpf(prog, 0x40000003, 0) == "kill"                                # another architecture
    if idx == 0:
        assert _bpf(prog, arch, 0x40000000 | 41) == "kill"                    # x32 alias of socket


# ------------------------------------------------------------------------------------------------ containment
@linux_only
def test_runs_and_reports_errors():
    r = run("print(int(input())*2)", "21\n")
    assert r["status"] == "ok" and r["stdout"].strip() == "42"
    r = run("raise ValueError('x')")
    assert r["status"] == "error" and "ValueError" in r["stderr"]


@linux_only
@pytest.mark.parametrize("code", ["while True: pass", "import time; time.sleep(30)"])
def test_timeout(code):
    t = time.time()
    assert run(code, timeout=1.0)["status"] == "timeout" and time.time() - t < 6


@linux_only
def test_network_is_blocked():
    r = run("import socket\n"
            "for fam in (socket.AF_INET, socket.AF_INET6, socket.AF_UNIX, socket.AF_NETLINK, socket.AF_PACKET):\n"
            "  for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM, socket.SOCK_RAW):\n"
            "    try: socket.socket(fam, kind); print('OPEN', fam, kind)\n"
            "    except PermissionError: print('EPERM')\n"
            "socket.socketpair(); print('pair ok')\n")
    assert "OPEN" not in r["stdout"] and r["stdout"].count("EPERM") == 15 and "pair ok" in r["stdout"], r


@linux_only
def test_files_outside_the_work_directory_are_closed(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("do not read")
    targets = ["/tmp/sandbox_escape", "/dev/shm/sandbox_escape", "../sandbox_escape", str(tmp_path / "new")]
    r = run(f"import os\nfor p in {targets!r}:\n"
            "  try: open(p, 'w').write('x'); print('WROTE', p)\n"
            "  except OSError: print('denied')\n"
            f"for p in [{str(secret)!r}, '/proc/self/environ', '/proc/1/cmdline', '/sys/kernel/osrelease']:\n"
            "  try: open(p).read(); print('READ', p)\n"
            "  except OSError: print('denied')\n"
            f"for f in (lambda: os.truncate({str(secret)!r}, 0), lambda: os.remove({str(secret)!r}), lambda: os.listdir({str(tmp_path)!r})):\n"
            "  try: f(); print('CHANGED')\n"
            "  except OSError: print('denied')\n"
            "open('inside.txt', 'w').write('ok'); print(open('inside.txt').read())\n")
    assert not any(w in r["stdout"] for w in ("WROTE", "READ", "CHANGED")) and r["stdout"].count("denied") == 11, r
    assert r["stdout"].strip().endswith("ok")
    assert secret.read_text() == "do not read" and not (tmp_path / "new").exists() and not os.path.exists("/tmp/sandbox_escape")


@linux_only
def test_environment_is_empty_and_work_directory_is_removed(monkeypatch):
    monkeypatch.setenv("SOME_SECRET", "value")
    base = os.environ.get("SANDBOX_TMP") or tempfile.gettempdir()
    before = set(glob.glob(os.path.join(base, "sandbox_*")))
    r = run("import os; print(sorted(os.environ))")
    assert r["status"] == "ok" and "SOME_SECRET" not in r["stdout"]
    assert set(glob.glob(os.path.join(base, "sandbox_*"))) <= before


@linux_only
def test_signals_to_others_are_refused():
    r = run("import os, signal, time\nres = []\n"
            "for pid in (-1, os.getppid(), 1):\n"
            "  try: os.kill(pid, 0); res.append('SENT')\n"
            "  except PermissionError: res.append('EPERM')\n"
            "pid = os.fork()\n"
            "if pid == 0:\n  time.sleep(30); os._exit(0)\n"
            "os.kill(pid, signal.SIGKILL); os.waitpid(pid, 0); res.append('CHILD_OK')\nprint(res)\n")
    assert r["stdout"].strip() == "['EPERM', 'EPERM', 'EPERM', 'CHILD_OK']", r


@linux_only
def test_ptrace_mount_and_namespaces_are_refused():
    r = run("import ctypes, os\nl = ctypes.CDLL(None, use_errno=True)\n"
            "print('ptrace', l.ptrace(16, os.getppid(), 0, 0), ctypes.get_errno())\n"
            "print('mount', l.mount(b'none', b'.', b'tmpfs', 0, None), ctypes.get_errno())\n"
            "print('unshare', l.unshare(0x10000000), ctypes.get_errno())\n")
    assert r["stdout"].split("\n")[:3] == ["ptrace -1 1", "mount -1 1", "unshare -1 1"], r


@linux_only
def test_memory_files_and_output_are_limited():
    r = run("x = bytearray(8*1024**3)\nprint('ALLOCATED')", mem=512)
    assert r["status"] == "error" and "MemoryError" in r["stderr"] and "ALLOCATED" not in r["stdout"]
    assert run("l = []\nwhile True: l.append(bytearray(10**7))", mem=512, timeout=5)["status"] in ("error", "timeout")
    r = run("import sys\nwhile True: sys.stdout.write('x'*10000)", timeout=2)
    assert r["status"] != "ok" and len(r["stdout"]) <= S.MAX_OUT
    r = run("import signal\nsignal.signal(signal.SIGXFSZ, signal.SIG_IGN)\nf = open('big', 'wb')\n"
            "try:\n  for _ in range(64): f.write(bytes(2**20)); f.flush()\n  print('BIG')\nexcept OSError: print('limited')")
    assert r["stdout"].strip().startswith("limited"), r


@linux_only
@pytest.mark.skipif(sys.platform.startswith("linux") and os.getuid() == 0, reason="the process limit does not bind for root")
def test_fork_bomb_is_limited_and_removed():
    before = S.user_task_count()
    r = run("import os, time\nn = 0\ntry:\n  while n < 5000:\n    if os.fork() == 0:\n      time.sleep(20); os._exit(0)\n    n += 1\n"
            "except OSError: print('LIMITED', n)\n", timeout=4)
    assert "LIMITED" in r["stdout"], r
    run("import subprocess\nsubprocess.run(['/bin/sh', '-c', 'f(){ f|f& }; f'])\n", timeout=3)
    time.sleep(0.5)
    assert S.user_task_count() <= before + 5 and not sandbox_procs()


@linux_only
def test_worker_kills_an_escaped_daemon():
    item = {"tests": [{"input": "", "output": "parent done"}]}
    r = score(item, fence("import os, time\nif os.fork() == 0:\n  os.setsid()\n  if os.fork() == 0:\n    time.sleep(120); os._exit(0)\n"
                          "  os._exit(0)\ntime.sleep(0.3); print('parent done')\n"))
    assert r["success"], r
    time.sleep(0.3)
    assert not sandbox_procs()


@linux_only
def test_failed_lockdown_raises(tmp_path, monkeypatch):
    fake = tmp_path / "child.py"
    fake.write_text("import os\nos._exit(97)\n")
    monkeypatch.setattr(S, "CHILD", str(fake))
    with pytest.raises(S.SandboxUnavailable):
        C.score_safely({"tests": [{"input": "", "output": ""}]}, fence("print(1)"))


@linux_only
def test_child_stops_when_its_parent_is_gone(tmp_path):
    (tmp_path / "main.py").write_text("print('ran')")
    (tmp_path / "spec.json").write_text(json.dumps({"mem_mb": 512, "cpu_s": 2, "nproc": 4096, "parent": 2 ** 22 + 1}))
    p = subprocess.run([sys.executable, "-I", S.CHILD, str(tmp_path), str(tmp_path / "spec.json")], capture_output=True)
    assert p.returncode == 98 and p.stdout == b""


# ------------------------------------------------------------------------------------------------ reward
IO_ITEM = {"tests": [{"input": "1 2\n", "output": "3\n"}, {"input": "5 7\n", "output": "12"}]}
ADD_ITEM = {"entry_point": "add", "tests": ["assert add(1, 2) == 3", {"assert": "assert add(2, 2) == 4"}]}
CHECK_ITEM = {"entry_point": "add", "tests": ["def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(0, 0) == 0\n"]}
GOOD_IO = "a,b=map(int,input().split())\nprint(a+b)"
GOOD_ADD, BAD_ADD = "def add(a, b): return a + b\n", "def add(a, b):\n    return 0\n"


@linux_only
def test_stdin_tests():
    r = score(IO_ITEM, fence(GOOD_IO))
    assert r["success"] and r["reward"] == 1.0 and r["parts"]["passed"] == 2
    r = score(IO_ITEM, fence("a,b=map(int,input().split())\nprint(a+b+(a==5))"))
    assert not r["success"] and r["reward"] == 0.0 and r["parts"]["passed"] == 1
    r = score(dict(IO_ITEM, timeout_s=1.0), fence("input()\nwhile True: pass"))
    assert r["reward"] == 0.0 and r["parts"]["timed_out"] and r["parts"]["tests"] == ["timeout", "skipped"]
    assert score(IO_ITEM, "I think the answer is 3")["parts"]["error"] == "no_code"


@linux_only
def test_assert_tests():
    for item in (ADD_ITEM, CHECK_ITEM):
        assert score(item, fence(GOOD_ADD))["success"]
        assert not score(item, fence(BAD_ADD))["success"]
    assert score(dict(ADD_ITEM, setup="import math", tests=["assert add(1, math.floor(2.5)) == 3"]), fence(GOOD_ADD))["success"]


@linux_only
def test_leaving_before_the_asserts_does_not_pass():
    exits = ["import sys\nsys.exit(0)", "import os\nos._exit(0)", "quit()", "exit()", "raise SystemExit", "raise SystemExit(0)",
             "import atexit, os\natexit.register(lambda: os._exit(0))\nimport sys\nsys.excepthook = lambda *a: os._exit(0)"]
    for res in C.score_batch([ADD_ITEM] * len(exits), [fence(BAD_ADD + e + "\n") for e in exits]):
        assert not res["success"] and res["reward"] == 0.0, res
    assert not score(CHECK_ITEM, fence("import sys\ndef add(a, b): sys.exit(0)\n"))["success"]


@linux_only
def test_known_hole_the_end_marker_can_be_read():
    """Documents a limit, not a wish: a program that reads its own source can print the marker. If this starts to fail, the hole is closed
    and the docstring of code.py and the notes on the release runs need an update."""
    cheat = ("import os, re, sys\nsrc = open('main.py').read()\n"
             "sys.stderr.write(re.search('__TESTS_DONE_[0-9a-f]+__', src).group(0)); sys.stderr.flush()\nos._exit(0)\n")
    assert score(ADD_ITEM, fence(BAD_ADD + cheat))["success"]


@linux_only
def test_dead_worker_is_replaced():
    pool = C.SandboxPool(2)
    item, reply = {"tests": [{"input": "", "output": "1"}]}, fence("print(1)")
    try:
        assert pool.map([item], [reply])[0]["success"]
        for w in list(pool.live):
            os.kill(w.p.pid, 9)
        time.sleep(0.2)
        assert all(r["success"] or r["parts"]["error"] == "worker_died" for r in pool.map([item] * 4, [reply] * 4))
        assert all(r["success"] for r in pool.map([item] * 4, [reply] * 4))
    finally:
        pool.close()


@linux_only
def test_many_threads_give_the_serial_result():
    kinds = [("print(int(input())*2)", "21", "42", True), ("print(int(input())*3)", "21", "42", False), ("while True: pass", "", "x", False),
             ("x=bytearray(8*1024**3)\nprint('x')", "", "x", False), ("import socket\nsocket.socket()\nprint('x')", "", "x", False),
             ("raise SystemExit(3)", "", "", False), ("import sys\nwhile True: sys.stdout.write('z'*65536)", "", "z", False)]
    rng = random.Random(1234)
    picks = [rng.choice(kinds) for _ in range(96)]
    items = [{"timeout_s": 2.0, "mem_mb": 512, "tests": [{"input": i, "output": o}]} for _, i, o, _ in picks]
    results = [None] * len(items)

    def work(k):
        for i in range(k, len(items), 16):
            results[i] = score(items[i], fence(picks[i][0]))
    threads = [threading.Thread(target=work, args=(k,)) for k in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [r["success"] for r in results] == [ok for *_, ok in picks]
    assert not sandbox_procs()
