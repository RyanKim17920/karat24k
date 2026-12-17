"""Runs untrusted Python in a locked-down child process. Linux on x86_64 or aarch64 only. Used by the RL code reward and by eval/.

    run_python(code, stdin="", timeout=4.0, mem_mb=3072) -> dict(status, rc, stdout, stderr, secs)
    SandboxUnavailable                                      raised when the lockdown cannot be applied

status is "ok" (exit code 0), "timeout" or "error". Every call starts a fresh `python -I _sandbox_child.py`, which locks itself down
(resource limits, Landlock, seccomp, see that file) before it runs the code. If the lockdown fails, the child exits before running the
code and SandboxUnavailable is raised. There is no mode without the lockdown. Code that itself exits with code 97 looks the same, so it
also raises.

Limits of the protection: there is no separate mount, pid, network or user namespace. The code runs with the same user id and on the
same kernel as the caller, so a kernel bug is an escape. Landlock does not cover chmod, chown, utime or stat, and covers truncate(2) only
from ABI 3 (kernel 6.2). The memory limit is per process, total disk use has no limit, and the process limit does not bind for root.
Run this in a disposable container or virtual machine, as a non-root user, with no credentials and no outbound network.

Environment: SANDBOX_PYTHON (interpreter of the child, default this one), SANDBOX_TMP (parent of the private work directories).
Standard library only, because the pool workers import it in isolated mode.
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

CHILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_sandbox_child.py")
PYTHON = os.environ.get("SANDBOX_PYTHON", sys.executable)
DEFAULT_TIMEOUT_S = 4.0
DEFAULT_MEM_MB = 3072
NPROC_MARGIN = 48        # processes and threads the code may add to those the user already has
MAX_OUT = 1 << 20        # bytes of stdout that are returned
ERR_TAIL = 4000          # bytes at the end of stderr that are returned
LOCKDOWN_FAILED = 97     # exit code of the child when it could not lock itself down
_PR_SET_CHILD_SUBREAPER = 36

_subreaper_set = False
_owns_all_children = False


class SandboxUnavailable(RuntimeError):
    """The lockdown cannot be applied on this machine, so no untrusted code was run."""


# ---------------------------------------------------------------------------------------------- process tools
def user_task_count() -> int:
    """Processes and threads of this user, the number that RLIMIT_NPROC is compared with."""
    uid = os.getuid()
    n = 0
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.stat(f"/proc/{d}").st_uid == uid:
                    try:
                        n += len(os.listdir(f"/proc/{d}/task"))
                    except OSError:
                        n += 1
            except OSError:
                pass
    return n


def _descendants(root_pid, sid=None):
    """Pids below root_pid in the process tree, plus every process of session `sid`."""
    kids, out = {}, set()
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                st = f.read()
            rest = st[st.rindex(")") + 2:].split()
            ppid, psid = int(rest[1]), int(rest[3])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
        if sid is not None and psid == sid:
            out.add(int(d))
    stack = [root_pid]
    while stack:
        p = stack.pop()
        for k in kids.get(p, []):
            if k not in out:
                out.add(k)
                stack.append(k)
    return out


def _alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            st = f.read()
        return st[st.rindex(")") + 2] != "Z"
    except (OSError, ValueError, IndexError):
        return False


def _kill_tree(proc):
    """SIGKILL the whole session and every descendant, then reap the orphans that were handed to this process (a child subreaper), so
    that zombies do not count against the process limit."""
    sid = proc.pid
    seen = set()
    for _ in range(5):
        try:
            os.killpg(sid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        ds = _descendants(proc.pid, sid)
        seen |= ds
        for p in ds:
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.02)
        live = [p for p in _descendants(proc.pid, sid) if _alive(p)]
        for p in list(seen):
            try:
                if os.waitpid(p, os.WNOHANG)[0] == p:
                    seen.discard(p)
            except ChildProcessError:
                seen.discard(p)
        if not live:
            break


def _set_subreaper():
    global _subreaper_set
    if not _subreaper_set:
        ctypes.CDLL(None).prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
        _subreaper_set = True


def own_all_children():
    """For a process whose only children are sandbox processes (the pool workers): after every run, kill and reap ALL its children.
    This also catches daemons that left the session and the process tree of the sandbox."""
    global _owns_all_children
    _owns_all_children = True
    _set_subreaper()


def reap_all_children():
    """SIGKILL and reap every child of this process. Only for a process that called own_all_children()."""
    me = os.getpid()
    for _ in range(20):
        kids = []
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as f:
                    st = f.read()
                if int(st[st.rindex(")") + 2:].split()[1]) == me:
                    kids.append(int(d))
            except (OSError, ValueError, IndexError):
                pass
        for k in kids:
            try:
                os.kill(k, signal.SIGKILL)
            except OSError:
                pass
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                break
        if not kids:
            return
        time.sleep(0.01)


# ---------------------------------------------------------------------------------------------- run
def run_python(code: str, stdin: str = "", timeout: float = DEFAULT_TIMEOUT_S, mem_mb: int = DEFAULT_MEM_MB) -> dict:
    """Run `code` as __main__ in a fresh locked-down child with a private, empty work directory."""
    if not sys.platform.startswith("linux"):
        raise SandboxUnavailable("the code sandbox needs Linux (Landlock and seccomp)")
    _set_subreaper()
    wd = tempfile.mkdtemp(prefix="sandbox_", dir=os.environ.get("SANDBOX_TMP") or None)
    files = []
    try:
        os.chmod(wd, 0o700)
        with open(os.path.join(wd, "main.py"), "w", encoding="utf-8") as f:
            f.write(code)
        spec = {"mem_mb": mem_mb, "cpu_s": int(timeout) + 2, "nproc": user_task_count() + NPROC_MARGIN, "parent": os.getpid()}
        spec_path = os.path.join(wd, ".spec.json")
        with open(spec_path, "w") as f:
            json.dump(spec, f)
        inp, out, err = (open(os.path.join(wd, n), "w+b") for n in (".stdin", ".stdout", ".stderr"))
        files += [inp, out, err]
        inp.write(stdin.encode("utf-8", "replace"))
        inp.flush()
        inp.seek(0)
        t0 = time.time()
        proc = subprocess.Popen([PYTHON, "-I", CHILD, wd, spec_path], stdin=inp, stdout=out, stderr=err, cwd=wd,
                                start_new_session=True, close_fds=True, env={"PATH": "/usr/bin:/bin"})
        status = "ok"
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            status = "timeout"
        _kill_tree(proc)
        proc.wait()
        if _owns_all_children:
            reap_all_children()
        rc, secs = proc.returncode, time.time() - t0
        out.seek(0)
        stdout = out.read(MAX_OUT).decode("utf-8", "replace")
        n_err = err.seek(0, os.SEEK_END)
        err.seek(max(0, n_err - ERR_TAIL))
        stderr = err.read().decode("utf-8", "replace")
        if status == "ok":
            if rc == LOCKDOWN_FAILED:
                raise SandboxUnavailable("sandbox lockdown failed: " + stderr[-500:])
            if rc in (-signal.SIGXCPU, -signal.SIGKILL) and secs >= timeout - 0.1:
                status = "timeout"
            elif rc != 0:
                status = "error"
        return {"status": status, "rc": rc, "stdout": stdout, "stderr": stderr, "secs": secs}
    finally:
        for f in files:
            try:
                f.close()
            except OSError:
                pass
        shutil.rmtree(wd, ignore_errors=True)
