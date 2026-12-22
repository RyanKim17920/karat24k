"""Worker of the code reward pool, started by code.SandboxPool as `python -I _sandbox_worker.py <pid of the parent>`.

Protocol: one JSON object per line on stdin, {"item", "response"}, and one JSON line per request on the original stdout, {"result": {...}}
or {"fatal": "..."} when the sandbox is unavailable. Descriptor 1 is pointed at stderr, so nothing else can write into the protocol.
The only children of a worker are sandbox processes, so it kills and reaps all of them after every test. It dies with its parent.
"""
import ctypes
import json
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

PR_SET_PDEATHSIG = 1


def main():
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    if os.getppid() != int(sys.argv[1]):     # the parent died before prctl
        os._exit(0)
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    from rl.rewards import code, sandbox
    linux = sys.platform.startswith("linux")
    if linux:
        sandbox.own_all_children()
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        try:
            out = {"result": code.score_safely(req["item"], req["response"])}
        except sandbox.SandboxUnavailable as e:
            out = {"fatal": str(e)}
        except BaseException as e:  # noqa: BLE001  (keep the protocol alive)
            out = {"result": {"reward": 0.0, "success": False, "parts": {"error": f"worker {type(e).__name__}: {e}"[:300]}}}
        if linux:
            sandbox.reap_all_children()
        proto.write(json.dumps(out) + "\n")
        proto.flush()


if __name__ == "__main__":
    main()
