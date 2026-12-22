"""Sandbox child: lock this process down, then run untrusted Python. Started by sandbox.py as
    python -I _sandbox_child.py <workdir> <spec.json>
Never import this module.

Lockdown, applied before the untrusted code runs. The process and its descendants cannot undo it:
  * rlimits: address space, CPU seconds, file size, open files, no core dumps, process count (current tasks of the user + a margin)
  * Landlock (kernel 5.13 or newer, ABI 4 or newer for the TCP rules): read-only access to the Python prefixes, /usr, /lib*, /bin, /sbin,
    /etc and a few /dev nodes, read and write access only to the private work directory, no TCP bind or connect. Everything else,
    including the home directory, /proc, /sys and the rest of /tmp, is closed.
  * seccomp-bpf (x86_64 and aarch64): socket(2) is refused for every family, and so are ptrace, mount, umount, pivot_root, chroot,
    unshare, setns, bpf, io_uring, perf_event_open, userfaultfd, process_vm_*, keyctl, kexec, reboot, module loading and
    open_by_handle_at. socketpair stays allowed (asyncio needs it).
    Signals may only go to pid 0 (the own group) or to pids and groups >= the pid of this process, which are its later descendants.
    kill(-1) and signals to the parent are refused. A process of the same user that starts AFTER this one has a larger pid and can
    still be signalled. When pids wrap around, a legitimate signal can fail.
  * no_new_privs, an own session (the parent can kill the whole group), and SIGKILL when the parent dies.
If Landlock or seccomp cannot be applied the child exits with code 97 before it runs the code.
"""
import ctypes
import json
import os
import struct
import sys

PR_SET_NO_NEW_PRIVS = 38
PR_SET_PDEATHSIG = 1
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2
MAX_FILE_MB = 32

_LL_FS = {"EXECUTE": 1 << 0, "WRITE_FILE": 1 << 1, "READ_FILE": 1 << 2, "READ_DIR": 1 << 3, "REMOVE_DIR": 1 << 4,
          "REMOVE_FILE": 1 << 5, "MAKE_CHAR": 1 << 6, "MAKE_DIR": 1 << 7, "MAKE_REG": 1 << 8, "MAKE_SOCK": 1 << 9,
          "MAKE_FIFO": 1 << 10, "MAKE_BLOCK": 1 << 11, "MAKE_SYM": 1 << 12, "REFER": 1 << 13, "TRUNCATE": 1 << 14,
          "IOCTL_DEV": 1 << 15}
_LL_NET_BIND, _LL_NET_CONNECT = 1 << 0, 1 << 1
_FILE_RIGHTS = _LL_FS["EXECUTE"] | _LL_FS["WRITE_FILE"] | _LL_FS["READ_FILE"] | _LL_FS["TRUNCATE"] | _LL_FS["IOCTL_DEV"]
_READ = _LL_FS["EXECUTE"] | _LL_FS["READ_FILE"] | _LL_FS["READ_DIR"]

_SYSCALLS = {  # name -> (x86_64, aarch64)
    "socket": (41, 198), "ptrace": (101, 117), "mount": (165, 40), "umount2": (166, 39), "pivot_root": (155, 41),
    "chroot": (161, 51), "unshare": (272, 97), "setns": (308, 268), "bpf": (321, 280), "io_uring_setup": (425, 425),
    "io_uring_enter": (426, 426), "io_uring_register": (427, 427), "perf_event_open": (298, 241),
    "userfaultfd": (323, 282), "process_vm_readv": (310, 270), "process_vm_writev": (311, 271), "keyctl": (250, 219),
    "add_key": (248, 217), "request_key": (249, 218), "kexec_load": (246, 104), "reboot": (169, 142),
    "init_module": (175, 105), "finit_module": (313, 273), "delete_module": (176, 106),
    "open_by_handle_at": (304, 265), "swapon": (167, 224), "swapoff": (168, 225),
}
_SIGNAL_SYSCALLS = {  # first argument is a pid / tgid (negative = process group for kill)
    "kill": (62, 129), "tkill": (200, 130), "tgkill": (234, 131), "rt_sigqueueinfo": (129, 138),
    "rt_tgsigqueueinfo": (297, 240), "pidfd_open": (434, 434), "pidfd_send_signal": (424, 424),
}


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def apply_rlimits(spec):
    import resource
    mem = int(spec["mem_mb"]) * 1024 * 1024
    cpu = int(spec["cpu_s"])
    for r, v in ((resource.RLIMIT_AS, mem), (resource.RLIMIT_CPU, cpu), (resource.RLIMIT_FSIZE, MAX_FILE_MB * 1024 * 1024),
                 (resource.RLIMIT_NOFILE, 256), (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NPROC, int(spec["nproc"]))):
        resource.setrlimit(r, (v, v))


def apply_landlock(workdir, read_paths):
    libc = _libc()
    abi = libc.syscall(444, None, 0, 1)
    if abi < 1:
        raise OSError("landlock unavailable")
    handled_fs = sum(_LL_FS.values()) if abi >= 3 else sum(v for k, v in _LL_FS.items() if k not in ("TRUNCATE", "IOCTL_DEV"))
    if abi < 2:
        handled_fs &= ~_LL_FS["REFER"]
    if abi < 5:
        handled_fs &= ~_LL_FS["IOCTL_DEV"]
    handled_net = (_LL_NET_BIND | _LL_NET_CONNECT) if abi >= 4 else 0
    attr = struct.pack("QQ" if abi >= 4 else "Q", *((handled_fs, handled_net) if abi >= 4 else (handled_fs,)))
    buf = ctypes.create_string_buffer(attr, len(attr))
    fd = libc.syscall(444, buf, len(attr), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")

    def add(path, access):
        try:
            pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        try:
            if not os.path.isdir(path):
                access &= _FILE_RIGHTS
            access &= handled_fs
            rule = struct.pack("=Qi", access, pfd)
            rb = ctypes.create_string_buffer(rule, len(rule))
            if libc.syscall(445, fd, 1, rb, 0) != 0:
                raise OSError(ctypes.get_errno(), "landlock_add_rule " + path)
        finally:
            os.close(pfd)

    for p in read_paths:
        add(p, _READ)
    add(workdir, handled_fs)
    for dev in ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random"):
        add(dev, _LL_FS["READ_FILE"] | _LL_FS["WRITE_FILE"] | _LL_FS["IOCTL_DEV"])
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError("no_new_privs")
    if libc.syscall(446, fd, 0) != 0:
        raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    os.close(fd)
    return abi


def seccomp_program(arch, own_pid):
    """-> list of (code, jt, jf, k) BPF instructions (labels resolved)."""
    if arch == "x86_64":
        idx, audit = 0, 0xC000003E
    elif arch == "aarch64":
        idx, audit = 1, 0xC00000B7
    else:
        raise OSError("seccomp: unsupported arch " + arch)
    LD, JEQ, JGE, JGT, RET = 0x20, 0x15, 0x35, 0x25, 0x06
    ALLOW, KILL, EPERM = 0x7FFF0000, 0x00000000, 0x00050000 | 1
    prog = []  # (code, jt_label|int, jf_label|int, k); label = str resolved below

    def ins(code, k, jt=0, jf=0, label=None):
        prog.append([code, jt, jf, k, label])
    ins(LD, 4)                                   # arch
    ins(JEQ, audit, jt=1)
    ins(RET, KILL)
    ins(LD, 0)                                   # syscall nr
    if idx == 0:                                 # x32 ABI aliases (nr | 0x40000000) would bypass the table -> kill
        ins(JGE, 0x40000000, jf=1)
        ins(RET, KILL)
    for v in _SYSCALLS.values():
        ins(JEQ, v[idx], jt="deny")
    for v in _SIGNAL_SYSCALLS.values():
        ins(JEQ, v[idx], jt="sig")
    ins(RET, ALLOW)
    own = int(own_pid) & 0xFFFFFFFF
    ins(LD, 16, label="sig")                     # low 32 bits of args[0] (little-endian)
    ins(JEQ, 0, jt="allow")                      # pid 0 = own process group
    ins(JGE, 0x80000000, jt="neg")
    ins(JGE, own, jt="allow", jf="deny")         # positive pid: only our own / later (descendant) pids
    ins(JGT, (1 << 32) - own, jt="deny", jf="allow", label="neg")   # -pgid: allowed iff pgid >= own; -1 denied
    ins(RET, ALLOW, label="allow")
    ins(RET, EPERM, label="deny")
    labels = {p[4]: n for n, p in enumerate(prog) if p[4]}
    out = []
    for n, (code, jt, jf, k, _) in enumerate(prog):
        jt = labels[jt] - n - 1 if isinstance(jt, str) else jt
        jf = labels[jf] - n - 1 if isinstance(jf, str) else jf
        assert 0 <= jt < 256 and 0 <= jf < 256
        out.append((code, jt, jf, k))
    return out


def apply_seccomp():
    import platform
    prog = seccomp_program(platform.machine(), os.getpid())
    blob = b"".join(struct.pack("=HBBI", *p) for p in prog)
    buf = ctypes.create_string_buffer(blob, len(blob))

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    fp = SockFprog(len(prog), ctypes.cast(buf, ctypes.c_void_p))
    libc = _libc()
    libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
    if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(fp), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "seccomp")


def default_read_paths():
    ps = {sys.base_prefix, sys.prefix, sys.exec_prefix, os.path.dirname(os.path.realpath(sys.executable)),
          "/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc"}
    ps.add(os.path.dirname(os.path.dirname(os.path.realpath(sys.executable))))
    return sorted(p for p in ps if p and os.path.exists(p))


def main():
    workdir, specp = sys.argv[1], sys.argv[2]
    with open(specp) as f:
        spec = json.load(f)
    if os.getpid() != os.getsid(0):
        os.setsid()
    _libc().prctl(PR_SET_PDEATHSIG, 9, 0, 0, 0)
    if os.getppid() != spec["parent"]:        # the parent died before prctl
        os._exit(98)
    os.chdir(workdir)
    os.environ.clear()
    os.environ.update({"HOME": workdir, "TMPDIR": workdir, "PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "LANG": "C.UTF-8",
                       "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    with open(os.path.join(workdir, "main.py"), encoding="utf-8") as f:
        code = compile(f.read(), "solution.py", "exec")
    import faulthandler  # noqa: F401  (loaded now, the runtime may need it after the lockdown)
    import traceback
    apply_rlimits(spec)
    try:
        apply_landlock(workdir, default_read_paths())
        apply_seccomp()
    except Exception as e:  # fail closed
        sys.stderr.write("SANDBOX_LOCKDOWN_FAILED: %r\n" % (e,))
        os._exit(97)
    sys.argv = ["solution.py"]
    g = {"__name__": "__main__", "__file__": "solution.py", "__builtins__": __builtins__}
    rc = 0
    try:
        exec(code, g)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        traceback.print_exc()
        rc = 1
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(rc & 0xFF)


if __name__ == "__main__":
    main()
