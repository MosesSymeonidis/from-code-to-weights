"""Coordinator-only development execution of a sealed Python candidate and separate bank."""
import argparse
import ctypes as ct
import errno
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import tempfile
from time import perf_counter_ns

LIMIT = 8 * 1024**2
PYTHON = "/usr/bin/python3"
SANDBOX = ["bwrap", "--unshare-user", "--unshare-pid", "--die-with-parent", "--clearenv", "--ro-bind", "/usr", "/usr",
           "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", "--tmpfs", "/tmp"]


def limits():
    for key, n in ((resource.RLIMIT_FSIZE, LIMIT), (resource.RLIMIT_AS, 512 * 1024**2),
                   (resource.RLIMIT_CPU, 30), (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64)):
        resource.setrlimit(key, (n, n))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_filter(stream):
    lib = ct.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ct.c_uint32]
    lib.seccomp_init.restype = ct.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ct.c_char_p]
    lib.seccomp_rule_add.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint]
    lib.seccomp_export_bpf.argtypes = [ct.c_void_p, ct.c_int]
    lib.seccomp_release.argtypes = [ct.c_void_p]
    ctx = lib.seccomp_init(0x7fff0000)
    if not ctx:
        raise RuntimeError("Unable to initialize the syscall filter")
    try:
        for name in (b"socket", b"socketpair", b"io_uring_setup", b"ptrace", b"process_vm_readv",
                     b"process_vm_writev", b"pidfd_getfd"):
            syscall = lib.seccomp_syscall_resolve_name(name)
            if syscall < 0 or lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, syscall, 0):
                raise RuntimeError(f"Unable to block syscall {name!r}")
        if lib.seccomp_export_bpf(ctx, stream.fileno()):
            raise RuntimeError("Unable to export the syscall filter")
        stream.seek(0)
    finally:
        lib.seccomp_release(ctx)


def execute(candidate, bank, inputs, output):
    identity = {"architecture_sha256": sha(candidate), "bank_sha256": sha(bank), "inputs_sha256": sha(inputs)}
    with (tempfile.TemporaryFile() as staging, tempfile.TemporaryFile() as errors,
          tempfile.TemporaryFile() as seccomp, inputs.open("rb") as source):
        install_filter(seccomp)
        command = [*SANDBOX, "--seccomp", str(seccomp.fileno()), "--dir", "/trial", "--ro-bind", str(candidate.resolve()), "/trial/candidate.py",
                   "--ro-bind", str(bank.resolve()), "/trial/bank.json", "--chdir", "/trial",
                   "--", PYTHON, "-I", "/trial/candidate.py", "/trial/bank.json"]
        start = perf_counter_ns()
        process = subprocess.run(command, stdin=source, stdout=staging, stderr=errors,
                                 timeout=45, preexec_fn=limits, pass_fds=(seccomp.fileno(),))
        duration = perf_counter_ns() - start
        errors.seek(0)
        if process.returncode:
            raise RuntimeError(f"Candidate execution exited {process.returncode}: {errors.read(2048)!r}")
        staging.seek(0)
        entries = [json.loads(line) for line in staging]
        if not all(isinstance(e, dict) and set(e) == {"id", "trace"} and isinstance(e["trace"], list)
                   for e in entries):
            raise ValueError("Invalid trace envelope")
        assert identity == {"architecture_sha256": sha(candidate), "bank_sha256": sha(bank), "inputs_sha256": sha(inputs)}
        with output.open("x") as stream:
            for entry in entries:
                print(json.dumps(entry, allow_nan=False, separators=(",", ":")), file=stream)
    return {"wall_ns": duration, "rows": len(entries), **identity}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "bank", "inputs", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(execute(args.candidate, args.bank, args.inputs, args.output)))
