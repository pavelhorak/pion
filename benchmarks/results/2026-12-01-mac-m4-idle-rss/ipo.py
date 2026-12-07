#!/usr/bin/env python3
"""Server instructions per op at a given table load (macOS, proc_pid_rusage).

ipo.py <binary> <nkeys> <reps> [port]
Preloads nkeys keys (`key:%012d` for hits, a second server with `kex:%012d`
for misses) with 3-byte values, then counts the server's retired instructions
over a fixed number of GET / SET / MSET requests with -r nkeys, minus the idle
rate over the same wall time. --no-wal. The data directory is always removed.
"""
import ctypes
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

BIN = os.path.abspath(sys.argv[1])
NK = int(sys.argv[2])
REPS = int(sys.argv[3])
PORT = int(sys.argv[4]) if len(sys.argv) > 4 else 6560
BENCH = shutil.which("valkey-benchmark") or shutil.which("redis-benchmark")
N = 1_000_000

lib = ctypes.CDLL("/usr/lib/libproc.dylib")


def counters(pid):
    buf = (ctypes.c_uint64 * 64)()
    if lib.proc_pid_rusage(pid, 4, ctypes.byref(buf)) != 0:
        raise RuntimeError("proc_pid_rusage")
    return buf[2 + 29], buf[2 + 30]          # instructions, cycles


def load(port, prefix):
    s = socket.create_connection(("127.0.0.1", port))
    f = s.makefile("rb")
    B = 2000
    for i in range(0, NK, B):
        out = []
        for j in range(i, min(NK, i + B)):
            k = b"%s:%012d" % (prefix, j)
            out.append(b"*3\r\n$3\r\nSET\r\n$%d\r\n%s\r\n$3\r\nxxx\r\n" % (len(k), k))
        s.sendall(b"".join(out))
        for _ in range(min(NK, i + B) - i):
            f.readline()
    s.close()


def wait(port):
    for _ in range(300):
        try:
            c = socket.create_connection(("127.0.0.1", port), timeout=1)
            c.sendall(b"PING\r\n")
            if c.recv(16).startswith(b"+PONG"):
                c.close()
                return
        except OSError:
            pass
        time.sleep(0.1)
    raise RuntimeError("no server")


def bench(port, test):
    rr = ["-r", str(NK)] if NK > 0 else []
    subprocess.run([BENCH, "-p", str(port), "-t", test, "-n", str(N)] + rr +
                   ["-c", "50", "-P", "10", "-q"], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=True)


def run(prefix, tests):
    d = tempfile.mkdtemp(prefix="ipo_")
    p = subprocess.Popen([BIN, "-p", str(PORT), "-w", "1", "--no-wal", "--no-auto-detect",
                          "--no-auto-embed", "--no-crash-log"], cwd=d,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res = {}
    try:
        wait(PORT)
        load(PORT, prefix)
        time.sleep(1.0)
        i0, _ = counters(p.pid)
        time.sleep(2.0)
        i1, _ = counters(p.pid)
        idle = (i1 - i0) / 2.0
        for t in tests:
            a, ca = counters(p.pid)
            t0 = time.time()
            bench(PORT, t)
            dt = time.time() - t0
            b, cb = counters(p.pid)
            res[t] = ((b - a - idle * dt) / N, (cb - ca) / N)
    finally:
        p.kill()
        p.wait()
        shutil.rmtree(d, ignore_errors=True)
    return res


out = {}
for r in range(REPS):
    for prefix, tests, tag in ((b"key", ["get", "set", "mset"], ""), (b"kex", ["get"], "miss_")):
        for t, (ins, cyc) in run(prefix, tests).items():
            out.setdefault(tag + t, []).append(ins)
for k, v in out.items():
    v.sort()
    print(f"{os.path.basename(BIN)} nk={NK} {k:9s} instr/op median {v[len(v)//2]:8.1f}  all "
          + " ".join(f"{x:.1f}" for x in v), flush=True)
