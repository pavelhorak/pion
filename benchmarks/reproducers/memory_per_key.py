#!/usr/bin/env python3
"""What a key costs in memory: Pion against Redis, same keys, same values.

    python3 benchmarks/reproducers/memory_per_key.py ./pion-server [nkeys] [value_bytes] [pion args...]

Starts Pion (`-w 1 --no-wal`), then `redis-server` from the PATH with
persistence off, and loads nkeys keys `k:<n>` with value_bytes-byte values,
1,000 per pipeline (default 200,000 x 200 B). For each it prints RSS idle and
loaded, the delta per key, INFO memory, and the memory map: the `vmmap` region
summary on macOS, `/proc/<pid>/smaps_rollup` and the THP mode on Linux. Each run
ends with one `SUMMARY` line that `memory_summary.py` tabulates.
`NO_REDIS=1` skips Redis, `NO_PION=1` Pion; `REDIS_SERVER=<path>` picks the
Redis binary (default: `redis-server` from the PATH); `NAME=<label>` names the
Pion side in the output (default: its arguments). Standard RESP over a socket, no client library;
nothing is written outside a temporary directory, which is removed.

The CHANGELOG entry for the hash table's 7/8 load factor has the numbers
before and after it.
"""
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

BIN = os.path.abspath(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
VB = int(sys.argv[3]) if len(sys.argv) > 3 else 200
EXTRA = sys.argv[4:]
VALUE = b"v" * VB


class Conn:
    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=60)
        self.f = self.s.makefile("rb", buffering=1 << 20)

    def _read(self):
        line = self.f.readline()
        t, b = line[:1], line[1:-2]
        if t == b"+":
            return b
        if t == b"-":
            raise RuntimeError(b.decode())
        if t == b":":
            return int(b)
        if t == b"$":
            n = int(b)
            return None if n < 0 else self.f.read(n + 2)[:-2]
        if t == b"*":
            return [self._read() for _ in range(int(b))]
        raise RuntimeError(repr(line))

    def many(self, cmds):
        out = []
        for c in cmds:
            out.append(b"*%d\r\n" % len(c))
            for a in c:
                a = a if isinstance(a, bytes) else str(a).encode()
                out.append(b"$%d\r\n%s\r\n" % (len(a), a))
        self.s.sendall(b"".join(out))
        return [self._read() for _ in cmds]

    def __call__(self, *a):
        return self.many([a])[0]


def wait(port):
    for _ in range(300):
        try:
            Conn(port)("PING")
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("no server")


def rss(pid):
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).strip()) * 1024


def thp_mode():
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            return re.search(r"\[(\w+)\]", f.read()).group(1)
    except Exception:
        return "-"


def smaps(pid):
    # Linux: the whole-process totals, AnonHugePages included (THP shows up there)
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            keep = ("Rss", "Pss", "Private_Dirty", "Anonymous", "AnonHugePages", "Swap")
            return "\n".join(l.rstrip() for l in f if l.split(":")[0] in keep)
    except Exception as e:
        return f"smaps_rollup failed: {e}"


def vmmap(pid):
    if sys.platform.startswith("linux"):
        return smaps(pid)
    if sys.platform != "darwin":
        return "(no memory map on this platform)"
    try:
        out = subprocess.check_output(["vmmap", "-summary", str(pid)], stderr=subprocess.DEVNULL, text=True)
    except Exception as e:
        return f"vmmap failed: {e}"
    keep = []
    on = False
    for l in out.split("\n"):
        if l.startswith("REGION TYPE"):
            on = True
        if on:
            keep.append(l)
        if on and l.startswith("TOTAL"):
            break
    return "\n".join(keep)


def info_mem(c):
    txt = c("INFO", "memory")
    txt = txt.decode() if isinstance(txt, bytes) else str(txt)
    d = {}
    for l in txt.split("\r\n"):
        if ":" in l:
            k, v = l.split(":", 1)
            d[k] = v
    return d


def load(c):
    B = 1000
    for i in range(0, N, B):
        c.many([("SET", b"k:%d" % j, VALUE) for j in range(i, min(N, i + B))])


def run(name, argv, port, cwd):
    p = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait(port)
        c = Conn(port)
        time.sleep(1.0)
        r0 = rss(p.pid)
        m0 = info_mem(c)
        v0 = vmmap(p.pid)
        t = time.time()
        load(c)
        dt = time.time() - t
        time.sleep(1.5)
        r1 = rss(p.pid)
        m1 = info_mem(c)
        v1 = vmmap(p.pid)
        print(f"===== {name}: {N:,} keys x {VB} B, load {dt:.1f}s, THP {thp_mode()}")
        print(f"RSS idle {r0/2**20:.1f} MB  loaded {r1/2**20:.1f} MB  delta {(r1-r0)/2**20:.1f} MB = {(r1-r0)/N:.0f} B/key")
        for k in ("used_memory", "used_memory_rss", "used_memory_dataset", "used_memory_overhead", "mem_allocator"):
            if k in m1:
                print(f"  {k}: idle {m0.get(k)} loaded {m1.get(k)}")
        print("--- memory map idle\n" + v0)
        print("--- memory map loaded\n" + v1)
        print(f"SUMMARY\t{name}\t{sys.platform}\t{thp_mode()}\t{N}\t{VB}\t{r0}\t{r1}\t{m1.get('mem_allocator', '-')}")
        print(flush=True)
    finally:
        p.kill()
        p.wait()


d = tempfile.mkdtemp(prefix="memprobe_")
try:
    if not os.environ.get("NO_PION"):
        run(os.environ.get("NAME") or ("pion " + " ".join(EXTRA)).strip(), [BIN, "-p", "6530", "-w", "1", "--no-wal", "--no-auto-detect",
                                        "--no-auto-embed", "--no-crash-log"] + EXTRA, 6530, d)
    redis = os.environ.get("REDIS_SERVER") or shutil.which("redis-server")
    if redis and not os.environ.get("NO_REDIS"):
        ver = subprocess.run([redis, "--version"], capture_output=True, text=True).stdout
        m = re.search(r"v=(\S+)", ver)
        run("redis " + (m.group(1) if m else "?"), [redis, "--port", "6540", "--save", "", "--appendonly", "no"], 6540, d)
finally:
    shutil.rmtree(d, ignore_errors=True)
