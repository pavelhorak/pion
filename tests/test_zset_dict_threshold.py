#!/usr/bin/env python3
"""Sorted sets and geo keys on both sides of the member-dict threshold,
against a live Redis (2026-11-28).

    python3 tests/test_zset_dict_threshold.py [./pion-server]

A sorted set builds its member -> score dict only past ZSET_DICT_MIN (32)
members; below that every lookup walks the list. That is a representation
switch, so every command that finds a member is exercised at sizes on both
sides of it and across it, and on both sides of Redis's listpack bound (128,
where OBJECT ENCODING turns to skiplist for good), growing and shrinking, with short (inline) and
long (heap) member names. Each reply is compared with a real redis-server.
ZSCAN is compared as the set of pairs a full iteration returns, because a
large set's scan order is hash order on both servers and the hashes differ.
The final state must also survive a restart (WAL replay).

Skips (exit 0) when redis-server is not on PATH.
"""
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resp_strict import wait_ready, wait_ready_pid, wait_port_free  # noqa: E402

BINARY = os.path.abspath(
    sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PION_BIN", "./pion-server"))
PION_PORT = 6477
REDIS_PORT = 6396
FAIL = []
DIFFS = []


class Conn:
    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=60)
        self.f = self.s.makefile("rb")

    def __call__(self, *a):
        parts = [x if isinstance(x, bytes) else str(x).encode() for x in a]
        self.s.sendall(b"*%d\r\n" % len(parts) + b"".join(b"$%d\r\n%s\r\n" % (len(p), p) for p in parts))
        return self.read()

    def read(self):
        line = self.f.readline()
        t, b = line[:1], line[1:-2]
        if t == b"+":
            return b.decode()
        if t == b"-":
            return ("ERR", b.decode().split(" ", 1)[0])
        if t == b":":
            return int(b)
        if t == b"$":
            n = int(b)
            return None if n < 0 else self.f.read(n + 2)[:-2]
        if t == b"*":
            n = int(b)
            return None if n < 0 else [self.read() for _ in range(n)]
        raise RuntimeError(f"bad reply {line!r}")


def norm(r):
    """Scores print differently only in the last digits of long fractions; the
    probes use scores with few digits, so compare floats as floats."""
    if isinstance(r, list):
        return [norm(x) for x in r]
    if isinstance(r, bytes):
        try:
            return ("f", round(float(r), 6)) if r not in (b"inf", b"-inf") and b"." in r else r
        except ValueError:
            return r
    return r


def scan_all(c, key):
    cur, pairs = b"0", set()
    for _ in range(10000):
        r = c("ZSCAN", key, cur, "COUNT", 7)
        cur, flat = r[0], r[1]
        for i in range(0, len(flat), 2):
            pairs.add((flat[i], round(float(flat[i + 1]), 6)))
        if cur == b"0":
            return pairs
    raise RuntimeError("ZSCAN did not finish")


def same(name, a, b):
    if norm(a) != norm(b):
        DIFFS.append((name, a, b))


def member(rng, pool):
    return rng.choice(pool)


def run(pion, redis):
    rng = random.Random(1128)
    # Short names stay inline (<= 23 bytes), long ones go to the heap.
    pool = [b"m%04d" % i for i in range(220)] + [b"long-member-name-%040d" % i for i in range(120)]
    steps = 0
    for key, target in [("z:a", 2), ("z:g", 31), ("z:h", 32), ("z:j", 33), ("z:b", 127), ("z:c", 128),
                        ("z:d", 129), ("z:e", 300)]:
        # Grow to the target, then churn around it, then shrink below 128.
        for phase in ("grow", "churn", "shrink"):
            for _ in range(target + 60 if phase != "shrink" else target):
                n = redis("ZCARD", key)
                op = rng.random()
                m = member(rng, pool)
                s = rng.choice([0, 1, 2, 2.5, -3, 10, 0.25])
                if phase == "grow" and n < target:
                    cmd = ("ZADD", key, s, m)
                elif phase == "shrink" and n > 1:
                    cmd = rng.choice([("ZREM", key, m), ("ZPOPMIN", key), ("ZPOPMAX", key),
                                      ("ZREM", key, m, member(rng, pool))])
                elif op < 0.15:
                    cmd = ("ZADD", key, rng.choice(["NX", "XX", "GT", "LT"]), "CH", s, m)
                elif op < 0.25:
                    cmd = ("ZINCRBY", key, s, m)
                elif op < 0.35:
                    cmd = ("ZADD", key, "INCR", s, m)
                elif op < 0.45:
                    cmd = ("ZSCORE", key, m)
                elif op < 0.55:
                    cmd = ("ZMSCORE", key, m, member(rng, pool))
                elif op < 0.62:
                    cmd = ("ZRANK", key, m)
                elif op < 0.69:
                    cmd = ("ZREVRANK", key, m)
                elif op < 0.76:
                    cmd = ("ZREM", key, m)
                elif op < 0.82:
                    cmd = ("ZADD", key, s, m, s, member(rng, pool))
                elif op < 0.88:
                    cmd = ("ZRANGE", key, 0, -1, "WITHSCORES")
                elif op < 0.92:
                    cmd = ("ZCOUNT", key, "-inf", "+inf")
                elif op < 0.96:
                    cmd = ("OBJECT", "ENCODING", key)
                else:
                    cmd = ("ZCARD", key)
                same(f"{key} {phase} {cmd}", pion(*cmd), redis(*cmd))
                steps += 1
            same(f"{key} after {phase}: ZRANGE", pion("ZRANGE", key, 0, -1, "WITHSCORES"),
                 redis("ZRANGE", key, 0, -1, "WITHSCORES"))
            # Redis never turns a skiplist back into a listpack; a set that has
            # passed 128 members reports skiplist even after it shrinks.
            same(f"{key} after {phase}: OBJECT ENCODING", pion("OBJECT", "ENCODING", key),
                 redis("OBJECT", "ENCODING", key))
            if scan_all(pion, key) != scan_all(redis, key):
                DIFFS.append((f"{key} after {phase}: ZSCAN pairs", "pion", "redis"))
    # Stores and set algebra over sets on both sides of the threshold.
    for cmd in [("ZUNIONSTORE", "z:u", 3, "z:a", "z:c", "z:e"),
                ("ZINTERSTORE", "z:i", 2, "z:d", "z:e"),
                ("ZDIFFSTORE", "z:f", 2, "z:e", "z:b"),
                ("ZUNIONSTORE", "z:s", 2, "z:g", "z:h"),
                ("ZRANGESTORE", "z:r", "z:e", 0, 200)]:
        same(str(cmd), pion(*cmd), redis(*cmd))
    for k in ("z:u", "z:i", "z:f", "z:r", "z:s"):
        same(f"{k} ZRANGE", pion("ZRANGE", k, 0, -1, "WITHSCORES"), redis("ZRANGE", k, 0, -1, "WITHSCORES"))
        for m in pool[:40] + pool[-10:]:
            same(f"{k} ZSCORE {m!r}", pion("ZSCORE", k, m), redis("ZSCORE", k, m))
    # Geo keys: members found by name (GEOPOS, GEODIST, re-adding a member).
    for key, n in [("g:a", 3), ("g:d", 33), ("g:b", 129), ("g:c", 260)]:
        for i in range(n):
            lon, lat = 13.0 + (i % 50) * 0.01, 38.0 + (i // 50) * 0.01
            cmd = ("GEOADD", key, lon, lat, pool[i % len(pool)])
            same(str(cmd), pion(*cmd), redis(*cmd))
        cmd = ("GEOADD", key, "CH", 14.5, 39.5, pool[1])          # an existing member moves
        same(str(cmd), pion(*cmd), redis(*cmd))
        for m in (pool[0], pool[1], pool[n - 1], b"absent"):
            p, r = pion("GEOPOS", key, m), redis("GEOPOS", key, m)
            same(f"{key} GEOPOS {m!r} nil", [x is None for x in p], [x is None for x in r])
            if p[0] is not None and r[0] is not None:
                same(f"{key} GEOPOS {m!r}", [round(float(v), 4) for v in p[0]], [round(float(v), 4) for v in r[0]])
        d1, d2 = pion("GEODIST", key, pool[0], pool[1]), redis("GEODIST", key, pool[0], pool[1])
        same(f"{key} GEODIST", round(float(d1), 1), round(float(d2), 1))
        same(f"{key} ZREM via geo", pion("ZREM", key, pool[2]), redis("ZREM", key, pool[2]))
    return steps


def main():
    exe = shutil.which("redis-server")
    if not exe:
        print("SKIP: redis-server not on PATH")
        return 0
    pd = tempfile.mkdtemp(prefix="pion_zdict_")
    rd = tempfile.mkdtemp(prefix="pion_zdict_redis_")
    env = dict(os.environ, LC_ALL="C")
    rp = subprocess.Popen([exe, "--port", str(REDIS_PORT), "--save", "", "--appendonly", "no",
                           "--dir", rd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    pp = None
    try:
        wait_ready(REDIS_PORT, 30, proc=rp)
        cmd = [BINARY, "-p", str(PION_PORT), "--no-auto-detect", "--no-auto-embed"]
        pp = subprocess.Popen(cmd, cwd=pd, stdout=open(os.path.join(pd, "out.log"), "a"), stderr=subprocess.STDOUT)
        wait_ready_pid(PION_PORT, pp, 60)
        pion, redis = Conn(PION_PORT), Conn(REDIS_PORT)
        steps = run(pion, redis)
        keys = sorted(k.decode() for k in redis("KEYS", "*"))
        want = {k: redis("ZRANGE", k, 0, -1, "WITHSCORES") for k in keys}
        print(f"  {steps} random steps over 8 sorted sets, 5 stores, 4 geo keys: {len(DIFFS)} differ")
        for d in DIFFS[:15]:
            print(f"    DIFF {d[0]}\n      pion  {d[1]!r}\n      redis {d[2]!r}")
        if DIFFS:
            FAIL.append("differential")
        # Restart from the WAL: every key comes back with the same members and scores.
        pp.kill()
        pp.wait()
        wait_port_free(PION_PORT)
        pp = subprocess.Popen(cmd, cwd=pd, stdout=open(os.path.join(pd, "out.log"), "a"), stderr=subprocess.STDOUT)
        wait_ready_pid(PION_PORT, pp, 60)
        pion = Conn(PION_PORT)
        bad = [k for k in keys if norm(pion("ZRANGE", k, 0, -1, "WITHSCORES")) != norm(want[k])]
        print(f"  after a restart (WAL replay): {len(keys) - len(bad)}/{len(keys)} keys identical")
        if bad:
            FAIL.append("restart: " + ", ".join(bad))
        # Lookups work on the replayed sets too (they were rebuilt by insert).
        for k in keys:
            for m in want[k][:20:2]:
                if norm(pion("ZSCORE", k, m)) != norm(redis("ZSCORE", k, m)):
                    FAIL.append(f"restart ZSCORE {k}")
                    break
    finally:
        for p in (pp, rp):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()
        shutil.rmtree(pd, ignore_errors=True)
        shutil.rmtree(rd, ignore_errors=True)
    print("PASS" if not FAIL else f"FAIL: {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
