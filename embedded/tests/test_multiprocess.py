"""One data directory, several processes (pionlite._share).

The first process to open a directory holds the engine and serves it on a Unix
socket; others connect to it, and one of them takes over when it exits.

    PYTHONPATH=embedded/python python3 embedded/tests/test_multiprocess.py
"""
import asyncio, os, shutil, signal, subprocess, sys, tempfile, threading, time

import redis
import pionlite as pion
import pionlite.asyncio

fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"), flush=True)
    if not ok:
        fails.append(name)


# A process that opens the directory first and then runs one Python line per
# stdin line against it (r is its client), printing "ok <repr>" for each.
OWNER = r"""
import sys, pionlite as pion
r = pion.Redis(dir=sys.argv[1], decode_responses=True)
r.set("from-owner", "1")
print("READY", r.pion_engine is not None, flush=True)
for line in sys.stdin:
    print("ok", repr(eval(line)), flush=True)
"""


class Owner:
    def __init__(self, d):
        self.p = subprocess.Popen([sys.executable, "-c", OWNER, d], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, env=os.environ.copy())
        self.ready = self.p.stdout.readline().strip()

    def run(self, expr):
        self.p.stdin.write(expr + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline().strip()

    def kill(self):
        self.p.send_signal(signal.SIGKILL)
        self.p.wait(timeout=10)

    def stop(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


base = tempfile.mkdtemp(prefix="pion-mp-")
d = os.path.join(base, "data")
o = Owner(d)
check("the first process holds the engine", o.ready == "READY True", o.ready)
check("it serves the directory on dir/pion.sock", os.path.exists(os.path.join(d, "pion.sock")))
check("the socket is the user's alone", oct(os.stat(os.path.join(d, "pion.sock")).st_mode & 0o777) == "0o600",
      oct(os.stat(os.path.join(d, "pion.sock")).st_mode))

r = pion.Redis(dir=d, decode_responses=True)
check("a second process opens the same directory", r.ping())
check("... through the owner, not an engine of its own", r.pion_engine is None, r.pion_info())
check("it reads the owner's writes", r.get("from-owner") == "1", r.get("from-owner"))
r.set("from-client", "2")
check("the owner reads its writes", o.run("r.get('from-client')") == "ok '2'")

# A blocking read here, answered by a push in the owner.
got = {}
t = threading.Thread(target=lambda: got.update(v=r.blpop("q", timeout=10)))
t.start()
time.sleep(0.3)
o.run("r.lpush('q', 'job')")
t.join(15)
check("BLPOP in one process, LPUSH in the other", tuple(got.get("v") or ()) == ("q", "job"), got)

# Pub/sub: subscribe here, publish from the owner.
ps = r.pubsub()
ps.subscribe("ch")
ps.get_message(timeout=2)            # the subscribe confirmation
o.run("r.publish('ch', 'hello')")
m = ps.get_message(timeout=5)
check("PUBLISH in the owner reaches a subscriber here", m is not None and m.get("data") == "hello", m)
ps.close()


async def async_side():
    ar = pionlite.asyncio.Redis(dir=d, decode_responses=True)
    v = await ar.get("from-owner")
    await ar.set("from-async", "3")
    await ar.aclose()
    return v


check("asyncio client through the owner", asyncio.run(async_side()) == "1")
check("... and its write is the owner's", o.run("r.get('from-async')") == "ok '3'")

# The owner dies without cleaning up; this process takes over the directory.
o.kill()
check("the dead owner left its socket file", os.path.exists(os.path.join(d, "pion.sock")))
v = None
for _ in range(3):
    try:
        v = r.get("from-client")
        break
    except redis.ConnectionError:
        continue
check("after the owner's kill -9 the client takes the directory over", r.pion_engine is not None, r.pion_info())
check("... with every acknowledged write", v == "2" and r.get("from-owner") == "1"
      and r.get("from-async") == "3", (v, r.get("from-owner"), r.get("from-async")))

# A new process now connects to this one.
THIRD = ("import sys, pionlite as pion; r = pion.Redis(dir=sys.argv[1], decode_responses=True); "
         "r.set('third', 'x'); print(r.pion_engine is None, r.get('from-owner'))")
e = subprocess.run([sys.executable, "-c", THIRD, d], capture_output=True, text=True, timeout=60, check=False)
check("a third process connects to the new owner", e.stdout.strip() == "True 1", e.stdout + e.stderr[-300:])
check("... and writes through it", r.get("third") == "x")
r.close()
pion.close()

# A path too long for a socket address: the socket lives in the temp directory.
long_dir = os.path.join(base, "x" * 60, "y" * 60)
o = Owner(long_dir)
LONG = ("import sys, pionlite as pion; from pionlite._share import socket_path; "
        "r = pion.Redis(dir=sys.argv[1], decode_responses=True); print(r.get('from-owner'), socket_path(sys.argv[1]))")
res = subprocess.run([sys.executable, "-c", LONG, long_dir], capture_output=True, text=True, timeout=60, check=False)
out = res.stdout.split()
check("a long directory path is shared through a socket in the temp directory",
      len(out) == 2 and out[0] == "1" and out[1].startswith(tempfile.gettempdir()) and os.path.exists(out[1]),
      res.stdout + res.stderr[-300:])
o.stop()
check("the owner removes its socket when it exits", len(out) == 2 and not os.path.exists(out[1]))

# The engine itself: an open refused because another process holds the
# directory hands back the process's one engine claim, so the same process
# can open the directory once the holder is gone (libpion 1.1.7 kept the
# claim, and that process could never own an engine again).
d2 = os.path.join(base, "reopen")
o = Owner(d2)
RETRY = r"""
import sys
from pionlite._engine import get_engine, PionError
try:
    get_engine(sys.argv[1], {})
    print("opened while held", flush=True)
except PionError as e:
    print("refused" if "in use by another process" in str(e) else "other: " + str(e), flush=True)
sys.stdin.readline()
try:
    get_engine(sys.argv[1], {})
    print("opened", flush=True)
except PionError as e:
    print("refused again: " + str(e), flush=True)
"""
p = subprocess.Popen([sys.executable, "-c", RETRY, d2], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
first = p.stdout.readline().strip()
o.kill()
p.stdin.write("go\n"); p.stdin.flush()
second = p.stdout.readline().strip()
p.wait(timeout=30)
check("an open refused while another process holds the directory", first == "refused", first)
check("... leaves this process free to open it after the holder exits", second == "opened", second)

shutil.rmtree(base, ignore_errors=True)
print(f"{'ALL PASSED' if not fails else str(len(fails)) + ' FAILED'}")
sys.exit(1 if fails else 0)
