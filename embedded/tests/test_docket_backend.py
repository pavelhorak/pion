"""docket on pion:// through pionlite's docket.backends entry point.

Needs pionlite installed as a wheel (the entry point lives in its metadata) and
pydocket 0.35 or later:  pip install pionlite 'pydocket>=0.35'
"""
import asyncio, subprocess, sys, tempfile
from datetime import timedelta
from importlib.metadata import entry_points

import pionlite
import pionlite.docket
from docket import Docket, Worker

(ep,) = entry_points(group="docket.backends", name="pion")
assert ep.load() is pionlite.docket.connection_pool, ep

d = tempfile.mkdtemp()
URL = "pion://" + d
done: list[int] = []


async def work(n: int) -> int:
    done.append(n)
    return n * 2


async def main() -> None:
    async with Docket(name="t", url=URL) as docket:
        docket.register(work)
        execs = [await docket.add(work)(i) for i in range(20)]
        await docket.add(work, when=None, key="later")(100)
        async with Worker(docket, minimum_check_interval=timedelta(milliseconds=10),
                          scheduling_resolution=timedelta(milliseconds=10)) as w:
            await w.run_until_finished()
        assert sorted(done) == list(range(20)) + [100], done
        assert [await e.get_result() for e in execs] == [i * 2 for i in range(20)]

    # A credential provider is refused, not ignored.
    from redis.credentials import UsernamePasswordCredentialProvider
    try:
        async with Docket(name="t2", url=URL,
                          credential_provider=UsernamePasswordCredentialProvider("u", "p")):
            pass
    except ValueError as e:
        assert "credential_provider" in str(e), e
    else:
        raise AssertionError("credential_provider was accepted")


asyncio.run(main())
# The engine outlives docket's pools: this process can still read the data.
r = pionlite.Redis(dir=d)
assert r.ping()


# docket's usual shape: this process schedules, a worker in another process
# runs the tasks. This process holds the directory; the worker connects to it.
WORKER = """
import asyncio, sys
from datetime import timedelta
from docket import Docket, Worker

async def triple(n: int) -> int:
    return n * 3

async def main():
    async with Docket(name="mp", url=sys.argv[1]) as docket:
        docket.register(triple)
        async with Worker(docket, minimum_check_interval=timedelta(milliseconds=10),
                          scheduling_resolution=timedelta(milliseconds=10)) as w:
            await w.run_until_finished()

asyncio.run(main())
import pionlite
print("worker owned the engine:", pionlite.Redis(dir=sys.argv[1][len("pion://"):]).pion_engine is not None)
"""


async def triple(n: int) -> int:
    return n * 3


async def schedule_then_collect() -> list[int]:
    async with Docket(name="mp", url=URL) as docket:
        docket.register(triple)
        execs = [await docket.add(triple)(i) for i in range(10)]
        p = await asyncio.to_thread(subprocess.run, [sys.executable, "-c", WORKER, URL],
                                    capture_output=True, text=True, timeout=120, check=False)
        assert p.returncode == 0, p.stderr[-2000:]
        assert "worker owned the engine: False" in p.stdout, p.stdout
        return [await e.get_result() for e in execs]


got = asyncio.run(schedule_then_collect())
assert got == [i * 3 for i in range(10)], got
print(sys.version.split()[0], "docket on pion:// ok,", len(done), "tasks in process,",
      len(got), "in a worker process")
