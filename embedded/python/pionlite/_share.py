"""One data directory, many processes.

The process that holds a directory's lock (dir/pion.lock) has the engine open
and serves it on a Unix socket; every other process connects to that socket.
Each connection decides when it connects:

1. this process has the engine open: in-process, no socket;
2. else, when the lock is free, open the engine here and become the owner
   (the previous owner exited: this is how a client takes over);
3. else connect to the owner's socket, as any redis-py client would.

A process that finds the directory held by something that does not share it
(pion-server --dir) waits up to its connect timeout, then gets redis-py's
ConnectionError saying so.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import socket
import tempfile
import threading
import time
from typing import Any

import redis

from ._engine import Engine, PionError, get_engine, peek_engine

# Shorter than sun_path on both platforms (104 bytes on macOS, 108 on Linux).
_SUN_PATH_MAX = 100
CONNECT_WAIT = 10.0     # seconds a client waits for an owner's socket by default


def socket_path(dir: str) -> str:
    """dir/pion.sock when it fits in a Unix socket address, else a name in the
    temp directory that every process derives from the directory's real path."""
    d = os.path.realpath(dir)
    p = os.path.join(d, "pion.sock")
    if len(os.fsencode(p)) <= _SUN_PATH_MAX:
        return p
    h = hashlib.sha256(os.fsencode(d)).hexdigest()[:16]
    return os.path.join(tempfile.gettempdir(), f"pion-{h}.sock")


def lock_is_free(dir: str) -> bool:
    """Whether no process holds dir/pion.lock. Only a hint: the engine takes
    the lock itself, and a process can take it between this and that."""
    try:
        fd = os.open(os.path.join(dir, "pion.lock"), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    finally:
        os.close(fd)     # closing releases the lock
    return True


def _held_elsewhere(e: PionError) -> bool:
    return "in use by another process" in str(e)


class Endpoint:
    """A data directory as this process reaches it: the engine, or its owner."""

    def __init__(self, dir: str, config: dict[str, str]):
        self.dir = os.path.abspath(dir)
        self.config = config
        self.sock = socket_path(self.dir)
        self._lock = threading.Lock()
        self.engine: Engine | None = None
        self.try_own()          # a refused config is an error now, as before

    def local_engine(self) -> Engine | None:
        e = self.engine
        if e is not None and not e.closed and e.pid == os.getpid():
            return e
        return None

    def try_own(self) -> Engine | None:
        """Open the engine here if this process can; None when another process
        holds the directory."""
        with self._lock:
            e = self.local_engine()
            if e is not None:
                return e
            had = peek_engine()
            if had is not None:
                if had.pid != os.getpid():
                    return None     # a forked child: the engine's state is its parent's
                if had.dir != self.dir:
                    raise PionError(f"this process already has {had.dir} open; one data directory per process")
                if had.closed:
                    raise PionError("the engine was closed; one engine per process")
            os.makedirs(self.dir, exist_ok=True)
            if had is None and not lock_is_free(self.dir):
                return None
            try:
                e = get_engine(self.dir, self.config)
            except PionError as err:
                if _held_elsewhere(err):
                    return None
                raise
            if e.listener is None:
                e.listener = Listener(e, self.sock)
            self.engine = e
            return e

    def connect_socket(self, timeout: float | None) -> socket.socket | None:
        """A connected socket to the owner, or None if there is none to reach."""
        try:
            st = os.stat(self.sock)
        except FileNotFoundError:
            return None
        if st.st_uid != os.getuid():
            raise redis.ConnectionError(f"{self.sock} belongs to another user; not connecting to it")
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(timeout)
            s.connect(self.sock)
        except OSError as e:
            s.close()
            if e.errno in (errno.ECONNREFUSED, errno.ENOENT):
                return None     # the owner died; its socket file stayed behind
            raise
        return s

    def resolve(self, wait: float | None) -> Engine | socket.socket:
        """The engine (in this process) or a socket to its owner, waiting up to
        `wait` seconds for one while another process opens the directory."""
        deadline = time.monotonic() + (CONNECT_WAIT if wait is None else wait)
        while True:
            e = self.try_own()
            if e is not None:
                return e
            s = self.connect_socket(max(0.1, deadline - time.monotonic()))
            if s is not None:
                return s
            if time.monotonic() >= deadline:
                raise redis.ConnectionError(
                    f"the data directory {self.dir} is in use by another process that does not "
                    f"share it (no {self.sock}): if it is pion-server --dir, connect to that server")
            time.sleep(0.05)


_endpoints: dict[str, Endpoint] = {}
_endpoints_lock = threading.Lock()


def endpoint(dir: str | None, config: dict[str, str]) -> Endpoint:
    if dir is None:
        e = peek_engine()
        if e is None:
            raise PionError("pass dir=: the data directory")
        dir = e.dir
    key = os.path.abspath(dir)
    with _endpoints_lock:
        ep = _endpoints.get(key)
        if ep is None:
            ep = _endpoints[key] = Endpoint(key, config)
        return ep


class Listener:
    """The owner's Unix socket: one thread accepts, one thread per connection
    serves it through the engine, as pionlite.proxy does over TCP."""

    def __init__(self, engine: Engine, path: str):
        from .proxy import serve_conn
        self.path = path
        self._serve = serve_conn
        self.engine = engine
        try:
            os.unlink(path)     # a previous owner's; this process holds the lock now
        except FileNotFoundError:
            pass
        ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        ls.bind(path)
        # Connecting takes write permission on the socket file. The engine has
        # no AUTH, so only this user may.
        os.chmod(path, 0o600)
        ls.listen(1024)
        self.sock = ls
        self.closed = False
        threading.Thread(target=self._accept, name="pion-share", daemon=True).start()

    def _accept(self):
        while not self.closed:
            try:
                s, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(self.engine, s, False),
                             name="pion-share-conn", daemon=True).start()

    def close(self):
        if self.closed:
            return
        self.closed = True
        # Before the engine lets go of the lock, so no new owner's socket can
        # be at this path yet.
        try:
            os.unlink(self.path)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def describe(ep: Endpoint) -> list[tuple[str, Any]]:
    return [("dir", ep.dir), ("owner", "this process" if ep.local_engine() else ep.sock)]
