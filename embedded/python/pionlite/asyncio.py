"""pionlite.asyncio.Redis: redis.asyncio.Redis on a data directory: the engine
in this process, or the process that has the directory open (pionlite._share).

Unlike a client bound to its event loop, the engine holds no loop state, so
clients on different loops (threads) share one engine."""
from __future__ import annotations

import asyncio
from typing import Any

import redis.asyncio
from redis.asyncio.connection import AbstractConnection
from redis._parsers import _AsyncRESP2Parser

from ._engine import Engine, EngineReader, EngineWriter
from ._share import Endpoint, endpoint


class PionAsyncConnection(AbstractConnection):
    def __init__(self, pion_endpoint: Endpoint, **kwargs: Any) -> None:
        for k in ("host", "port", "path", "socket_keepalive", "socket_keepalive_options",
                  "socket_type", "unix_socket_path"):
            kwargs.pop(k, None)
        kwargs.setdefault("parser_class", _AsyncRESP2Parser)
        self.pion_endpoint = pion_endpoint
        super().__init__(**kwargs)

    def repr_pieces(self) -> list[tuple[str, Any]]:
        return [("dir", self.pion_endpoint.dir), ("db", self.db)]

    async def _connect(self):
        ep = self.pion_endpoint
        e = ep.local_engine()
        if e is None:
            # Taking the lock, opening the engine (WAL replay) or waiting for
            # another process's socket can block: off the event loop.
            got = await asyncio.to_thread(ep.resolve, self.socket_connect_timeout)
        else:
            got = e
        if isinstance(got, Engine):
            c = got.conn_new()
            self._reader = EngineReader(got, c)
            self._writer = EngineWriter(got, self._reader, c)
            return
        got.setblocking(False)
        self._reader, self._writer = await asyncio.open_unix_connection(sock=got)

    def _host_error(self) -> str:
        return "pion:" + self.pion_endpoint.dir


class ConnectionPool(redis.asyncio.ConnectionPool):
    """redis.asyncio.ConnectionPool on the engine in this process, for code that
    builds its own pool and hands it to redis.asyncio.Redis (docket does).

        pool = pionlite.asyncio.ConnectionPool.from_url("pion:///abs/path/to/data")
        r = redis.asyncio.Redis(connection_pool=pool)

    Closing the pool closes its connections, not the engine."""

    def __init__(self, dir: str | None = None, **kwargs: Any) -> None:
        from . import split_kwargs
        cfg, kwargs = split_kwargs(kwargs)
        kwargs.pop("connection_class", None)
        super().__init__(connection_class=PionAsyncConnection,
                         pion_endpoint=endpoint(dir, cfg), **kwargs)

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> ConnectionPool:
        from . import _parse_url
        d, kw = _parse_url(url)
        kw.update(kwargs)
        return cls(dir=d, **kw)


class Redis(redis.asyncio.Redis):
    def __init__(self, dir: str | None = None, **kwargs: Any) -> None:
        from . import split_kwargs
        cfg, kwargs = split_kwargs(kwargs)
        ep = endpoint(dir, cfg)
        single = kwargs.pop("single_connection_client", False)
        given = kwargs.pop("connection_pool", None)
        pool = given or redis.asyncio.ConnectionPool(
            connection_class=PionAsyncConnection, pion_endpoint=ep, **kwargs)
        super().__init__(connection_pool=pool, single_connection_client=single)
        # A pool this client made is this client's to close, as from_url's is:
        # aclose() otherwise leaves every connection open.
        self.auto_close_connection_pool = given is None
        self.pion_endpoint = ep

    @property
    def pion_engine(self) -> Engine | None:
        """The engine, when this process has the directory open; else None."""
        return self.pion_endpoint.local_engine()


def from_url(url: str, **kwargs: Any) -> Redis:
    from . import _parse_url
    d, kw = _parse_url(url)
    kw.update(kwargs)
    return Redis(dir=d, **kw)
