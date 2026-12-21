"""Pion without the server: the engine in this process, behind redis-py.

    import pionlite as pion
    r = pion.Redis(dir="./data")          # a redis.Redis: every redis-py method works
    ar = pion.asyncio.Redis(dir="./data") # a redis.asyncio.Redis
    r = pion.from_url("pion:///abs/path/to/data")

Writes go to the server's write-ahead log in `dir` as each command runs, so an
acknowledged write survives the process being killed. One data directory per
process. Several processes may open the same directory: the first holds the
engine and serves it on a Unix socket, the others connect to it, and when the
holder exits another process takes over. KV only: no vector search.

The wheel is `pionlite` on PyPI, also attached to each Pion release. With
docket installed, `pion://` URLs work in docket too (`pionlite.docket`).
"""
from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlparse

import redis
from redis._parsers import _RESP2Parser
from redis.connection import AbstractConnection

from ._engine import Engine, PionError, close, EngineSocket
from ._share import Endpoint, endpoint
from . import asyncio  # noqa: F401  (pionlite.asyncio.Redis)

__all__ = ["Redis", "from_url", "close", "PionError", "PionConnection"]

_ENGINE_KEYS = ("appendonly", "wal_size_mb", "maxmemory", "maxmemory_policy")


def engine_config(appendonly: bool = True, wal_size_mb: int | None = None, maxmemory: int | None = None,
                  maxmemory_policy: str | None = None) -> dict[str, str]:
    cfg = {"appendonly": "yes" if appendonly else "no"}
    if wal_size_mb is not None:
        cfg["wal-size"] = str(int(wal_size_mb))
    if maxmemory is not None:
        cfg["maxmemory"] = str(int(maxmemory))
    if maxmemory_policy is not None:
        cfg["maxmemory-policy"] = str(maxmemory_policy)
    return cfg


def split_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    eng = {k: kwargs.pop(k) for k in _ENGINE_KEYS if k in kwargs}
    return engine_config(**eng), kwargs


class PionConnection(AbstractConnection):
    """A redis-py connection to a data directory: to the engine when this
    process has it open, else to the process that does (pionlite._share)."""

    def __init__(self, pion_endpoint: Endpoint, **kwargs: Any) -> None:
        for k in ("host", "port", "path", "socket_keepalive", "socket_keepalive_options",
                  "socket_type", "unix_socket_path"):
            kwargs.pop(k, None)
        kwargs.setdefault("parser_class", _RESP2Parser)   # RESP3 when protocol=3 (redis-py swaps it)
        self.pion_endpoint = pion_endpoint
        super().__init__(**kwargs)

    def repr_pieces(self) -> list[tuple[str, Any]]:
        return [("dir", self.pion_endpoint.dir), ("db", self.db)]

    def _connect(self):
        got = self.pion_endpoint.resolve(self.socket_connect_timeout)
        if isinstance(got, Engine):
            return EngineSocket(got, self.socket_timeout)
        got.settimeout(self.socket_timeout)
        return got

    def _host_error(self) -> str:
        return "pion:" + self.pion_endpoint.dir


_REDIS_ONLY = ("single_connection_client",)


class Redis(redis.Redis):
    """redis.Redis on a data directory: the engine in this process, or the
    process that has the directory open."""

    def __init__(self, dir: str | None = None, **kwargs: Any) -> None:
        cfg, kwargs = split_kwargs(kwargs)
        ep = endpoint(dir, cfg)
        top = {k: kwargs.pop(k) for k in _REDIS_ONLY if k in kwargs}
        given = kwargs.pop("connection_pool", None)
        pool = given or redis.ConnectionPool(
            connection_class=PionConnection, pion_endpoint=ep, **kwargs)
        super().__init__(connection_pool=pool, **top)
        self.auto_close_connection_pool = given is None   # close() closes the pool it made
        self.pion_endpoint = ep

    @property
    def pion_engine(self) -> Engine | None:
        """The engine, when this process has the directory open; else None."""
        return self.pion_endpoint.local_engine()

    def pion_info(self) -> dict[str, Any]:
        ep = self.pion_endpoint
        e = ep.local_engine()
        if e is None:
            return {"dir": ep.dir, "owner": "another process", "socket": ep.sock}
        return {"version": e.version(), "dir": e.dir, "appendonly": e.config.get("appendonly"),
                "owner": "this process", "socket": ep.sock}


def _parse_url(url: str) -> tuple[str | None, dict[str, Any]]:
    u = urlparse(url)
    if u.scheme != "pion":
        raise ValueError("a pion:// URL: pion:///abs/path/to/data")
    q = {k: v[-1] for k, v in parse_qs(u.query).items()}
    kw: dict[str, Any] = {}
    if "appendonly" in q:
        kw["appendonly"] = q.pop("appendonly") not in ("no", "0", "false")
    for k in ("wal_size_mb", "maxmemory"):
        if k in q:
            kw[k] = int(q.pop(k))
    if "maxmemory_policy" in q:
        kw["maxmemory_policy"] = q.pop("maxmemory_policy")
    if "protocol" in q:
        kw["protocol"] = int(q.pop("protocol"))
    if "decode_responses" in q:
        kw["decode_responses"] = q.pop("decode_responses") in ("1", "yes", "true")
    return (u.netloc + u.path) or None, kw


def from_url(url: str, **kwargs: Any) -> Redis:
    d, kw = _parse_url(url)
    kw.update(kwargs)
    return Redis(dir=d, **kw)
