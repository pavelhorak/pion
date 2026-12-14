"""docket's pion:// backend: Pion in this process, persisted in the URL's path.

pionlite registers this in docket's ``docket.backends`` entry-point group, so
with both installed (docket 0.35 or later) a pion:// URL works wherever docket
takes one:

    async with Docket(name="orders", url="pion:///abs/path/to/data") as docket:
        ...

docket calls ``connection_pool`` once per pool it builds, and every pool for a
directory shares the process's one engine. Closing a pool closes its
connections; the engine stays open for the process's other pools.
"""
from __future__ import annotations

from typing import Any

from .asyncio import ConnectionPool


def connection_pool(url: str, **kwargs: Any) -> ConnectionPool:
    """A redis.asyncio.ConnectionPool on the engine in this process.

    It has the signature of redis.asyncio.ConnectionPool.from_url, which is
    what docket calls a backend with. The engine has no users and no AUTH, so
    a credential_provider is refused rather than ignored: redis-py would send
    its credentials to the engine as AUTH on every new connection.
    """
    if kwargs.pop("credential_provider", None) is not None:
        raise ValueError(
            "pion:// URLs take no credential_provider: the engine runs in this "
            "process and has no users or passwords")
    return ConnectionPool.from_url(url, **kwargs)
