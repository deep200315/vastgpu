"""Blocks network access in Python processes that tests start (put this folder on PYTHONPATH).

The same guard as the in-process one in tests/conftest.py: a connect to any address off this
machine, or a DNS lookup of any name but localhost, raises, so a test that reaches the network
fails instead of passing by luck. The fake vastai and ssh run with it. (A copy of Project 2's.)
"""

import socket
from typing import Any

_connect = socket.socket.connect
_connect_ex = socket.socket.connect_ex
_getaddrinfo = socket.getaddrinfo


LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class NetworkBlockedError(OSError):
    pass


def _is_local(address: object) -> bool:
    host = address[0] if isinstance(address, tuple) and address else address
    return isinstance(host, str) and (host in LOOPBACK_HOSTS or host.startswith("127."))


def _refuse(what: object) -> NetworkBlockedError:
    return NetworkBlockedError(f"network access is blocked in tests (tried {what!r})")


def _guarded_connect(self: socket.socket, address: object) -> None:
    if self.family == socket.AF_UNIX or _is_local(address):
        return _connect(self, address)  # type: ignore[arg-type]
    raise _refuse(address)


def _guarded_connect_ex(self: socket.socket, address: object) -> int:
    if self.family == socket.AF_UNIX or _is_local(address):
        return _connect_ex(self, address)  # type: ignore[arg-type]
    raise _refuse(address)


def _guarded_getaddrinfo(host: object, *args: Any, **kwargs: Any) -> Any:
    if _is_local(host):
        return _getaddrinfo(host, *args, **kwargs)  # type: ignore[arg-type]
    raise _refuse(host)


GUARDS = {
    (socket.socket, "connect"): _guarded_connect,
    (socket.socket, "connect_ex"): _guarded_connect_ex,
    (socket, "getaddrinfo"): _guarded_getaddrinfo,
}

if __name__ == "sitecustomize":  # a child process; conftest applies GUARDS per test instead
    for (owner, name), guard in GUARDS.items():
        setattr(owner, name, guard)
