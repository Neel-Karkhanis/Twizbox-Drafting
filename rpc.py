"""Wire protocol between the untrusted agent and the trusted broker.

One JSON object per line over a socket. Requests carry an id so a client that
was interrupted mid-call (Ctrl+C) can skip the stale reply. Nothing secret lives
here: both sides import this module.
"""

import itertools
import json
import socket

# Which credential each agent-facing tool needs. `list` is a read operation.
CREDENTIAL_FOR = {
    "read": "read",
    "list": "read",
    "write": "write",
    "make": "make",
    "delete": "delete",
}

MAX_MESSAGE_BYTES = 4_000_000


class RpcError(Exception):
    """The other side reported an error, or the stream is unusable."""


class RpcClosed(RpcError):
    """The other side hung up."""


def send(stream, obj) -> None:
    stream.write(json.dumps(obj).encode("utf-8") + b"\n")
    stream.flush()


def recv(stream):
    """Next message, or None at end of stream."""
    line = stream.readline(MAX_MESSAGE_BYTES + 1)
    if not line:
        return None
    if not line.endswith(b"\n"):
        raise RpcError("message too large or truncated")
    return json.loads(line)


class Client:
    def __init__(self, sock: socket.socket):
        self._stream = sock.makefile("rwb")
        self._ids = itertools.count(1)

    def call(self, method: str, **params):
        request_id = next(self._ids)
        send(self._stream, {"id": request_id, "method": method, "params": params})
        while True:
            message = recv(self._stream)
            if message is None:
                raise RpcClosed("broker closed the connection")
            if isinstance(message, dict) and message.get("id") == request_id:
                break  # anything else is a reply to a call we abandoned
        if "error" in message:
            raise RpcError(message["error"])
        return message.get("result")


def serve(sock: socket.socket, handle) -> None:
    """Answer requests with handle(method, params) until the client hangs up."""
    stream = sock.makefile("rwb")
    while True:
        try:
            message = recv(stream)
        except (RpcError, ValueError):
            return  # framing is broken; stop rather than guess
        if message is None:
            return
        if not (
            isinstance(message, dict)
            and isinstance(message.get("method"), str)
            and isinstance(message.get("params", {}), dict)
        ):
            send(stream, {"id": None, "error": "malformed request"})
            continue
        reply = {"id": message.get("id")}
        try:
            reply["result"] = handle(message["method"], message.get("params", {}))
        except Exception as exc:  # report it to the client, keep serving
            reply["error"] = f"{type(exc).__name__}: {exc}"
        send(stream, reply)
