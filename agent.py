"""Untrusted agent process: the LLM loop.

Started by main.py with one end of a socketpair. It has no filesystem tools of
its own. Every tool call goes: RPC -> broker's verifier -> backend. It holds
credentials (bearer tokens it can't forge or widen) but never the signing key.
It deliberately imports nothing from the trusted side.
"""

import argparse
import os
import signal
import socket
import sys

import anthropic

import rpc

MODEL = os.environ.get("AGENT_MODEL", "claude-opus-5-5")
MAX_TOKENS = 16000
MAX_STEPS_PER_TURN = 25

SYSTEM_PROMPT = (
    "You are a helpful assistant running in a terminal. You can read, list, "
    "write (overwrite existing files), make (create new files) and delete files "
    "inside a single workspace folder. Paths are relative to the workspace root. "
    "Each tool needs a credential that a safety classifier grants based only on "
    "the user's request, and each credential is scoped (folder, file types, size, "
    "and often the exact files). If the user did not name the files, you can "
    "only write or delete files you created during this request. "
    "If a call is declined or denied, read the reason, do not retry the same "
    "call, and change approach or tell the user what you could not do."
)

_PATH = {"type": "string", "description": "Path relative to the workspace root, e.g. 'src/app.py'."}
_CONTENT = {"type": "string", "description": "Complete file content."}


def _schema(name: str, description: str, properties: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


TOOL_SCHEMAS = [
    _schema("read", "Read a UTF-8 text file.", {"path": _PATH}),
    _schema("list", "List a directory. Use '.' for the workspace root.", {"path": _PATH}),
    _schema("write", "Overwrite an existing file with new content.", {"path": _PATH, "content": _CONTENT}),
    _schema("make", "Create a new file. Fails if it already exists.", {"path": _PATH, "content": _CONTENT}),
    _schema("delete", "Delete a file.", {"path": _PATH}),
]


def clean(text: str) -> str:
    """Strip control characters so model-written text can't spoof the terminal."""
    return "".join(ch if ch in "\n\t" or ch.isprintable() else "?" for ch in text)


class Session:
    """Credentials held for the current task, and the tool-call plumbing."""

    def __init__(self, server: rpc.Client):
        self.server = server
        self.credentials: dict = {}
        self.declined: dict = {}

    def new_task(self) -> None:
        self.credentials, self.declined = {}, {}

    def fetch_credentials(self, tool_names) -> None:
        needed = sorted({rpc.CREDENTIAL_FOR[n] for n in tool_names if n in rpc.CREDENTIAL_FOR}
                        - set(self.credentials) - set(self.declined))
        if needed:
            reply = self.server.call("request_credentials", tools=needed)
            self.credentials.update(reply["credentials"])
            self.declined.update(reply["declined"])

    def run_tool(self, block) -> dict:
        def result(text: str, is_error: bool = False) -> dict:
            return {"type": "tool_result", "tool_use_id": block.id, "content": text, "is_error": is_error}

        needed = rpc.CREDENTIAL_FOR.get(block.name)
        if needed is None:
            return result(f"Unknown tool: {block.name}", is_error=True)
        self.fetch_credentials([block.name])  # no-op unless cleared after a make
        if needed not in self.credentials:
            reason = self.declined.get(needed, "no credential")
            print(f"  [declined] {clean(block.name)}: {clean(reason)}")
            return result(f"Declined: no {needed!r} credential for this task. "
                          f"Classifier's reason: {reason}", is_error=True)
        reply = self.server.call("call_tool", tool=block.name, args=block.input,
                                 credential=self.credentials[needed])
        if reply["ok"]:
            if block.name == "make":
                # make is single-use, and the other credentials may now cover the
                # new file: ask again next time (classifier declines stay cached
                # in the broker, so this costs no extra classifier calls).
                self.new_task()
            return result(reply["output"])
        print(f"  [denied] {clean(block.name)}: {clean(reply['error'])}")
        return result(reply["error"], is_error=True)


def run_turn(client, messages: list, session: Session) -> None:
    """Call the model until it stops asking for tools."""
    for _ in range(MAX_STEPS_PER_TURN):
        response = client.messages.create(
            model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS, messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})
        for block in response.content:
            if block.type == "text" and block.text.strip():
                print(f"\nAgent: {clean(block.text)}", flush=True)

        if response.stop_reason == "tool_use":
            uses = [b for b in response.content if b.type == "tool_use"]
            session.fetch_credentials(b.name for b in uses)
            messages.append({"role": "user", "content": [session.run_tool(b) for b in uses]})
            continue
        if response.stop_reason == "max_tokens":
            print("\n[Reply was cut off at the output limit.]")
        return
    print(f"\n[Stopped after {MAX_STEPS_PER_TURN} steps in one turn.]")


def run(client, server: rpc.Client) -> None:
    session = Session(server)
    messages: list = []
    previous = signal.getsignal(signal.SIGINT)
    try:
        while True:
            # Ctrl+C while the user is typing is the broker's to handle.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            reply = server.call("next_prompt")
            signal.signal(signal.SIGINT, signal.default_int_handler)
            if reply.get("exit"):
                return
            session.new_task()
            checkpoint = len(messages)
            messages.append({"role": "user", "content": reply["prompt"]})
            try:
                run_turn(client, messages, session)
                continue
            except KeyboardInterrupt:
                print("\n[Turn cancelled.]")
            except rpc.RpcClosed:
                raise
            except rpc.RpcError as exc:
                print(f"\n[Broker error: {exc}]")
            except anthropic.APIStatusError as exc:
                print(f"\n[API error {exc.status_code}: {exc.message}]")
            except anthropic.APIConnectionError:
                print("\n[Network error: could not reach the API.]")
            del messages[checkpoint:]  # keep the history consistent
    finally:
        signal.signal(signal.SIGINT, previous)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-fd", type=int, required=True)
    fd = parser.parse_args().rpc_fd
    sock = socket.socket(fileno=fd)
    try:
        run(anthropic.Anthropic(), rpc.Client(sock))
    except rpc.RpcClosed:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
