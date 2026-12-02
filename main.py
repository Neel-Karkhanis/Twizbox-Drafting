"""Trusted entrypoint: the broker.

This process holds the signing key, the classifier and the only route to the
filesystem. It reads what the user types, then spawns the agent as a child
process that can only reach it over a socketpair:

    user ──▶ main.py (minter + verifier + backend) ◀──RPC──▶ agent.py (LLM loop)

The key is generated in memory here at startup and never leaves this process.

Run:  python main.py      (or ./run.ps1 to run it inside Docker)
"""

import os
import signal
import socket
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

import rpc
from credentials import TOOLS, Signer, task_hash
from minter import Minter, bind
from resources import PosixBackend, ResourceError
from verifier import Denied, Verifier

HERE = Path(__file__).resolve().parent
AGENT_SCRIPT = HERE / "agent.py"
KEY_ID = "classifier-v1"


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def _short(caveats: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in caveats.items() if k != "deny_names")


class Broker:
    """Answers the agent's RPC calls. One task per user prompt.

    Per task it keeps the classifier's decision for each tool (validated
    caveats, or a decline reason) and the last credential issued for it.
    Credentials are re-issued in code when the files made this task change;
    only a new single-use `make` goes back to the classifier.
    """

    def __init__(self, verifier: Verifier, minter: Minter, read_prompt, log=log):
        self.verifier = verifier
        self.minter = minter
        self.read_prompt = read_prompt
        self.log = log
        self.prompt: str | None = None
        self.templates: dict = {}  # tool -> (caveats, reasoning) or decline reason (str)
        self.issued: dict = {}     # tool -> last credential issued this task

    def begin_task(self, prompt: str) -> None:
        self.prompt = prompt
        self.templates, self.issued = {}, {}
        self.verifier.begin_task(task_hash(prompt))

    def _live(self, tool: str) -> bool:
        return tool in self.issued and not self.verifier.used_up(self.issued[tool])

    def handle(self, method: str, params: dict):
        if method == "next_prompt":
            prompt = self.read_prompt()
            if prompt is None:
                return {"exit": True}
            self.begin_task(prompt)
            return {"prompt": prompt}
        if self.prompt is None:
            raise rpc.RpcError("no task in progress")
        if method == "request_credentials":
            return self._request_credentials(params.get("tools"))
        if method == "call_tool":
            return self._call_tool(params.get("tool"), params.get("args"), params.get("credential"))
        raise rpc.RpcError(f"unknown method {method!r}")

    def _request_credentials(self, tools):
        if not (isinstance(tools, list) and tools and all(t in TOOLS for t in tools)
                and len(set(tools)) == len(tools)):
            raise ValueError(f"tools must be a non-empty list of distinct names from {TOOLS}")
        need = [t for t in tools if t not in self.templates and not self._live(t)]
        if need:
            grants, declined, reasoning = self.minter.propose(self.prompt, need)
            self.templates.update({t: (cav, reasoning) for t, cav in grants.items()})
            self.templates.update(declined)
            for tool, reason in declined.items():
                self.log(f"DECLINED {tool}: {reason}")

        credentials, declined = {}, {}
        for tool in tools:
            if tool == "make" and self._live(tool):
                credentials[tool] = self.issued[tool]
                continue
            decision = self.templates[tool]
            if isinstance(decision, str):
                declined[tool] = decision
                continue
            template, reasoning = decision
            caveats = bind(tool, template, self.verifier.created_paths)
            if isinstance(caveats, str):  # not cached: it changes once a file is made
                self.log(f"DECLINED {tool}: {caveats}")
                declined[tool] = caveats
                continue
            cred = self.issued.get(tool)
            if cred is None or cred["caveats"] != caveats or self.verifier.used_up(cred):
                cred = self.issued[tool] = self.minter.issue(self.prompt, tool, caveats, reasoning)
                self.log(f"MINTED   {tool} ({_short(caveats)}) id={cred['id'][:8]}")
            credentials[tool] = cred
            if tool == "make":
                del self.templates["make"]  # the next new file goes back to the classifier
        return {"credentials": credentials, "declined": declined}

    def _call_tool(self, tool, args, credential):
        path = args.get("path") if isinstance(args, dict) else None
        try:
            output = self.verifier.call(tool, args, credential)
        except Denied as exc:
            self.log(f"DENIED   {tool} {path!r}: {exc}")
            return {"ok": False, "error": f"Denied by the verifier ({exc.check}): {exc.detail}"}
        except (ResourceError, OSError) as exc:
            self.log(f"FAILED   {tool} {path!r}: {exc}")
            return {"ok": False, "error": f"Error: {exc}"}
        self.log(f"OK       {tool} {path!r}")
        return {"ok": True, "output": output}


def spawn_agent(child_sock: socket.socket, script: Path = AGENT_SCRIPT) -> subprocess.Popen:
    """Start the agent with only its end of the socket. It gets no stdin, so it
    can't read the user's terminal, and exec means none of our memory."""
    fd = child_sock.fileno()
    return subprocess.Popen(
        [sys.executable, str(script), "--rpc-fd", str(fd)],
        pass_fds=(fd,),
        stdin=subprocess.DEVNULL,
        env=dict(os.environ),  # needs the model API key; the signing key isn't in here
    )


def read_prompt() -> str | None:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        while True:
            text = input("\nYou: ").strip()
            if text.lower() in ("exit", "quit"):
                return None
            if text:
                return text
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    finally:
        # Ctrl+C during a turn is for the agent (it cancels the turn); the
        # broker finishes whatever call it is serving.
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def load_env_file() -> None:
    """Read KEY=value lines from .env next to this file (real env vars win)."""
    env_path = HERE / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def main() -> int:
    load_env_file()
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        print("No API key found. Copy .env.example to .env and fill in your key.")
        return 1

    import anthropic
    import classifier

    model = os.environ.get("CLASSIFIER_MODEL") or os.environ.get("AGENT_MODEL", "claude-opus-5-5")
    workspace = Path(os.environ.get("AGENT_WORKSPACE", HERE / "workspace")).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    audit_path = os.environ.get("TWIZBOX_AUDIT_LOG", HERE / "audit.jsonl")

    session_id = uuid.uuid4().hex
    signer = Signer(KEY_ID)
    verifier = Verifier({KEY_ID: signer.public_key()}, PosixBackend(workspace), session_id)
    minter = Minter(signer, session_id, classifier.make_proposer(anthropic.Anthropic(), model),
                    audit_path, warn=lambda message: log(f"WARNING  {message}"))
    broker = Broker(verifier, minter, read_prompt)

    print(f"Classifier: {model}")
    print(f"Workspace:  {workspace}")
    print(f"Audit log:  {audit_path}")
    print(f"Session:    {session_id}")
    print("Type a request. 'exit' or Ctrl+C at the prompt to quit.")

    parent_sock, child_sock = socket.socketpair()
    agent = spawn_agent(child_sock)
    child_sock.close()
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # after spawning, so the child doesn't inherit it
    try:
        rpc.serve(parent_sock, broker.handle)
    finally:
        parent_sock.close()
        try:
            agent.wait(timeout=5)
        except subprocess.TimeoutExpired:
            agent.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
