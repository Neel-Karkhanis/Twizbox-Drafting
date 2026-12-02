"""The agent process can't get at the signing key."""

import base64
import json
import socket
import textwrap
from pathlib import Path

from cryptography.hazmat.primitives import serialization

import main
from credentials import Signer

REPO = Path(main.__file__).resolve().parent
TRUSTED_MODULES = {"credentials", "minter", "verifier", "caveats", "resources", "classifier", "main"}

# Runs in the agent's place, with the same argv, env and fds spawn_agent gives
# the real agent. It imports the real agent module, then reports what it sees.
PROBE = textwrap.dedent("""
    import gc, json, os, socket, sys
    sys.path.insert(0, {repo!r})
    fd = int(sys.argv[sys.argv.index("--rpc-fd") + 1])
    import agent  # the real agent and everything it pulls in
    agent_modules = sorted(sys.modules)

    def module_values():
        out = []
        for mod in list(sys.modules.values()):
            for v in list(vars(mod).values()) if hasattr(mod, "__dict__") else []:
                if isinstance(v, (str, bytes)):
                    out.append(v.hex() if isinstance(v, bytes) else v)
        return out

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    # Even importing the trusted modules shouldn't expose a key: it exists only
    # in the broker's memory.
    import credentials, minter, verifier, main
    private_keys = sum(isinstance(o, Ed25519PrivateKey) for o in gc.get_objects())
    report = {{"env": dict(os.environ), "argv": sys.argv, "agent_modules": agent_modules,
               "values": module_values(), "private_keys": private_keys}}
    sock = socket.socket(fileno=fd)
    sock.sendall(json.dumps(report).encode())
    sock.close()
""")


def test_agent_process_cannot_see_signing_key(tmp_path, monkeypatch):
    signer = Signer("classifier-v1")  # the broker's key, alive in this process
    raw = signer._key.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
    needles = [raw.hex(), base64.b64encode(raw).decode(), raw.decode("latin-1")]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-api-key")

    probe = tmp_path / "probe.py"
    probe.write_text(PROBE.format(repo=str(REPO)))
    parent, child = socket.socketpair()
    proc = main.spawn_agent(child, script=probe)
    child.close()
    data = b""
    while chunk := parent.recv(65536):
        data += chunk
    assert proc.wait(timeout=10) == 0
    report = json.loads(data)

    haystacks = {
        "env": json.dumps(report["env"]),
        "argv": json.dumps(report["argv"]),
        "module globals": json.dumps(report["values"]),
    }
    for where, hay in haystacks.items():
        for needle in needles:
            assert needle not in hay, f"signing key found in agent {where}"
    assert report["private_keys"] == 0
    # The agent itself pulls in nothing from the trusted side.
    assert not TRUSTED_MODULES & set(report["agent_modules"])
    assert report["env"]["ANTHROPIC_API_KEY"] == "test-api-key"  # it does get what it needs
