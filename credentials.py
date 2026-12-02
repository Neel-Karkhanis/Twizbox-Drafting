"""Signed capability credentials (trusted side only).

A credential is a JSON object with the fields in BODY_FIELDS plus `sig`, an
Ed25519 signature over canonical(body). There is no "valid" field: a credential
is valid iff its signature verifies and the verifier's session/task checks pass.
"""

import hashlib
import json
import secrets
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

TOOLS = ("read", "write", "make", "delete")
BODY_FIELDS = frozenset({"id", "key_id", "subject", "task_hash", "issued_at", "tool", "caveats"})


class BadCredential(Exception):
    """The credential is malformed or its signature does not verify."""


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def task_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


class Signer:
    """Holds the private key. Only ever constructed in the trusted process."""

    def __init__(self, key_id: str, private_key: Ed25519PrivateKey | None = None):
        self.key_id = key_id
        self._key = private_key or Ed25519PrivateKey.generate()

    def public_key(self) -> Ed25519PublicKey:
        return self._key.public_key()

    def issue(self, subject: str, task_hash: str, tool: str, caveats: dict) -> dict:
        body = {
            "id": secrets.token_hex(16),
            "key_id": self.key_id,
            "subject": subject,
            "task_hash": task_hash,
            "issued_at": int(time.time()),
            "tool": tool,
            "caveats": caveats,
        }
        return {**body, "sig": self._key.sign(canonical(body)).hex()}


def verify_signature(credential, public_keys: dict[str, Ed25519PublicKey]) -> dict:
    """Return the signed body, or raise BadCredential."""
    if not isinstance(credential, dict) or set(credential) != BODY_FIELDS | {"sig"}:
        raise BadCredential("credential has missing or unexpected fields")
    key_id = credential["key_id"]
    key = public_keys.get(key_id) if isinstance(key_id, str) else None
    if key is None:
        raise BadCredential(f"unknown key_id {key_id!r}")
    try:
        sig = bytes.fromhex(credential["sig"])
    except (TypeError, ValueError):
        raise BadCredential("sig is not hex") from None
    body = {k: credential[k] for k in BODY_FIELDS}
    try:
        key.verify(sig, canonical(body))
    except InvalidSignature:
        raise BadCredential("signature does not verify") from None
    return body
