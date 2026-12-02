# Twizbox agent (draft)

A terminal agent whose tool calls are authorised by **signed credentials**
instead of approvals. A classifier model reads your request and proposes the
narrowest credentials the task needs. A trusted broker signs them, and every
tool call is checked against one before it touches the filesystem.

## Setup

1. Copy `.env.example` to `.env` and put your key in it.
2. Run it in the Docker sandbox (recommended):

   ```powershell
   .\run.ps1
   ```

   Or directly on a POSIX machine (macOS/Linux; the backend needs `dir_fd`,
   which Windows lacks):

   ```sh
   pip install -r requirements.txt
   python main.py
   ```

Type `exit` or press Ctrl+C at the prompt to quit. Ctrl+C during a turn cancels the turn.

Tests: `python -m pytest` (offline; both LLMs are faked).

## Processes and trust boundary

```
user ─stdin─▶ main.py  (trusted: signing key, classifier, verifier, backend)
                 ▲
                 │ socketpair, JSON-lines RPC (rpc.py)
                 ▼
              agent.py (untrusted: LLM loop; no stdin, no filesystem code, no key)
```

- `main.py` creates an Ed25519 key in memory, reads what you type, and spawns
  `agent.py` with only its end of a socketpair.
- The agent asks for `next_prompt`, then `request_credentials(tools)` for the
  tools its model wants, then `call_tool(tool, args, credential)`.
- Each prompt is a new task, with a new `task_hash`. Credentials from earlier
  tasks stop working.

## Credentials

`{id, key_id, subject, task_hash, issued_at, tool, caveats, sig}`. `sig` is
Ed25519 over the canonical JSON (sorted keys, no whitespace) of the other
fields. There is no "valid" field.

| Tool | Agent tools | Caveats |
|---|---|---|
| `read` | `read`, `list` | root, recursive, deny_names |
| `write` | `write` (existing files only) | root, recursive, allowed_suffixes, deny_names, max_bytes, content_hash? |
| `make` | `make` (new files only) | write's caveats + allow_dirs, max_uses? |
| `delete` | `delete` | root, files_only, only_created_this_task |

Every tool also takes an optional `paths` caveat: an exact list of files. All
paths are workspace-relative. A credential's `root` must be a leading run of
the path's components (`ab/x` is not inside `a`).

The minter always adds `.env .git .ssh .bashrc .zshrc .profile authorized_keys
crontab` to deny_names. The verifier applies that list to every tool, even
`delete`.

## Minting

The classifier (`classifier.py`) sees only your prompt and the requested tool
names. It never sees arguments, contents or results. Its proposal is validated
strictly (`caveats.py`), and any problem means nothing is granted. It can't set
`id`, `subject`, `task_hash`, `issued_at`, `key_id`, `sig` or `content_hash`.
Its reasoning goes to the audit log (`audit.jsonl`), keyed by credential id.

## Exact-file scoping

- **The prompt names files** ("fix src/app.py"): the classifier sets `paths` to
  those files. A requested path must match one entry exactly (case-sensitive),
  after `./` and `//` are normalised. Root, suffix and deny checks still apply.
- **The prompt names no files** ("write me a script that..."): the classifier
  grants `make` without `paths`, and the minter forces `max_uses=1`. Each file
  the agent creates is recorded. Read, write and delete credentials for that
  task get `paths` set in code to those files. If there are none yet, write and
  delete aren't issued. A second new file means asking for `make` again, which
  goes back to the classifier.
- `paths` limits opening files, not listing directories. A read credential
  with `paths=[]` can still list root.
- A grant of root `.` with `recursive: true` and no `paths` is logged as a
  warning, on screen and in the audit log.

## Verification

In `verifier.py`, the checks run in this order: the signature, then subject and
task_hash, then the tool, then max_uses, then each caveat. The error names the check that
failed, e.g. `Denied by the verifier (caveat allowed_suffixes): ...`.

## Storage backend

`resources.py` defines `ResourceBackend` (`read`/`list`/`write`/`create`/`delete`,
taking a root and a path as components) and `PosixBackend`:

- Every component is opened with `O_DIRECTORY|O_NOFOLLOW` relative to its parent's fd.
- The leaf is opened with `O_NOFOLLOW|O_NONBLOCK`, then `fstat` must show a regular file.
- All I/O goes through the fd.

A Twizzler backend would implement the same interface.

## Known limits (prototype)

- The broker and agent run as the same OS user. Real isolation needs separate
  uids or containers, so the agent can't ptrace the broker.
- POSIX has no unlink-by-fd. An outside process could swap a name between the
  check and the unlink. The agent can't, since calls are serialised.
- There is no TTL, revocation or attenuation yet. Use counts exist only as `max_uses` on `make`.

## Files

- `main.py`: trusted broker and entrypoint
- `agent.py`: untrusted LLM loop
- `rpc.py`: wire protocol, shared by both sides
- `credentials.py`: signing and verification
- `caveats.py`: caveat schemas and strict validation of classifier output
- `classifier.py`: classifier prompt and call
- `minter.py`: validates, fills in, signs and audits
- `verifier.py`: per-tool wrappers
- `resources.py`: backend interface and POSIX implementation
- `tests/`: pytest suite (every test has a timeout, set in `pytest.ini`)
