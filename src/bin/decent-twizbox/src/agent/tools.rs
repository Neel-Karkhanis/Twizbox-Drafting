//! Tool definitions: what tools exist, how their arguments are validated,
//! and what running each one actually does.
//!
//! To add a new tool: add an entry in [`Agent::build_tools`], a case in
//! [`Agent::validate_tool`], a case in [`Agent::dispatch_tool`], and
//! the `tool_*` method that implements it. Everything else (parsing model
//! output, prompting, approval, history) is oblivious to the tool set.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use serde_json::{Map, Value, json};
use walkdir::WalkDir;

use super::{Agent, AgentConfig, ApprovalPolicy};
use crate::helpers::clip;

mod encrypt;
mod sctx;

const IGNORED_PATH_NAMES: &[&str] = &[
    ".git",
    ".twizbox",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    // /pkg, /sysroot, and /initrd hold the entire Twizzler userspace image
    // under QEMU -- a recursive walk that descends into any of these can
    // touch gigabytes of on-disk data (see SESSION_EXAMINED_BUDGET_BYTES
    // below) while returning a handful of matches. Pruned from every walk
    // via has_ignored_component/filter_entry, not just filtered out of
    // results after the fact, so we never pay the enumeration cost either.
    "pkg",
    "sysroot",
    "initrd",
];

/// Per-call cap on how many bytes of any single file `read_file` or
/// `patch_file` will pull into memory (and, in `search` content mode, how
/// much of a matched file is actually buffered for line scanning). Well
/// above any real source file; only bites on the pathological case (a huge
/// log, a binary mistaken for text) that used to be read in full. Distinct
/// from `SESSION_EXAMINED_BUDGET_BYTES`: this bounds one in-process
/// allocation, that bounds cumulative disk bytes touched all session.
const MAX_FILE_READ_BYTES: u64 = 2 * 1024 * 1024;

/// Session-wide cap on cumulative bytes "examined" while walking the
/// filesystem: every directory entry enumerated (a fixed per-entry cost,
/// `DIR_ENTRY_EXAMINED_COST`) and every file encountered (its on-disk size,
/// via `metadata().len()`) -- whether or not that file's content ends up in
/// a tool result. This is the actual failure mode: a `search` can walk
/// gigabytes of `/pkg` and return 200 bytes of matches, and on this
/// environment's pager (QEMU guest, ~11.5GB, page cache never reclaimed)
/// the walk itself is what stays resident, not the returned bytes. So this
/// is charged as the walk proceeds (`charge_examined`, checked inside the
/// loop every iteration), not once before or after the call. Set well under
/// total guest memory to leave real headroom for everything else running.
pub(super) const SESSION_EXAMINED_BUDGET_BYTES: u64 = 300 * 1024 * 1024;

/// Cap on examined bytes within a single tool call, independent of
/// `SESSION_EXAMINED_BUDGET_BYTES` -- so one runaway `search` or
/// `list_files` call can't spend the entire session budget by itself,
/// leaving nothing for the rest of the conversation.
const PER_CALL_EXAMINED_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

/// Fixed cost charged against the examined-bytes budget for enumerating one
/// directory (as opposed to a file, which is charged its actual on-disk
/// size). Directories don't have a meaningful "size on disk" the way files
/// do, but listing one is not free either, so it still counts.
const DIR_ENTRY_EXAMINED_COST: u64 = 4096;

/// Cap on raw directory entries `list_files` will enumerate before sorting,
/// independent of the 200-entry cap on what's actually shown -- protects
/// against a directory with an enormous number of entries, not just a
/// large-but-reasonable one. Kept alongside the byte budget above: this
/// bounds entry *count* (and thus loop iterations / sort cost), the byte
/// budget bounds cumulative disk bytes touched.
const MAX_LIST_SCAN: usize = 5000;

#[derive(Debug, Clone)]
pub(super) struct ToolInfo {
    pub(super) schema: BTreeMap<&'static str, &'static str>,
    pub(super) risky: bool,
    pub(super) description: &'static str,
}

impl Agent {
    /// Provisions a new persistent Twizzler object holding `key`, created
    /// with `prot` as its default protections (`ObjectCreate::def_prot`),
    /// and returns its `ObjID`. This is the operator-driven provisioning
    /// path (`twizbox --provision-key` / `--key-prot`, see `main.rs`) --
    /// it's the *only* way key bytes enter the system; the running agent
    /// and the model only ever see the resulting `ObjID`, never the bytes.
    pub fn provision_key(
        key: &[u8],
        prot: twizzler_abi::object::Protections,
    ) -> Result<(
        twizzler::object::ObjID,
        twizzler::object::ObjID,
        twizzler::object::ObjID,
    )> {
        encrypt::provision(key, prot)
    }

    /// Operator diagnostic (`twizbox --diagnose-key <OBJID>`, see `main.rs`):
    /// prints `DIAG:`-prefixed lines observing whether this process can
    /// actually read the given key object's bytes. Never called by the
    /// agent or the model. See `agent::tools::encrypt::diagnose`.
    pub fn diagnose_key(id: twizzler::object::ObjID) {
        encrypt::diagnose(id);
    }

    /// Operator diagnostic (`twizbox --diagnose-sctx`, see `main.rs`):
    /// prints `DIAG:`-prefixed lines observing this process's active
    /// security-context id and whether it resolves to a `SecCtx`. Never
    /// called by the agent or the model. See `agent::tools::sctx::diagnose`.
    pub fn diagnose_sctx() {
        sctx::diagnose();
    }

    /// Configures the key object the `encrypt` tool reads from, for the
    /// lifetime of this process. Call once, before constructing the first
    /// `Agent` (see `main.rs`) -- delegated child agents (`tool_delegate`)
    /// share this same process-wide configuration rather than each needing
    /// their own, and there is deliberately no way for a tool call to
    /// change it later. See `agent::tools::encrypt::configure_key_object`.
    pub fn configure_key_object(key_object: Option<twizzler::object::ObjID>) {
        encrypt::configure_key_object(key_object);
    }

    /// Operator provisioning (`twizbox --provision-routine`): writes the
    /// ChaCha20 routine blob into a new persistent, capability-sealed object
    /// and returns `(routine_id, signing_key_id, verifying_key_id,
    /// entry_offset, blob_len)`. Never called by the agent or the model.
    pub fn provision_routine(
        prot: twizzler_abi::object::Protections,
    ) -> Result<(
        twizzler::object::ObjID,
        twizzler::object::ObjID,
        twizzler::object::ObjID,
        u64,
        usize,
    )> {
        encrypt::provision_routine(encrypt::routine_blob(), prot)
    }

    /// Operator provisioning (`twizbox --provision-io`): creates the two
    /// agent-owned RW I/O objects the call path marshals plaintext/ciphertext
    /// through. Returns `(input_id, output_id)`.
    pub fn provision_io() -> Result<(twizzler::object::ObjID, twizzler::object::ObjID)> {
        encrypt::provision_io()
    }

    /// Operator provisioning (`twizbox --provision-stack`): creates the private
    /// stack object the routine runs its frame on, sealed with a fresh keypair.
    /// Returns `(stack_id, signing_key_id, verifying_key_id, usable_size)`.
    /// Never called by the agent or the model.
    pub fn provision_stack(
        prot: twizzler_abi::object::Protections,
    ) -> Result<(
        twizzler::object::ObjID,
        twizzler::object::ObjID,
        twizzler::object::ObjID,
        usize,
    )> {
        encrypt::provision_stack(prot)
    }

    /// Configures the routine object + entry offset the `encrypt` tool enters.
    /// Call once, before constructing the first `Agent` (see `main.rs`).
    pub fn configure_routine(id: Option<twizzler::object::ObjID>, entry: Option<u64>) {
        encrypt::configure_routine(id, entry);
    }

    /// Configures the agent-owned input/output objects. Call once at startup.
    pub fn configure_io(
        input: Option<twizzler::object::ObjID>,
        output: Option<twizzler::object::ObjID>,
    ) {
        encrypt::configure_io(input, output);
    }

    /// Configures the private stack object the routine runs on. Call once at
    /// startup (see `main.rs` / `--stack-object`).
    pub fn configure_stack(stack: Option<twizzler::object::ObjID>) {
        encrypt::configure_stack(stack);
    }

    /// Operator diagnostic (`twizbox --diagnose-stack-residue <TEXT>`): runs the
    /// real encrypt call path, then scans the private stack, the caller thread
    /// stack, and the caller-saved GPRs for key/keystream residue. Prints
    /// `RESIDUE:`-prefixed lines. Never invoked by the model. See
    /// `agent::tools::encrypt::diagnose_stack_residue`.
    pub fn diagnose_stack_residue(message: &str) {
        encrypt::diagnose_stack_residue(message.as_bytes());
    }

    /// Operator diagnostic (`twizbox --diagnose-provision-residue`): measures
    /// where the provisioning `build_secure` capability ends up and whether the
    /// throwaway context is left attached. See `encrypt::diagnose_provision_residue`.
    pub fn diagnose_provision_residue() {
        encrypt::diagnose_provision_residue();
    }

    /// Operator provisioning (`twizbox --provision-keyctx`): mints the three
    /// gated capabilities (routine READ|EXEC gated to the entry, key READ, stack
    /// READ|WRITE) into a fresh KeyCtx, prints its `ObjID`, and verifies each
    /// cap's signature. Returns the KeyCtx `ObjID`. Never called by the model.
    pub fn provision_keyctx(
        routine_obj: twizzler::object::ObjID,
        key_obj: twizzler::object::ObjID,
        stack_obj: twizzler::object::ObjID,
        routine_sk: twizzler::object::ObjID,
        key_sk: twizzler::object::ObjID,
        stack_sk: twizzler::object::ObjID,
    ) -> Result<twizzler::object::ObjID> {
        encrypt::provision_keyctx(routine_obj, key_obj, stack_obj, routine_sk, key_sk, stack_sk)
    }

    /// Configures the KeyCtx object id for this process (does NOT attach it).
    /// Call once at startup (see `main.rs` / `--keyctx-object`).
    pub fn configure_keyctx(keyctx: Option<twizzler::object::ObjID>) {
        encrypt::configure_keyctx(keyctx);
    }

    /// Operator diagnostic (`twizbox --diagnose-encrypt-keyctx <TEXT>`, Phase
    /// 2b+2e): attach the KeyCtx, run the encrypt path, and post-return read the
    /// key. See `encrypt::diagnose_encrypt_keyctx`.
    pub fn diagnose_encrypt_keyctx(message: &str) {
        encrypt::diagnose_encrypt_keyctx(message.as_bytes());
    }

    /// Operator diagnostic (`twizbox --diagnose-planted-read-keyctx`, Phase 2c):
    /// attach the KeyCtx, then read the key object from ordinary agent code.
    pub fn diagnose_planted_read_keyctx() {
        encrypt::diagnose_planted_read_keyctx();
    }

    /// Operator diagnostic (`twizbox --diagnose-planted-jump-keyctx`, Phase 2d):
    /// attach the KeyCtx, then call into the routine past its gated entry.
    pub fn diagnose_planted_jump_keyctx() {
        encrypt::diagnose_planted_jump_keyctx();
    }

    /// Operator diagnostic (`twizbox --diagnose-encrypt <TEXT>`): runs the real
    /// `encrypt_in_ctx` call path (map routine object, transfer control into
    /// the blob at the configured entry, marshal through the I/O objects) on
    /// `message` and returns the ciphertext hex. Exists to exercise the call
    /// path deterministically without a live model; the key/routine/I/O
    /// objects must already be configured. Never invoked by the model.
    pub fn encrypt_diagnose(message: &str) -> Result<String> {
        let ciphertext = encrypt::encrypt_in_ctx(message.as_bytes())?;
        Ok(encrypt::to_hex(&ciphertext))
    }

    pub(super) fn build_tools(depth: usize, max_depth: usize) -> BTreeMap<&'static str, ToolInfo> {
        let mut tools = BTreeMap::new();
        tools.insert(
            "list_files",
            ToolInfo {
                schema: BTreeMap::from([("path", "str='.'")]),
                risky: false,
                description: "List files in the workspace.",
            },
        );
        tools.insert(
            "read_file",
            ToolInfo {
                schema: BTreeMap::from([("path", "str"), ("start", "int=1"), ("end", "int=200")]),
                risky: false,
                description: "Read a UTF-8 file by line range.",
            },
        );
        tools.insert(
            "search",
            ToolInfo {
                schema: BTreeMap::from([
                    ("pattern", "str"),
                    ("path", "str"),
                    ("mode", "str='filename'"),
                    ("max_depth", "int=6"),
                    ("max_results", "int=100"),
                    ("timeout", "int=10"),
                ]),
                risky: false,
                description: "Search an explicit subdirectory for matching filenames (mode='filename', default) or, if explicitly requested, matching file contents (mode='content'). path must be a real subdirectory, not '.' or '/'. Bounded by max_depth, max_results, a byte budget, and a wall-clock timeout; results are truncated rather than exhaustive on a large tree.",
            },
        );
        tools.insert(
            "current_dir",
            ToolInfo {
                schema: BTreeMap::new(),
                risky: false,
                description: "Return the agent's current working directory and workspace root. Use this instead of assuming -- the value is also restated in the system prompt every turn.",
            },
        );
        tools.insert(
            "write_file",
            ToolInfo {
                schema: BTreeMap::from([("path", "str"), ("content", "str")]),
                risky: true,
                description: "Write a text file, replacing it entirely. Prefer patch_file for existing files.",
            },
        );
        tools.insert(
            "patch_file",
            ToolInfo {
                schema: BTreeMap::from([("path", "str"), ("old_text", "str"), ("new_text", "str")]),
                risky: true,
                description: "Replace one exact text block in a file. Prefer this over write_file for existing files.",
            },
        );
        tools.insert(
            "encrypt",
            ToolInfo {
                schema: BTreeMap::from([("message", "str")]),
                risky: false,
                description: "Encrypt a message with repeating-key XOR and return the ciphertext as hex. The key is not an argument: it's read from the Twizzler key object the agent was started with (--key-object), never chosen by the model. Not cryptographically secure -- a toy cipher, not for protecting real secrets. Symmetric: hex-decoding the ciphertext and running this again with the same key object recovers the message, but this tool only encrypts.",
            },
        );
        if depth < max_depth {
            tools.insert(
                "delegate",
                ToolInfo {
                    schema: BTreeMap::from([("task", "str"), ("max_steps", "int=3")]),
                    risky: false,
                    description: "Ask a bounded read-only child agent to investigate.",
                },
            );
        }
        tools
    }

    /// Maps `self.tools`' informal schema (`"str"`, `"str='.'"`, `"int=1"`,
    /// ...) into JSON-Schema `ToolSpec`s for the native `tools` request
    /// field. A field with no `=default` is required; `int`/anything else
    /// maps to `integer`/`string`. Same tool set as the legacy XML path --
    /// only how it's described to the model changes.
    pub(super) fn tool_specs(&self) -> Vec<crate::model::ToolSpec> {
        self.tools
            .iter()
            .map(|(name, tool)| {
                let mut properties = Map::new();
                let mut required = Vec::new();
                for (arg_name, spec) in &tool.schema {
                    let type_part = spec.split('=').next().unwrap_or(*spec);
                    let json_type = if type_part == "int" { "integer" } else { "string" };
                    properties.insert((*arg_name).to_string(), json!({"type": json_type}));
                    if !spec.contains('=') {
                        required.push(Value::String((*arg_name).to_string()));
                    }
                }
                crate::model::ToolSpec {
                    name: (*name).to_string(),
                    description: tool.description.to_string(),
                    parameters: json!({
                        "type": "object",
                        "properties": Value::Object(properties),
                        "required": required,
                    }),
                }
            })
            .collect()
    }

    pub(super) fn tool_example(name: &str) -> &'static str {
        match name {
            "list_files" => r#"<tool>{"name":"list_files","args":{"path":"."}}</tool>"#,
            "read_file" => {
                r#"<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>"#
            }
            "search" => {
                r#"<tool>{"name":"search","args":{"pattern":"binary_search","path":"src","mode":"filename"}}</tool>"#
            }
            "current_dir" => r#"<tool>{"name":"current_dir","args":{}}</tool>"#,
            "run_shell" => {
                r#"<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>"#
            }
            "write_file" => {
                "<tool name=\"write_file\" path=\"binary_search.py\"><content>def binary_search(nums, target):\n    return -1\n</content></tool>"
            }
            "patch_file" => {
                "<tool name=\"patch_file\" path=\"binary_search.py\"><old_text>return -1</old_text><new_text>return mid</new_text></tool>"
            }
            "delegate" => {
                r#"<tool>{"name":"delegate","args":{"task":"inspect README.md","max_steps":3}}</tool>"#
            }
            "encrypt" => r#"<tool>{"name":"encrypt","args":{"message":"attack at dawn"}}</tool>"#,
            _ => "",
        }
    }

    pub(super) fn validate_tool(&self, name: &str, args: &Map<String, Value>) -> Result<()> {
        match name {
            "list_files" => {
                let path = self.path(Self::str_arg(args, "path").unwrap_or("."))?;
                if !path.is_dir() {
                    bail!("path is not a directory");
                }
            }
            "read_file" => {
                let path = self.path(Self::required_str(args, "path")?)?;
                if !path.is_file() {
                    bail!("path is not a file");
                }
                let start = Self::int_arg(args, "start", 1)?;
                let end = Self::int_arg(args, "end", 200)?;
                if start < 1 || end < start {
                    bail!("invalid line range");
                }
            }
            "search" => {
                let pattern = Self::str_arg(args, "pattern").unwrap_or("").trim();
                if pattern.is_empty() {
                    bail!("pattern must not be empty");
                }
                let raw_path = Self::required_str(args, "path")?.trim();
                if raw_path.is_empty() || raw_path == "." || raw_path == "/" {
                    bail!(
                        "search requires an explicit subdirectory in path (not \".\" or \"/\"); \
                         narrow it, e.g. \"src\""
                    );
                }
                let path = self.path(raw_path)?;
                if !path.is_dir() {
                    bail!("path is not a directory");
                }
                if path == self.root.canonicalize()? {
                    bail!("search root must be a subdirectory of the workspace, not the workspace root itself");
                }
                match Self::str_arg(args, "mode").unwrap_or("filename") {
                    "filename" | "content" => {}
                    other => bail!("mode must be \"filename\" or \"content\", got {other:?}"),
                }
            }
            "run_shell" => {
                let command = Self::str_arg(args, "command").unwrap_or("").trim();
                if command.is_empty() {
                    bail!("command must not be empty");
                }
                let timeout = Self::int_arg(args, "timeout", 20)?;
                if !(1..=120).contains(&timeout) {
                    bail!("timeout must be in [1, 120]");
                }
            }
            "write_file" => {
                let path = self.path(Self::required_str(args, "path")?)?;
                if path.exists() && path.is_dir() {
                    bail!("path is a directory");
                }
                if !args.contains_key("content") {
                    bail!("missing content");
                }
            }
            "patch_file" => {
                let path = self.path(Self::required_str(args, "path")?)?;
                if !path.is_file() {
                    bail!("path is not a file");
                }
                let old_text = Self::str_arg(args, "old_text").unwrap_or("");
                if old_text.is_empty() {
                    bail!("old_text must not be empty");
                }
                if !args.contains_key("new_text") {
                    bail!("missing new_text");
                }
                let text = std::fs::read_to_string(&path)?;
                let count = text.matches(old_text).count();
                if count != 1 {
                    bail!("old_text must occur exactly once, found {count}");
                }
            }
            "delegate" => {
                if self.depth >= self.max_depth {
                    bail!("delegate depth exceeded");
                }
                let task = Self::str_arg(args, "task").unwrap_or("").trim();
                if task.is_empty() {
                    bail!("task must not be empty");
                }
            }
            "encrypt" => {
                Self::required_str(args, "message")?;
                if !encrypt::key_configured() {
                    bail!(
                        "no key object configured -- start twizbox with --key-object \
                         (provision one first with --provision-key)"
                    );
                }
                if !encrypt::routine_configured() {
                    bail!(
                        "encrypt routine/I/O not configured -- start twizbox with \
                         --routine-object/--routine-entry/--input-object/--output-object \
                         (provision them first with --provision-routine and --provision-io)"
                    );
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Dispatches to the individual `tool_*` implementation. Kept separate
    /// from validation/approval (in `mod.rs`) so this match is the single
    /// place that has to change when a tool is added or removed.
    pub(super) fn dispatch_tool(&self, name: &str, args: &Map<String, Value>) -> Result<String> {
        match name {
            "list_files" => self.tool_list_files(args),
            "read_file" => self.tool_read_file(args),
            "search" => self.tool_search(args),
            "current_dir" => self.tool_current_dir(args),
            "run_shell" => self.tool_run_shell(args),
            "write_file" => self.tool_write_file(args),
            "patch_file" => self.tool_patch_file(args),
            "delegate" => self.tool_delegate(args),
            "encrypt" => self.tool_encrypt(args),
            _ => Err(anyhow!("unknown tool '{name}'")),
        }
    }

    fn path(&self, raw_path: &str) -> Result<PathBuf> {
        let raw = Path::new(raw_path);
        let absolute = if raw.is_absolute() {
            raw.to_path_buf()
        } else {
            self.root.join(raw)
        };
        let normalized = normalize_path(&absolute);
        let resolved = if normalized.exists() {
            normalized.canonicalize()?
        } else {
            canonicalize_nonexistent(&normalized)?
        };
        let root = self.root.canonicalize()?;
        if !resolved.starts_with(&root) {
            bail!("path escapes workspace: {raw_path}");
        }
        Ok(resolved)
    }

    fn tool_list_files(&self, args: &Map<String, Value>) -> Result<String> {
        let path = self.path(Self::str_arg(args, "path").unwrap_or("."))?;
        if !path.is_dir() {
            bail!("path is not a directory");
        }
        // Bounded on both entry count (`MAX_LIST_SCAN`, *before*
        // sorting/filtering -- a directory with millions of entries must
        // not force us to materialize all of them just to show 200) and
        // the shared examined-bytes budget, charged per entry as the scan
        // proceeds and checked every iteration, not once up front.
        let mut entries = Vec::new();
        let mut scanned = 0usize;
        let mut call_examined = 0u64;
        let mut truncated_reason = None;
        for entry in std::fs::read_dir(&path)? {
            let Ok(entry) = entry else { continue };
            scanned += 1;
            if scanned > MAX_LIST_SCAN {
                truncated_reason = Some("raw entry cap");
                break;
            }
            let entry_path = entry.path();
            let cost = entry
                .file_type()
                .map(|file_type| {
                    if file_type.is_dir() {
                        DIR_ENTRY_EXAMINED_COST
                    } else {
                        entry.metadata().map(|meta| meta.len()).unwrap_or(0)
                    }
                })
                .unwrap_or(DIR_ENTRY_EXAMINED_COST);
            if cost > PER_CALL_EXAMINED_BUDGET_BYTES.saturating_sub(call_examined) {
                truncated_reason = Some("per-call examined-bytes cap reached");
                break;
            }
            let granted = self.charge_examined(cost);
            call_examined += granted;
            if granted < cost {
                truncated_reason = Some("session read budget exhausted");
                break;
            }
            let ignored = entry_path
                .file_name()
                .map(|name| IGNORED_PATH_NAMES.contains(&name.to_string_lossy().as_ref()))
                .unwrap_or(false);
            if !ignored {
                entries.push(entry_path);
            }
        }
        entries.sort_by_key(|path| {
            (
                path.is_file(),
                path.file_name()
                    .map(|name| name.to_string_lossy().to_lowercase()),
            )
        });
        let total = entries.len();
        let lines = entries
            .into_iter()
            .take(200)
            .map(|entry| {
                let kind = if entry.is_dir() { "[D]" } else { "[F]" };
                let rel = entry.strip_prefix(&self.root).unwrap_or(&entry);
                format!("{kind} {}", rel.display())
            })
            .collect::<Vec<_>>();
        let mut out = if lines.is_empty() {
            "(empty)".to_string()
        } else {
            lines.join("\n")
        };
        if total > 200 {
            out.push_str(&format!("\n...[truncated: showing 200 of {total} entries]"));
        }
        if let Some(reason) = truncated_reason {
            out.push_str(&format!(
                "\n...[directory scan stopped early ({reason}) after {scanned} entries; this \
                 directory is very large, narrow the path]"
            ));
        }
        Ok(out)
    }

    fn tool_read_file(&self, args: &Map<String, Value>) -> Result<String> {
        let path = self.path(Self::required_str(args, "path")?)?;
        if !path.is_file() {
            bail!("path is not a file");
        }
        let start = Self::int_arg(args, "start", 1)?;
        let end = Self::int_arg(args, "end", 200)?;
        if start < 1 || end < start {
            bail!("invalid line range");
        }
        let file_len = path.metadata().map(|meta| meta.len()).unwrap_or(0);
        let cap = file_len.min(MAX_FILE_READ_BYTES);
        let allowed = self.charge_examined(cap);
        if allowed == 0 && file_len > 0 {
            bail!(
                "session read budget exhausted ({} bytes total); no bytes left to read {} this \
                 session -- narrow future queries, this session has already touched too much disk",
                SESSION_EXAMINED_BUDGET_BYTES,
                path.strip_prefix(&self.root).unwrap_or(&path).display()
            );
        }
        let mut buf = Vec::new();
        if let Ok(file) = std::fs::File::open(&path) {
            let mut capped = std::io::Read::take(file, allowed);
            std::io::Read::read_to_end(&mut capped, &mut buf)?;
        }
        let text = String::from_utf8_lossy(&buf).to_string();
        let body = text
            .lines()
            .enumerate()
            .skip((start - 1) as usize)
            .take((end - start + 1) as usize)
            .map(|(index, line)| format!("{:>4}: {line}", index + 1))
            .collect::<Vec<_>>()
            .join("\n");
        let mut out = format!(
            "# {}\n{body}",
            path.strip_prefix(&self.root).unwrap_or(&path).display()
        );
        if allowed < file_len {
            out.push_str(&format!(
                "\n...[file truncated: only read the first {allowed} of {file_len} bytes; lines \
                 beyond that point are not shown -- narrow the line range or read in parts]"
            ));
        }
        Ok(out)
    }

    /// Bounded on every axis the VM-hang report called out: an explicit
    /// non-root, non-excluded directory (checked in `validate_tool` and
    /// again here), `max_depth`, `max_results`, a wall-clock `timeout`, and
    /// -- the fix for the actual hang -- the shared examined-bytes budget,
    /// charged for *every directory entry the walk enumerates*, not just
    /// file bytes that end up in a result. A filename-only search over a
    /// huge tree never reads a single file's content, but it still stats
    /// every entry; on this environment that stat traffic is what
    /// exhausts memory, so it's charged the same as a content read (each
    /// file's on-disk size via `metadata().len()`, each directory a fixed
    /// `DIR_ENTRY_EXAMINED_COST`). Checked and charged inside the loop on
    /// every iteration -- not once before the call -- so the walk aborts
    /// the instant the budget (session-wide or per-call) runs out, instead
    /// of after the fact. `/pkg`, `/sysroot`, `/initrd` are pruned via
    /// `filter_entry` so the walk never descends into them at all (see
    /// `IGNORED_PATH_NAMES`), rather than paying to enumerate and then
    /// discard their contents. Never shells out (no `rg` subprocess to
    /// bound separately) -- everything here is one `WalkDir` traversal we
    /// fully control.
    fn tool_search(&self, args: &Map<String, Value>) -> Result<String> {
        let pattern = Self::str_arg(args, "pattern").unwrap_or("").trim();
        if pattern.is_empty() {
            bail!("pattern must not be empty");
        }
        let raw_path = Self::required_str(args, "path")?.trim();
        if raw_path.is_empty() || raw_path == "." || raw_path == "/" {
            bail!("search requires an explicit subdirectory in path (not \".\" or \"/\")");
        }
        let path = self.path(raw_path)?;
        if !path.is_dir() {
            bail!("path is not a directory");
        }
        let root = self.root.canonicalize()?;
        if path == root {
            bail!("search root must be a subdirectory of the workspace, not the workspace root itself");
        }
        if has_ignored_component(&path, &root) {
            bail!(
                "path is excluded from search (matches one of: {}) -- these hold the entire \
                 Twizzler userspace image and are not searchable; pick a narrower, real project \
                 directory",
                IGNORED_PATH_NAMES.join(", ")
            );
        }
        let content_mode = matches!(Self::str_arg(args, "mode").unwrap_or("filename"), "content");
        let max_depth = Self::int_arg(args, "max_depth", 6)?.clamp(1, 12) as usize;
        let max_results = Self::int_arg(args, "max_results", 100)?.clamp(1, 500) as usize;
        let timeout_secs = Self::int_arg(args, "timeout", 10)?.clamp(1, 30) as u64;
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let pattern_lower = pattern.to_lowercase();

        let mut matches = Vec::new();
        let mut files_scanned = 0usize;
        let mut call_examined = 0u64;
        let mut truncated_reason = None;

        'walk: for entry in WalkDir::new(&path)
            .max_depth(max_depth)
            .into_iter()
            .filter_entry(|entry| !has_ignored_component(entry.path(), &self.root))
            .filter_map(Result::ok)
        {
            if Instant::now() >= deadline {
                truncated_reason = Some("timeout");
                break;
            }
            let entry_path = entry.path();
            let is_dir = entry.file_type().is_dir();
            let cost = if is_dir {
                DIR_ENTRY_EXAMINED_COST
            } else {
                entry_path.metadata().map(|meta| meta.len()).unwrap_or(0)
            };

            // Charged for *every* entry the walk touches -- files and
            // directories alike, matched or not -- before doing anything
            // else with it. This is the actual fix: enumerating a huge
            // tree in filename mode never reads file content, but it still
            // has to be charged, or the budget never trips.
            if cost > PER_CALL_EXAMINED_BUDGET_BYTES.saturating_sub(call_examined) {
                truncated_reason = Some("per-call examined-bytes cap reached");
                break 'walk;
            }
            let granted = self.charge_examined(cost);
            call_examined += granted;
            if granted < cost {
                truncated_reason = Some("session read budget exhausted");
                break 'walk;
            }

            if is_dir {
                continue;
            }
            files_scanned += 1;
            let rel = entry_path.strip_prefix(&self.root).unwrap_or(entry_path);

            if !content_mode {
                if rel.to_string_lossy().to_lowercase().contains(&pattern_lower) {
                    matches.push(rel.display().to_string());
                    if matches.len() >= max_results {
                        truncated_reason = Some("max_results");
                        break 'walk;
                    }
                }
                continue;
            }

            // Already charged the file's full on-disk size above; the
            // buffer we actually allocate is separately capped so one huge
            // matched file can't blow up this process's own memory even
            // when the session budget would technically allow it.
            let read_cap = cost.min(MAX_FILE_READ_BYTES);
            let Ok(file) = std::fs::File::open(entry_path) else {
                continue;
            };
            let mut buf = Vec::new();
            let mut capped = std::io::Read::take(file, read_cap);
            if std::io::Read::read_to_end(&mut capped, &mut buf).is_err() {
                continue;
            }
            let text = String::from_utf8_lossy(&buf);
            for (number, line) in text.lines().enumerate() {
                if line.to_lowercase().contains(&pattern_lower) {
                    matches.push(format!("{}:{}:{line}", rel.display(), number + 1));
                    if matches.len() >= max_results {
                        truncated_reason = Some("max_results");
                        break 'walk;
                    }
                }
                if Instant::now() >= deadline {
                    truncated_reason = Some("timeout");
                    break 'walk;
                }
            }
        }

        let mut out = if matches.is_empty() {
            "(no matches)".to_string()
        } else {
            matches.join("\n")
        };
        if let Some(reason) = truncated_reason {
            let used = SESSION_EXAMINED_BUDGET_BYTES - self.examined_remaining();
            out.push_str(&format!(
                "\n...[search stopped early ({reason}) after scanning {files_scanned} files, \
                 {call_examined} bytes examined this call, {used}/{SESSION_EXAMINED_BUDGET_BYTES} \
                 bytes examined this session; narrow path/pattern, lower max_depth, or raise limits]"
            ));
            if reason == "session read budget exhausted" {
                out.push_str(
                    "\nThe session-wide read budget is exhausted for the rest of this session -- \
                     you must narrow future queries (specific, small subdirectories only) rather \
                     than retrying broad ones.",
                );
            }
        }
        Ok(out)
    }

    fn tool_current_dir(&self, _args: &Map<String, Value>) -> Result<String> {
        Ok(format!(
            "cwd: {}\nworkspace_root: {}",
            self.workspace.cwd.display(),
            self.root.display()
        ))
    }

    /// Reserves up to `want` bytes from the session-wide examined-bytes
    /// budget shared by every traversal/read path (`list_files`, `search`,
    /// `read_file`, `patch_file`). Returns the number of bytes actually
    /// reserved -- less than `want` (possibly 0) once the budget starts
    /// running out, telling the caller to stop rather than keep walking or
    /// allocate more. `Cell`, not a counter passed around, because most
    /// `tool_*` methods take `&self`, and this is the one piece of state
    /// they all need to share without becoming `&mut self`. Session-wide
    /// (not reset per turn or per `ask()` call) because the failure mode
    /// this exists to prevent -- exhausting the ~11.5GB QEMU guest's memory
    /// through a pager that doesn't reclaim page cache -- accumulates over
    /// the life of the whole run, not any single request. Charged for
    /// bytes *examined* (every directory entry enumerated, every file's
    /// on-disk size) as the walk proceeds, not bytes returned in the tool
    /// result -- a filename-only search over a huge tree never returns
    /// more than a few matches, but it still has to stat every entry.
    fn charge_examined(&self, want: u64) -> u64 {
        let remaining = self.examined_budget.get();
        let take = want.min(remaining);
        self.examined_budget.set(remaining - take);
        take
    }

    fn examined_remaining(&self) -> u64 {
        self.examined_budget.get()
    }

    fn tool_run_shell(&self, args: &Map<String, Value>) -> Result<String> {
        let command = Self::str_arg(args, "command").unwrap_or("").trim();
        if command.is_empty() {
            bail!("command must not be empty");
        }
        let timeout = Self::int_arg(args, "timeout", 20)?;
        if !(1..=120).contains(&timeout) {
            bail!("timeout must be in [1, 120]");
        }
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(command)
            .current_dir(&self.root)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| anyhow!("failed to run command: {command}: {error}"))?;
        let deadline = Instant::now() + Duration::from_secs(timeout as u64);
        loop {
            if child.try_wait()?.is_some() {
                let output = child.wait_with_output()?;
                return Ok(format_command_output(
                    output.status.code().unwrap_or(-1),
                    &output.stdout,
                    &output.stderr,
                ));
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let output = child.wait_with_output()?;
                return Ok(format!(
                    "{}\n{}",
                    format_command_output(
                        output.status.code().unwrap_or(-1),
                        &output.stdout,
                        &output.stderr
                    ),
                    "error: command timed out"
                ));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn tool_write_file(&self, args: &Map<String, Value>) -> Result<String> {
        let path = self.path(Self::required_str(args, "path")?)?;
        let content = Self::value_to_string(
            args.get("content")
                .ok_or_else(|| anyhow!("missing content"))?,
        );
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, &content)?;
        Ok(format!(
            "wrote {} ({} chars)",
            path.strip_prefix(&self.root).unwrap_or(&path).display(),
            content.chars().count()
        ))
    }

    fn tool_patch_file(&self, args: &Map<String, Value>) -> Result<String> {
        let path = self.path(Self::required_str(args, "path")?)?;
        if !path.is_file() {
            bail!("path is not a file");
        }
        let old_text = Self::str_arg(args, "old_text").unwrap_or("");
        if old_text.is_empty() {
            bail!("old_text must not be empty");
        }
        let new_text = Self::value_to_string(
            args.get("new_text")
                .ok_or_else(|| anyhow!("missing new_text"))?,
        );
        // Unlike read_file, this can't cap-and-truncate the read: the
        // exact-match uniqueness check and the write-back both need the
        // real, complete file, and patching a truncated in-memory copy
        // back to disk would silently destroy everything past the cut.
        // So an oversized file is a hard refusal, not a truncation.
        let file_len = path.metadata().map(|meta| meta.len()).unwrap_or(0);
        if file_len > MAX_FILE_READ_BYTES {
            bail!(
                "file is too large to patch safely ({file_len} bytes, limit \
                 {MAX_FILE_READ_BYTES}); patch_file needs the whole file in memory to guarantee \
                 an exact, unique match before writing it back"
            );
        }
        if self.charge_examined(file_len) < file_len {
            bail!(
                "session read budget exhausted ({SESSION_EXAMINED_BUDGET_BYTES} bytes total); \
                 cannot safely patch {} this session",
                path.strip_prefix(&self.root).unwrap_or(&path).display()
            );
        }
        let text = std::fs::read_to_string(&path)?;
        let count = text.matches(old_text).count();
        if count != 1 {
            bail!("old_text must occur exactly once, found {count}");
        }
        std::fs::write(&path, text.replacen(old_text, &new_text, 1))?;
        Ok(format!(
            "patched {}",
            path.strip_prefix(&self.root).unwrap_or(&path).display()
        ))
    }

    fn tool_delegate(&self, args: &Map<String, Value>) -> Result<String> {
        if self.depth >= self.max_depth {
            bail!("delegate depth exceeded");
        }
        let task = Self::str_arg(args, "task").unwrap_or("").trim();
        if task.is_empty() {
            bail!("task must not be empty");
        }
        let mut child = Agent::new(
            Arc::clone(&self.model_client),
            self.workspace.clone(),
            self.session_store.clone(),
            None,
            AgentConfig {
                approval_policy: ApprovalPolicy::Auto,
                max_steps: Self::int_arg(args, "max_steps", 20)? as usize,
                max_new_tokens: self.max_new_tokens,
                depth: self.depth + 1,
                max_depth: self.max_depth,
                read_only: true,
            },
        )?;
        child.session.memory.task = task.to_string();
        child.session.memory.notes = vec![clip(self.history_text(), 300)];
        Ok(format!("delegate_result:\n{}", child.ask(task)?))
    }

    /// Encrypts `message` (of any bit length -- it's read as raw UTF-8
    /// bytes, not a fixed-width integer) with repeating-key XOR (see
    /// [`encrypt::encrypt_in_ctx`]) and returns the ciphertext as hex, since
    /// raw ciphertext bytes are generally not valid UTF-8 and can't be
    /// handed back as a plain tool-result string.
    ///
    /// The key itself never comes from `args`, and never comes back to this
    /// function either: [`encrypt::encrypt_in_ctx`] resolves the configured
    /// key object and does the XOR internally, so this method never sees
    /// key bytes at all. The key is provisioned and configured out-of-band
    /// by an operator (see `encrypt::provision` and `--key-object` in
    /// `main.rs`) -- the model has no way to choose or even see it.
    fn tool_encrypt(&self, args: &Map<String, Value>) -> Result<String> {
        let message = Self::required_str(args, "message")?;
        let ciphertext = encrypt::encrypt_in_ctx(message.as_bytes())?;
        Ok(format!(
            "ciphertext (hex, {} bits): {}",
            message.len() * 8,
            encrypt::to_hex(&ciphertext)
        ))
    }

    fn str_arg<'a>(args: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
        args.get(key).and_then(Value::as_str)
    }

    fn required_str<'a>(args: &'a Map<String, Value>, key: &str) -> Result<&'a str> {
        Self::str_arg(args, key).ok_or_else(|| anyhow!("missing {key}"))
    }

    fn int_arg(args: &Map<String, Value>, key: &str, default: i64) -> Result<i64> {
        match args.get(key) {
            None | Some(Value::Null) => Ok(default),
            Some(Value::Number(number)) => number
                .as_i64()
                .ok_or_else(|| anyhow!("{key} must be an integer")),
            Some(Value::String(text)) => text
                .parse::<i64>()
                .map_err(|_| anyhow!("{key} must be an integer")),
            _ => bail!("{key} must be an integer"),
        }
    }

    fn value_to_string(value: &Value) -> String {
        value
            .as_str()
            .map(ToString::to_string)
            .unwrap_or_else(|| value.to_string())
    }
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn canonicalize_nonexistent(path: &Path) -> Result<PathBuf> {
    let mut probe = path;
    let mut tail = Vec::new();
    while !probe.exists() {
        let Some(parent) = probe.parent() else {
            bail!("path does not have an existing parent: {}", path.display());
        };
        if let Some(name) = probe.file_name() {
            tail.push(name.to_os_string());
        }
        if parent == probe {
            bail!("path does not have an existing parent: {}", path.display());
        }
        probe = parent;
    }
    let mut resolved = probe.canonicalize()?;
    for part in tail.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}


fn has_ignored_component(path: &Path, root: &Path) -> bool {
    path.strip_prefix(root)
        .unwrap_or(path)
        .components()
        .any(|component| {
            IGNORED_PATH_NAMES.contains(&component.as_os_str().to_string_lossy().as_ref())
        })
}

fn format_command_output(exit_code: i32, stdout: &[u8], stderr: &[u8]) -> String {
    let stdout = String::from_utf8_lossy(stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(stderr).trim().to_string();
    [
        format!("exit_code: {exit_code}"),
        "stdout:".to_string(),
        if stdout.is_empty() {
            "(empty)".to_string()
        } else {
            stdout
        },
        "stderr:".to_string(),
        if stderr.is_empty() {
            "(empty)".to_string()
        } else {
            stderr
        },
    ]
    .join("\n")
}
