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

const IGNORED_PATH_NAMES: &[&str] = &[
    ".git",
    ".twizbox",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
];

/// Per-call cap on how many bytes of any single file `read_file`,
/// `patch_file`, or `search` (content mode) will pull into memory. Well
/// above any real source file; only bites on the pathological case (a huge
/// log, a binary mistaken for text) that used to be read in full.
const MAX_FILE_READ_BYTES: usize = 2 * 1024 * 1024;

/// Total bytes every file-content-reading tool call may consume across the
/// whole life of one `Agent` (see `Agent::read_budget` / `charge_read_budget`
/// in the impl below) -- not per call, not per turn. Sized well under the
/// ~12GB QEMU guest this runs in, since the pager there doesn't appear to
/// reclaim page cache and this process may run for a long time.
pub(super) const SESSION_READ_BUDGET_BYTES: usize = 32 * 1024 * 1024;

/// Cap on raw directory entries `list_files` will enumerate before sorting,
/// independent of the 200-entry cap on what's actually shown -- protects
/// against a directory with an enormous number of entries, not just a
/// large-but-reasonable one.
const MAX_LIST_SCAN: usize = 5000;

#[derive(Debug, Clone)]
pub(super) struct ToolInfo {
    pub(super) schema: BTreeMap<&'static str, &'static str>,
    pub(super) risky: bool,
    pub(super) description: &'static str,
}

impl Agent {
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
        // `read_dir` is bounded to `MAX_LIST_SCAN` raw entries *before*
        // sorting/filtering -- a directory with millions of entries (a
        // stray `node_modules`, a build output dir) must not force us to
        // materialize all of them just to show the first 200.
        let mut entries = Vec::new();
        let mut scanned = 0usize;
        let mut scan_truncated = false;
        for entry in std::fs::read_dir(&path)? {
            let Ok(entry) = entry else { continue };
            scanned += 1;
            if scanned > MAX_LIST_SCAN {
                scan_truncated = true;
                break;
            }
            let entry_path = entry.path();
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
        if scan_truncated {
            out.push_str(&format!(
                "\n...[directory scan stopped after {MAX_LIST_SCAN} raw entries; this directory is very large, narrow the path]"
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
        let file_len = path.metadata().map(|meta| meta.len() as usize).unwrap_or(0);
        let cap = file_len.min(MAX_FILE_READ_BYTES);
        let allowed = self.charge_read_budget(cap);
        if allowed == 0 && file_len > 0 {
            bail!(
                "session read budget exhausted ({} bytes total); no bytes left to read {} this \
                 session -- start a new session or read fewer/smaller files",
                SESSION_READ_BUDGET_BYTES,
                path.strip_prefix(&self.root).unwrap_or(&path).display()
            );
        }
        let mut buf = Vec::new();
        if let Ok(file) = std::fs::File::open(&path) {
            let mut capped = std::io::Read::take(file, allowed as u64);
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
    /// non-root directory (checked in `validate_tool`), `max_depth`,
    /// `max_results`, a wall-clock `timeout`, and (in content mode) the
    /// shared session read budget charged per file via
    /// `charge_read_budget`. Filename matching is the default; content
    /// matching is opt-in via `mode="content"` and is the only mode that
    /// reads file bytes at all. Never shells out (no `rg` subprocess to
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
        let content_mode = matches!(Self::str_arg(args, "mode").unwrap_or("filename"), "content");
        let max_depth = Self::int_arg(args, "max_depth", 6)?.clamp(1, 12) as usize;
        let max_results = Self::int_arg(args, "max_results", 100)?.clamp(1, 500) as usize;
        let timeout_secs = Self::int_arg(args, "timeout", 10)?.clamp(1, 30) as u64;
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let pattern_lower = pattern.to_lowercase();

        let mut matches = Vec::new();
        let mut files_scanned = 0usize;
        let mut truncated_reason = None;

        'walk: for entry in WalkDir::new(&path)
            .max_depth(max_depth)
            .into_iter()
            .filter_map(Result::ok)
        {
            if Instant::now() >= deadline {
                truncated_reason = Some("timeout");
                break;
            }
            let entry_path = entry.path();
            if !entry.file_type().is_file() || has_ignored_component(entry_path, &self.root) {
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

            let file_len = entry_path.metadata().map(|meta| meta.len() as usize).unwrap_or(0);
            let allowed = self.charge_read_budget(file_len.min(MAX_FILE_READ_BYTES));
            if allowed == 0 {
                truncated_reason = Some("session read budget exhausted");
                break 'walk;
            }
            let Ok(file) = std::fs::File::open(entry_path) else {
                continue;
            };
            let mut buf = Vec::new();
            let mut capped = std::io::Read::take(file, allowed as u64);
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
            out.push_str(&format!(
                "\n...[search truncated: stopped early ({reason}) after scanning {files_scanned} \
                 files; narrow path/pattern or raise limits for more]"
            ));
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

    /// Reserves up to `want` bytes from the session-wide read budget shared
    /// by every tool that reads file contents (`read_file`, `patch_file`,
    /// `search` in content mode). Returns the number of bytes actually
    /// reserved -- less than `want` (possibly 0) once the budget starts
    /// running out, telling the caller to stop reading rather than
    /// allocate more. `Cell`, not a counter passed around, because most
    /// `tool_*` methods take `&self`, and this is the one piece of state
    /// they all need to share without becoming `&mut self`. Session-wide
    /// (not reset per turn or per `ask()` call) because the failure mode
    /// this exists to prevent -- exhausting the ~12GB QEMU guest's memory
    /// through a pager that doesn't reclaim page cache -- accumulates over
    /// the life of the whole run, not any single request.
    fn charge_read_budget(&self, want: usize) -> usize {
        let remaining = self.read_budget.get();
        let take = want.min(remaining);
        self.read_budget.set(remaining - take);
        take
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
        let file_len = path.metadata().map(|meta| meta.len() as usize).unwrap_or(0);
        if file_len > MAX_FILE_READ_BYTES {
            bail!(
                "file is too large to patch safely ({file_len} bytes, limit \
                 {MAX_FILE_READ_BYTES}); patch_file needs the whole file in memory to guarantee \
                 an exact, unique match before writing it back"
            );
        }
        if self.charge_read_budget(file_len) < file_len {
            bail!(
                "session read budget exhausted ({SESSION_READ_BUDGET_BYTES} bytes total); cannot \
                 safely patch {} this session",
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
