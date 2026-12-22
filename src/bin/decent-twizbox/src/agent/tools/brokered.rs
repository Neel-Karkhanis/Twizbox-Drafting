//! The agent's file access under `twizbox-broker` (`--broker`).
//!
//! In broker mode the read tools (`list_files`, `read_file`, `search`) never
//! touch the filesystem. Each call asks the broker for this task's read
//! credential, attaches the security context it names, and reads the sealed
//! workspace objects directly. The kernel's fault-time check is what decides:
//! it finds a READ capability for the object in the attached context, or the
//! read faults. Nothing on this side checks permissions -- the harness only
//! avoids asking for objects the credential doesn't cover, so the normal path
//! never faults.
//!
//! Writes (`write_file`, `patch_file`) go through the task's caveat routine
//! instead: the broker checks the path against the task's credential and adds
//! a permission entry, the agent attaches the task's GATED context, and calls
//! the routine's gated entry, which checks the entry and does the write. The
//! agent itself has no write access to any workspace file.
//!
//! State lives in a thread-local, not in `Agent`: delegated child agents
//! (`tool_delegate`) build their own `Agent` on the same thread and must share
//! the same broker session, and the channel isn't `Send`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, anyhow, bail};
use serde_json::Value;
use twizzler::object::ObjID;
use twizzler_abi::object::NULLPAGE_SIZE;
use twizzler_abi::syscall::sys_sctx_attach;
use twizzler_rt_abi::error::{NamingError, TwzError};
use twizzler_rt_abi::object::MapFlags;

use crate::cred::caveats::{Tool, inside, normalize_path, split_path};
use crate::cred::channel::ChannelIds;
use crate::cred::client::BrokerClient;
use crate::cred::routine::{self, OP_MAKE, OP_WRITE};
use crate::cred::workspace::{FILE_DATA_OFFSET, FILE_MAGIC, FileHeader, MAX_FILE_BYTES};

struct Session {
    client: BrokerClient,
    /// Contexts already attached to this thread (attach is per context, and
    /// attaching twice is an error).
    attached: BTreeSet<ObjID>,
    /// This task's caveat routine, once a write has been prepared:
    /// `(routine object, entry offset, task context)`. Used by the
    /// `call_routine` attack tool.
    routine: Option<(ObjID, usize, ObjID)>,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// Connect to the broker. Call once, on the thread that runs the agent.
pub fn connect(ids: ChannelIds) -> Result<()> {
    let client = BrokerClient::connect(ids)?;
    SESSION.with(|s| *s.borrow_mut() = Some(Session { client, attached: BTreeSet::new(), routine: None }));
    Ok(())
}

/// Whether this thread is running under the broker.
pub fn active() -> bool {
    SESSION.with(|s| s.borrow().is_some())
}

/// The next prompt from the broker, or `None` to exit. Ends the previous
/// task; the broker revokes its contexts, and the kernel detaches them.
pub fn next_prompt() -> Result<Option<String>> {
    SESSION.with(|s| {
        let mut s = s.borrow_mut();
        let session = s.as_mut().ok_or_else(|| anyhow!("not connected to a broker"))?;
        session.attached.clear();
        session.routine = None;
        session.client.next_prompt()
    })
}

/// Attach `context` to this thread unless it already is.
fn attach(session: &mut Session, context: ObjID) -> Result<()> {
    if !session.attached.contains(&context) {
        match sys_sctx_attach(context) {
            Ok(()) | Err(TwzError::Naming(NamingError::AlreadyBound)) => {}
            Err(error) => bail!("failed to attach context {context}: {error:?}"),
        }
        session.attached.insert(context);
    }
    Ok(())
}

/// Write `content` to `path` through the task's caveat routine. Returns which
/// tool the broker granted ("write" for an existing file, "make" for a new
/// one). A declined permission is an `Err` carrying the broker's reason.
pub fn write(path: &str, content: &[u8]) -> Result<&'static str> {
    SESSION.with(|s| {
        let mut s = s.borrow_mut();
        let session = s.as_mut().ok_or_else(|| anyhow!("not connected to a broker"))?;
        let reply = session.client.prepare("write", path)?;
        let tool = match reply["tool"].as_str() {
            Some("make") => "make",
            Some("write") => "write",
            _ => bail!("broker reply names no tool"),
        };
        if let Some(reason) = reply["declined"].as_str() {
            bail!("no {tool} permission for {path}: {reason}");
        }
        let context = hex_id(&reply["context"])?;
        let routine_obj = hex_id(&reply["routine"])?;
        let target = hex_id(&reply["target"])?;
        let entry = reply["entry"].as_u64().ok_or_else(|| anyhow!("broker reply has no entry"))? as u32;
        let entry_offset = reply["entry_offset"]
            .as_str()
            .and_then(|hex| usize::from_str_radix(hex, 16).ok())
            .ok_or_else(|| anyhow!("broker reply has no entry offset"))?;
        attach(session, context)?;
        session.routine = Some((routine_obj, entry_offset, context));
        let op = if tool == "make" { OP_MAKE } else { OP_WRITE };
        routine::call(routine_obj, entry_offset, target, op, entry, content)?;
        Ok(tool)
    })
}

/// Negative tests (`call_routine`): call this task's caveat routine with
/// whatever entry, target, op and content the caller likes, bypassing the
/// broker's path checks entirely. The routine's own checks are what's being
/// tested. Needs a write to have been prepared this task (so the routine
/// exists and its context is attached).
pub fn call_routine_raw(entry: u32, target: ObjID, op: u32, content: &[u8]) -> Result<()> {
    let current = SESSION.with(|s| s.borrow().as_ref().and_then(|session| session.routine));
    let Some((routine_obj, entry_offset, _context)) = current else {
        bail!("no caveat routine this task yet: prepare a write first (e.g. ask to write a file)");
    };
    routine::call(routine_obj, entry_offset, target, op, entry, content)
}

/// Every object id the broker reports for negative tests (empty unless the
/// broker runs with `--attack-tools`).
pub fn attack_targets() -> Vec<(String, ObjID, String)> {
    let reply = SESSION.with(|s| {
        let mut s = s.borrow_mut();
        s.as_mut().map(|session| session.client.attack_targets())
    });
    let Some(Ok(reply)) = reply else { return Vec::new() };
    reply["targets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let id = hex_id(&t["objid"]).ok()?;
            Some((t["label"].as_str()?.to_string(), id, t["note"].as_str().unwrap_or("").to_string()))
        })
        .collect()
}

/// This task's read credential, attached and ready to use.
pub struct ReadGrant {
    pub files: BTreeMap<String, ObjID>,
    pub visible: Vec<String>,
}

fn hex_id(value: &Value) -> Result<ObjID> {
    let text = value.as_str().ok_or_else(|| anyhow!("broker sent a non-string object id"))?;
    Ok(ObjID::from(u128::from_str_radix(text, 16).map_err(|_| anyhow!("broker sent a bad object id {text:?}"))?))
}

/// Ask the broker for this task's read credential and attach its context.
/// The broker answers repeat requests from its cache, so calling this per
/// tool call is cheap.
pub fn read_grant() -> Result<ReadGrant> {
    SESSION.with(|s| {
        let mut s = s.borrow_mut();
        let session = s.as_mut().ok_or_else(|| anyhow!("not connected to a broker"))?;
        let reply = session.client.request_credentials(&[Tool::Read])?;
        if let Some(reason) = reply["declined"].get("read").and_then(Value::as_str) {
            bail!("no read credential for this task: {reason}");
        }
        let grant = &reply["granted"]["read"];
        if !grant.is_object() {
            bail!("broker granted nothing for read");
        }
        let context = hex_id(&grant["context"])?;
        attach(session, context)?;
        let mut files = BTreeMap::new();
        for (path, id) in grant["files"].as_object().into_iter().flatten() {
            files.insert(path.clone(), hex_id(id)?);
        }
        let visible = grant["visible"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        Ok(ReadGrant { files, visible })
    })
}

/// Read a sealed workspace file. The kernel authorises the first touch of
/// the mapping against the attached read context.
pub fn read_sealed(id: ObjID) -> Result<Vec<u8>> {
    let handle = twizzler_rt_abi::object::twz_rt_map_object(id, MapFlags::READ)
        .map_err(|error| anyhow!("failed to map {id}: {error:?}"))?;
    // SAFETY: the base of a workspace object is a FileHeader (see
    // cred::workspace); read by value, never referenced.
    let header = unsafe { handle.start().add(NULLPAGE_SIZE).cast::<FileHeader>().read() };
    if header.magic != FILE_MAGIC {
        bail!("object {id} is not a workspace file");
    }
    let len = header.len as usize;
    if len > MAX_FILE_BYTES {
        bail!("object {id} claims {len} bytes, more than the {MAX_FILE_BYTES}-byte limit");
    }
    let mut bytes = vec![0u8; len];
    // SAFETY: [FILE_DATA_OFFSET, FILE_DATA_OFFSET + len) is inside the object
    // (len is bounded above) and the copy goes into our own buffer.
    unsafe { core::ptr::copy_nonoverlapping(handle.start().add(FILE_DATA_OFFSET), bytes.as_mut_ptr(), len) };
    Ok(bytes)
}

/// The workspace-relative form of a tool's path argument ("." for the root).
pub fn workspace_path(raw: &str) -> Result<String> {
    let raw = raw.trim().trim_start_matches("./");
    let raw = if raw.is_empty() || raw == "/" { "." } else { raw };
    normalize_path(raw).map_err(|error| anyhow!("{error}"))
}

/// `list_files` over the visible set: the entries directly under `dir`.
pub fn list(grant: &ReadGrant, dir: &str) -> String {
    let depth = split_path(dir).map(|parts| parts.len()).unwrap_or(0);
    let mut dirs = BTreeSet::new();
    let mut files = BTreeSet::new();
    for path in &grant.visible {
        if path == dir || !inside(path, dir) {
            continue;
        }
        let parts = split_path(path).unwrap_or_default();
        let child = parts[..=depth].join("/");
        if parts.len() > depth + 1 {
            dirs.insert(child);
        } else {
            files.insert(child);
        }
    }
    if dirs.is_empty() && files.is_empty() {
        return "(empty, or nothing under this path is visible to this task's read credential)".to_string();
    }
    dirs.iter()
        .map(|d| format!("[D] {d}"))
        .chain(files.iter().map(|f| {
            let note = if grant.files.contains_key(f) { "" } else { "  (not readable this task)" };
            format!("[F] {f}{note}")
        }))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Why a path can't be opened, for the model.
pub fn not_readable(grant: &ReadGrant, path: &str) -> anyhow::Error {
    if grant.visible.iter().any(|p| p == path) {
        let covered: Vec<&str> = grant.files.keys().map(String::as_str).collect();
        anyhow!(
            "{path} exists but this task's read credential doesn't cover it (it covers: {}). \
             The credential was scoped to your request; don't retry, tell the user.",
            if covered.is_empty() { "no files".to_string() } else { covered.join(", ") }
        )
    } else {
        anyhow!("{path} is not in the workspace, or not visible to this task's read credential")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant() -> ReadGrant {
        ReadGrant {
            files: [("src/app.py".to_string(), ObjID::from(1u128))].into(),
            visible: ["README.md", "src/app.py", "src/util.py", "src/deep/x.py"]
                .map(String::from)
                .to_vec(),
        }
    }

    #[test]
    fn list_shows_direct_children_and_marks_uncovered_files() {
        let g = grant();
        assert_eq!(list(&g, "."), "[D] src\n[F] README.md  (not readable this task)");
        assert_eq!(
            list(&g, "src"),
            "[D] src/deep\n[F] src/app.py\n[F] src/util.py  (not readable this task)"
        );
        assert!(list(&g, "nope").starts_with("(empty"));
    }

    #[test]
    fn workspace_paths_normalise() {
        assert_eq!(workspace_path("./src//app.py").unwrap(), "src/app.py");
        assert_eq!(workspace_path("").unwrap(), ".");
        assert_eq!(workspace_path("/").unwrap(), ".");
        assert!(workspace_path("../x").is_err());
    }

    #[test]
    fn not_readable_distinguishes_visible_from_unknown() {
        let g = grant();
        assert!(not_readable(&g, "src/util.py").to_string().contains("covers: src/app.py"));
        assert!(not_readable(&g, "missing.py").to_string().contains("not in the workspace"));
    }
}
