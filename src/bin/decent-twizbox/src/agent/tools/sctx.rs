//! Operator diagnostic for this process's active security context
//! (`twizbox --diagnose-sctx`, never called by the agent or the model).
//!
//! Exists to answer, empirically, a question the `sign` tool's own
//! doc comments leave open (see `agent::tools::encrypt::provision` and
//! `::diagnose`, and `SecureBuilderExt::build_secure` in
//! `twizzler-security`): is this process's active security-context id
//! actually a real, mappable `SecCtxBase` object -- the thing
//! `SecCtx::active_ctx()` (and anything built on it, like `build_secure`)
//! needs in order to work at all.
//!
//! # Why there is no "enumerate my attached contexts" here
//!
//! [`diagnose`] and [`dump_sctx`] can only ever look at *one* security
//! context: the active one (whatever `sys_thread_active_sctx_id` returns),
//! or one named explicitly by `ObjID`. Neither can list the *inactive*
//! (attached-but-not-active) set, because nothing in userspace can. Checked
//! (2026-09-21), and it is a genuine absence, not an oversight in this crate:
//!
//! - The kernel tracks the set per thread as `SecCtxMgr.inner.inactive`
//!   (`BTreeMap<ObjID, SecurityContextRef>`, `src/kernel/src/security.rs:29`),
//!   but exposes no read-back of it. The only thread-control command that
//!   touches security contexts is `ThreadControl::GetActiveSctxId = 18`
//!   (`src/lib/twizzler-abi/src/syscall/thread_control.rs:65`), surfaced as
//!   `sys_thread_active_sctx_id` -- it returns the single active id and
//!   nothing about the inactive map. `SctxAttach`
//!   (`src/lib/twizzler-abi/src/syscall/mod.rs:62`) can *add* a context to
//!   that map (`sys_sctx_attach`) but there is no detach and no list syscall.
//! - The `twizzler-security` userspace API mirrors that: `SecCtx::active_ctx`
//!   (`src/lib/twizzler-security/src/sec_ctx/user.rs:51`) is just
//!   `try_from(sys_thread_active_sctx_id())`; the type has `attach` /
//!   `set_active` (`user.rs:59`/`:64`) but no enumerator over what a thread
//!   currently has attached.
//!
//! So the plan's Part A items 2-3 (enumerate every attached context and mark
//! the active one) are not implementable from here without a new kernel
//! syscall, which is out of scope. [`dump_sctx`] (item 4) is the fallback: it
//! dumps *one* context named by `ObjID`.

use twizzler::object::{MapFlags, Object, ObjID, RawObject, TypedObject};
use twizzler_abi::syscall::sys_thread_active_sctx_id;
use twizzler_security::{Cap, CtxMapItemType, SecCtx, SecCtxBase};

/// Prints the active security-context id and whether it resolves to a
/// `SecCtx`.
///
/// Deliberately calls `SecCtx::try_from` directly instead of
/// `SecCtx::active_ctx()`: `active_ctx()` (`twizzler-security/src/sec_ctx/user.rs`)
/// is `SecCtx::try_from(sys_thread_active_sctx_id())` followed by
/// `.expect("We should always be able to parse...")` -- it panics on a
/// failed resolution rather than returning it, so there is no way to
/// observe an `Err` through `active_ctx()` itself without this process
/// aborting. `try_from` is the same underlying operation, minus the
/// panic, so this is the only way to print "Ok" *or* the full `Err`
/// rather than just crashing in the `Err` case.
pub(super) fn diagnose() {
    let id = sys_thread_active_sctx_id();
    println!("DIAG: sys_thread_active_sctx_id() = {id}");

    match SecCtx::try_from(id) {
        Ok(ctx) => println!("DIAG: SecCtx::try_from({id}) = Ok({ctx})"),
        Err(error) => println!("DIAG: SecCtx::try_from({id}) = Err({error:?})"),
    }
}

/// Recovers a `Cap`'s gate for display. The `gate` field is *private* on
/// `twizzler_security::Cap` (only `target`, `accessor`, `protections`, and
/// `revocation` are `pub`), and `twizzler-security` is out of scope to
/// modify, so there is no accessor to call. `Cap` does derive `Debug`,
/// though, and `Gate`'s own derived `Debug` is a single brace-delimited
/// `Gate { offset: N, length: N, align: N }` with no nested braces -- so the
/// gate is lifted out of the whole-`Cap` `Debug` string by finding the
/// `gate: ` marker and taking up to the first `}` after it. Falls back to a
/// marker if the format ever changes rather than guessing.
fn cap_gate_debug(cap: &Cap) -> String {
    let debug = format!("{cap:?}");
    if let Some(start) = debug.find("gate: ") {
        let rest = &debug[start + "gate: ".len()..];
        if let Some(end) = rest.find('}') {
            return rest[..=end].to_string();
        }
    }
    "<gate unavailable: Cap Debug format changed>".to_string()
}

/// Maps the security-context object `id` and prints its flags, global mask,
/// and every capability it holds -- target `ObjID`, protections, and gate --
/// one `[sctx]`-prefixed line each. Run-and-exit backing for
/// `twizbox --dump-sctx <objid>` (see `main.rs`); never called by the agent
/// or the model.
///
/// This is the Part A fallback for the (non-existent) "enumerate attached
/// contexts" path -- see the module doc: it can only dump a context named
/// explicitly, not discover which ones a thread has attached. It is the same
/// read-back `provision_keyctx`'s own `verify_keyctx` does, but over an
/// arbitrary context object and printing (not signature-checking) each cap.
///
/// Reads the context's `SecCtxBase` and the `Cap`s stored after it, so it
/// only works on a context object this process can actually read (e.g. a
/// KeyCtx minted here, created with `def_prot = READ|WRITE`). If the kernel
/// denies the read under the active context, the deref faults and the thread
/// wedges rather than returning -- so the mapping address is announced and
/// stdout flushed *before* the first field is touched, matching the
/// `--diagnose-*` convention (see `encrypt::read_key_first_n`).
pub(super) fn dump_sctx(id: ObjID) {
    use std::io::Write;

    let active = sys_thread_active_sctx_id();
    println!("[sctx] dump-sctx target={:032x}", id.raw());
    println!("[sctx] active sctx (this thread) = {:032x}", active.raw());
    if id == active {
        println!("[sctx] NOTE: target IS this thread's active context");
    }

    // The map itself reads nothing (it records a MapRegion; the base-pointer
    // arithmetic below reads nothing either), so this line always prints even
    // if reading the base then faults. Mapped READ|WRITE to match how a KeyCtx
    // is created (def_prot = READ|WRITE) and how `SecCtx::try_from` maps it.
    let ctx_obj = match Object::<SecCtxBase>::map(id, MapFlags::READ | MapFlags::WRITE) {
        Ok(obj) => obj,
        Err(error) => {
            println!("[sctx] ERROR: map security-context object failed: {error:?}");
            return;
        }
    };
    println!("[sctx]   (mapped at {:p}; reading its base next)", ctx_obj.base_ptr::<u8>());
    let _ = std::io::stdout().flush();

    // First deref of the context object. Denied -> fault -> wedged thread, so
    // everything above is already on the wire.
    let base = ctx_obj.base();
    println!("[sctx]   flags = {:?}", base.flags);
    println!("[sctx]   global_mask = {:?}", base.global_mask);

    let mut count = 0usize;
    for (_target, items) in base.map.iter() {
        for item in items.iter() {
            if !matches!(item.item_type, CtxMapItemType::Cap) {
                println!("[sctx]   item type={:?} offset={:#x} (not a Cap, skipped)", item.item_type, item.offset);
                continue;
            }
            let Some(ptr) = ctx_obj.lea(item.offset, core::mem::size_of::<Cap>()) else {
                println!("[sctx]   cap offset {:#x} out of object bounds", item.offset);
                continue;
            };
            // SAFETY: insert_cap wrote a Cap at this 0x10-aligned offset.
            let cap: &Cap = unsafe { &*(ptr as *const Cap) };
            count += 1;
            println!(
                "[sctx]   cap target={:032x} accessor={:032x} prots={:?} gate={}",
                cap.target.raw(),
                cap.accessor.raw(),
                cap.protections,
                cap_gate_debug(cap),
            );
        }
    }
    println!("[sctx]   total_caps = {count}");
}
