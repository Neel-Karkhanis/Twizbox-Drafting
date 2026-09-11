//! Operator diagnostic for this process's active security context
//! (`twizbox --diagnose-sctx`, never called by the agent or the model).
//!
//! Exists to answer, empirically, a question the `encrypt` tool's own
//! doc comments leave open (see `agent::tools::encrypt::provision` and
//! `::diagnose`, and `SecureBuilderExt::build_secure` in
//! `twizzler-security`): is this process's active security-context id
//! actually a real, mappable `SecCtxBase` object -- the thing
//! `SecCtx::active_ctx()` (and anything built on it, like `build_secure`)
//! needs in order to work at all.

use twizzler_abi::syscall::sys_thread_active_sctx_id;
use twizzler_security::SecCtx;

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
