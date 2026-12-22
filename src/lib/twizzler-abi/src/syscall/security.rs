use twizzler_rt_abi::Result;

use super::{convert_codes_to_result, twzerr, Syscall};
use crate::{arch::syscall::raw_syscall, object::ObjID};

/// Attach to a given security context.
pub fn sys_sctx_attach(id: ObjID) -> Result<()> {
    let args = [id.parts()[0], id.parts()[1], 0, 0, 0];
    let (code, val) = unsafe { raw_syscall(Syscall::SctxAttach, &args) };
    convert_codes_to_result(code, val, |c, _| c == 1, |_, _| (), twzerr)
}

/// Make the revocation of a security context immediate.
///
/// The context object must already carry `SecCtxFlags::REVOKED` (set by whoever can write it);
/// otherwise this fails with `InvalidArgument`. That requirement is what lets the call be
/// unprivileged: it only ever enforces what the context object already says, so it can remove
/// access but never grant any. The kernel then drops its cached permissions for the context,
/// detaches it from every thread that has it attached, and unmaps every page mapped through it.
pub fn sys_sctx_revoke(id: ObjID) -> Result<()> {
    let args = [id.parts()[0], id.parts()[1], 0, 0, 0];
    let (code, val) = unsafe { raw_syscall(Syscall::SctxRevoke, &args) };
    convert_codes_to_result(code, val, |c, _| c == 1, |_, _| (), twzerr)
}
