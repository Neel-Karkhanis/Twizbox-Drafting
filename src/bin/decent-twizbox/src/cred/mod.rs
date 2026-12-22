//! Caveated credentials, enforced by the Twizzler kernel.
//!
//! This combines the Python draft's credential system (a classifier proposes
//! narrowly-scoped caveats per task, strict validation, code-only binding
//! rules) with kernel enforcement through security contexts and gates.
//!
//! # Pipeline
//!
//! 1. [`classifier`] sees only the user's prompt and the requested tool
//!    names, and proposes caveats.
//! 2. [`minter`] validates the proposal strictly ([`caveats`]), fails closed,
//!    applies the code-only [`minter::bind`] rules, and audits everything.
//! 3. The broker (trusted program, owns the workspace signing key) turns each
//!    [`minter::Grant`] into enforcement for the current task.
//!
//! # Who enforces each caveat
//!
//! | Caveat | Enforced by |
//! |---|---|
//! | `paths` (which files) | kernel: one `Cap` per file object |
//! | read vs write | kernel: `Cap.protections` |
//! | the task | kernel: `Cap.accessor` is the task's own context |
//! | `deny_names`, `root`/`recursive` | minter: resolved to an exact object set; no cap otherwise |
//! | `allowed_suffixes`, `max_bytes`, `content_hash` | the gated caveat routine |
//! | `max_uses`, `only_created_this_task` | the gated caveat routine (task state) |
//! | make / delete | the gated caveat routine (pre-made slots + manifest) |
//!
//! Reads go straight to the kernel: the agent maps a file object and the
//! fault-time check finds (or doesn't find) a READ cap in the task's
//! `ReadCtx`. Writes, makes and deletes go through the caveat routine, which
//! the agent can only enter at its gated entry, into the task's GATED
//! `TaskCtx` -- the only context holding write caps for workspace objects.
//!
//! # Processes
//!
//! ```text
//! user --stdin--> twizbox-broker   (trusted: signing key, classifier, minter)
//!                      |  queue + buffer objects (`channel`)
//!                      v
//!                 twizbox --broker (untrusted LLM loop, a child compartment)
//! ```
//!
//! The broker is the program the user runs: it owns the terminal, so the
//! classifier only ever sees prompts the user actually typed. It loads the
//! agent as a child compartment and answers its requests ([`broker`]).
//!
//! # Known gap: the null context (deferred)
//!
//! Every user thread keeps the kernel's null context (id 0) attached after
//! the runtime switches it into its compartment's context, and the kernel lets
//! any thread switch back into it explicitly. The fault handler gives the null
//! context every permission with no checks. So code that can issue raw
//! syscalls -- not the tools the model drives, but real arbitrary code
//! execution in the agent -- can currently switch off all of the enforcement
//! above. `sys_sctx_attach` likewise has no authorization: a thread that learns
//! a context's id can attach it. Both are upstream Twizzler prototype gaps,
//! deliberately left for later; nothing here depends on them staying open.

pub mod authority;
pub mod broker;
pub mod caveats;
pub mod channel;
pub mod classifier;
pub mod client;
pub mod minter;
pub mod routine;
pub mod workspace;
