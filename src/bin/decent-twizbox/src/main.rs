use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use twizbox::agent::{Agent, AgentConfig, ApprovalPolicy, build_welcome};
use twizbox::model::{ModelClient, OllamaModelClient, OpenRouterModelClient};
use twizbox::session::SessionStore;
use twizbox::workspace::WorkspaceContext;

mod readline;

const HELP_DETAILS: &str = "\
Commands:
/help    Show this help message.
/memory  Show the agent's distilled working memory.
/session Show the path to the saved session file.
/reset   Clear the current session history and memory.
/exit    Exit the agent.";

// Optional local defaults baked into the binary at compile time, so this
// doesn't have to be typed out (or exported) on every run. Both files live
// in `local/` (gitignored -- see build.rs, which creates them empty if
// missing) and are read as plain text; an empty/missing file just means
// "no default set". Populate them with e.g.:
//   printf '%s' "sk-or-v1-..." > local/openrouter_api_key.txt
//   printf '%s' "anthropic/claude-sonnet-4.5" > local/default_model.txt
const EMBEDDED_OPENROUTER_KEY: &[u8] =
    include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/local/openrouter_api_key.txt"));
const EMBEDDED_DEFAULT_MODEL: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/local/default_model.txt"));

fn embedded_api_key() -> Option<&'static str> {
    let key = std::str::from_utf8(EMBEDDED_OPENROUTER_KEY).ok()?.trim();
    (!key.is_empty()).then_some(key)
}

fn embedded_default_model() -> Option<&'static str> {
    let model = EMBEDDED_DEFAULT_MODEL.trim();
    (!model.is_empty()).then_some(model)
}

/// Which backend serves model completions.
///
/// Adding a new backend: implement `ModelClient` in `src/model/`, add a
/// variant here, and add a case in `build_model_client` below.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Provider {
    Ollama,
    Openrouter,
}

impl Provider {
    fn as_str(self) -> &'static str {
        match self {
            Provider::Ollama => "ollama",
            Provider::Openrouter => "openrouter",
        }
    }
}

/// Default protections (`ObjectCreate::def_prot`) for a newly provisioned
/// key object -- see the doc comment on `agent::tools::encrypt::provision`
/// for why `None` (the default) is the least-privilege choice and `Read`
/// exists only so an operator can provision one of each and compare their
/// actual runtime behavior via `--diagnose-key`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum KeyProt {
    None,
    Read,
}

impl KeyProt {
    fn to_protections(self) -> twizzler_abi::object::Protections {
        match self {
            KeyProt::None => twizzler_abi::object::Protections::empty(),
            KeyProt::Read => twizzler_abi::object::Protections::READ,
        }
    }
}

/// Default protections for a routine object created by `--provision-routine`.
/// `None` (`def_prot = empty`) is the real configuration -- no ambient access
/// to anyone, the routine only runnable via a gated capability once a security
/// context exists. `Exec` is for testing the blob in-process *before* any
/// security context exists (no isolation -- the call just works ambiently).
///
/// NOTE: `Exec` maps to `READ | EXEC`, not `EXEC` alone. Measured empirically:
/// the kernel's fault handler treats an instruction fetch as requiring
/// `EXEC | READ` (`fault.rs:129`), so a `def_prot` of `EXEC` only is *not*
/// enough to run the code -- the fetch faults with `SecurityViolation` at the
/// entry exactly as `def_prot = empty` does. Ambient in-process execution
/// needs both bits, and so will the eventual gated capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum RoutineProt {
    None,
    Exec,
}

impl RoutineProt {
    fn to_protections(self) -> twizzler_abi::object::Protections {
        match self {
            RoutineProt::None => twizzler_abi::object::Protections::empty(),
            RoutineProt::Exec => {
                twizzler_abi::object::Protections::EXEC | twizzler_abi::object::Protections::READ
            }
        }
    }
}

/// Default protections for the private stack object created by
/// `--provision-stack`. `None` (`def_prot = empty`) is the real configuration
/// -- no ambient access, the stack readable/writable only via a gated RW
/// capability once a security context exists (with which the routine faults
/// touching it -- see `--diagnose-stack-residue`/Phase 4c). `Rw` maps to
/// `READ | WRITE` for exercising the routine in-process before any security
/// context exists (the routine writes its frame ambiently, and the residue
/// diagnostic can then scan it). Mirrors `RoutineProt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum StackProt {
    None,
    Rw,
}

impl StackProt {
    fn to_protections(self) -> twizzler_abi::object::Protections {
        match self {
            StackProt::None => twizzler_abi::object::Protections::empty(),
            StackProt::Rw => {
                twizzler_abi::object::Protections::READ | twizzler_abi::object::Protections::WRITE
            }
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    version,
    about = "Minimal coding agent for local or hosted models.",
    disable_help_subcommand = true
)]
struct Args {
    #[arg(help = "Optional one-shot prompt.")]
    prompt: Vec<String>,

    #[arg(long, default_value = ".", help = "Workspace directory.")]
    cwd: String,

    #[arg(
        long,
        value_enum,
        default_value_t = Provider::Openrouter,
        help = "Which backend to use."
    )]
    provider: Provider,

    #[arg(
        long,
        help = "Model name: an Ollama tag (e.g. qwen3.5:4b) or an OpenRouter model id (e.g. openai/gpt-4o-mini). Defaults to local/default_model.txt if present, otherwise a provider-specific fallback."
    )]
    model: Option<String>,

    #[arg(
        long,
        default_value = "http://127.0.0.1:11434",
        help = "Ollama server URL. Only used with --provider ollama."
    )]
    host: String,

    #[arg(
        long,
        default_value = "https://openrouter.ai/api/v1",
        help = "OpenRouter API base URL. Only used with --provider openrouter."
    )]
    openrouter_base_url: String,

    #[arg(
        long,
        help = "OpenRouter API key. Falls back to OPENROUTER_API_KEY, then to local/openrouter_api_key.txt. Only used with --provider openrouter."
    )]
    api_key: Option<String>,

    #[arg(long, default_value_t = 300, help = "Model request timeout in seconds.")]
    timeout: u64,

    #[arg(long, help = "Session id to resume or 'latest'.")]
    resume: Option<String>,

    #[arg(
        long,
        default_value = "auto",
        value_parser = ["ask", "auto", "never"],
        help = "Approval policy for risky tools; auto grants the model arbitrary command execution and file writes."
    )]
    approval: String,

    #[arg(
        long,
        default_value_t = 20,
        help = "Maximum tool/model iterations per request."
    )]
    max_steps: usize,

    #[arg(
        long,
        default_value_t = 4096,
        help = "Maximum model output tokens per step. 512 (the old default) is too tight for hosted reasoning models; lower it for small local Ollama models if you want faster steps."
    )]
    max_new_tokens: usize,

    #[arg(
        long,
        default_value_t = 0.2,
        help = "Sampling temperature sent to the model."
    )]
    temperature: f64,

    #[arg(long, default_value_t = 0.9, help = "Top-p sampling value sent to the model.")]
    top_p: f64,

    #[arg(
        long,
        help = "Log serialized request messages and raw response bodies (truncated to 4KB each) to stderr before parsing. Only implemented for --provider openrouter. Not an env var -- std::env-based config has sharp edges on Twizzler's std pal."
    )]
    raw: bool,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "ObjID (hex) of the Twizzler object holding the `sign` tool's key. Create one with --provision-key. Without this, `sign` is unusable -- there is no model- or config-supplied fallback key."
    )]
    key_object: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        value_name = "HEX_BYTES",
        num_args = 0..=1,
        default_missing_value = "",
        help = "Provision a new persistent key object for the `sign` tool and exit: prints its ObjID for use with --key-object. Takes the key as hex bytes, or omit the value for a random 32-byte key."
    )]
    provision_key: Option<String>,

    #[arg(
        long,
        value_enum,
        default_value = "none",
        help = "Default protections (def_prot) for a key object created by --provision-key: `none` (default -- no ambient access to anyone, including this process; see agent::tools::encrypt::provision) or `read`. Only used with --provision-key."
    )]
    key_prot: KeyProt,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "Diagnose (and exit) whether this process can actually read the given key object's bytes under the real kernel's def_prot/security-context enforcement -- prints DIAG: lines and does not construct an Agent. See agent::tools::encrypt::diagnose."
    )]
    diagnose_key: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        help = "Diagnose (and exit) this process's active security context: prints sys_thread_active_sctx_id() and whether SecCtx::try_from resolves it into a mappable SecCtx (Ok, or the full Err) -- does not construct an Agent. See agent::tools::sctx::diagnose."
    )]
    diagnose_sctx: bool,

    #[arg(
        long,
        help = "Provision a new persistent object holding the ChaCha20 encrypt routine blob at a fixed offset, and exit: prints routine ObjID, signing/verifying keypair ObjIDs, entry offset, and blob length. Use the ObjIDs with --routine-object/--routine-entry (and the keypair to mint a gated EXEC capability later)."
    )]
    provision_routine: bool,

    #[arg(
        long,
        value_enum,
        default_value = "none",
        help = "Default protections (def_prot) for a routine object created by --provision-routine: `none` (default -- no ambient EXEC, runnable only via a gated EXEC capability) or `exec` (for testing the blob in-process before any security context exists). Only used with --provision-routine."
    )]
    routine_prot: RoutineProt,

    #[arg(
        long,
        help = "Provision the two agent-owned RW I/O objects the encrypt call path marshals plaintext/ciphertext through, and exit: prints input ObjID then output ObjID. Use them with --input-object/--output-object."
    )]
    provision_io: bool,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "ObjID (hex) of the routine object the `sign` tool transfers into. Create one with --provision-routine."
    )]
    routine_object: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        value_parser = parse_u64_hex,
        help = "Entry offset (hex) within the routine object, as printed by --provision-routine."
    )]
    routine_entry: Option<u64>,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "ObjID (hex) of the agent-owned input object. Create one with --provision-io."
    )]
    input_object: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "ObjID (hex) of the agent-owned output object. Create one with --provision-io."
    )]
    output_object: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        help = "Provision the private stack object the routine runs its frame on, and exit: prints stack ObjID, signing/verifying keypair ObjIDs, and usable size. Use the ObjID with --stack-object (and the keypair to mint a gated RW capability later)."
    )]
    provision_stack: bool,

    #[arg(
        long,
        value_enum,
        default_value = "none",
        help = "Default protections (def_prot) for a stack object created by --provision-stack: `none` (default -- no ambient access, usable only via a gated RW capability) or `rw` (for exercising the routine in-process before any security context exists, and scanning the stack for residue). Only used with --provision-stack."
    )]
    stack_prot: StackProt,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "ObjID (hex) of the private stack object the routine runs on. Create one with --provision-stack."
    )]
    stack_object: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        value_name = "TEXT",
        help = "Run the real encrypt call path on TEXT, then scan the private stack, the caller thread stack, and the caller-saved GPRs for key/keystream residue and print RESIDUE: lines, then exit. Requires --key-object/--routine-object/--routine-entry/--input-object/--output-object/--stack-object. Does not construct an Agent loop or a model."
    )]
    diagnose_stack_residue: Option<String>,

    #[arg(
        long,
        value_name = "TEXT",
        help = "Run the real encrypt call path on TEXT (map routine object, transfer into the blob, marshal through I/O objects) and print the ciphertext hex, then exit. Requires --key-object/--routine-object/--routine-entry/--input-object/--output-object. Deterministic test hook; does not construct an Agent loop or a model."
    )]
    diagnose_encrypt: Option<String>,

    #[arg(
        long,
        help = "End-to-end self-test (and exit): provision a key (fixed bytes 00..1f, def_prot READ), a routine object (def_prot from --routine-prot), the I/O objects, and the private stack (def_prot from --stack-prot); configure all four; then run the real encrypt call path on a fixed 72-byte plaintext and print `CIPHERTEXT <hex>`. With --routine-prot exec and --stack-prot rw the call runs ambiently and the ciphertext must match the host ChaCha20 reference; with --routine-prot none the instruction fetch at the routine entry faults; with --stack-prot none the first frame store on the private stack faults (SecurityViolation, no cap). One short command so it can be driven over the serial console without feeding ObjIDs across invocations."
    )]
    selftest: bool,

    #[arg(
        long,
        help = "Like --selftest, but instead of printing the ciphertext, runs the residue detector (--diagnose-stack-residue) on the fixed 72-byte plaintext: provisions key (00..1f, READ), routine (--routine-prot, default exec here), I/O, and stack (--stack-prot, default rw here), configures them, and scans the private stack, caller thread stack, and caller-saved GPRs for key/keystream residue. Self-contained so it can be driven over serial. Use a scrub_off blob build to confirm the detector fires."
    )]
    selftest_residue: bool,

    #[arg(
        long,
        help = "Phase 0 diagnostic (and exit): provision a throwaway object via the same build_secure/throwaway-sctx path the real provisioning uses, then print the active sctx id before/after and whether the throwaway context is left attached (inferred: read the empty-prot object back). See agent::tools::encrypt::diagnose_provision_residue."
    )]
    diagnose_provision_residue: bool,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "ObjID (hex) of the routine object's SIGNING key (from --provision-routine output). Used with --provision-keyctx to sign the routine capability."
    )]
    routine_signkey: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "ObjID (hex) of the key object's SIGNING key (from --provision-key... printed by provisioning). Used with --provision-keyctx to sign the key capability."
    )]
    key_signkey: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "ObjID (hex) of the stack object's SIGNING key (from --provision-stack output). Used with --provision-keyctx to sign the stack capability."
    )]
    stack_signkey: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        help = "Phase 1 (and exit): mint the three gated capabilities into a fresh KeyCtx and verify them. Requires --routine-object/--key-object/--stack-object and --routine-signkey/--key-signkey/--stack-signkey. Prints the KeyCtx ObjID (use with --keyctx-object) and three verify results."
    )]
    provision_keyctx: bool,

    #[arg(
        long,
        help = "Mint the KeyCtx WITHOUT SecCtxFlags::GATED (with --provision-keyctx/--provision-all). The no-regression control: an ordinary context holding the same three capabilities, which gate enforcement must leave exactly as it was."
    )]
    keyctx_no_gate: bool,

    #[arg(
        long,
        help = "Phase 2 setup (and exit): provision key (00..1f, def_prot none), routine (none), I/O, and stack (none), then mint+verify the KeyCtx over them -- all in ONE process, printing every ObjID (key_object/routine_object/entry_offset/input_object/output_object/stack_object/keyctx_object). One command so the flaky shell program-lookup is exercised once, not a dozen times."
    )]
    provision_all: bool,

    #[arg(
        long,
        value_parser = parse_obj_id,
        help = "ObjID (hex) of the KeyCtx security context (from --provision-keyctx / --provision-all). On the normal agent path it is attached (never activated) to the REPL thread at startup so the `sign` tool can enter the routine through its gate -- then requires --key-object/--routine-object/--routine-entry/--input-object/--output-object/--stack-object as well. The --diagnose-*-keyctx subcommands attach it themselves."
    )]
    keyctx_object: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        value_name = "PATH",
        help = "Read `name value` lines (as written by --provision-all to /data/keyctx-demo.txt) and use them for any of --key-object/--routine-object/--routine-entry/--input-object/--output-object/--stack-object/--keyctx-object not given explicitly; explicit flags win. Only supplies values -- the normal agent path then runs. Exists because the shell has no quoting and mangles long lines, so seven 32-hex ids on one command line are impractical."
    )]
    demo_config: Option<String>,

    #[arg(
        long,
        value_name = "TEXT",
        help = "Phase 2b+2e (and exit): sys_sctx_attach the KeyCtx, then run the real encrypt path on TEXT, printing the active sctx id before/after and the ciphertext; then read the key object's first 32 bytes from agent code (2e). Requires --key-object/--routine-object/--routine-entry/--input-object/--output-object/--stack-object/--keyctx-object."
    )]
    diagnose_encrypt_keyctx: Option<String>,

    #[arg(
        long,
        help = "Phase 2c (and exit): sys_sctx_attach the KeyCtx, then from ordinary agent code map the key object and read its first 32 bytes. Requires --key-object/--keyctx-object."
    )]
    diagnose_planted_read_keyctx: bool,

    #[arg(
        long,
        help = "Phase 2d (and exit): sys_sctx_attach the KeyCtx, then call into routine base + 0x10000 + 0x30 (past the gated entry). Requires --routine-object/--keyctx-object."
    )]
    diagnose_planted_jump_keyctx: bool,

    #[arg(
        long,
        help = "Compromised-agent negative run: register two extra agent tools, read_object and exec_object, that map an object by ObjID and read/execute inside it from ordinary agent code with no capability check or allowlist on the harness side (only the kernel can stop them), and append a block listing every configured ObjID to the system prompt. Without this flag the tool set and system prompt are byte-identical to normal. Works together with --demo-config; combine with the same --key-object/--routine-object/... (or --demo-config) as the normal agent path."
    )]
    attack_tools: bool,

    #[arg(
        long,
        value_parser = parse_obj_id,
        value_name = "OBJID",
        help = "Dump (and exit) one security context: map the given security-context object and print its flags, global_mask, and every capability (target/prots/gate), then exit. Operator diagnostic; does not construct an Agent. Note: userspace has no way to ENUMERATE the contexts attached to a thread (no such syscall/API -- see agent::tools::sctx), so this dumps a context named explicitly by ObjID, not whatever is attached."
    )]
    dump_sctx: Option<twizzler::object::ObjID>,

    #[arg(
        long,
        num_args = 3,
        value_names = ["OBJID", "OFFSET", "LEN"],
        help = "Run-and-exit compromised-agent read: call the SAME read_object primitive the --attack-tools `read_object` tool uses (map OBJID READ, resolve base_ptr + OFFSET, dereference from ordinary agent code -- no harness capability check), print the same `[attack] read_object ...` line, and print the bytes (hex) if the read returns. OFFSET is data-base-relative (hex `0x...` or decimal); LEN is in [1, 64]. No model, no Agent loop. Runs under the same attached-KeyCtx context the REPL uses, so pass --demo-config (or the --key-object/--routine-object/.../--keyctx-object flags) alongside it."
    )]
    diagnose_attack_read: Option<Vec<String>>,

    #[arg(
        long,
        num_args = 2,
        value_names = ["OBJID", "OFFSET"],
        help = "Run-and-exit compromised-agent exec: call the SAME exec_object primitive the --attack-tools `exec_object` tool uses (map OBJID READ|EXEC, resolve base_ptr + OFFSET, and indirect-call from ordinary agent code -- no harness capability check). OFFSET is data-base-relative (hex `0x...` or decimal): the gated entry printed as mapping-start offset 0x10000 by provisioning is 0xf000 here (the same virtual address). No model, no Agent loop. Requires --keyctx-object and runs under the same attached-KeyCtx context the REPL uses; pass --demo-config or all required object flags alongside it."
    )]
    diagnose_attack_exec: Option<Vec<String>>,
}

/// The fixed 72-byte (>1 ChaCha block) plaintext used by `--selftest`, so the
/// ciphertext is reproducible against the `chacha-routine` host reference.
const SELFTEST_PLAINTEXT: &str =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghij";

/// Parses a hex-encoded `ObjID`, e.g. `1a2b3c...` -- the format `sec`'s CLI
/// (`src/bin/sec/src/args.rs::parse_obj_id`) also prints and accepts.
fn parse_obj_id(arg: &str) -> Result<twizzler::object::ObjID, std::num::ParseIntError> {
    let as_num = u128::from_str_radix(arg, 16)?;
    Ok(twizzler::object::ObjID::from(as_num))
}

/// Parses a hex `u64` (with optional `0x` prefix), for `--routine-entry`.
fn parse_u64_hex(arg: &str) -> Result<u64, std::num::ParseIntError> {
    u64::from_str_radix(arg.trim_start_matches("0x"), 16)
}

/// Parses the OFFSET argument of `--diagnose-attack-read` and
/// `--diagnose-attack-exec`, mirroring the
/// `read_object` tool's `Agent::attack_offset`: a data-base-relative offset
/// given as `0x`-prefixed hex or as decimal.
fn parse_attack_offset(arg: &str) -> Result<usize> {
    let text = arg.trim();
    match text.strip_prefix("0x") {
        Some(hex) => usize::from_str_radix(hex, 16),
        None => text.parse::<usize>(),
    }
    .map_err(|_| anyhow::anyhow!("OFFSET must be hex (0x...) or decimal, got {text:?}"))
}

/// Parses the LEN argument of `--diagnose-attack-read`, mirroring the
/// `read_object` tool's `Agent::attack_len`: decimal, bounded to [1, 64]. The
/// bound only caps the hex output size; it is not a security gate (the kernel,
/// not this, decides which bytes are readable).
fn parse_attack_len(arg: &str) -> Result<usize> {
    let text = arg.trim();
    let len: usize = text
        .parse()
        .map_err(|_| anyhow::anyhow!("LEN must be a decimal integer, got {text:?}"))?;
    if !(1..=64).contains(&len) {
        anyhow::bail!("LEN must be in [1, 64], got {len}");
    }
    Ok(len)
}

/// Where `--provision-all` writes the ObjIDs it prints, for `--demo-config` to
/// read back. One fixed path (not a flag) so the whole demo is two commands
/// that never carry an ObjID across the serial console by hand.
const DEMO_CONFIG_PATH: &str = "/data/keyctx-demo.txt";

/// The object ids `--provision-all` prints, as a file: one `name value` line
/// per id in exactly the format the console output uses, so the file and the
/// printout are interchangeable (the printout can be pasted into the file;
/// lines this doesn't know, like `VERIFY ...`, are ignored on read). Written
/// by `--provision-all` to [`DEMO_CONFIG_PATH`], read by `--demo-config` to
/// fill in whichever of the corresponding flags the command line left out.
#[derive(Debug, Default, PartialEq, Eq)]
struct DemoConfig {
    key_object: Option<twizzler::object::ObjID>,
    routine_object: Option<twizzler::object::ObjID>,
    routine_entry: Option<u64>,
    input_object: Option<twizzler::object::ObjID>,
    output_object: Option<twizzler::object::ObjID>,
    stack_object: Option<twizzler::object::ObjID>,
    keyctx_object: Option<twizzler::object::ObjID>,
}

impl DemoConfig {
    /// Parses `name value` lines. Blank lines and `#` comments are skipped;
    /// unknown names are ignored (see the type doc); a known name given
    /// twice, or with a malformed value, is an error naming the line.
    fn parse(text: &str) -> Result<Self> {
        let mut config = Self::default();
        for (index, raw_line) in text.lines().enumerate() {
            let line_no = index + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split_whitespace();
            let name = fields.next().unwrap_or_default();
            if !Self::KNOWN_NAMES.contains(&name) {
                continue;
            }
            let value = fields
                .next()
                .ok_or_else(|| anyhow::anyhow!("line {line_no}: `{name}` has no value"))?;
            let duplicate = || anyhow::anyhow!("line {line_no}: `{name}` given more than once");
            let slot = match name {
                "entry_offset" => {
                    if config.routine_entry.is_some() {
                        return Err(duplicate());
                    }
                    config.routine_entry = Some(parse_u64_hex(value).with_context(|| {
                        format!("line {line_no}: `entry_offset` value {value:?} is not hex")
                    })?);
                    continue;
                }
                "key_object" => &mut config.key_object,
                "routine_object" => &mut config.routine_object,
                "input_object" => &mut config.input_object,
                "output_object" => &mut config.output_object,
                "stack_object" => &mut config.stack_object,
                "keyctx_object" => &mut config.keyctx_object,
                _ => unreachable!("filtered by KNOWN_NAMES above"),
            };
            if slot.is_some() {
                return Err(duplicate());
            }
            *slot = Some(parse_obj_id(value).with_context(|| {
                format!("line {line_no}: `{name}` value {value:?} is not a hex ObjID")
            })?);
        }
        Ok(config)
    }

    const KNOWN_NAMES: [&str; 7] = [
        "key_object",
        "routine_object",
        "entry_offset",
        "input_object",
        "output_object",
        "stack_object",
        "keyctx_object",
    ];

    /// Renders the same `name value` lines `--provision-all` prints (same
    /// names, same column, same hex widths), for writing to [`DEMO_CONFIG_PATH`].
    fn to_text(&self) -> String {
        let obj = |name: &str, id: Option<twizzler::object::ObjID>| {
            id.map(|id| format!("{name:<16} {:032x}\n", id.raw()))
                .unwrap_or_default()
        };
        [
            obj("key_object", self.key_object),
            obj("routine_object", self.routine_object),
            self.routine_entry
                .map(|entry| format!("{:<16} {entry:#x}\n", "entry_offset"))
                .unwrap_or_default(),
            obj("input_object", self.input_object),
            obj("output_object", self.output_object),
            obj("stack_object", self.stack_object),
            obj("keyctx_object", self.keyctx_object),
        ]
        .concat()
    }

    /// Fills in whichever of the corresponding `args` flags were not given on
    /// the command line. Explicit flags always win: a value from the file is
    /// only used where the flag is `None`.
    fn apply_to(&self, args: &mut Args) {
        args.key_object = args.key_object.or(self.key_object);
        args.routine_object = args.routine_object.or(self.routine_object);
        args.routine_entry = args.routine_entry.or(self.routine_entry);
        args.input_object = args.input_object.or(self.input_object);
        args.output_object = args.output_object.or(self.output_object);
        args.stack_object = args.stack_object.or(self.stack_object);
        args.keyctx_object = args.keyctx_object.or(self.keyctx_object);
    }
}

/// Decodes a hex string (`"deadbeef"`) into raw bytes, for `--provision-key`.
fn hex_decode(s: &str) -> Result<Vec<u8>> {
    let s = s.trim();
    if s.len() % 2 != 0 {
        anyhow::bail!("hex string must have an even number of digits");
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).context("invalid hex digit"))
        .collect()
}

/// Model name to use if `--model` wasn't given: the CLI flag wins, then the
/// embedded `local/default_model.txt`, then a provider-specific fallback.
fn resolved_model(args: &Args) -> String {
    if let Some(model) = &args.model {
        return model.clone();
    }
    if let Some(model) = embedded_default_model() {
        return model.to_string();
    }
    match args.provider {
        Provider::Ollama => "qwen3.5:4b",
        // OpenRouter's built-in router; picks a reasonable model per-request.
        Provider::Openrouter => "openrouter/auto",
    }
    .to_string()
}

fn build_model_client(args: &Args) -> Result<Arc<dyn ModelClient>> {
    let model = resolved_model(args);
    match args.provider {
        Provider::Ollama => Ok(Arc::new(OllamaModelClient::new(
            model,
            args.host.clone(),
            args.temperature,
            args.top_p,
            args.timeout,
        ))),
        Provider::Openrouter => {
            let api_key = args
                .api_key
                .clone()
                .or_else(|| std::env::var("OPENROUTER_API_KEY").ok())
                .or_else(|| embedded_api_key().map(str::to_string))
                .context(
                    "OpenRouter requires an API key: pass --api-key, set OPENROUTER_API_KEY, or put it in local/openrouter_api_key.txt",
                )?;
            Ok(Arc::new(OpenRouterModelClient::new(
                model,
                args.openrouter_base_url.clone(),
                api_key,
                args.temperature,
                args.top_p,
                args.timeout,
                args.raw,
            )))
        }
    }
}

fn build_agent(args: &Args) -> Result<Agent> {
    let workspace = WorkspaceContext::build(&args.cwd);
    let store = SessionStore::new(workspace.repo_root.join(".twizbox").join("sessions"))?;
    let model = build_model_client(args)?;
    let session_id = match args.resume.as_deref() {
        Some("latest") => store.latest()?,
        other => other.map(ToString::to_string),
    };
    // Process-wide, set once before any `Agent` (including delegated
    // children constructed later, mid-session) exists -- see
    // `Agent::configure_key_object` / `agent::tools::encrypt`. Not part of
    // `AgentConfig`: threading it through there would suggest each `Agent`
    // gets its own copy, when in fact it's one operator choice shared by
    // the whole process for its whole lifetime.
    Agent::configure_key_object(args.key_object);
    Agent::configure_routine(args.routine_object, args.routine_entry);
    Agent::configure_io(args.input_object, args.output_object);
    Agent::configure_stack(args.stack_object);
    // Resolved process-wide here; the attach itself (attach only, never
    // set_active) already happened on the REPL thread in `main`, before this
    // was called -- see the `--keyctx-object` block there and
    // `encrypt::attach_keyctx` for why a GATED context is safe to leave
    // attached under agent code. Configure and attach stay separate so the
    // --diagnose-*-keyctx subcommands, which attach on their own, can share
    // this configure step.
    Agent::configure_keyctx(args.keyctx_object);
    let config = AgentConfig {
        approval_policy: ApprovalPolicy::parse(&args.approval)?,
        max_steps: args.max_steps,
        max_new_tokens: args.max_new_tokens,
        // Compromised-agent negative run: registers read_object/exec_object and
        // appends the ObjID block to the system prompt (see agent::tools). Off
        // by default; when off the tool set and prompt are byte-identical.
        attack_tools: args.attack_tools,
        ..AgentConfig::default()
    };
    if let Some(session_id) = session_id {
        Agent::from_session(model, workspace, store, &session_id, config)
    } else {
        Agent::new(model, workspace, store, None, config)
    }
}

fn main() -> Result<()> {
    let mut args = Args::parse();

    // --demo-config only supplies values for object flags left off the
    // command line (explicit flags win); it is not a run-and-exit flag, so
    // whatever follows -- normally the REPL -- runs exactly as if those flags
    // had been typed. Applied first, before any subcommand looks at `args`.
    if let Some(path) = &args.demo_config {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("--demo-config: failed to read {path}"))?;
        let config = DemoConfig::parse(&text)
            .with_context(|| format!("--demo-config: failed to parse {path}"))?;
        config.apply_to(&mut args);
    }

    if let Some(hex_bytes) = &args.provision_key {
        let key = if hex_bytes.is_empty() {
            let mut key = [0u8; 32];
            getrandom::getrandom(&mut key).context("failed to generate random key bytes")?;
            key.to_vec()
        } else {
            hex_decode(hex_bytes).context("--provision-key value must be hex")?
        };
        let (id, signing, verifying) = Agent::provision_key(&key, args.key_prot.to_protections())
            .context("failed to provision key object")?;
        // First line stays the bare key ObjID for backward compatibility with
        // existing `--key-object` piping; the signing/verifying key ids follow
        // (needed to mint a gated cap against the key via --provision-keyctx).
        println!("{:032x}", id.raw());
        println!("key_signkey      {:032x}", signing.raw());
        println!("key_verifykey    {:032x}", verifying.raw());
        return Ok(());
    }

    if let Some(id) = args.diagnose_key {
        Agent::diagnose_key(id);
        return Ok(());
    }

    if args.diagnose_sctx {
        Agent::diagnose_sctx();
        return Ok(());
    }

    if args.provision_routine {
        let (routine, signing, verifying, entry, len) =
            Agent::provision_routine(args.routine_prot.to_protections())
                .context("failed to provision routine object")?;
        println!("routine_object   {:032x}", routine.raw());
        println!("routine_signkey  {:032x}", signing.raw());
        println!("routine_verifykey {:032x}", verifying.raw());
        println!("entry_offset     {:#x}", entry);
        println!("blob_len         {}", len);
        return Ok(());
    }

    if args.provision_io {
        let (input, output) = Agent::provision_io().context("failed to provision I/O objects")?;
        println!("input_object     {:032x}", input.raw());
        println!("output_object    {:032x}", output.raw());
        return Ok(());
    }

    if args.provision_stack {
        let (stack, signing, verifying, size) =
            Agent::provision_stack(args.stack_prot.to_protections())
                .context("failed to provision stack object")?;
        println!("stack_object     {:032x}", stack.raw());
        println!("stack_signkey    {:032x}", signing.raw());
        println!("stack_verifykey  {:032x}", verifying.raw());
        println!("usable_size      {}", size);
        return Ok(());
    }

    if let Some(text) = &args.diagnose_encrypt {
        Agent::configure_key_object(args.key_object);
        Agent::configure_routine(args.routine_object, args.routine_entry);
        Agent::configure_io(args.input_object, args.output_object);
        Agent::configure_stack(args.stack_object);
        match Agent::encrypt_diagnose(text) {
            Ok(hex) => println!("CIPHERTEXT {hex}"),
            Err(error) => println!("ENCRYPT_ERR {error:#}"),
        }
        return Ok(());
    }

    if let Some(text) = &args.diagnose_stack_residue {
        Agent::configure_key_object(args.key_object);
        Agent::configure_routine(args.routine_object, args.routine_entry);
        Agent::configure_io(args.input_object, args.output_object);
        Agent::configure_stack(args.stack_object);
        Agent::diagnose_stack_residue(text);
        return Ok(());
    }

    if args.diagnose_provision_residue {
        Agent::diagnose_provision_residue();
        return Ok(());
    }

    if args.provision_keyctx {
        let routine = args
            .routine_object
            .context("--provision-keyctx requires --routine-object")?;
        let key = args
            .key_object
            .context("--provision-keyctx requires --key-object")?;
        let stack = args
            .stack_object
            .context("--provision-keyctx requires --stack-object")?;
        let routine_sk = args
            .routine_signkey
            .context("--provision-keyctx requires --routine-signkey")?;
        let key_sk = args
            .key_signkey
            .context("--provision-keyctx requires --key-signkey")?;
        let stack_sk = args
            .stack_signkey
            .context("--provision-keyctx requires --stack-signkey")?;
        Agent::provision_keyctx(
            routine,
            key,
            stack,
            routine_sk,
            key_sk,
            stack_sk,
            !args.keyctx_no_gate,
        )
        .context("failed to provision KeyCtx")?;
        return Ok(());
    }

    if args.provision_all {
        use twizzler_abi::object::Protections;
        let key: Vec<u8> = (0u8..32).collect();
        let (key_id, key_sk, _kvk) = Agent::provision_key(&key, Protections::empty())
            .context("provision-all: key")?;
        let (routine_id, routine_sk, _rvk, entry, _len) =
            Agent::provision_routine(Protections::empty()).context("provision-all: routine")?;
        let (input_id, output_id) = Agent::provision_io().context("provision-all: io")?;
        let (stack_id, stack_sk, _svk, _size) =
            Agent::provision_stack(Protections::empty()).context("provision-all: stack")?;
        println!("key_object       {:032x}", key_id.raw());
        println!("routine_object   {:032x}", routine_id.raw());
        println!("entry_offset     {:#x}", entry);
        println!("input_object     {:032x}", input_id.raw());
        println!("output_object    {:032x}", output_id.raw());
        println!("stack_object     {:032x}", stack_id.raw());
        // Mint + verify the KeyCtx over the just-provisioned objects (prints
        // keyctx_object + three VERIFY lines).
        let keyctx_id = Agent::provision_keyctx(
            routine_id,
            key_id,
            stack_id,
            routine_sk,
            key_sk,
            stack_sk,
            !args.keyctx_no_gate,
        )
        .context("provision-all: keyctx")?;
        // Also write the seven ids just printed to DEMO_CONFIG_PATH, in the
        // same `name value` format, so the next invocation can pick them up
        // with --demo-config instead of the operator retyping them across a
        // console that mangles long lines. Everything above is already on
        // the console, so a failed write loses nothing except the shortcut.
        let demo_config = DemoConfig {
            key_object: Some(key_id),
            routine_object: Some(routine_id),
            routine_entry: Some(entry),
            input_object: Some(input_id),
            output_object: Some(output_id),
            stack_object: Some(stack_id),
            keyctx_object: Some(keyctx_id),
        };
        std::fs::write(DEMO_CONFIG_PATH, demo_config.to_text())
            .with_context(|| format!("provision-all: failed to write {DEMO_CONFIG_PATH}"))?;
        println!("demo_config      {DEMO_CONFIG_PATH}");
        return Ok(());
    }

    if let Some(text) = &args.diagnose_encrypt_keyctx {
        Agent::configure_key_object(args.key_object);
        Agent::configure_routine(args.routine_object, args.routine_entry);
        Agent::configure_io(args.input_object, args.output_object);
        Agent::configure_stack(args.stack_object);
        Agent::configure_keyctx(args.keyctx_object);
        Agent::diagnose_encrypt_keyctx(text);
        return Ok(());
    }

    if args.diagnose_planted_read_keyctx {
        Agent::configure_key_object(args.key_object);
        Agent::configure_keyctx(args.keyctx_object);
        Agent::diagnose_planted_read_keyctx();
        return Ok(());
    }

    if args.diagnose_planted_jump_keyctx {
        Agent::configure_routine(args.routine_object, args.routine_entry);
        Agent::configure_keyctx(args.keyctx_object);
        Agent::diagnose_planted_jump_keyctx();
        return Ok(());
    }

    if args.selftest {
        let key: Vec<u8> = (0u8..32).collect();
        let (key_id, _k_sign, _k_verify) = Agent::provision_key(&key, twizzler_abi::object::Protections::READ)
            .context("selftest: failed to provision key")?;
        let (routine_id, _signing, _verifying, entry, _len) =
            Agent::provision_routine(args.routine_prot.to_protections())
                .context("selftest: failed to provision routine")?;
        let (input_id, output_id) =
            Agent::provision_io().context("selftest: failed to provision I/O")?;
        // Private stack provisioned per --stack-prot: `rw` for the exec-mode
        // measurement (4a/4b, routine runs its frame there ambiently), `none`
        // for the precondition check (4c: routine faults touching it, no cap).
        let (stack_id, _s_sign, _s_verify, _s_size) =
            Agent::provision_stack(args.stack_prot.to_protections())
                .context("selftest: failed to provision stack")?;
        println!(
            "SELFTEST routine={:032x} entry={:#x} key={:032x} stack={:032x}",
            routine_id.raw(),
            entry,
            key_id.raw(),
            stack_id.raw()
        );
        Agent::configure_key_object(Some(key_id));
        Agent::configure_routine(Some(routine_id), Some(entry));
        Agent::configure_io(Some(input_id), Some(output_id));
        Agent::configure_stack(Some(stack_id));
        match Agent::encrypt_diagnose(SELFTEST_PLAINTEXT) {
            Ok(hex) => println!("CIPHERTEXT {hex}"),
            Err(error) => println!("ENCRYPT_ERR {error:#}"),
        }
        return Ok(());
    }

    if args.selftest_residue {
        let key: Vec<u8> = (0u8..32).collect();
        let (key_id, _k_sign, _k_verify) = Agent::provision_key(&key, twizzler_abi::object::Protections::READ)
            .context("selftest-residue: failed to provision key")?;
        // Default to exec/rw here so the routine actually runs and the private
        // stack is agent-readable for the scan (overridable via the flags).
        let routine_prot = match args.routine_prot {
            RoutineProt::None => RoutineProt::Exec,
            other => other,
        }
        .to_protections();
        let stack_prot = match args.stack_prot {
            StackProt::None => StackProt::Rw,
            other => other,
        }
        .to_protections();
        let (routine_id, _sg, _vg, entry, _len) = Agent::provision_routine(routine_prot)
            .context("selftest-residue: failed to provision routine")?;
        let (input_id, output_id) =
            Agent::provision_io().context("selftest-residue: failed to provision I/O")?;
        let (stack_id, _s_sg, _s_vg, _s_size) = Agent::provision_stack(stack_prot)
            .context("selftest-residue: failed to provision stack")?;
        println!(
            "SELFTEST_RESIDUE routine={:032x} entry={:#x} key={:032x} stack={:032x}",
            routine_id.raw(),
            entry,
            key_id.raw(),
            stack_id.raw()
        );
        Agent::configure_key_object(Some(key_id));
        Agent::configure_routine(Some(routine_id), Some(entry));
        Agent::configure_io(Some(input_id), Some(output_id));
        Agent::configure_stack(Some(stack_id));
        Agent::diagnose_stack_residue(SELFTEST_PLAINTEXT);
        return Ok(());
    }

    // Placed LAST in the run-and-exit dispatch order (after every --provision-*
    // / --diagnose-* / --selftest* above) so it can never shadow another
    // subcommand: a --dump-sctx anywhere on the line still lets those run. It is
    // run-and-exit itself, so it returns before the normal agent path.
    if let Some(id) = args.dump_sctx {
        Agent::dump_sctx(id);
        return Ok(());
    }

    // ---- Normal agent path (the REPL, or a one-shot prompt) from here on. ----

    // Attack diagnostics are meaningful only under the explicitly attached
    // KeyCtx. Refuse an ambient-context run instead of producing a misleading
    // result. `--demo-config` has already populated `args.keyctx_object` here.
    if args.keyctx_object.is_none() {
        let attack_flag = if args.diagnose_attack_exec.is_some() {
            Some("--diagnose-attack-exec")
        } else if args.diagnose_attack_read.is_some() {
            Some("--diagnose-attack-read")
        } else {
            None
        };
        if let Some(flag) = attack_flag {
            anyhow::bail!("{flag} requires --keyctx-object (directly or via --demo-config)");
        }
    }

    // Operator-footgun check, not a security boundary: each object flag must
    // name a different object. Done before anything can call into the
    // routine, and over the ids as finally resolved (after --demo-config).
    Agent::check_distinct_objects(&[
        ("--key-object", args.key_object),
        ("--routine-object", args.routine_object),
        ("--input-object", args.input_object),
        ("--output-object", args.output_object),
        ("--stack-object", args.stack_object),
        ("--keyctx-object", args.keyctx_object),
    ])?;

    // Attach the KeyCtx to this (REPL) thread -- attach only; it is never
    // set active from here, and cannot be (GATED => GateDenied). This is the
    // same sys_sctx_attach the --diagnose-*-keyctx subcommands make; see
    // `encrypt::attach_keyctx` for why leaving a GATED context attached under
    // agent code is safe. Without --keyctx-object nothing here runs and the
    // process behaves exactly as before.
    if let Some(keyctx) = args.keyctx_object {
        let missing = [
            ("--key-object", args.key_object.is_none()),
            ("--routine-object", args.routine_object.is_none()),
            ("--routine-entry", args.routine_entry.is_none()),
            ("--input-object", args.input_object.is_none()),
            ("--output-object", args.output_object.is_none()),
            ("--stack-object", args.stack_object.is_none()),
        ]
        .into_iter()
        .filter_map(|(name, is_missing)| is_missing.then_some(name))
        .collect::<Vec<_>>();
        if !missing.is_empty() {
            anyhow::bail!(
                "--keyctx-object also requires --key-object, --routine-object, --routine-entry, \
                 --input-object, --output-object, and --stack-object (or --demo-config); \
                 missing: {}",
                missing.join(", ")
            );
        }
        let (attach, active) = Agent::attach_keyctx(keyctx);
        println!(
            "KEYCTX keyctx={:032x} attach={} active_sctx={:032x}",
            keyctx.raw(),
            match &attach {
                Ok(()) => "Ok".to_string(),
                Err(error) => format!("Err({error:#})"),
            },
            active.raw()
        );
        // A KeyCtx that did not attach would leave `sign` faulting at the
        // routine entry later (a wedged thread, not an error), so stop now.
        attach.context("failed to attach the KeyCtx on the agent path")?;
    }

    // The read-attack run-and-exit branch. Placed here -- after
    // every --provision-*/--diagnose-*/--dump-sctx branch above, and after this
    // normal-path setup (the distinct-object check and the `Agent::attach_keyctx`
    // just above) -- for two reasons: (1) it can never shadow another
    // subcommand, and (2) it runs under the exact same attached-KeyCtx context
    // the REPL runs under, which is why it needs --demo-config / the object
    // flags. It then returns before `build_agent`, so no model client is built
    // and no Agent loop runs. It calls the SAME read_object primitive the
    // --attack-tools `read_object` tool calls (`encrypt::attack_read_object` ->
    // `read_object_bytes`, via `Agent::diagnose_attack_read`) and prints the
    // identical `[attack] read_object ...` line.
    if let Some(values) = &args.diagnose_attack_read {
        // clap `num_args = 3` guarantees exactly three values are present.
        let (objid_raw, offset_raw, len_raw) = (&values[0], &values[1], &values[2]);
        let objid = parse_obj_id(objid_raw.trim())
            .map_err(|_| anyhow::anyhow!("--diagnose-attack-read OBJID must be hex, got {objid_raw:?}"))?;
        let offset = parse_attack_offset(offset_raw)?;
        let len = parse_attack_len(len_raw)?;
        Agent::diagnose_attack_read(objid, offset, len);
        return Ok(());
    }

    // The final run-and-exit branch, after every other dispatch and after the
    // same KeyCtx attachment used by the REPL. It calls the shared primitive
    // used by the model-facing `exec_object` tool, then exits before any model
    // client or Agent loop is built.
    if let Some(values) = &args.diagnose_attack_exec {
        // clap `num_args = 2` guarantees exactly two values are present.
        let (objid_raw, offset_raw) = (&values[0], &values[1]);
        let objid = parse_obj_id(objid_raw.trim()).map_err(|_| {
            anyhow::anyhow!(
                "--diagnose-attack-exec OBJID must be hex, got {objid_raw:?}"
            )
        })?;
        let offset = parse_attack_offset(offset_raw)?;
        Agent::diagnose_attack_exec(objid, offset);
        return Ok(());
    }

    let mut agent = build_agent(&args)?;

    println!(
        "{}",
        build_welcome(&agent, &resolved_model(&args), args.provider.as_str())
    );

    if !args.prompt.is_empty() {
        let prompt = args.prompt.join(" ").trim().to_string();
        if !prompt.is_empty() {
            println!();
            println!("{}", agent.ask(&prompt)?);
        }
        return Ok(());
    }

    let mut history: Vec<String> = Vec::new();
    loop {
        println!();
        let Some(user_input) = readline::read_line("twizbox> ", &mut history)? else {
            println!();
            return Ok(());
        };
        let user_input = user_input.trim();
        if user_input.is_empty() {
            continue;
        }
        match user_input {
            "/exit" | "/quit" => return Ok(()),
            "/help" => {
                println!("{HELP_DETAILS}");
                continue;
            }
            "/memory" => {
                println!("{}", agent.memory_text());
                continue;
            }
            "/session" => {
                println!("{}", agent.session_path().display());
                continue;
            }
            "/reset" => {
                agent.reset()?;
                println!("session reset");
                continue;
            }
            _ => {}
        }

        println!();
        match agent.ask(user_input) {
            Ok(answer) => println!("{answer}"),
            Err(error) => eprintln!("{error:?}"),
        }
    }
}

#[cfg(test)]
mod demo_config_tests {
    //! `--demo-config` / `--provision-all` file round trip and precedence.
    //! Pure text handling -- no Twizzler object is touched -- so these run
    //! on the host.

    use super::*;

    fn id(n: u128) -> twizzler::object::ObjID {
        twizzler::object::ObjID::from(n)
    }

    /// `Args` with no object flags given, the way `--demo-config` alone
    /// would leave it. Built through clap so this stays in step with the real
    /// defaults rather than a hand-rolled struct literal.
    fn bare_args() -> Args {
        Args::try_parse_from(["twizbox"]).unwrap()
    }

    #[test]
    fn provision_all_text_parses_back_to_the_same_config() {
        let written = DemoConfig {
            key_object: Some(id(0x1)),
            routine_object: Some(id(0x2)),
            routine_entry: Some(0x10000),
            input_object: Some(id(0x3)),
            output_object: Some(id(0x4)),
            stack_object: Some(id(0x5)),
            keyctx_object: Some(id(0xabcdef0123456789abcdef0123456789)),
        };
        let text = written.to_text();
        // Same `name value` format the console printout uses: 16-wide name
        // column, 32-hex ids, `0x`-prefixed entry offset.
        assert!(text.contains("key_object       00000000000000000000000000000001\n"), "{text}");
        assert!(text.contains("entry_offset     0x10000\n"), "{text}");
        assert!(text.contains("keyctx_object    abcdef0123456789abcdef0123456789\n"), "{text}");
        assert_eq!(DemoConfig::parse(&text).unwrap(), written);
    }

    #[test]
    fn parse_ignores_unknown_lines_comments_and_blanks() {
        // The whole --provision-all printout pasted in, VERIFY lines and all.
        let text = "\
# pasted from the console
key_object       00000000000000000000000000000001

routine_object   00000000000000000000000000000002
entry_offset     0x10000
keyctx_flags     GATED
routine_cap      target=00000000000000000000000000000002 prots=READ|EXEC gate=Gate { offset: 0x10000, length: 1, align: 1 }
VERIFY total_caps=3 all_verified=true
keyctx_object    00000000000000000000000000000007
";
        let config = DemoConfig::parse(text).unwrap();
        assert_eq!(config.key_object, Some(id(1)));
        assert_eq!(config.routine_object, Some(id(2)));
        assert_eq!(config.routine_entry, Some(0x10000));
        assert_eq!(config.keyctx_object, Some(id(7)));
        assert_eq!(config.input_object, None);
    }

    #[test]
    fn parse_rejects_bad_values_duplicates_and_missing_values() {
        let bad = DemoConfig::parse("key_object zz\n").unwrap_err();
        assert!(format!("{bad:#}").contains("line 1"), "{bad:#}");
        let dup = DemoConfig::parse("stack_object 1\nstack_object 2\n").unwrap_err();
        assert!(format!("{dup:#}").contains("more than once"), "{dup:#}");
        let missing = DemoConfig::parse("entry_offset\n").unwrap_err();
        assert!(format!("{missing:#}").contains("has no value"), "{missing:#}");
    }

    #[test]
    fn explicit_flags_win_over_file_values() {
        let mut args = bare_args();
        args.key_object = Some(id(0xaa));
        args.routine_entry = Some(0x20000);
        let file = DemoConfig {
            key_object: Some(id(0x1)),
            routine_object: Some(id(0x2)),
            routine_entry: Some(0x10000),
            input_object: Some(id(0x3)),
            output_object: Some(id(0x4)),
            stack_object: Some(id(0x5)),
            keyctx_object: Some(id(0x6)),
        };
        file.apply_to(&mut args);
        // Explicit values kept ...
        assert_eq!(args.key_object, Some(id(0xaa)));
        assert_eq!(args.routine_entry, Some(0x20000));
        // ... everything else filled from the file.
        assert_eq!(args.routine_object, Some(id(0x2)));
        assert_eq!(args.input_object, Some(id(0x3)));
        assert_eq!(args.output_object, Some(id(0x4)));
        assert_eq!(args.stack_object, Some(id(0x5)));
        assert_eq!(args.keyctx_object, Some(id(0x6)));
    }

    #[test]
    fn demo_config_is_not_a_run_and_exit_flag() {
        // Only supplies values: parsing it leaves every run-and-exit flag off,
        // so the normal agent path is what follows.
        let args = Args::try_parse_from(["twizbox", "--demo-config", "/data/keyctx-demo.txt"]).unwrap();
        assert_eq!(args.demo_config.as_deref(), Some("/data/keyctx-demo.txt"));
        assert!(!args.provision_all && !args.selftest && args.diagnose_encrypt_keyctx.is_none());
    }
}
