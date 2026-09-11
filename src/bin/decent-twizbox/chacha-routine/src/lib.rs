//! ChaCha20 (RFC 8439) keystream-XOR, compiled to a flat, position-independent
//! `.text` blob with **no** `call` instructions, **no** relocations, **no**
//! `__rust_probestack`, and **no** `.rodata`/`.data`/GOT references. Those are
//! hard requirements (the blob is meant to be copied raw into a Twizzler
//! object and entered by an ordinary indirect call on the same thread, with a
//! security context later holding a gated EXEC capability on it), so the code
//! is written against them deliberately:
//!
//!   - **No slices, no indexing, no array initializers.** `[0u8; N]` can lower
//!     to `memset` and `a[i]` can lower to `panic_bounds_check` (a `call`).
//!     Everything is raw-pointer reads/writes and named scalar locals.
//!   - **All arithmetic is `wrapping_*`** so no overflow-check panic path is
//!     ever emitted (belt-and-suspenders with `overflow-checks = false`).
//!   - **Constants are immediates** (the ChaCha sigma words, masks), never
//!     `static`s, so PIC codegen never needs a GOT load.
//!   - **The quarter-round is a macro** mutating locals in place, and every
//!     helper is `#[inline(always)]`, so nothing becomes an out-of-line call.
//!
//! These properties are not trusted from reading the source -- they are
//! verified on the compiled object with `objdump -d` / `readelf -r` / `nm`
//! (see the task report). This comment only explains *why* the code looks the
//! way it does.
//!
//! All arguments are adversary-controlled. The key length is *not* passed in:
//! the routine reads it itself out of the `KeyBase` the agent mapped.
//! `key_base` points at that object's base; the u32 length prefix lives at
//! [`KEY_LEN_OFFSET`] and the key bytes at [`KEY_BYTES_OFFSET`]. This is the
//! whole point of the argument shape -- *agent code never dereferences the key
//! object at all*; the first load of any key byte (the length included)
//! happens here, inside the blob, under whatever security context authorized
//! the fetch of this very instruction. That length is untrusted: it is clamped
//! to 32 (never believed), and `input_len` to `MAX_INPUT` (4096); nothing is
//! read or written past those. `stack_top` is validated by nothing here (there
//! is nothing to validate it against without calling out): under a KeyCtx a
//! hostile pointer can only reach objects that context can write; under the
//! agent's own context the private stack object faults. See the task report,
//! Phase 1.
//!
//! # Private stack (Phase 1/2)
//!
//! `encrypt_entry` runs its whole body on a *private* stack whose top the
//! caller passes in `stack_top`. The compiler's frame -- every spill, every
//! local, the 16 ChaCha state words that used to land on the caller's thread
//! stack -- is redirected there by switching `rsp` in the prologue `asm!`
//! before any of that frame is touched, and switched back in the epilogue
//! `asm!` before the compiler's own `ret`. On the way out the entire frame
//! region on the private stack is zeroed and every GPR that could hold key or
//! keystream material is cleared, so nothing the agent can read (the caller's
//! stack, the registers on return) carries key-derived state. The private
//! stack itself is the thing a KeyCtx capability gates: with no such
//! capability the agent cannot read it either.
#![no_std]
#![allow(clippy::missing_safety_doc)]

use core::arch::asm;

/// Largest plaintext this routine will process in one call. Inputs longer than
/// this are silently truncated (only the first `MAX_INPUT` bytes are XORed and
/// counted in the return value) -- a hard cap, not an error, because this is a
/// fixed-size code blob with no way to signal a rich error and no allocator.
const MAX_INPUT: usize = 4096;

/// ChaCha key length in bytes. Keys shorter than this are zero-extended; keys
/// longer than this are truncated to the first 32 bytes.
const KEY_LEN: usize = 32;

/// Byte offsets, within the `KeyBase` object the agent maps and hands us as
/// `key_base`, of its u32 length prefix and of the key bytes that follow. The
/// routine reads the length from `key_base + KEY_LEN_OFFSET` and the key from
/// `key_base + KEY_BYTES_OFFSET` -- so that agent code never has to touch the
/// key object to learn either. These MUST match `KeyBase`'s `#[repr(C)]`
/// layout in the agent crate (`decent-twizbox` `src/agent/tools/encrypt.rs`):
/// `len: u32` at offset 0, `bytes: [u8; _]` at offset 4. `#[repr(C)]` there is
/// what makes these offsets fixed and knowable from here (a `repr(Rust)`
/// `KeyBase` would reorder the array ahead of the length).
const KEY_LEN_OFFSET: usize = 0;
const KEY_BYTES_OFFSET: usize = 4;

/// Bytes reserved just below `stack_top` for `encrypt_entry`'s
/// compiler-generated frame. Must be **>= the frame size** `objdump` reports
/// for the function and a multiple of 16 (to keep `rsp` 16-aligned per SysV).
/// The prologue sets `rsp = (stack_top & !15) - PRIVATE_FRAME_BYTES`, so the
/// whole frame lives in `[rsp, stack_top&!15)`, and the epilogue zeroes
/// exactly that region. Sized generously (the measured frame is a few hundred
/// bytes) so it stays correct across edits to the compute; the private stack
/// object is far larger than this.
const PRIVATE_FRAME_BYTES: usize = 0x1000;

/// The only export. Encrypts (== decrypts; it is a stream cipher) `input_len`
/// bytes at `input` into `output` using ChaCha20 with the given `key`/`nonce`,
/// returning the number of bytes written.
///
/// `stack_top` is a pointer to the top (highest address) of a private stack
/// the routine runs on; see the module-level "Private stack" note. It is the
/// **first** argument so it arrives in a register (`rdi`) that the prologue
/// consumes directly: making it the 7th (stack-passed) argument instead made
/// the compiler load it and spill another argument to the caller frame
/// *before* the switch (an rsp-relative store the switch is meant to preclude
/// -- observed in objdump). In `rdi` no such pre-switch store is emitted.
///
/// Nonce mapping: RFC 8439 uses a 96-bit nonce (state words 13,14,15). This
/// routine takes a `u64`: word 13 is fixed to 0, word 14 = low 32 bits of
/// `nonce`, word 15 = high 32 bits. The block counter (word 12) starts at 1,
/// matching the RFC 8439 §2.4.2 worked example (block 0 is conventionally
/// reserved, e.g. for a Poly1305 key). So the §2.4.2 vector is reproduced with
/// `nonce == 0x0000_0000_4a00_0000`.
///
/// # Safety
/// `key_base` must point at a readable `KeyBase`: a u32 length prefix at
/// [`KEY_LEN_OFFSET`] followed by key bytes at [`KEY_BYTES_OFFSET`]. The
/// routine reads that u32 and then at most `min(len, 32)` key bytes, and
/// nothing else from the object. `input` must be readable and `output`
/// writable for `min(input_len, 4096)` bytes. `output` must not alias the key
/// object. `input`/`output` may alias (in-place) since each output byte is
/// written after its corresponding input byte is read. `stack_top` must point
/// just past a writable region of at least `PRIVATE_FRAME_BYTES` bytes.
#[no_mangle]
pub unsafe extern "C" fn encrypt_entry(
    stack_top: *mut u8,
    key_base: *const u8,
    input: *const u8,
    input_len: usize,
    output: *mut u8,
    nonce: u64,
) -> usize {
    // ---- PROLOGUE: switch onto the private stack ---------------------------
    // r15 <- caller rsp (the value just after the compiler's own prologue;
    //        restored on exit so the compiler epilogue's pops/ret work).
    // r14 <- (stack_top & !15), the 16-aligned private top; also the upper
    //        bound of the scrub. rsp <- r14 - PRIVATE_FRAME_BYTES, so every
    //        rsp-relative spill the compiler emits below lands on the private
    //        stack. No rsp-relative *store* precedes this switch (verified with
    //        objdump); the only thing before it is the load of `stack_top`.
    let saved_rsp: u64;
    let aligned_top: u64;
    // The five data arguments are passed *through* the prologue as `inout`
    // (read then clobbered), so their live-across-the-switch home is the
    // asm's output register, never a caller-frame slot. This is not cosmetic:
    // the compiler assumes `rsp` is unchanged by the asm, so a value it spills
    // to `k(%rsp)` before the switch and reloads from `k(%rsp)` after would
    // read the *private* frame (garbage) -- a real crash observed when these
    // were plain inputs. `key_base` is carried the same way: the key length
    // read and the key-byte reads below all happen *after* the switch, off the
    // register the asm hands back. Referenced in the trailing comment so the
    // macro accepts them; the asm does not actually modify the registers.
    let (mut key_base, mut input, mut input_len, mut output, mut nonce) =
        (key_base, input, input_len, output, nonce);
    asm!(
        "mov r15, rsp",
        "mov r14, {arg}",
        "and r14, -16",
        "mov rsp, r14",
        "sub rsp, {frame}",
        "// carried: {kb} {in} {il} {out} {n}",
        arg = in(reg) stack_top,
        frame = const PRIVATE_FRAME_BYTES,
        kb = inout(reg) key_base,
        in = inout(reg) input,
        il = inout(reg) input_len,
        out = inout(reg) output,
        n = inout(reg) nonce,
        out("r15") saved_rsp,
        out("r14") aligned_top,
    );

    // Read the key length straight out of the mapped object (this is the load
    // that used to live in agent code) and clamp it. The length is untrusted:
    // a garbage or huge value is clamped to KEY_LEN, never believed, so at most
    // KEY_LEN key bytes are ever read (see `kbyte`'s `i < klen` guard). Both
    // this load and every key-byte load below happen after the rsp switch, off
    // the `key_base` register the prologue handed back.
    let raw_len = core::ptr::read_unaligned(key_base.add(KEY_LEN_OFFSET) as *const u32) as usize;
    let klen = if raw_len > KEY_LEN { KEY_LEN } else { raw_len };
    let key: *const u8 = key_base.add(KEY_BYTES_OFFSET);
    let ilen = if input_len > MAX_INPUT { MAX_INPUT } else { input_len };

    // Read one key byte with zero-extension past `klen`. Inlined -> no call.
    #[inline(always)]
    unsafe fn kbyte(key: *const u8, klen: usize, i: usize) -> u32 {
        if i < klen { core::ptr::read(key.add(i)) as u32 } else { 0 }
    }
    // Assemble a little-endian key word j (bytes 4j..4j+4). Inlined.
    #[inline(always)]
    unsafe fn kword(key: *const u8, klen: usize, j: usize) -> u32 {
        let b = j.wrapping_mul(4);
        kbyte(key, klen, b)
            | (kbyte(key, klen, b.wrapping_add(1)) << 8)
            | (kbyte(key, klen, b.wrapping_add(2)) << 16)
            | (kbyte(key, klen, b.wrapping_add(3)) << 24)
    }

    // Fixed ChaCha initial state, minus the per-block counter (word 12).
    // Sigma "expand 32-byte k" as four immediates -> no .rodata.
    let c0: u32 = 0x6170_7865;
    let c1: u32 = 0x3320_646e;
    let c2: u32 = 0x7962_2d32;
    let c3: u32 = 0x6b20_6574;
    let k0 = kword(key, klen, 0);
    let k1 = kword(key, klen, 1);
    let k2 = kword(key, klen, 2);
    let k3 = kword(key, klen, 3);
    let k4 = kword(key, klen, 4);
    let k5 = kword(key, klen, 5);
    let k6 = kword(key, klen, 6);
    let k7 = kword(key, klen, 7);
    let n0: u32 = 0; // fixed high nonce word
    let n1: u32 = (nonce & 0xffff_ffff) as u32;
    let n2: u32 = (nonce >> 32) as u32;

    // XOR one state word's 4 little-endian keystream bytes into output at
    // `base..base+4`, guarded so we never touch a byte past `ilen`. Inlined.
    #[inline(always)]
    unsafe fn emit(w: u32, base: usize, inp: *const u8, outp: *mut u8, ilen: usize) {
        let b0 = w as u8;
        let b1 = (w >> 8) as u8;
        let b2 = (w >> 16) as u8;
        let b3 = (w >> 24) as u8;
        if base < ilen {
            core::ptr::write(outp.add(base), core::ptr::read(inp.add(base)) ^ b0);
        }
        let o1 = base.wrapping_add(1);
        if o1 < ilen {
            core::ptr::write(outp.add(o1), core::ptr::read(inp.add(o1)) ^ b1);
        }
        let o2 = base.wrapping_add(2);
        if o2 < ilen {
            core::ptr::write(outp.add(o2), core::ptr::read(inp.add(o2)) ^ b2);
        }
        let o3 = base.wrapping_add(3);
        if o3 < ilen {
            core::ptr::write(outp.add(o3), core::ptr::read(inp.add(o3)) ^ b3);
        }
    }

    // Quarter-round, mutating four locals in place. rotate_left lowers to `rol`
    // (no call); wrapping_add to `add`.
    macro_rules! qr {
        ($a:ident, $b:ident, $c:ident, $d:ident) => {{
            $a = $a.wrapping_add($b); $d ^= $a; $d = $d.rotate_left(16);
            $c = $c.wrapping_add($d); $b ^= $c; $b = $b.rotate_left(12);
            $a = $a.wrapping_add($b); $d ^= $a; $d = $d.rotate_left(8);
            $c = $c.wrapping_add($d); $b ^= $c; $b = $b.rotate_left(7);
        }};
    }

    let mut off: usize = 0;
    let mut counter: u32 = 1; // RFC 8439 §2.4.2 initial block counter
    while off < ilen {
        // Working state for this block.
        let mut x0 = c0;  let mut x1 = c1;  let mut x2 = c2;  let mut x3 = c3;
        let mut x4 = k0;  let mut x5 = k1;  let mut x6 = k2;  let mut x7 = k3;
        let mut x8 = k4;  let mut x9 = k5;  let mut x10 = k6; let mut x11 = k7;
        let mut x12 = counter; let mut x13 = n0; let mut x14 = n1; let mut x15 = n2;

        // 20 rounds == 10 column+diagonal double-rounds.
        let mut r: u32 = 0;
        while r < 10 {
            qr!(x0, x4, x8, x12);
            qr!(x1, x5, x9, x13);
            qr!(x2, x6, x10, x14);
            qr!(x3, x7, x11, x15);
            qr!(x0, x5, x10, x15);
            qr!(x1, x6, x11, x12);
            qr!(x2, x7, x8, x13);
            qr!(x3, x4, x9, x14);
            r = r.wrapping_add(1);
        }

        // Add the original input words back (mod 2^32).
        x0 = x0.wrapping_add(c0);   x1 = x1.wrapping_add(c1);
        x2 = x2.wrapping_add(c2);   x3 = x3.wrapping_add(c3);
        x4 = x4.wrapping_add(k0);   x5 = x5.wrapping_add(k1);
        x6 = x6.wrapping_add(k2);   x7 = x7.wrapping_add(k3);
        x8 = x8.wrapping_add(k4);   x9 = x9.wrapping_add(k5);
        x10 = x10.wrapping_add(k6); x11 = x11.wrapping_add(k7);
        x12 = x12.wrapping_add(counter);
        x13 = x13.wrapping_add(n0); x14 = x14.wrapping_add(n1); x15 = x15.wrapping_add(n2);

        // XOR this 64-byte keystream block into the output.
        emit(x0, off, input, output, ilen);
        emit(x1, off.wrapping_add(4), input, output, ilen);
        emit(x2, off.wrapping_add(8), input, output, ilen);
        emit(x3, off.wrapping_add(12), input, output, ilen);
        emit(x4, off.wrapping_add(16), input, output, ilen);
        emit(x5, off.wrapping_add(20), input, output, ilen);
        emit(x6, off.wrapping_add(24), input, output, ilen);
        emit(x7, off.wrapping_add(28), input, output, ilen);
        emit(x8, off.wrapping_add(32), input, output, ilen);
        emit(x9, off.wrapping_add(36), input, output, ilen);
        emit(x10, off.wrapping_add(40), input, output, ilen);
        emit(x11, off.wrapping_add(44), input, output, ilen);
        emit(x12, off.wrapping_add(48), input, output, ilen);
        emit(x13, off.wrapping_add(52), input, output, ilen);
        emit(x14, off.wrapping_add(56), input, output, ilen);
        emit(x15, off.wrapping_add(60), input, output, ilen);

        counter = counter.wrapping_add(1);
        off = off.wrapping_add(64);
    }

    // ---- EPILOGUE: scrub the private frame, clear GPRs, restore rsp --------
    //
    // One `asm!` block, deliberately not split: `saved_rsp`/`aligned_top` are
    // read into r15/r14 *before* the block runs, so the scrub loop cannot zero
    // a spill slot the restore then reloads from. `rax` (== `ilen`) is
    // preserved as the return value; `rbp` is left to the compiler epilogue
    // (frame-pointer safety) and, like rbx/r12/r13/r14, is popped back to the
    // caller's value regardless -- callee-saved registers never carry a secret
    // out of the function. The caller-saved r{c,d}x/rsi/rdi/r8..r11 are the
    // ones that *would* leak keystream words, so they are cleared here.
    //
    // The scrub is `#[cfg]`'d out under `scrub_off` (the Phase-4b positive
    // control that proves the residue detector fires). The compiler cannot
    // elide the stores otherwise: they are plain `asm!` writes.
    //
    // `ilen` is carried in `rax` (`inout`) so the return value is materialized
    // *before* the block restores `rsp`; otherwise the compiler reloads it from
    // the (private) frame after the restore, reading the caller frame instead
    // -- the mirror of the prologue's pass-through, and just as load-bearing.
    let mut ilen = ilen;
    #[cfg(not(feature = "scrub_off"))]
    asm!(
        // zero [aligned_top - PRIVATE_FRAME_BYTES, aligned_top) == the whole
        // frame region, from the lowest rsp reached up to the private top.
        "mov r11, r14",
        "sub r11, {frame}",
        "2:",
        "cmp r11, r14",
        "jae 3f",
        "mov qword ptr [r11], 0",
        "add r11, 8",
        "jmp 2b",
        "3:",
        // clear every GPR that could hold key/keystream state (rax kept).
        "xor ecx, ecx",
        "xor edx, edx",
        "xor esi, esi",
        "xor edi, edi",
        "xor r8d, r8d",
        "xor r9d, r9d",
        "xor r10d, r10d",
        "xor r11d, r11d",
        "xor r12d, r12d",
        "xor r13d, r13d",
        // restore the caller's rsp, then clear the two remaining temporaries.
        "mov rsp, r15",
        "xor r14d, r14d",
        "xor r15d, r15d",
        frame = const PRIVATE_FRAME_BYTES,
        inout("rax") ilen,
        inout("r14") aligned_top => _,
        inout("r15") saved_rsp => _,
        out("rcx") _, out("rdx") _, out("rsi") _, out("rdi") _,
        out("r8") _, out("r9") _, out("r10") _, out("r11") _,
        out("r12") _, out("r13") _,
    );
    #[cfg(feature = "scrub_off")]
    asm!(
        // Same rsp restore, but NO frame scrub and NO GPR clears: this build
        // exists only to confirm the Phase-4b detector can see residue.
        "mov rsp, r15",
        inout("rax") ilen,
        inout("r14") aligned_top => _,
        inout("r15") saved_rsp => _,
    );

    ilen
}

/// Required for a `#[no_std]` crate. Never reached (no panic path exists in
/// `encrypt_entry`); compiles to a bare `jmp .` so the blob stays call-free.
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
