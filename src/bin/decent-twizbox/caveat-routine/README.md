# caveat-routine

The only code that can write a Twizbox workspace file. It runs inside each
task's GATED security context and is entered only at its gate; the design is
in `../src/cred/routine.rs`.

It is built separately, for bare `x86_64-unknown-none`, linked into a flat
image based at 0 (`link.ld`: one `.text` section, entry first, no data, GOT
or BSS), and extracted as raw bytes into `blob/`. `decent-twizbox` embeds
`blob/caveat.blob` and `blob/entry_offset` with `include_bytes!`; while they
are empty (the committed placeholders), the broker declines every write,
make and delete with "caveat routine blob not built".

## Build

```sh
./build-blob.sh
```

It refuses to write the blob unless:

1. the linked image has no relocations,
2. its only allocated section is `.text`,
3. `caveat_entry` is at offset 0,
4. the disassembly has no absolute addressing (`movabs`, `[0x...]`).

Then rebuild Twizbox so the new blob is embedded. Commit `blob/` once it is
built so the image build doesn't depend on running this.

## Layout contract

The constants at the top of `src/main.rs` mirror `../src/cred/routine.rs`
(record, state, stack and code offsets, entry and state layouts, op and status
codes) and `../src/cred/workspace.rs` (file header and data offset). Change
both together. `routine.rs` asserts the slot size, null page, file data offset
and file size limit at compile time.
