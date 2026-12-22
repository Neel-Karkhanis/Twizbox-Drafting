/* Everything the routine needs, in one section, entry first. Any writable
   data, GOT or BSS use is discarded, which makes the link fail loudly if code
   ever starts depending on them: the routine must be pure code + constants. */
ENTRY(caveat_entry)
SECTIONS {
    . = 0;
    .text : {
        KEEP(*(.text.caveat_entry))
        *(.text .text.*)
        *(.rodata .rodata.*)
    }
    /DISCARD/ : {
        *(.data .data.* .bss .bss.* .got .got.* .got.plt .eh_frame .eh_frame_hdr .comment .note .note.*)
    }
}
