//! Ed25519 signing routine built as a self-contained, position-independent
//! `.text` blob. The compiled object is accepted only if inspection confirms
//! no calls, relocations, external data sections, or compiler support symbols.
#![no_std]
#![allow(clippy::missing_safety_doc)]

use core::arch::asm;

const MAX_MESSAGE: usize = 4096;
const KEY_LEN_OFFSET: usize = 0;
const KEY_BYTES_OFFSET: usize = 4;
const PRIVATE_FRAME_BYTES: usize = 0x4000;

type Gf = [i64; 16];
type Point = [Gf; 4];

#[inline(always)]
fn opaque_zero_i64() -> i64 {
    let z: i64;
    unsafe { asm!("xor {0:e}, {0:e}", out(reg) z, options(nomem, nostack)) }
    z
}

#[inline(always)]
fn gf0() -> Gf { [opaque_zero_i64(); 16] }

#[inline(always)]
fn zero_i64_31() -> [i64; 31] { [opaque_zero_i64(); 31] }

#[inline(always)]
fn zero_i64_64() -> [i64; 64] { [opaque_zero_i64(); 64] }

#[inline(always)]
fn zero_u8_32() -> [u8; 32] {
    unsafe { core::mem::transmute([opaque_zero_i64() as u64; 4]) }
}

#[inline(always)]
fn zero_u8_64() -> [u8; 64] {
    unsafe { core::mem::transmute([opaque_zero_i64() as u64; 8]) }
}

#[inline(always)]
fn zero_u64_16() -> [u64; 16] { [opaque_zero_i64() as u64; 16] }

#[inline(always)]
fn gf1() -> Gf { let mut x = gf0(); x[0] = 1; x }

#[inline(always)]
fn d2() -> Gf {
    [0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0,
     0xd130, 0xeef3, 0x80f2, 0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406]
}

#[inline(always)]
fn base_x() -> Gf {
    [0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c,
     0xdc5c, 0xfdd6, 0xe231, 0xc0a4, 0x53fe, 0xcd6e, 0x36d3, 0x2169]
}

#[inline(always)]
fn base_y() -> Gf {
    [0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
     0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666]
}

#[inline(always)]
fn car25519(o: &mut Gf) {
    let mut i = 0usize;
    while i < 16 {
        o[i] = o[i].wrapping_add(1i64 << 16);
        let c = o[i] >> 16;
        let ni = if i < 15 { i + 1 } else { 0 };
        let extra = if i == 15 { 37 } else { 0 };
        o[ni] = o[ni].wrapping_add(c.wrapping_sub(1).wrapping_add(
            extra * c.wrapping_sub(1)));
        o[i] = o[i].wrapping_sub(c << 16);
        i += 1;
    }
}

#[inline(always)]
fn sel25519(p: &mut Gf, q: &mut Gf, b: u8) {
    let c = !(b as i64).wrapping_sub(1);
    let mut i = 0usize;
    while i < 16 {
        let t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
        i += 1;
    }
}

#[inline(always)]
unsafe fn pack25519(out: *mut u8, n: &Gf) {
    let mut t = *n;
    car25519(&mut t); car25519(&mut t); car25519(&mut t);
    let mut round = 0;
    while round < 2 {
        let mut m = gf0();
        m[0] = t[0].wrapping_sub(0xffed);
        let mut i = 1usize;
        while i < 15 {
            m[i] = t[i].wrapping_sub(0xffff).wrapping_sub((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
            i += 1;
        }
        m[15] = t[15].wrapping_sub(0x7fff).wrapping_sub((m[14] >> 16) & 1);
        let b = ((m[15] >> 16) & 1) as u8;
        m[14] &= 0xffff;
        sel25519(&mut t, &mut m, 1u8.wrapping_sub(b));
        round += 1;
    }
    let mut i = 0usize;
    while i < 16 {
        core::ptr::write(out.add(2 * i), t[i] as u8);
        core::ptr::write(out.add(2 * i + 1), (t[i] >> 8) as u8);
        i += 1;
    }
}

#[inline(always)]
fn add_gf(a: &Gf, b: &Gf) -> Gf {
    let mut o = gf0();
    let mut i = 0; while i < 16 { o[i] = a[i].wrapping_add(b[i]); i += 1; } o
}

#[inline(always)]
fn sub_gf(a: &Gf, b: &Gf) -> Gf {
    let mut o = gf0();
    let mut i = 0; while i < 16 { o[i] = a[i].wrapping_sub(b[i]); i += 1; } o
}

#[inline(always)]
fn mul_gf(a: &Gf, b: &Gf) -> Gf {
    let mut t = zero_i64_31();
    let mut i = 0usize;
    while i < 16 {
        let mut j = 0usize;
        while j < 16 {
            t[i + j] = t[i + j].wrapping_add(a[i].wrapping_mul(b[j]));
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < 15 { t[i] = t[i].wrapping_add(38i64.wrapping_mul(t[i + 16])); i += 1; }
    let mut o = gf0();
    i = 0; while i < 16 { o[i] = t[i]; i += 1; }
    car25519(&mut o); car25519(&mut o); o
}

#[inline(always)]
fn square_gf(a: &Gf) -> Gf { mul_gf(a, a) }

#[inline(always)]
fn inv25519(input: &Gf) -> Gf {
    let mut c = *input;
    let mut a = 253i32;
    while a >= 0 {
        c = square_gf(&c);
        if a != 2 && a != 4 { c = mul_gf(&c, input); }
        a -= 1;
    }
    c
}

#[inline(always)]
fn point_add(p: &mut Point, q: &Point) {
    let a = mul_gf(&sub_gf(&p[1], &p[0]), &sub_gf(&q[1], &q[0]));
    let b = mul_gf(&add_gf(&p[0], &p[1]), &add_gf(&q[0], &q[1]));
    let c = mul_gf(&mul_gf(&p[3], &q[3]), &d2());
    let d = add_gf(&mul_gf(&p[2], &q[2]), &mul_gf(&p[2], &q[2]));
    let e = sub_gf(&b, &a);
    let f = sub_gf(&d, &c);
    let g = add_gf(&d, &c);
    let h = add_gf(&b, &a);
    p[0] = mul_gf(&e, &f);
    p[1] = mul_gf(&h, &g);
    p[2] = mul_gf(&g, &f);
    p[3] = mul_gf(&e, &h);
}

#[inline(always)]
fn point_cswap(p: &mut Point, q: &mut Point, b: u8) {
    let mut i = 0; while i < 4 { sel25519(&mut p[i], &mut q[i], b); i += 1; }
}

#[inline(always)]
unsafe fn scalarbase(out: *mut u8, scalar: *const u8) {
    let x = base_x(); let y = base_y();
    let mut q = [x, y, gf1(), mul_gf(&x, &y)];
    let mut p = [gf0(), gf1(), gf1(), gf0()];
    let mut i = 255i32;
    while i >= 0 {
        let b = (core::ptr::read(scalar.add((i as usize) >> 3)) >> ((i as usize) & 7)) & 1;
        point_cswap(&mut p, &mut q, b);
        point_add(&mut q, &p);
        let pc = p;
        point_add(&mut p, &pc);
        point_cswap(&mut p, &mut q, b);
        i -= 1;
    }
    let zi = inv25519(&p[2]);
    let tx = mul_gf(&p[0], &zi);
    let ty = mul_gf(&p[1], &zi);
    pack25519(out, &ty);
    let mut xb = zero_u8_32();
    pack25519(xb.as_mut_ptr(), &tx);
    let last = core::ptr::read(out.add(31));
    core::ptr::write(out.add(31), last ^ ((xb[0] & 1) << 7));
}

#[inline(always)]
fn rotr(x: u64, n: u32) -> u64 { x.rotate_right(n) }
#[inline(always)]
fn big0(x: u64) -> u64 { rotr(x,28)^rotr(x,34)^rotr(x,39) }
#[inline(always)]
fn big1(x: u64) -> u64 { rotr(x,14)^rotr(x,18)^rotr(x,41) }
#[inline(always)]
fn small0(x: u64) -> u64 { rotr(x,1)^rotr(x,8)^(x>>7) }
#[inline(always)]
fn small1(x: u64) -> u64 { rotr(x,19)^rotr(x,61)^(x>>6) }

#[inline(always)]
fn eq_mask(x: usize, y: usize) -> u64 {
    let v = (x ^ y) as u64;
    let nonzero = (v | v.wrapping_neg()) >> 63;
    0u64.wrapping_sub(nonzero ^ 1)
}

#[inline(always)]
unsafe fn segment_byte(a: *const u8, al: usize, b: *const u8, bl: usize,
                       c: *const u8, cl: usize, pos: usize) -> u8 {
    if pos < al { core::ptr::read(a.add(pos)) }
    else if pos < al.wrapping_add(bl) { core::ptr::read(b.add(pos - al)) }
    else if pos < al.wrapping_add(bl).wrapping_add(cl) { core::ptr::read(c.add(pos - al - bl)) }
    else { 0 }
}

#[inline(always)]
fn k(i: usize) -> u64 {
    let mut r = 0u64;
    macro_rules! take { ($n:expr,$v:expr) => {{ r |= ($v as u64) & eq_mask(i,$n); core::hint::black_box(r); }}; }
    take!(0,0x428a2f98d728ae22);take!(1,0x7137449123ef65cd);take!(2,0xb5c0fbcfec4d3b2f);take!(3,0xe9b5dba58189dbbc);
    take!(4,0x3956c25bf348b538);take!(5,0x59f111f1b605d019);take!(6,0x923f82a4af194f9b);take!(7,0xab1c5ed5da6d8118);
    take!(8,0xd807aa98a3030242);take!(9,0x12835b0145706fbe);take!(10,0x243185be4ee4b28c);take!(11,0x550c7dc3d5ffb4e2);
    take!(12,0x72be5d74f27b896f);take!(13,0x80deb1fe3b1696b1);take!(14,0x9bdc06a725c71235);take!(15,0xc19bf174cf692694);
    take!(16,0xe49b69c19ef14ad2);take!(17,0xefbe4786384f25e3);take!(18,0x0fc19dc68b8cd5b5);take!(19,0x240ca1cc77ac9c65);
    take!(20,0x2de92c6f592b0275);take!(21,0x4a7484aa6ea6e483);take!(22,0x5cb0a9dcbd41fbd4);take!(23,0x76f988da831153b5);
    take!(24,0x983e5152ee66dfab);take!(25,0xa831c66d2db43210);take!(26,0xb00327c898fb213f);take!(27,0xbf597fc7beef0ee4);
    take!(28,0xc6e00bf33da88fc2);take!(29,0xd5a79147930aa725);take!(30,0x06ca6351e003826f);take!(31,0x142929670a0e6e70);
    take!(32,0x27b70a8546d22ffc);take!(33,0x2e1b21385c26c926);take!(34,0x4d2c6dfc5ac42aed);take!(35,0x53380d139d95b3df);
    take!(36,0x650a73548baf63de);take!(37,0x766a0abb3c77b2a8);take!(38,0x81c2c92e47edaee6);take!(39,0x92722c851482353b);
    take!(40,0xa2bfe8a14cf10364);take!(41,0xa81a664bbc423001);take!(42,0xc24b8b70d0f89791);take!(43,0xc76c51a30654be30);
    take!(44,0xd192e819d6ef5218);take!(45,0xd69906245565a910);take!(46,0xf40e35855771202a);take!(47,0x106aa07032bbd1b8);
    take!(48,0x19a4c116b8d2d0c8);take!(49,0x1e376c085141ab53);take!(50,0x2748774cdf8eeb99);take!(51,0x34b0bcb5e19b48a8);
    take!(52,0x391c0cb3c5c95a63);take!(53,0x4ed8aa4ae3418acb);take!(54,0x5b9cca4f7763e373);take!(55,0x682e6ff3d6b2b8a3);
    take!(56,0x748f82ee5defb2fc);take!(57,0x78a5636f43172f60);take!(58,0x84c87814a1f0ab72);take!(59,0x8cc702081a6439ec);
    take!(60,0x90befffa23631e28);take!(61,0xa4506cebde82bde9);take!(62,0xbef9a3f7b2c67915);take!(63,0xc67178f2e372532b);
    take!(64,0xca273eceea26619c);take!(65,0xd186b8c721c0c207);take!(66,0xeada7dd6cde0eb1e);take!(67,0xf57d4f7fee6ed178);
    take!(68,0x06f067aa72176fba);take!(69,0x0a637dc5a2c898a6);take!(70,0x113f9804bef90dae);take!(71,0x1b710b35131c471b);
    take!(72,0x28db77f523047d84);take!(73,0x32caab7b40c72493);take!(74,0x3c9ebe0a15c9bebc);take!(75,0x431d67c49c100d4c);
    take!(76,0x4cc5d4becb3e42b6);take!(77,0x597f299cfc657e2a);take!(78,0x5fcb6fab3ad6faec);take!(79,0x6c44198c4a475817);
    r
}

#[inline(always)]
unsafe fn sha512(out: *mut u8, a: *const u8, al: usize, b: *const u8, bl: usize,
                 c: *const u8, cl: usize) {
    let total = al.wrapping_add(bl).wrapping_add(cl);
    let blocks = total.wrapping_add(17).wrapping_add(127) / 128;
    let mut h = [0x6a09e667f3bcc908u64,0xbb67ae8584caa73b,0x3c6ef372fe94f82b,0xa54ff53a5f1d36f1,
                 0x510e527fade682d1,0x9b05688c2b3e6c1f,0x1f83d9abfb41bd6b,0x5be0cd19137e2179];
    let mut block = 0usize;
    while block < blocks {
        let mut w = zero_u64_16();
        let mut j = 0usize;
        while j < 16 {
            let mut v = 0u64;
            let mut z = 0usize;
            while z < 8 {
                let pos = block * 128 + j * 8 + z;
                let byte = if pos < total { segment_byte(a,al,b,bl,c,cl,pos) }
                    else if pos == total { 0x80 }
                    else if pos >= blocks * 128 - 8 {
                        let shift = ((blocks * 128 - 1 - pos) * 8) as u32;
                        (((total as u64).wrapping_mul(8) >> shift) & 0xff) as u8
                    } else { 0 };
                v = (v << 8) | byte as u64;
                z += 1;
            }
            w[j] = v; j += 1;
        }
        let (mut aa,mut bb,mut cc,mut dd,mut ee,mut ff,mut gg,mut hh)=(h[0],h[1],h[2],h[3],h[4],h[5],h[6],h[7]);
        let mut i = 0usize;
        while i < 80 {
            let wi = if i < 16 { w[i] } else {
                let q = small1(w[(i+14)&15]).wrapping_add(w[(i+9)&15])
                    .wrapping_add(small0(w[(i+1)&15])).wrapping_add(w[i&15]);
                w[i&15]=q; q
            };
            let t1=hh.wrapping_add(big1(ee)).wrapping_add((ee&ff)^((!ee)&gg)).wrapping_add(k(i)).wrapping_add(wi);
            let t2=big0(aa).wrapping_add((aa&bb)^(aa&cc)^(bb&cc));
            hh=gg;gg=ff;ff=ee;ee=dd.wrapping_add(t1);dd=cc;cc=bb;bb=aa;aa=t1.wrapping_add(t2);
            i+=1;
        }
        h[0]=h[0].wrapping_add(aa);h[1]=h[1].wrapping_add(bb);h[2]=h[2].wrapping_add(cc);h[3]=h[3].wrapping_add(dd);
        h[4]=h[4].wrapping_add(ee);h[5]=h[5].wrapping_add(ff);h[6]=h[6].wrapping_add(gg);h[7]=h[7].wrapping_add(hh);
        block+=1;
    }
    let mut i=0usize; while i<8 { let mut j=0; while j<8 { core::ptr::write(out.add(i*8+j),(h[i]>>(56-8*j)) as u8); j+=1;} i+=1; }
}

#[inline(always)]
fn lbyte(i: usize) -> i64 {
    let mut r=0u64;
    macro_rules! take { ($n:expr,$v:expr) => {{ r |= ($v as u64) & eq_mask(i,$n); core::hint::black_box(r); }}; }
    take!(0,0xed);take!(1,0xd3);take!(2,0xf5);take!(3,0x5c);take!(4,0x1a);take!(5,0x63);take!(6,0x12);take!(7,0x58);
    take!(8,0xd6);take!(9,0x9c);take!(10,0xf7);take!(11,0xa2);take!(12,0xde);take!(13,0xf9);take!(14,0xde);take!(15,0x14);take!(31,0x10);r as i64
}

#[inline(always)]
unsafe fn mod_l(out: *mut u8, x: &mut [i64;64]) {
    let mut i=63i32;
    while i>=32 {
        let mut carry=0i64; let mut j=i-32;
        while j<i-12 {
            let u=j as usize; x[u]=x[u].wrapping_add(carry).wrapping_sub(16i64.wrapping_mul(x[i as usize]).wrapping_mul(lbyte((j-(i-32)) as usize)));
            carry=(x[u].wrapping_add(128))>>8; x[u]=x[u].wrapping_sub(carry<<8); j+=1;
        }
        x[j as usize]=x[j as usize].wrapping_add(carry); x[i as usize]=0; i-=1;
    }
    let mut carry=0i64; let mut j=0usize;
    while j<32 { x[j]=x[j].wrapping_add(carry).wrapping_sub((x[31]>>4).wrapping_mul(lbyte(j))); carry=x[j]>>8; x[j]&=255; j+=1; }
    j=0; while j<32 { x[j]=x[j].wrapping_sub(carry.wrapping_mul(lbyte(j))); j+=1; }
    i=0; while i<32 { x[i as usize+1]=x[i as usize+1].wrapping_add(x[i as usize]>>8); core::ptr::write(out.add(i as usize),x[i as usize] as u8); i+=1; }
}

#[inline(always)]
unsafe fn reduce(buf: *mut u8) {
    let mut x=zero_i64_64(); let mut i=0; while i<64 { x[i]=core::ptr::read(buf.add(i)) as i64; i+=1; } mod_l(buf,&mut x);
}

#[inline(always)]
unsafe fn sign_core(key_base:*const u8,msg:*const u8,n:usize,out:*mut u8)->usize {
    let len=core::ptr::read_unaligned(key_base.add(KEY_LEN_OFFSET) as *const u32) as usize;
    if len!=32 || n>MAX_MESSAGE { return 0; }
    let seed=key_base.add(KEY_BYTES_OFFSET);
    let mut d=zero_u8_64(); sha512(d.as_mut_ptr(),seed,32,core::ptr::null(),0,core::ptr::null(),0);
    d[0]&=248; d[31]&=127; d[31]|=64;
    let mut public=zero_u8_32(); scalarbase(public.as_mut_ptr(),d.as_ptr());
    let mut r=zero_u8_64(); sha512(r.as_mut_ptr(),d.as_ptr().add(32),32,msg,n,core::ptr::null(),0); reduce(r.as_mut_ptr());
    scalarbase(out,r.as_ptr());
    let mut h=zero_u8_64(); sha512(h.as_mut_ptr(),out,32,public.as_ptr(),32,msg,n); reduce(h.as_mut_ptr());
    let mut x=zero_i64_64(); let mut i=0; while i<32 { x[i]=r[i] as i64; i+=1; }
    i=0; while i<32 { let mut j=0; while j<32 { x[i+j]=x[i+j].wrapping_add((h[i] as i64).wrapping_mul(d[j] as i64)); j+=1;} i+=1; }
    mod_l(out.add(32),&mut x); 64
}

#[no_mangle]
pub unsafe extern "C" fn sign_entry(stack_top:*mut u8,key_base:*const u8,message:*const u8,message_len:usize,signature_out:*mut u8)->usize {
    let saved_rsp:u64; let aligned_top:u64;
    let (mut kb,mut m,mut ml,mut out)=(key_base,message,message_len,signature_out);
    asm!("mov r15, rsp","mov r14, {arg}","and r14, -16","mov rsp, r14","sub rsp, {frame}","// carried: {kb} {m} {ml} {out}",
        arg=in(reg) stack_top,frame=const PRIVATE_FRAME_BYTES,kb=inout(reg) kb,m=inout(reg) m,ml=inout(reg) ml,out=inout(reg) out,
        out("r15") saved_rsp,out("r14") aligned_top);
    let mut written=sign_core(kb,m,ml,out);
    #[cfg(not(feature="scrub_off"))]
    asm!("mov r11, r14","sub r11, {frame}","2:","cmp r11, r14","jae 3f","mov qword ptr [r11], 0","add r11, 8","jmp 2b","3:",
        "pxor xmm0, xmm0","pxor xmm1, xmm1","pxor xmm2, xmm2","pxor xmm3, xmm3","pxor xmm4, xmm4","pxor xmm5, xmm5","pxor xmm6, xmm6","pxor xmm7, xmm7",
        "pxor xmm8, xmm8","pxor xmm9, xmm9","pxor xmm10, xmm10","pxor xmm11, xmm11","pxor xmm12, xmm12","pxor xmm13, xmm13","pxor xmm14, xmm14","pxor xmm15, xmm15",
        "xor ecx,ecx","xor edx,edx","xor esi,esi","xor edi,edi","xor r8d,r8d","xor r9d,r9d","xor r10d,r10d","xor r11d,r11d","xor r12d,r12d","xor r13d,r13d",
        "mov rsp,r15","xor r14d,r14d","xor r15d,r15d",frame=const PRIVATE_FRAME_BYTES,inout("rax") written,inout("r14") aligned_top=>_,inout("r15") saved_rsp=>_,
        out("rcx")_,out("rdx")_,out("rsi")_,out("rdi")_,out("r8")_,out("r9")_,out("r10")_,out("r11")_,out("r12")_,out("r13")_,
        out("xmm0")_,out("xmm1")_,out("xmm2")_,out("xmm3")_,out("xmm4")_,out("xmm5")_,out("xmm6")_,out("xmm7")_,out("xmm8")_,out("xmm9")_,out("xmm10")_,out("xmm11")_,out("xmm12")_,out("xmm13")_,out("xmm14")_,out("xmm15")_);
    #[cfg(feature="scrub_off")]
    asm!("mov rsp,r15",inout("rax") written,inout("r14") aligned_top=>_,inout("r15") saved_rsp=>_);
    written
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! { loop {} }
