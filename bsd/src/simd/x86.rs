//! x86_64 specializations (`Sse2`, `Sse4_2`, `Avx2`, `Avx512`) for [`BSDSimd`].

use std::arch::x86_64::*;

use fearless_simd::{f64x2, f64x4, f64x8, prelude::*, Avx2, Avx512};

use super::BSDSimd;

const LUT2_DIRTY: [u16; 4] = [0x0000, 0x00FF, 0xFF00, 0xFFFF];

#[rustfmt::skip]
const LUT4_DIRTY: [u32; 16] = [
    0x0000_0000, 0x0000_00FF, 0x0000_FF00, 0x0000_FFFF,
    0x00FF_0000, 0x00FF_00FF, 0x00FF_FF00, 0x00FF_FFFF,
    0xFF00_0000, 0xFF00_00FF, 0xFF00_FF00, 0xFF00_FFFF,
    0xFFFF_0000, 0xFFFF_00FF, 0xFFFF_FF00, 0xFFFF_FFFF,
];

#[inline(always)]
unsafe fn sse_store_dirty_bytes(dfp_ptr: *mut u8, mask_bits: u64) {
    *(dfp_ptr as *mut u16) = *LUT2_DIRTY.get_unchecked((mask_bits & 3) as usize);
}

#[inline(always)]
unsafe fn sse_zchain_dirty_mask(
    df: *const u8,
    fb: *const u16,
    es: usize,
    deg: usize,
    w: usize,
    valid_mask: u32,
) -> u32 {
    let mut dv = _mm_setzero_si128();
    let mut dv_hi = 0u16;
    for i in 0..deg {
        let p = df.add(*fb.add(es + i) as usize);
        dv = _mm_or_si128(dv, _mm_loadu_si128(p as *const __m128i));
        if w > 16 {
            dv_hi |= p.add(16).cast::<u16>().read_unaligned();
        }
    }
    let lo16 = _mm_movemask_epi8(dv) as u32;
    let hi2 = if w > 16 {
        (((dv_hi >> 7) & 1) as u32) | ((((dv_hi >> 15) & 1) as u32) << 1)
    } else {
        0
    };
    (lo16 | (hi2 << 16)) & valid_mask
}

/// 2-step Goldschmidt FMA reciprocal (~46-bit precision) for 4-wide `f64` (`den` in normal `f32` range).
#[target_feature(enable = "avx2,fma")]
#[inline]
fn avx2_rcp_nr2(den: __m256d, one: __m256d) -> __m256d {
    let r0 = _mm256_cvtps_pd(_mm_rcp_ps(_mm256_cvtpd_ps(den)));
    let e0 = _mm256_fnmadd_pd(den, r0, one);
    let r1 = _mm256_fmadd_pd(r0, e0, r0);
    let e1 = _mm256_mul_pd(e0, e0);
    _mm256_fmadd_pd(r1, e1, r1)
}

/// 2-step Goldschmidt FMA reciprocal for 2-wide `f64` tail (`den` in normal `f32` range).
#[target_feature(enable = "avx2,fma")]
#[inline]
fn sse_rcp_nr2(den: __m128d, one: __m128d) -> __m128d {
    let r0 = _mm_cvtps_pd(_mm_rcp_ps(_mm_cvtpd_ps(den)));
    let e0 = _mm_fnmadd_pd(den, r0, one);
    let r1 = _mm_fmadd_pd(r0, e0, r0);
    let e1 = _mm_mul_pd(e0, e0);
    _mm_fmadd_pd(r1, e1, r1)
}

/// Evaluate `sqrt(z * (1 - pc) / (1 + pc))` with a degree-four reciprocal-square-root correction.
#[target_feature(enable = "avx2,fma")]
#[inline]
fn avx2_horner4_zc2v(vpc: __m256d, vz: __m256d, one: __m256d) -> __m256d {
    let om_p2 = _mm256_fnmadd_pd(vpc, vpc, one);
    let x = _mm256_mul_pd(vz, om_p2);
    let u = _mm256_mul_pd(vz, _mm256_sub_pd(one, vpc));
    let y0 = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(x)));
    let r = _mm256_fnmadd_pd(x, _mm256_mul_pd(y0, y0), one);
    let p3 = _mm256_fmadd_pd(_mm256_set1_pd(0.2734375), r, _mm256_set1_pd(0.3125));
    let p2 = _mm256_fmadd_pd(p3, r, _mm256_set1_pd(0.375));
    let p1 = _mm256_fmadd_pd(p2, r, _mm256_set1_pd(0.5));
    let poly = _mm256_fmadd_pd(p1, r, one);
    _mm256_mul_pd(_mm256_mul_pd(u, y0), poly)
}

/// 2-wide tail variant of [`avx2_horner4_zc2v`].
#[target_feature(enable = "avx2,fma")]
#[inline]
fn sse_horner4_zc2v(vpc: __m128d, vz: __m128d, one: __m128d) -> __m128d {
    let om_p2 = _mm_fnmadd_pd(vpc, vpc, one);
    let x = _mm_mul_pd(vz, om_p2);
    let u = _mm_mul_pd(vz, _mm_sub_pd(one, vpc));
    let y0 = _mm_cvtps_pd(_mm_rsqrt_ps(_mm_cvtpd_ps(x)));
    let r = _mm_fnmadd_pd(x, _mm_mul_pd(y0, y0), one);
    let p3 = _mm_fmadd_pd(_mm_set1_pd(0.2734375), r, _mm_set1_pd(0.3125));
    let p2 = _mm_fmadd_pd(p3, r, _mm_set1_pd(0.375));
    let p1 = _mm_fmadd_pd(p2, r, _mm_set1_pd(0.5));
    let poly = _mm_fmadd_pd(p1, r, one);
    _mm_mul_pd(_mm_mul_pd(u, y0), poly)
}

/// Native AVX-512 14-bit `vrcp14pd` + 1 NR + fused quotient refinement (`<= 0.5 ULP`, full `f64` range).
#[target_feature(enable = "avx512f,fma")]
#[inline]
fn avx512_div_rcp14(num: __m512d, den: __m512d, one: __m512d) -> __m512d {
    let r0 = _mm512_rcp14_pd(den);
    let e0 = _mm512_fnmadd_pd(den, r0, one);
    let r1 = _mm512_fmadd_pd(r0, e0, r0);
    let q0 = _mm512_mul_pd(num, r1);
    let rem = _mm512_fnmadd_pd(den, q0, num);
    _mm512_fmadd_pd(rem, r1, q0)
}

impl BSDSimd for fearless_simd::Sse2 {
    #[inline(always)]
    unsafe fn store_dirty_bytes(self, dfp_ptr: *mut u8, mask_bits: u64) {
        sse_store_dirty_bytes(dfp_ptr, mask_bits);
    }

    #[inline(always)]
    unsafe fn zchain_dirty_mask(
        self,
        df: *const u8,
        fb: *const u16,
        es: usize,
        deg: usize,
        w: usize,
        valid_mask: u32,
    ) -> u32 {
        sse_zchain_dirty_mask(df, fb, es, deg, w, valid_mask)
    }
}

impl BSDSimd for fearless_simd::Sse4_2 {
    #[inline(always)]
    unsafe fn store_dirty_bytes(self, dfp_ptr: *mut u8, mask_bits: u64) {
        sse_store_dirty_bytes(dfp_ptr, mask_bits);
    }

    #[inline(always)]
    unsafe fn zchain_dirty_mask(
        self,
        df: *const u8,
        fb: *const u16,
        es: usize,
        deg: usize,
        w: usize,
        valid_mask: u32,
    ) -> u32 {
        sse_zchain_dirty_mask(df, fb, es, deg, w, valid_mask)
    }
}

impl BSDSimd for Avx2 {
    #[inline(always)]
    unsafe fn prefetch_t0(self, ptr: *const f64) {
        _mm_prefetch::<_MM_HINT_T0>(ptr as *const i8);
    }

    #[inline(always)]
    unsafe fn load_f64s(self, ptr: *const f64) -> Self::f64s {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(tok: Avx2, ptr: *const f64) -> f64x4<Avx2> {
                unsafe { _mm256_loadu_pd(ptr) }.simd_into(tok)
            }
        );
        k(self, ptr)
    }

    #[inline(always)]
    unsafe fn store_f64s(self, ptr: *mut f64, v: Self::f64s) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(_tok: Avx2, ptr: *mut f64, v: f64x4<Avx2>) {
                unsafe { _mm256_storeu_pd(ptr, v.into()) };
            }
        );
        k(self, ptr, v);
    }

    #[inline(always)]
    unsafe fn load_f64x2(self, ptr: *const f64) -> f64x2<Self> {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(tok: Avx2, ptr: *const f64) -> f64x2<Avx2> {
                unsafe { _mm_loadu_pd(ptr) }.simd_into(tok)
            }
        );
        k(self, ptr)
    }

    #[inline(always)]
    unsafe fn store_f64x2(self, ptr: *mut f64, v: f64x2<Self>) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(_tok: Avx2, ptr: *mut f64, v: f64x2<Avx2>) {
                unsafe { _mm_storeu_pd(ptr, v.into()) };
            }
        );
        k(self, ptr, v);
    }

    #[inline(always)]
    unsafe fn gather_f64s(self, base: *const f64, vars: *const u32) -> Self::f64s {
        // Manual 4x scalar loads + pack beats vgatherdpd across all 5 circuits on Raptor Lake
        // (lower latency and zero microcode/port contention with FMA pipelines).
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(tok: Avx2, base: *const f64, vars: *const u32) -> f64x4<Avx2> {
                unsafe {
                    let v0 = *base.add(*vars as usize);
                    let v1 = *base.add(*vars.add(1) as usize);
                    let v2 = *base.add(*vars.add(2) as usize);
                    let v3 = *base.add(*vars.add(3) as usize);
                    _mm256_set_pd(v3, v2, v1, v0).simd_into(tok)
                }
            }
        );
        k(self, base, vars)
    }

    #[inline(always)]
    unsafe fn load_m6x2_a(self, z_prev: *const f64, bvk: *const u32, u: usize) -> Self::f64s {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(tok: Avx2, z_prev: *const f64, bvk: *const u32, u: usize) -> f64x4<Avx2> {
                unsafe {
                    let lo = _mm_loadu_pd(z_prev.add(*bvk.add(u * 2) as usize));
                    let hi = _mm_loadu_pd(z_prev.add(*bvk.add(u * 2 + 1) as usize));
                    _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(lo), hi).simd_into(tok)
                }
            }
        );
        k(self, z_prev, bvk, u)
    }

    #[inline(always)]
    unsafe fn scatter_m6x2_mul(self, z_cur: *mut f64, bvk: *const u32, u: usize, val: Self::f64s) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(_tok: Avx2, z_cur: *mut f64, bvk: *const u32, u: usize, val: f64x4<Avx2>) {
                unsafe {
                    let v: __m256d = val.into();
                    let cp0 = z_cur.add(*bvk.add(u * 2) as usize);
                    let cp1 = z_cur.add(*bvk.add(u * 2 + 1) as usize);
                    let lo = _mm256_castpd256_pd128(v);
                    let hi = _mm256_extractf128_pd::<1>(v);
                    _mm_storeu_pd(cp0, _mm_mul_pd(_mm_loadu_pd(cp0), lo));
                    _mm_storeu_pd(cp1, _mm_mul_pd(_mm_loadu_pd(cp1), hi));
                }
            }
        );
        k(self, z_cur, bvk, u, val);
    }

    #[inline(always)]
    unsafe fn scatter_mul_f64s(self, base: *mut f64, vars: *const u32, val: Self::f64s) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(_tok: Avx2, base: *mut f64, vars: *const u32, val: f64x4<Avx2>) {
                unsafe {
                    let v: __m256d = val.into();
                    let v0 = *vars as usize;
                    let v1 = *vars.add(1) as usize;
                    let v2 = *vars.add(2) as usize;
                    let v3 = *vars.add(3) as usize;
                    let lo = _mm256_castpd256_pd128(v);
                    let hi = _mm256_extractf128_pd::<1>(v);
                    let lo1 = _mm_unpackhi_pd(lo, lo);
                    let hi1 = _mm_unpackhi_pd(hi, hi);
                    *base.add(v0) *= _mm_cvtsd_f64(lo);
                    *base.add(v1) *= _mm_cvtsd_f64(lo1);
                    *base.add(v2) *= _mm_cvtsd_f64(hi);
                    *base.add(v3) *= _mm_cvtsd_f64(hi1);
                }
            }
        );
        k(self, base, vars, val);
    }

    #[inline(always)]
    unsafe fn store_contig15_tail_mul(
        self,
        cp_tail: *mut f64,
        val: Self::f64s,
        _valid_lanes: usize,
    ) {
        // Single-threaded 256-bit masked RMW via vblendpd: lane 3 keeps exact `cur[3]`
        // (always in-bounds due to +16 sentinel padding on z_total_cur) while eliminating
        // 128b+64b split-store forwarding stalls on subsequent 256-bit loads.
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(_tok: Avx2, cp_tail: *mut f64, val: f64x4<Avx2>) {
                unsafe {
                    let cur = _mm256_loadu_pd(cp_tail);
                    let prod = _mm256_mul_pd(cur, val.into());
                    _mm256_storeu_pd(cp_tail, _mm256_blend_pd::<0x8>(prod, cur));
                }
            }
        );
        k(self, cp_tail, val);
    }

    #[inline(always)]
    fn tanh_ab(
        self,
        vec_idx: usize,
        a: Self::f64s,
        b: Self::f64s,
        v_one: Self::f64s,
        v_two: Self::f64s,
        v_t18: Self::f64s,
    ) -> Self::f64s {
        // Heterogeneous 1:1 Port-0 vdivpd + FMA Goldschmidt NR co-scheduling.
        if (vec_idx & 1) == 0 {
            fearless_simd::kernel!(
                #[inline(always)]
                fn k_div(
                    tok: Avx2,
                    a: f64x4<Avx2>,
                    b: f64x4<Avx2>,
                    v_one: f64x4<Avx2>,
                    v_two: f64x4<Avx2>,
                    v_t18: f64x4<Avx2>,
                ) -> f64x4<Avx2> {
                    let va: __m256d = a.into();
                    let vb: __m256d = b.into();
                    let mn = _mm256_min_pd(va, vb);
                    let q = _mm256_div_pd(mn, _mm256_add_pd(va, vb));
                    let mag = _mm256_min_pd(
                        _mm256_fnmadd_pd(v_two.into(), q, v_one.into()),
                        v_t18.into(),
                    );
                    let sign = _mm256_and_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(vb, va));
                    _mm256_or_pd(sign, mag).simd_into(tok)
                }
            );
            k_div(self, a, b, v_one, v_two, v_t18)
        } else {
            fearless_simd::kernel!(
                #[inline(always)]
                fn k_nr(
                    tok: Avx2,
                    a: f64x4<Avx2>,
                    b: f64x4<Avx2>,
                    v_one: f64x4<Avx2>,
                    v_two: f64x4<Avx2>,
                    v_t18: f64x4<Avx2>,
                ) -> f64x4<Avx2> {
                    let ac = _mm256_min_pd(a.into(), _mm256_set1_pd(1e35));
                    let vb: __m256d = b.into();
                    let one: __m256d = v_one.into();
                    let mn = _mm256_min_pd(ac, vb);
                    let q = _mm256_mul_pd(mn, avx2_rcp_nr2(_mm256_add_pd(ac, vb), one));
                    let mag = _mm256_min_pd(_mm256_fnmadd_pd(v_two.into(), q, one), v_t18.into());
                    let sign = _mm256_and_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(vb, ac));
                    _mm256_or_pd(sign, mag).simd_into(tok)
                }
            );
            k_nr(self, a, b, v_one, v_two, v_t18)
        }
    }

    #[inline(always)]
    fn tanh_ab_x2(
        self,
        a: f64x2<Self>,
        b: f64x2<Self>,
        v_one: f64x2<Self>,
        v_two: f64x2<Self>,
        v_t18: f64x2<Self>,
    ) -> f64x2<Self> {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k_nr2(
                tok: Avx2,
                a: f64x2<Avx2>,
                b: f64x2<Avx2>,
                v_one: f64x2<Avx2>,
                v_two: f64x2<Avx2>,
                v_t18: f64x2<Avx2>,
            ) -> f64x2<Avx2> {
                let ac = _mm_min_pd(a.into(), _mm_set1_pd(1e35));
                let vb: __m128d = b.into();
                let one: __m128d = v_one.into();
                let mn = _mm_min_pd(ac, vb);
                let q = _mm_mul_pd(mn, sse_rcp_nr2(_mm_add_pd(ac, vb), one));
                let mag = _mm_min_pd(_mm_fnmadd_pd(v_two.into(), q, one), v_t18.into());
                let sign = _mm_and_pd(_mm_set1_pd(-0.0), _mm_sub_pd(vb, ac));
                _mm_or_pd(sign, mag).simd_into(tok)
            }
        );
        k_nr2(self, a, b, v_one, v_two, v_t18)
    }

    #[inline(always)]
    fn update_zc2v<const NO_CLAMP: bool>(
        self,
        vec_idx: usize,
        p: Self::f64s,
        z: Self::f64s,
        v_one: Self::f64s,
        v_lo: Self::f64s,
        v_hi: Self::f64s,
    ) -> Self::f64s {
        // Heterogeneous 1:3 Port-0 vdivpd+vsqrtpd + FMA Horner-4 rsqrt co-scheduling.
        let pc = if NO_CLAMP { p } else { p.max(v_lo).min(v_hi) };
        if (vec_idx & 3) == 0 {
            let zn = z * (v_one - pc);
            (zn / (v_one + pc)).sqrt()
        } else {
            fearless_simd::kernel!(
                #[inline(always)]
                fn k_horner4(
                    tok: Avx2,
                    pc: f64x4<Avx2>,
                    z: f64x4<Avx2>,
                    v_one: f64x4<Avx2>,
                ) -> f64x4<Avx2> {
                    avx2_horner4_zc2v(pc.into(), z.into(), v_one.into()).simd_into(tok)
                }
            );
            k_horner4(self, pc, z, v_one)
        }
    }

    #[inline(always)]
    fn update_zc2v_x2<const NO_CLAMP: bool>(
        self,
        p: f64x2<Self>,
        z: f64x2<Self>,
        v_one: f64x2<Self>,
        v_lo: f64x2<Self>,
        v_hi: f64x2<Self>,
    ) -> f64x2<Self> {
        let pc = if NO_CLAMP { p } else { p.max(v_lo).min(v_hi) };
        fearless_simd::kernel!(
            #[inline(always)]
            fn k_horner4_x2(
                tok: Avx2,
                pc: f64x2<Avx2>,
                z: f64x2<Avx2>,
                v_one: f64x2<Avx2>,
            ) -> f64x2<Avx2> {
                sse_horner4_zc2v(pc.into(), z.into(), v_one.into()).simd_into(tok)
            }
        );
        k_horner4_x2(self, pc, z, v_one)
    }

    #[inline(always)]
    fn update_zc2v_sq<const NO_CLAMP: bool>(
        self,
        vec_idx: usize,
        p: Self::f64s,
        z: Self::f64s,
        v_one: Self::f64s,
        v_lo: Self::f64s,
        v_hi: Self::f64s,
    ) -> Self::f64s {
        // Heterogeneous 1:1 Port-0 vdivpd + FMA Goldschmidt NR for sqrt-free final iteration.
        let pc = if NO_CLAMP { p } else { p.max(v_lo).min(v_hi) };
        if (vec_idx & 1) == 0 {
            (z * (v_one - pc)) / (v_one + pc)
        } else {
            fearless_simd::kernel!(
                #[inline(always)]
                fn k_sq_nr(
                    tok: Avx2,
                    pc: f64x4<Avx2>,
                    z: f64x4<Avx2>,
                    v_one: f64x4<Avx2>,
                ) -> f64x4<Avx2> {
                    let vpc: __m256d = pc.into();
                    let one: __m256d = v_one.into();
                    let num = _mm256_mul_pd(z.into(), _mm256_sub_pd(one, vpc));
                    let den = _mm256_add_pd(one, vpc);
                    _mm256_mul_pd(num, avx2_rcp_nr2(den, one)).simd_into(tok)
                }
            );
            k_sq_nr(self, pc, z, v_one)
        }
    }

    #[inline(always)]
    fn update_zc2v_sq_x2<const NO_CLAMP: bool>(
        self,
        p: f64x2<Self>,
        z: f64x2<Self>,
        v_one: f64x2<Self>,
        v_lo: f64x2<Self>,
        v_hi: f64x2<Self>,
    ) -> f64x2<Self> {
        let pc = if NO_CLAMP { p } else { p.max(v_lo).min(v_hi) };
        fearless_simd::kernel!(
            #[inline(always)]
            fn k_sq_nr2(
                tok: Avx2,
                pc: f64x2<Avx2>,
                z: f64x2<Avx2>,
                v_one: f64x2<Avx2>,
            ) -> f64x2<Avx2> {
                let vpc: __m128d = pc.into();
                let one: __m128d = v_one.into();
                let num = _mm_mul_pd(z.into(), _mm_sub_pd(one, vpc));
                let den = _mm_add_pd(one, vpc);
                _mm_mul_pd(num, sse_rcp_nr2(den, one)).simd_into(tok)
            }
        );
        k_sq_nr2(self, pc, z, v_one)
    }

    #[inline(always)]
    fn div_pow_u(self, num: Self::f64s, den: Self::f64s, v_one: Self::f64s) -> Self::f64s {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(tok: Avx2, num: f64x4<Avx2>, den: f64x4<Avx2>, v_one: f64x4<Avx2>) -> f64x4<Avx2> {
                _mm256_mul_pd(num.into(), avx2_rcp_nr2(den.into(), v_one.into())).simd_into(tok)
            }
        );
        k(self, num, den, v_one)
    }

    #[inline(always)]
    unsafe fn store_dirty_bytes(self, dfp_ptr: *mut u8, mask_bits: u64) {
        *(dfp_ptr as *mut u32) = *LUT4_DIRTY.get_unchecked((mask_bits & 0xF) as usize);
    }

    #[inline(always)]
    unsafe fn pack_dirty_word(
        self,
        bits: u64,
        base: u32,
        p: *const f64,
        out_z: *mut u32,
        out_p: *mut f64,
    ) -> bool {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(
                _simd: Avx2,
                bits: u64,
                base: u32,
                p: *const f64,
                out_z: *mut u32,
                out_p: *mut f64,
            ) {
                // Each selected f64 occupies two adjacent 32-bit lanes in vpermd.
                const SHUFFLE: [([i32; 8], [i32; 4]); 16] = {
                    let mut table = [([0; 8], [0; 4]); 16];
                    let mut mask = 1;
                    while mask < 16 {
                        let mut bits = mask as u32;
                        let mut dst = 0;
                        while bits != 0 {
                            let src = bits.trailing_zeros() as i32;
                            table[mask].0[2 * dst] = 2 * src;
                            table[mask].0[2 * dst + 1] = 2 * src + 1;
                            table[mask].1[dst] = src;
                            dst += 1;
                            bits &= bits - 1;
                        }
                        mask += 1;
                    }
                    table
                };
                let mut bits = bits;
                let mut len = 0;
                for offset in (0..64).step_by(4) {
                    let mask = (bits & 15) as usize;
                    let (perm, ids) = &SHUFFLE[mask];
                    unsafe {
                        let values = _mm256_loadu_si256(p.add(offset).cast());
                        let packed = _mm256_permutevar8x32_epi32(
                            values,
                            _mm256_loadu_si256(perm.as_ptr().cast()),
                        );
                        _mm256_storeu_si256(out_p.add(len).cast(), packed);
                        let cols = _mm_add_epi32(
                            _mm_set1_epi32(base as i32 + offset as i32),
                            _mm_loadu_si128(ids.as_ptr().cast()),
                        );
                        _mm_storeu_si128(out_z.add(len).cast(), cols);
                    }
                    len += mask.count_ones() as usize;
                    bits >>= 4;
                }
            }
        );
        k(self, bits, base, p, out_z, out_p);
        true
    }

    #[inline(always)]
    unsafe fn zchain_dirty_mask(
        self,
        df: *const u8,
        fb: *const u16,
        es: usize,
        deg: usize,
        w: usize,
        valid_mask: u32,
    ) -> u32 {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(
                _tok: Avx2,
                df: *const u8,
                fb: *const u16,
                es: usize,
                deg: usize,
                w: usize,
                valid_mask: u32,
            ) -> u32 {
                unsafe {
                    if w > 16 {
                        let mut dirty = _mm256_setzero_si256();
                        for i in 0..deg {
                            let p = df.add(*fb.add(es + i) as usize);
                            dirty = _mm256_or_si256(dirty, _mm256_loadu_si256(p.cast()));
                        }
                        _mm256_movemask_epi8(dirty) as u32 & valid_mask
                    } else {
                        sse_zchain_dirty_mask(df, fb, es, deg, w, valid_mask)
                    }
                }
            }
        );
        k(self, df, fb, es, deg, w, valid_mask)
    }
}

impl BSDSimd for Avx512 {
    #[inline(always)]
    unsafe fn prefetch_t0(self, ptr: *const f64) {
        _mm_prefetch::<_MM_HINT_T0>(ptr as *const i8);
    }

    #[inline(always)]
    unsafe fn load_f64s(self, ptr: *const f64) -> Self::f64s {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(tok: Avx512, ptr: *const f64) -> f64x8<Avx512> {
                unsafe { _mm512_loadu_pd(ptr) }.simd_into(tok)
            }
        );
        k(self, ptr)
    }

    #[inline(always)]
    unsafe fn store_f64s(self, ptr: *mut f64, v: Self::f64s) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(_tok: Avx512, ptr: *mut f64, v: f64x8<Avx512>) {
                unsafe { _mm512_storeu_pd(ptr, v.into()) };
            }
        );
        k(self, ptr, v);
    }

    #[inline(always)]
    unsafe fn gather_f64s(self, base: *const f64, vars: *const u32) -> Self::f64s {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(tok: Avx512, base: *const f64, vars: *const u32) -> f64x8<Avx512> {
                unsafe {
                    let idx = _mm256_loadu_si256(vars as *const __m256i);
                    _mm512_i32gather_pd::<8>(idx, base).simd_into(tok)
                }
            }
        );
        k(self, base, vars)
    }

    #[inline(always)]
    unsafe fn store_contig15_tail_mul(
        self,
        cp_tail: *mut f64,
        val: Self::f64s,
        valid_lanes: usize,
    ) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(_tok: Avx512, cp_tail: *mut f64, val: f64x8<Avx512>, valid_lanes: usize) {
                unsafe {
                    let mask = ((1u16 << valid_lanes) - 1) as u8;
                    let cur = _mm512_maskz_loadu_pd(mask, cp_tail);
                    _mm512_mask_storeu_pd(cp_tail, mask, _mm512_mul_pd(cur, val.into()));
                }
            }
        );
        k(self, cp_tail, val, valid_lanes);
    }

    #[inline(always)]
    fn tanh_ab(
        self,
        _vec_idx: usize,
        a: Self::f64s,
        b: Self::f64s,
        v_one: Self::f64s,
        v_two: Self::f64s,
        v_t18: Self::f64s,
    ) -> Self::f64s {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(
                tok: Avx512,
                a: f64x8<Avx512>,
                b: f64x8<Avx512>,
                v_one: f64x8<Avx512>,
                v_two: f64x8<Avx512>,
                v_t18: f64x8<Avx512>,
            ) -> f64x8<Avx512> {
                let va: __m512d = a.into();
                let vb: __m512d = b.into();
                let one: __m512d = v_one.into();
                let q = avx512_div_rcp14(_mm512_min_pd(va, vb), _mm512_add_pd(va, vb), one);
                let mag = _mm512_min_pd(_mm512_fnmadd_pd(v_two.into(), q, one), v_t18.into());
                let sign = _mm512_and_pd(_mm512_set1_pd(-0.0), _mm512_sub_pd(vb, va));
                _mm512_or_pd(sign, mag).simd_into(tok)
            }
        );
        k(self, a, b, v_one, v_two, v_t18)
    }

    #[inline(always)]
    fn update_zc2v<const NO_CLAMP: bool>(
        self,
        _vec_idx: usize,
        p: Self::f64s,
        z: Self::f64s,
        v_one: Self::f64s,
        v_lo: Self::f64s,
        v_hi: Self::f64s,
    ) -> Self::f64s {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k_body(
                tok: Avx512,
                pc: f64x8<Avx512>,
                z: f64x8<Avx512>,
                v_one: f64x8<Avx512>,
            ) -> f64x8<Avx512> {
                let vpc: __m512d = pc.into();
                let vz: __m512d = z.into();
                let one: __m512d = v_one.into();
                let u = _mm512_mul_pd(vz, _mm512_sub_pd(one, vpc));
                let x = _mm512_mul_pd(u, _mm512_add_pd(one, vpc));
                let y0 = _mm512_rsqrt14_pd(x);
                let hx = _mm512_mul_pd(_mm512_set1_pd(0.5), x);
                let c1p5 = _mm512_set1_pd(1.5);
                let y1 = _mm512_mul_pd(y0, _mm512_fnmadd_pd(hx, _mm512_mul_pd(y0, y0), c1p5));
                let y2 = _mm512_mul_pd(y1, _mm512_fnmadd_pd(hx, _mm512_mul_pd(y1, y1), c1p5));
                _mm512_mul_pd(u, y2).simd_into(tok)
            }
        );
        let pc = if NO_CLAMP { p } else { p.max(v_lo).min(v_hi) };
        k_body(self, pc, z, v_one)
    }

    #[inline(always)]
    fn update_zc2v_sq<const NO_CLAMP: bool>(
        self,
        _vec_idx: usize,
        p: Self::f64s,
        z: Self::f64s,
        v_one: Self::f64s,
        v_lo: Self::f64s,
        v_hi: Self::f64s,
    ) -> Self::f64s {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k_sq(
                tok: Avx512,
                pc: f64x8<Avx512>,
                z: f64x8<Avx512>,
                v_one: f64x8<Avx512>,
            ) -> f64x8<Avx512> {
                let vpc: __m512d = pc.into();
                let one: __m512d = v_one.into();
                let num = _mm512_mul_pd(z.into(), _mm512_sub_pd(one, vpc));
                let den = _mm512_add_pd(one, vpc);
                avx512_div_rcp14(num, den, one).simd_into(tok)
            }
        );
        let pc = if NO_CLAMP { p } else { p.max(v_lo).min(v_hi) };
        k_sq(self, pc, z, v_one)
    }

    #[inline(always)]
    unsafe fn store_dirty_bytes(self, dfp_ptr: *mut u8, mask_bits: u64) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(_tok: Avx512, dfp_ptr: *mut u8, mask_bits: u64) {
                let bytes = _mm_maskz_mov_epi8((mask_bits & 0xFF) as u16, _mm_set1_epi8(-1));
                unsafe {
                    *(dfp_ptr as *mut i64) = _mm_cvtsi128_si64(bytes);
                }
            }
        );
        k(self, dfp_ptr, mask_bits);
    }

    #[inline(always)]
    unsafe fn zchain_dirty_mask(
        self,
        df: *const u8,
        fb: *const u16,
        es: usize,
        deg: usize,
        w: usize,
        valid_mask: u32,
    ) -> u32 {
        fearless_simd::kernel!(
            #[inline(always)]
            fn k(
                _tok: Avx512,
                df: *const u8,
                fb: *const u16,
                es: usize,
                deg: usize,
                w: usize,
                valid_mask: u32,
            ) -> u32 {
                unsafe {
                    if w > 16 {
                        let mut dv = _mm256_setzero_si256();
                        for i in 0..deg {
                            dv = _mm256_or_si256(
                                dv,
                                _mm256_loadu_si256(
                                    df.add(*fb.add(es + i) as usize) as *const __m256i
                                ),
                            );
                        }
                        _mm256_test_epi8_mask(dv, dv) & valid_mask
                    } else {
                        let mut dv = _mm_setzero_si128();
                        for i in 0..deg {
                            dv = _mm_or_si128(
                                dv,
                                _mm_loadu_si128(df.add(*fb.add(es + i) as usize) as *const __m128i),
                            );
                        }
                        u32::from(_mm_test_epi8_mask(dv, dv)) & valid_mask
                    }
                }
            }
        );
        k(self, df, fb, es, deg, w, valid_mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_packs_all_four_lane_masks_in_column_order() {
        let Some(simd) = fearless_simd::Level::new().as_avx2() else {
            return;
        };
        let probs: [f64; 64] = std::array::from_fn(|i| i as f64 / 64.0);
        let bits = (0..16).fold(0u64, |bits, i| bits | i << (4 * i));
        let mut cols = [0; 68];
        let mut packed = [0.0; 68];
        unsafe {
            simd.pack_dirty_word(
                bits,
                64,
                probs.as_ptr(),
                cols.as_mut_ptr(),
                packed.as_mut_ptr(),
            );
        }
        let ids: Vec<_> = (0..64).filter(|i| bits & (1 << i) != 0).collect();
        for (j, i) in ids.into_iter().enumerate() {
            assert_eq!(cols[j], 64 + i as u32);
            assert_eq!(packed[j], probs[i]);
        }
    }
}
