//! Single generic SIMD kernel implementation across all `fearless_simd` backends
//! (`Avx512`, `Avx2`, `Sse4_2`, `Sse2`, `Neon`, `Fallback`).

use super::*;
use fearless_simd::{f64x2, f64x4, prelude::*};
use std::mem::MaybeUninit;

// ============================================================================
// Dense SP check-group kernels (generic over S: BSDSimd)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn group_signs<const N: usize>(bits: u32) -> [f64; N] {
    std::array::from_fn(|lane| if bits & (1 << lane) != 0 { -1.0 } else { 1.0 })
}

#[inline(always)]
fn eval_zc2v<S: BSDSimd, const IS_LAST: bool, const NO_CLAMP: bool>(
    simd: S,
    vec_idx: usize,
    p: S::f64s,
    z: S::f64s,
    v_one: S::f64s,
    v_lo: S::f64s,
    v_hi: S::f64s,
) -> S::f64s {
    if IS_LAST {
        simd.update_zc2v_sq::<NO_CLAMP>(vec_idx, p, z, v_one, v_lo, v_hi)
    } else {
        simd.update_zc2v::<NO_CLAMP>(vec_idx, p, z, v_one, v_lo, v_hi)
    }
}

#[inline(always)]
fn eval_zc2v_x2<S: BSDSimd, const IS_LAST: bool, const NO_CLAMP: bool>(
    simd: S,
    p: f64x2<S>,
    z: f64x2<S>,
    v_one: f64x2<S>,
    v_lo: f64x2<S>,
    v_hi: f64x2<S>,
) -> f64x2<S> {
    if IS_LAST {
        simd.update_zc2v_sq_x2::<NO_CLAMP>(p, z, v_one, v_lo, v_hi)
    } else {
        simd.update_zc2v_x2::<NO_CLAMP>(p, z, v_one, v_lo, v_hi)
    }
}

/// Contiguous `W`-wide check-chain kernel (`deg >= 5` -> `NO_CLAMP = true`).
/// `V` is the number of native `S::f64s` vectors (`V * LEN + (if HAS_TAIL2 { 2 } else { 0 }) == W`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_contig_native<
    S: BSDSimd,
    const V: usize,
    const W: usize,
    const HAS_TAIL2: bool,
    const IS_INIT: bool,
    const IS_LAST: bool,
>(
    simd: S,
    deg: usize,
    bv: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    signs: [f64; W],
    fired_bits: u32,
    s_pt: *mut f64,
    s_zold: *mut f64,
    tanh_18: f64,
) {
    let lanes = S::f64s::LEN;
    let v_one = S::f64s::splat(simd, 1.0);
    let v_two = S::f64s::splat(simd, 2.0);
    let v_t18 = S::f64s::splat(simd, tanh_18);
    let v_lo = S::f64s::splat(simd, -RATIO_LIMIT);
    let v_hi = S::f64s::splat(simd, RATIO_LIMIT);

    let v_one2 = f64x2::splat(simd, 1.0);
    let v_two2 = f64x2::splat(simd, 2.0);
    let v_t18_2 = f64x2::splat(simd, tanh_18);
    let v_lo2 = f64x2::splat(simd, -RATIO_LIMIT);
    let v_hi2 = f64x2::splat(simd, RATIO_LIMIT);

    let mut p = [v_one; V];
    for (u, slot) in p.iter_mut().enumerate() {
        *slot = simd.load_f64s(signs.as_ptr().add(u * lanes));
    }
    let mut p_tail = if HAS_TAIL2 {
        simd.load_f64x2(signs.as_ptr().add(V * lanes))
    } else {
        v_one2
    };

    if IS_INIT && fired_bits != 0 {
        let lane_mask = (1u32 << lanes) - 1;
        let mut fm = [<S::f64s as SimdBase<S>>::Mask::splat(simd, false); V];
        let mut vec_fired = 0u32;
        for (u, slot) in fm.iter_mut().enumerate() {
            let bits = (fired_bits >> (u * lanes)) & lane_mask;
            if bits != 0 {
                vec_fired |= 1u32 << u;
                *slot = <S::f64s as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(bits));
            }
        }
        let tail_bits = if HAS_TAIL2 {
            (fired_bits >> (V * lanes)) & 3
        } else {
            0
        };
        let fm_tail = <f64x2<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(tail_bits));

        for k in 0..deg {
            let off = k * W;
            let pto = k * (W * 2);
            let ap = z_total_prev.add(*bv.add(k) as usize);
            let pf_ap = z_total_prev.add(*bv.add(k + 2) as usize);
            simd.prefetch_t0(pf_ap);
            if W > 8 {
                simd.prefetch_t0(pf_ap.add(8));
                simd.prefetch_t0(pf_ap.add(W - 1));
            } else if W == 8 {
                simd.prefetch_t0(pf_ap.add(7));
            }
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.load_f64s(ap.add(u * lanes));
                let b0 = simd.load_f64s(zero_z0_ptr.add(uo));
                let b = if (vec_fired & (1u32 << u)) != 0 {
                    let c = fm[u].select(v_one / b0, b0);
                    simd.store_f64s(s_zold.add(uo), c);
                    c
                } else {
                    b0
                };
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
            if HAS_TAIL2 {
                let uo = off + V * lanes;
                let a = simd.load_f64x2(ap.add(V * lanes));
                let b0 = simd.load_f64x2(zero_z0_ptr.add(uo));
                let b = if tail_bits != 0 {
                    let c = fm_tail.select(v_one2 / b0, b0);
                    simd.store_f64x2(s_zold.add(uo), c);
                    c
                } else {
                    b0
                };
                let t = simd.tanh_ab_x2(a, b, v_one2, v_two2, v_t18_2);
                let dst = s_pt.add(pto + V * (lanes * 2));
                simd.store_f64x2(dst, p_tail);
                simd.store_f64x2(dst.add(2), t);
                p_tail *= t;
            }
        }
        let mut sf = [v_one; V];
        let mut sf_tail = v_one2;
        for k in (0..deg).rev() {
            let off = k * W;
            let pto = k * (W * 2);
            let cp = z_total_cur.add(*bv.add(k) as usize);
            for (u, sfu) in sf.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let src = s_pt.add(pto + u * (lanes * 2));
                let pr = simd.load_f64s(src) * *sfu;
                *sfu *= simd.load_f64s(src.add(lanes));
                let z = if (vec_fired & (1u32 << u)) != 0 {
                    simd.load_f64s(s_zold.add(uo))
                } else {
                    simd.load_f64s(zero_z0_ptr.add(uo))
                };
                let zn = eval_zc2v::<S, IS_LAST, true>(simd, u, pr, z, v_one, v_lo, v_hi);
                if !IS_LAST {
                    simd.store_f64s(z_ptr.add(uo), zn);
                }
                let cur = simd.load_f64s(cp.add(u * lanes));
                simd.store_f64s(cp.add(u * lanes), cur * zn);
            }
            if HAS_TAIL2 {
                let uo = off + V * lanes;
                let src = s_pt.add(pto + V * (lanes * 2));
                let pr = simd.load_f64x2(src) * sf_tail;
                sf_tail *= simd.load_f64x2(src.add(2));
                let z = if tail_bits != 0 {
                    simd.load_f64x2(s_zold.add(uo))
                } else {
                    simd.load_f64x2(zero_z0_ptr.add(uo))
                };
                let zn = eval_zc2v_x2::<S, IS_LAST, true>(simd, pr, z, v_one2, v_lo2, v_hi2);
                if !IS_LAST {
                    simd.store_f64x2(z_ptr.add(uo), zn);
                }
                let cur = simd.load_f64x2(cp.add(V * lanes));
                simd.store_f64x2(cp.add(V * lanes), cur * zn);
            }
        }
    } else {
        let z_src: *const f64 = if IS_INIT {
            zero_z0_ptr
        } else {
            z_ptr as *const f64
        };
        for k in 0..deg {
            let off = k * W;
            let pto = k * (W * 2);
            let ap = z_total_prev.add(*bv.add(k) as usize);
            let pf_ap = z_total_prev.add(*bv.add(k + 2) as usize);
            simd.prefetch_t0(pf_ap);
            if W > 8 {
                simd.prefetch_t0(pf_ap.add(8));
                simd.prefetch_t0(pf_ap.add(W - 1));
            } else if W == 8 {
                simd.prefetch_t0(pf_ap.add(7));
            }
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.load_f64s(ap.add(u * lanes));
                let b = simd.load_f64s(z_src.add(uo));
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
            if HAS_TAIL2 {
                let uo = off + V * lanes;
                let a = simd.load_f64x2(ap.add(V * lanes));
                let b = simd.load_f64x2(z_src.add(uo));
                let t = simd.tanh_ab_x2(a, b, v_one2, v_two2, v_t18_2);
                let dst = s_pt.add(pto + V * (lanes * 2));
                simd.store_f64x2(dst, p_tail);
                simd.store_f64x2(dst.add(2), t);
                p_tail *= t;
            }
        }
        let mut sf = [v_one; V];
        let mut sf_tail = v_one2;
        if V == 2 && !HAS_TAIL2 {
            let mut k = deg;
            while k >= 2 {
                for step in 0..2 {
                    k -= 1;
                    let off = k * W;
                    let pto = k * (W * 2);
                    let cp = z_total_cur.add(*bv.add(k) as usize);
                    let pf_cp = z_total_cur.add(*bv.add(k.saturating_sub(2)) as usize);
                    simd.prefetch_t0(pf_cp);
                    simd.prefetch_t0(pf_cp.add(7));
                    for (u, sfu) in sf.iter_mut().enumerate() {
                        let uo = off + u * lanes;
                        let src = s_pt.add(pto + u * (lanes * 2));
                        let pr = simd.load_f64s(src) * *sfu;
                        *sfu *= simd.load_f64s(src.add(lanes));
                        let z = simd.load_f64s(z_src.add(uo));
                        let zn = eval_zc2v::<S, IS_LAST, true>(
                            simd,
                            step * 2 + u,
                            pr,
                            z,
                            v_one,
                            v_lo,
                            v_hi,
                        );
                        if !IS_LAST {
                            simd.store_f64s(z_ptr.add(uo), zn);
                        }
                        let cur = simd.load_f64s(cp.add(u * lanes));
                        simd.store_f64s(cp.add(u * lanes), cur * zn);
                    }
                }
            }
            if k == 1 {
                let cp = z_total_cur.add(*bv as usize);
                for (u, sfu) in sf.iter_mut().enumerate() {
                    let uo = u * lanes;
                    let src = s_pt.add(u * (lanes * 2));
                    let pr = simd.load_f64s(src) * *sfu;
                    *sfu *= simd.load_f64s(src.add(lanes));
                    let z = simd.load_f64s(z_src.add(uo));
                    let zn = eval_zc2v::<S, IS_LAST, true>(simd, u + 1, pr, z, v_one, v_lo, v_hi);
                    if !IS_LAST {
                        simd.store_f64s(z_ptr.add(uo), zn);
                    }
                    let cur = simd.load_f64s(cp.add(u * lanes));
                    simd.store_f64s(cp.add(u * lanes), cur * zn);
                }
            }
        } else {
            for k in (0..deg).rev() {
                let off = k * W;
                let pto = k * (W * 2);
                let cp = z_total_cur.add(*bv.add(k) as usize);
                for (u, sfu) in sf.iter_mut().enumerate() {
                    let uo = off + u * lanes;
                    let src = s_pt.add(pto + u * (lanes * 2));
                    let pr = simd.load_f64s(src) * *sfu;
                    *sfu *= simd.load_f64s(src.add(lanes));
                    let z = simd.load_f64s(z_src.add(uo));
                    let zn = eval_zc2v::<S, IS_LAST, true>(simd, u, pr, z, v_one, v_lo, v_hi);
                    if !IS_LAST {
                        simd.store_f64s(z_ptr.add(uo), zn);
                    }
                    let cur = simd.load_f64s(cp.add(u * lanes));
                    simd.store_f64s(cp.add(u * lanes), cur * zn);
                }
                if HAS_TAIL2 {
                    let uo = off + V * lanes;
                    let src = s_pt.add(pto + V * (lanes * 2));
                    let pr = simd.load_f64x2(src) * sf_tail;
                    sf_tail *= simd.load_f64x2(src.add(2));
                    let z = simd.load_f64x2(z_src.add(uo));
                    let zn = eval_zc2v_x2::<S, IS_LAST, true>(simd, pr, z, v_one2, v_lo2, v_hi2);
                    if !IS_LAST {
                        simd.store_f64x2(z_ptr.add(uo), zn);
                    }
                    let cur = simd.load_f64x2(cp.add(V * lanes));
                    simd.store_f64x2(cp.add(V * lanes), cur * zn);
                }
            }
        }
    }
}

/// Time-contiguous `W = 15` kernel (padded stride `16` in `z_c2v`, non-destructive tail store on last vector).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_contig15_native<
    S: BSDSimd,
    const V: usize,
    const IS_INIT: bool,
    const IS_LAST: bool,
>(
    simd: S,
    deg: usize,
    bv: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    signs: [f64; 16],
    fired_bits: u32,
    s_pt: *mut f64,
    s_zold: *mut f64,
    tanh_18: f64,
) {
    let lanes = S::f64s::LEN;
    let valid_last = lanes - 1; // 1 for LEN=2, 3 for LEN=4, 7 for LEN=8
    let v_one = S::f64s::splat(simd, 1.0);
    let v_two = S::f64s::splat(simd, 2.0);
    let v_t18 = S::f64s::splat(simd, tanh_18);
    let v_lo = S::f64s::splat(simd, -RATIO_LIMIT);
    let v_hi = S::f64s::splat(simd, RATIO_LIMIT);

    let mut p = [v_one; V];
    for (u, slot) in p.iter_mut().enumerate() {
        *slot = simd.load_f64s(signs.as_ptr().add(u * lanes));
    }

    if IS_INIT && fired_bits != 0 {
        let lane_mask = (1u32 << lanes) - 1;
        let mut fm = [<S::f64s as SimdBase<S>>::Mask::splat(simd, false); V];
        let mut vec_fired = 0u32;
        for (u, slot) in fm.iter_mut().enumerate() {
            let bits = (fired_bits >> (u * lanes)) & lane_mask;
            if bits != 0 {
                vec_fired |= 1u32 << u;
                *slot = <S::f64s as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(bits));
            }
        }
        for k in 0..deg {
            let off = k * 16;
            let pto = k * 32;
            let ap = z_total_prev.add(*bv.add(k) as usize);
            let pf_ap = z_total_prev.add(*bv.add(k + 2) as usize);
            simd.prefetch_t0(pf_ap);
            simd.prefetch_t0(pf_ap.add(8));
            simd.prefetch_t0(pf_ap.add(14));
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.load_f64s(ap.add(u * lanes));
                let b0 = simd.load_f64s(zero_z0_ptr.add(uo));
                let b = if (vec_fired & (1u32 << u)) != 0 {
                    let c = fm[u].select(v_one / b0, b0);
                    simd.store_f64s(s_zold.add(uo), c);
                    c
                } else {
                    b0
                };
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        let mut sf = [v_one; V];
        for k in (0..deg).rev() {
            let off = k * 16;
            let pto = k * 32;
            let cp = z_total_cur.add(*bv.add(k) as usize);
            let pf_cp = z_total_cur.add(*bv.add(k.saturating_sub(2)) as usize);
            simd.prefetch_t0(pf_cp);
            simd.prefetch_t0(pf_cp.add(8));
            simd.prefetch_t0(pf_cp.add(14));
            for (u, sfu) in sf.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let src = s_pt.add(pto + u * (lanes * 2));
                let pr = simd.load_f64s(src) * *sfu;
                *sfu *= simd.load_f64s(src.add(lanes));
                let z = if (vec_fired & (1u32 << u)) != 0 {
                    simd.load_f64s(s_zold.add(uo))
                } else {
                    simd.load_f64s(zero_z0_ptr.add(uo))
                };
                let zn = eval_zc2v::<S, IS_LAST, true>(simd, u, pr, z, v_one, v_lo, v_hi);
                if !IS_LAST {
                    simd.store_f64s(z_ptr.add(uo), zn);
                }
                if u + 1 < V {
                    let cur = simd.load_f64s(cp.add(u * lanes));
                    simd.store_f64s(cp.add(u * lanes), cur * zn);
                } else {
                    simd.store_contig15_tail_mul(cp.add(u * lanes), zn, valid_last);
                }
            }
        }
    } else {
        let z_src: *const f64 = if IS_INIT {
            zero_z0_ptr
        } else {
            z_ptr as *const f64
        };
        for k in 0..deg {
            let off = k * 16;
            let pto = k * 32;
            let ap = z_total_prev.add(*bv.add(k) as usize);
            let pf_ap = z_total_prev.add(*bv.add(k + 2) as usize);
            simd.prefetch_t0(pf_ap);
            simd.prefetch_t0(pf_ap.add(8));
            simd.prefetch_t0(pf_ap.add(14));
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.load_f64s(ap.add(u * lanes));
                let b = simd.load_f64s(z_src.add(uo));
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        let mut sf = [v_one; V];
        for k in (0..deg).rev() {
            let off = k * 16;
            let pto = k * 32;
            let cp = z_total_cur.add(*bv.add(k) as usize);
            let pf_cp = z_total_cur.add(*bv.add(k.saturating_sub(2)) as usize);
            simd.prefetch_t0(pf_cp);
            simd.prefetch_t0(pf_cp.add(8));
            simd.prefetch_t0(pf_cp.add(14));
            for (u, sfu) in sf.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let src = s_pt.add(pto + u * (lanes * 2));
                let pr = simd.load_f64s(src) * *sfu;
                *sfu *= simd.load_f64s(src.add(lanes));
                let z = simd.load_f64s(z_src.add(uo));
                let zn = eval_zc2v::<S, IS_LAST, true>(simd, u, pr, z, v_one, v_lo, v_hi);
                if !IS_LAST {
                    simd.store_f64s(z_ptr.add(uo), zn);
                }
                if u + 1 < V {
                    let cur = simd.load_f64s(cp.add(u * lanes));
                    simd.store_f64s(cp.add(u * lanes), cur * zn);
                } else {
                    simd.store_contig15_tail_mul(cp.add(u * lanes), zn, valid_last);
                }
            }
        }
    }
}

/// Fused 6 x (W=2) contiguous pair kernel (12 checks, `V = 12 / LEN` when `LEN in {2, 4}`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_m6x2_native<
    S: BSDSimd,
    const V: usize,
    const IS_INIT: bool,
    const IS_LAST: bool,
>(
    simd: S,
    deg: usize,
    bv: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    signs: [f64; 12],
    fired_bits: u32,
    s_pt: *mut f64,
    s_zold: *mut f64,
    tanh_18: f64,
) {
    let lanes = S::f64s::LEN;
    let v_one = S::f64s::splat(simd, 1.0);
    let v_two = S::f64s::splat(simd, 2.0);
    let v_t18 = S::f64s::splat(simd, tanh_18);
    let v_lo = S::f64s::splat(simd, -RATIO_LIMIT);
    let v_hi = S::f64s::splat(simd, RATIO_LIMIT);

    let mut p = [v_one; V];
    for (u, slot) in p.iter_mut().enumerate() {
        *slot = simd.load_f64s(signs.as_ptr().add(u * lanes));
    }

    if IS_INIT && fired_bits != 0 {
        let lane_mask = (1u32 << lanes) - 1;
        let mut fm = [<S::f64s as SimdBase<S>>::Mask::splat(simd, false); V];
        let mut vec_fired = 0u32;
        for (u, slot) in fm.iter_mut().enumerate() {
            let bits = (fired_bits >> (u * lanes)) & lane_mask;
            if bits != 0 {
                vec_fired |= 1u32 << u;
                *slot = <S::f64s as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(bits));
            }
        }
        for k in 0..deg {
            let off = k * 12;
            let pto = k * 24;
            let bvk = bv.add(k * 6);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.load_m6x2_a(z_total_prev, bvk, u);
                let b0 = simd.load_f64s(zero_z0_ptr.add(uo));
                let b = if (vec_fired & (1u32 << u)) != 0 {
                    let c = fm[u].select(v_one / b0, b0);
                    simd.store_f64s(s_zold.add(uo), c);
                    c
                } else {
                    b0
                };
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        let mut sf = [v_one; V];
        for k in (0..deg).rev() {
            let off = k * 12;
            let pto = k * 24;
            let bvk = bv.add(k * 6);
            for (u, sfu) in sf.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let src = s_pt.add(pto + u * (lanes * 2));
                let pr = simd.load_f64s(src) * *sfu;
                *sfu *= simd.load_f64s(src.add(lanes));
                let z = if (vec_fired & (1u32 << u)) != 0 {
                    simd.load_f64s(s_zold.add(uo))
                } else {
                    simd.load_f64s(zero_z0_ptr.add(uo))
                };
                let zn = eval_zc2v::<S, IS_LAST, true>(simd, u, pr, z, v_one, v_lo, v_hi);
                if !IS_LAST {
                    simd.store_f64s(z_ptr.add(uo), zn);
                }
                simd.scatter_m6x2_mul(z_total_cur, bvk, u, zn);
            }
        }
    } else {
        let z_src: *const f64 = if IS_INIT {
            zero_z0_ptr
        } else {
            z_ptr as *const f64
        };
        for k in 0..deg {
            let off = k * 12;
            let pto = k * 24;
            let bvk = bv.add(k * 6);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.load_m6x2_a(z_total_prev, bvk, u);
                let b = simd.load_f64s(z_src.add(uo));
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        let mut sf = [v_one; V];
        for k in (0..deg).rev() {
            let off = k * 12;
            let pto = k * 24;
            let bvk = bv.add(k * 6);
            for (u, sfu) in sf.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let src = s_pt.add(pto + u * (lanes * 2));
                let pr = simd.load_f64s(src) * *sfu;
                *sfu *= simd.load_f64s(src.add(lanes));
                let z = simd.load_f64s(z_src.add(uo));
                let zn = eval_zc2v::<S, IS_LAST, true>(simd, u, pr, z, v_one, v_lo, v_hi);
                if !IS_LAST {
                    simd.store_f64s(z_ptr.add(uo), zn);
                }
                simd.scatter_m6x2_mul(z_total_cur, bvk, u, zn);
            }
        }
    }
}

/// Fixed 3 x `f64x4` fallback for `W = 12` on 8-wide (`Avx512`) where `12 % 8 != 0`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_w12_x4<
    S: BSDSimd,
    const IS_INIT: bool,
    const IS_LAST: bool,
    const NO_CLAMP: bool,
>(
    simd: S,
    deg: usize,
    vars_ptr: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    signs: [f64; 12],
    fired_bits: u32,
    s_pt: *mut f64,
    s_zold: *mut f64,
    tanh_18: f64,
) {
    let v_one = f64x4::splat(simd, 1.0);
    let v_two = f64x4::splat(simd, 2.0);
    let v_t18 = f64x4::splat(simd, tanh_18);
    let v_lo = f64x4::splat(simd, -RATIO_LIMIT);
    let v_hi = f64x4::splat(simd, RATIO_LIMIT);

    let load4 = |p: *const f64| f64x4::from_slice(simd, std::slice::from_raw_parts(p, 4));
    let store4 = |p: *mut f64, v: f64x4<S>| v.store_slice(std::slice::from_raw_parts_mut(p, 4));
    let gather4 = |vp: *const u32| -> f64x4<S> {
        f64x4::simd_from(
            simd,
            [
                *z_total_prev.add(*vp as usize),
                *z_total_prev.add(*vp.add(1) as usize),
                *z_total_prev.add(*vp.add(2) as usize),
                *z_total_prev.add(*vp.add(3) as usize),
            ],
        )
    };
    let tanh4 = |a: f64x4<S>, b: f64x4<S>| -> f64x4<S> {
        let mn = a.min(b);
        let q = mn / (a + b);
        ((-v_two).mul_add(q, v_one)).min(v_t18).copysign(b - a)
    };
    let upd4 = |pr: f64x4<S>, z: f64x4<S>| -> f64x4<S> {
        let pc = if NO_CLAMP { pr } else { pr.max(v_lo).min(v_hi) };
        let q = z * (v_one - pc) / (v_one + pc);
        if IS_LAST {
            q
        } else {
            q.sqrt()
        }
    };

    let mut p = [
        load4(signs.as_ptr()),
        load4(signs.as_ptr().add(4)),
        load4(signs.as_ptr().add(8)),
    ];
    let z_src: *const f64 = if IS_INIT {
        if fired_bits != 0 {
            s_zold
        } else {
            zero_z0_ptr
        }
    } else {
        z_ptr as *const f64
    };
    let fm = [
        <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(fired_bits & 0xF)),
        <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from((fired_bits >> 4) & 0xF)),
        <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from((fired_bits >> 8) & 0xF)),
    ];
    for k in 0..deg {
        let off = k * 12;
        let pto = k * 24;
        let vp = vars_ptr.add(off);
        for (u, pu) in p.iter_mut().enumerate() {
            let uo = off + u * 4;
            let a = gather4(vp.add(u * 4));
            let b = if IS_INIT && fired_bits != 0 {
                let b0 = load4(zero_z0_ptr.add(uo));
                let c = fm[u].select(v_one / b0, b0);
                store4(s_zold.add(uo), c);
                c
            } else {
                load4(z_src.add(uo))
            };
            let t = tanh4(a, b);
            let dst = s_pt.add(pto + u * 8);
            store4(dst, *pu);
            store4(dst.add(4), t);
            *pu *= t;
        }
    }
    let mut sf = [v_one; 3];
    for k in (0..deg).rev() {
        let off = k * 12;
        let pto = k * 24;
        let vp = vars_ptr.add(off);
        for (u, sfu) in sf.iter_mut().enumerate() {
            let uo = off + u * 4;
            let src = s_pt.add(pto + u * 8);
            let pr = load4(src) * *sfu;
            *sfu *= load4(src.add(4));
            let z = load4(z_src.add(uo));
            let zn = upd4(pr, z);
            if !IS_LAST {
                store4(z_ptr.add(uo), zn);
            }
            let s = zn.as_slice();
            for (i, &val) in s.iter().enumerate() {
                *z_total_cur.add(*vp.add(u * 4 + i) as usize) *= val;
            }
        }
    }
}

/// Homogeneous `W = 12` kernel (`V = 12 / LEN` when `LEN in {2, 4}`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_w12_native<
    S: BSDSimd,
    const V: usize,
    const IS_INIT: bool,
    const IS_LAST: bool,
    const NO_CLAMP: bool,
>(
    simd: S,
    deg: usize,
    vars_ptr: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    signs: [f64; 12],
    fired_bits: u32,
    s_pt: *mut f64,
    s_zold: *mut f64,
    tanh_18: f64,
) {
    let lanes = S::f64s::LEN;
    let v_one = S::f64s::splat(simd, 1.0);
    let v_two = S::f64s::splat(simd, 2.0);
    let v_t18 = S::f64s::splat(simd, tanh_18);
    let v_lo = S::f64s::splat(simd, -RATIO_LIMIT);
    let v_hi = S::f64s::splat(simd, RATIO_LIMIT);

    let mut p = [v_one; V];
    for (u, slot) in p.iter_mut().enumerate() {
        *slot = simd.load_f64s(signs.as_ptr().add(u * lanes));
    }

    if IS_INIT && fired_bits != 0 {
        let lane_mask = (1u32 << lanes) - 1;
        let mut fm = [<S::f64s as SimdBase<S>>::Mask::splat(simd, false); V];
        let mut vec_fired = 0u32;
        for (u, slot) in fm.iter_mut().enumerate() {
            let bits = (fired_bits >> (u * lanes)) & lane_mask;
            if bits != 0 {
                vec_fired |= 1u32 << u;
                *slot = <S::f64s as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(bits));
            }
        }
        for k in 0..deg {
            let off = k * 12;
            let pto = k * 24;
            let vp = vars_ptr.add(off);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b0 = simd.load_f64s(zero_z0_ptr.add(uo));
                let b = if (vec_fired & (1u32 << u)) != 0 {
                    let c = fm[u].select(v_one / b0, b0);
                    simd.store_f64s(s_zold.add(uo), c);
                    c
                } else {
                    b0
                };
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        let mut sf = [v_one; V];
        for k in (0..deg).rev() {
            let off = k * 12;
            let pto = k * 24;
            let vp = vars_ptr.add(off);
            for (u, sfu) in sf.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let src = s_pt.add(pto + u * (lanes * 2));
                let pr = simd.load_f64s(src) * *sfu;
                *sfu *= simd.load_f64s(src.add(lanes));
                let z = if (vec_fired & (1u32 << u)) != 0 {
                    simd.load_f64s(s_zold.add(uo))
                } else {
                    simd.load_f64s(zero_z0_ptr.add(uo))
                };
                let zn = eval_zc2v::<S, IS_LAST, NO_CLAMP>(simd, u, pr, z, v_one, v_lo, v_hi);
                if !IS_LAST {
                    simd.store_f64s(z_ptr.add(uo), zn);
                }
                simd.scatter_mul_f64s(z_total_cur, vp.add(u * lanes), zn);
            }
        }
    } else {
        let z_src: *const f64 = if IS_INIT {
            zero_z0_ptr
        } else {
            z_ptr as *const f64
        };
        for k in 0..deg {
            let off = k * 12;
            let pto = k * 24;
            let vp = vars_ptr.add(off);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b = simd.load_f64s(z_src.add(uo));
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        let mut sf = [v_one; V];
        for k in (0..deg).rev() {
            let off = k * 12;
            let pto = k * 24;
            let vp = vars_ptr.add(off);
            for (u, sfu) in sf.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let src = s_pt.add(pto + u * (lanes * 2));
                let pr = simd.load_f64s(src) * *sfu;
                *sfu *= simd.load_f64s(src.add(lanes));
                let z = simd.load_f64s(z_src.add(uo));
                let zn = eval_zc2v::<S, IS_LAST, NO_CLAMP>(simd, u, pr, z, v_one, v_lo, v_hi);
                if !IS_LAST {
                    simd.store_f64s(z_ptr.add(uo), zn);
                }
                simd.scatter_mul_f64s(z_total_cur, vp.add(u * lanes), zn);
            }
        }
    }
}

/// General `W = 4` or `W = 8` fused 2-pass kernel (`V = W / LEN`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_small_native<
    S: BSDSimd,
    const V: usize,
    const W: usize,
    const IS_INIT: bool,
    const IS_LAST: bool,
    const NO_CLAMP: bool,
>(
    simd: S,
    deg: usize,
    min_deg: usize,
    vars_ptr: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    tail_masks_ptr: *const [u64; 8],
    signs: [f64; 8],
    fired_bits: u32,
    s_pt: *mut f64,
    s_zold: *mut f64,
    tanh_18: f64,
) {
    let lanes = S::f64s::LEN;
    let v_one = S::f64s::splat(simd, 1.0);
    let v_two = S::f64s::splat(simd, 2.0);
    let v_t18 = S::f64s::splat(simd, tanh_18);
    let v_lo = S::f64s::splat(simd, -RATIO_LIMIT);
    let v_hi = S::f64s::splat(simd, RATIO_LIMIT);

    let mut p = [v_one; V];
    for (u, slot) in p.iter_mut().enumerate() {
        *slot = simd.load_f64s(signs.as_ptr().add(u * lanes));
    }

    let load_tail_mask = |tm: *const u64, u: usize| -> <S::f64s as SimdBase<S>>::Mask {
        #[cfg(target_arch = "x86_64")]
        {
            // Each validity lane stores exactly zero or all bits set.
            let mask = std::slice::from_raw_parts(tm.add(u * lanes).cast::<i64>(), lanes);
            <S::f64s as SimdBase<S>>::Mask::from_vector(SimdBase::from_slice(simd, mask))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut bits = 0u64;
            for l in 0..lanes {
                if *tm.add(u * lanes + l) != 0 {
                    bits |= 1u64 << l;
                }
            }
            <S::f64s as SimdBase<S>>::Mask::from_bitmask(simd, bits)
        }
    };

    if IS_INIT && fired_bits != 0 {
        let lane_mask = (1u32 << lanes) - 1;
        let mut fm = [<S::f64s as SimdBase<S>>::Mask::splat(simd, false); V];
        let mut vec_fired = 0u32;
        for (u, slot) in fm.iter_mut().enumerate() {
            let bits = (fired_bits >> (u * lanes)) & lane_mask;
            if bits != 0 {
                vec_fired |= 1u32 << u;
                *slot = <S::f64s as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(bits));
            }
        }
        for k in 0..min_deg {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b0 = simd.load_f64s(zero_z0_ptr.add(uo));
                let b = if (vec_fired & (1u32 << u)) != 0 {
                    let c = fm[u].select(v_one / b0, b0);
                    simd.store_f64s(s_zold.add(uo), c);
                    c
                } else {
                    b0
                };
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        for k in min_deg..deg {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            let tm = tail_masks_ptr.add(k - min_deg) as *const u64;
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b0 = simd.load_f64s(zero_z0_ptr.add(uo));
                let b = if (vec_fired & (1u32 << u)) != 0 {
                    let c = fm[u].select(v_one / b0, b0);
                    simd.store_f64s(s_zold.add(uo), c);
                    c
                } else {
                    b0
                };
                let raw_t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let t = load_tail_mask(tm, u).select(raw_t, v_one);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        let mut sf = [v_one; V];
        for k in (0..deg).rev() {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            for (u, sfu) in sf.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let src = s_pt.add(pto + u * (lanes * 2));
                let pr = simd.load_f64s(src) * *sfu;
                *sfu *= simd.load_f64s(src.add(lanes));
                let z = if (vec_fired & (1u32 << u)) != 0 {
                    simd.load_f64s(s_zold.add(uo))
                } else {
                    simd.load_f64s(zero_z0_ptr.add(uo))
                };
                // Single-vector groups (V == 1, e.g. W = 4 on AVX2) route through the quartic rsqrt / FMA-NR
                // (vec_idx = 1) to avoid Port-0 divider/sqrt stalls.
                let zn = eval_zc2v::<S, IS_LAST, NO_CLAMP>(
                    simd,
                    if V == 1 { 1 } else { u },
                    pr,
                    z,
                    v_one,
                    v_lo,
                    v_hi,
                );
                if !IS_LAST {
                    simd.store_f64s(z_ptr.add(uo), zn);
                }
                simd.scatter_mul_f64s(z_total_cur, vp.add(u * lanes), zn);
            }
        }
    } else {
        let z_src: *const f64 = if IS_INIT {
            zero_z0_ptr
        } else {
            z_ptr as *const f64
        };
        for k in 0..min_deg {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b = simd.load_f64s(z_src.add(uo));
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        for k in min_deg..deg {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            let tm = tail_masks_ptr.add(k - min_deg) as *const u64;
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b = simd.load_f64s(z_src.add(uo));
                let raw_t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let t = load_tail_mask(tm, u).select(raw_t, v_one);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        let mut sf = [v_one; V];
        for k in (0..deg).rev() {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            for (u, sfu) in sf.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let src = s_pt.add(pto + u * (lanes * 2));
                let pr = simd.load_f64s(src) * *sfu;
                *sfu *= simd.load_f64s(src.add(lanes));
                let z = simd.load_f64s(z_src.add(uo));
                let zn = eval_zc2v::<S, IS_LAST, NO_CLAMP>(
                    simd,
                    if V == 1 { 1 } else { u },
                    pr,
                    z,
                    v_one,
                    v_lo,
                    v_hi,
                );
                if !IS_LAST {
                    simd.store_f64s(z_ptr.add(uo), zn);
                }
                simd.scatter_mul_f64s(z_total_cur, vp.add(u * lanes), zn);
            }
        }
    }
}

/// Fixed 1 x `f64x4` fallback for `W = 4` small groups on 8-wide (`Avx512`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_small_w4_x4<
    S: BSDSimd,
    const IS_INIT: bool,
    const IS_LAST: bool,
    const NO_CLAMP: bool,
>(
    simd: S,
    deg: usize,
    min_deg: usize,
    vars_ptr: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    tail_masks_ptr: *const [u64; 8],
    signs: [f64; 8],
    fired_bits: u32,
    s_pt: *mut f64,
    s_zold: *mut f64,
    tanh_18: f64,
) {
    let v_one = f64x4::splat(simd, 1.0);
    let v_two = f64x4::splat(simd, 2.0);
    let v_t18 = f64x4::splat(simd, tanh_18);
    let v_lo = f64x4::splat(simd, -RATIO_LIMIT);
    let v_hi = f64x4::splat(simd, RATIO_LIMIT);

    let load4 = |p: *const f64| f64x4::from_slice(simd, std::slice::from_raw_parts(p, 4));
    let store4 = |p: *mut f64, v: f64x4<S>| v.store_slice(std::slice::from_raw_parts_mut(p, 4));
    let mut p = load4(signs.as_ptr());
    let fm = <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(fired_bits & 0xF));
    let z_src: *const f64 = if IS_INIT {
        if fired_bits != 0 {
            s_zold
        } else {
            zero_z0_ptr
        }
    } else {
        z_ptr as *const f64
    };
    for k in 0..deg {
        let off = k * 4;
        let pto = k * 8;
        let vp = vars_ptr.add(off);
        let a = f64x4::simd_from(
            simd,
            [
                *z_total_prev.add(*vp as usize),
                *z_total_prev.add(*vp.add(1) as usize),
                *z_total_prev.add(*vp.add(2) as usize),
                *z_total_prev.add(*vp.add(3) as usize),
            ],
        );
        let b = if IS_INIT && fired_bits != 0 {
            let b0 = load4(zero_z0_ptr.add(off));
            let c = fm.select(v_one / b0, b0);
            store4(s_zold.add(off), c);
            c
        } else {
            load4(z_src.add(off))
        };
        let mn = a.min(b);
        let q = mn / (a + b);
        let raw_t = ((-v_two).mul_add(q, v_one)).min(v_t18).copysign(b - a);
        let t = if k >= min_deg {
            let tm = tail_masks_ptr.add(k - min_deg) as *const u64;
            let mut bits = 0u64;
            for l in 0..4 {
                if *tm.add(l) != 0 {
                    bits |= 1u64 << l;
                }
            }
            <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, bits).select(raw_t, v_one)
        } else {
            raw_t
        };
        store4(s_pt.add(pto), p);
        store4(s_pt.add(pto + 4), t);
        p *= t;
    }
    let mut sf = v_one;
    for k in (0..deg).rev() {
        let off = k * 4;
        let pto = k * 8;
        let vp = vars_ptr.add(off);
        let pr = load4(s_pt.add(pto)) * sf;
        sf *= load4(s_pt.add(pto + 4));
        let z = load4(z_src.add(off));
        let pc = if NO_CLAMP { pr } else { pr.max(v_lo).min(v_hi) };
        let q = z * (v_one - pc) / (v_one + pc);
        let zn = if IS_LAST { q } else { q.sqrt() };
        if !IS_LAST {
            store4(z_ptr.add(off), zn);
        }
        let s = zn.as_slice();
        for (i, &val) in s.iter().enumerate() {
            *z_total_cur.add(*vp.add(i) as usize) *= val;
        }
    }
}

/// Scalar fallback for `ContigGroup<W>` when `W` does not align cleanly to `LEN == 8` (e.g. W=14/12/6 on AVX-512).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_contig_x2<
    S: BSDSimd,
    const V2: usize,
    const W: usize,
    const IS_INIT: bool,
    const IS_LAST: bool,
>(
    simd: S,
    deg: usize,
    bv: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    signs: [f64; W],
    fired_bits: u32,
    s_pt: *mut f64,
    s_zold: *mut f64,
    tanh_18: f64,
) {
    let v_one = f64x2::splat(simd, 1.0);
    let v_two = f64x2::splat(simd, 2.0);
    let v_t18 = f64x2::splat(simd, tanh_18);
    let v_lo = f64x2::splat(simd, -RATIO_LIMIT);
    let v_hi = f64x2::splat(simd, RATIO_LIMIT);

    let mut p = [v_one; V2];
    for (u, slot) in p.iter_mut().enumerate() {
        *slot = simd.load_f64x2(signs.as_ptr().add(u * 2));
    }
    let z_src: *const f64 = if IS_INIT {
        if fired_bits != 0 {
            s_zold
        } else {
            zero_z0_ptr
        }
    } else {
        z_ptr as *const f64
    };
    for k in 0..deg {
        let off = k * W;
        let pto = k * (W * 2);
        let ap = z_total_prev.add(*bv.add(k) as usize);
        for (u, pu) in p.iter_mut().enumerate() {
            let uo = off + u * 2;
            let a = simd.load_f64x2(ap.add(u * 2));
            let b = if IS_INIT && fired_bits != 0 {
                let b0 = simd.load_f64x2(zero_z0_ptr.add(uo));
                let bits = (fired_bits >> (u * 2)) & 3;
                let c = if bits != 0 {
                    <f64x2<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(bits))
                        .select(v_one / b0, b0)
                } else {
                    b0
                };
                simd.store_f64x2(s_zold.add(uo), c);
                c
            } else {
                simd.load_f64x2(z_src.add(uo))
            };
            let t = simd.tanh_ab_x2(a, b, v_one, v_two, v_t18);
            let dst = s_pt.add(pto + u * 4);
            simd.store_f64x2(dst, *pu);
            simd.store_f64x2(dst.add(2), t);
            *pu *= t;
        }
    }
    let mut sf = [v_one; V2];
    for k in (0..deg).rev() {
        let off = k * W;
        let pto = k * (W * 2);
        let cp = z_total_cur.add(*bv.add(k) as usize);
        for (u, sfu) in sf.iter_mut().enumerate() {
            let uo = off + u * 2;
            let src = s_pt.add(pto + u * 4);
            let pr = simd.load_f64x2(src) * *sfu;
            *sfu *= simd.load_f64x2(src.add(2));
            let z = simd.load_f64x2(z_src.add(uo));
            let zn = eval_zc2v_x2::<S, IS_LAST, true>(simd, pr, z, v_one, v_lo, v_hi);
            if !IS_LAST {
                simd.store_f64x2(z_ptr.add(uo), zn);
            }
            let cur = simd.load_f64x2(cp.add(u * 2));
            simd.store_f64x2(cp.add(u * 2), cur * zn);
        }
    }
}

/// 6 x `f64x2` fallback for `MultiContig6x2` on 8-wide (`Avx512`) where `12 % 8 != 0`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_m6x2_x2<S: BSDSimd, const IS_INIT: bool, const IS_LAST: bool>(
    simd: S,
    deg: usize,
    bv: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    signs: [f64; 12],
    fired_bits: u32,
    s_pt: *mut f64,
    s_zold: *mut f64,
    tanh_18: f64,
) {
    let v_one = f64x2::splat(simd, 1.0);
    let v_two = f64x2::splat(simd, 2.0);
    let v_t18 = f64x2::splat(simd, tanh_18);
    let v_lo = f64x2::splat(simd, -RATIO_LIMIT);
    let v_hi = f64x2::splat(simd, RATIO_LIMIT);
    let mut p = [v_one; 6];
    for (m, slot) in p.iter_mut().enumerate() {
        *slot = simd.load_f64x2(signs.as_ptr().add(m * 2));
    }
    let z_src: *const f64 = if IS_INIT {
        if fired_bits != 0 {
            s_zold
        } else {
            zero_z0_ptr
        }
    } else {
        z_ptr as *const f64
    };
    for k in 0..deg {
        let off = k * 12;
        let pto = k * 24;
        let bvk = bv.add(k * 6);
        for (m, pu) in p.iter_mut().enumerate() {
            let uo = off + m * 2;
            let a = simd.load_f64x2(z_total_prev.add(*bvk.add(m) as usize));
            let b = if IS_INIT && fired_bits != 0 {
                let b0 = simd.load_f64x2(zero_z0_ptr.add(uo));
                let bits = (fired_bits >> (m * 2)) & 3;
                let c = if bits != 0 {
                    <f64x2<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(bits))
                        .select(v_one / b0, b0)
                } else {
                    b0
                };
                simd.store_f64x2(s_zold.add(uo), c);
                c
            } else {
                simd.load_f64x2(z_src.add(uo))
            };
            let t = simd.tanh_ab_x2(a, b, v_one, v_two, v_t18);
            let dst = s_pt.add(pto + m * 4);
            simd.store_f64x2(dst, *pu);
            simd.store_f64x2(dst.add(2), t);
            *pu *= t;
        }
    }
    let mut sf = [v_one; 6];
    for k in (0..deg).rev() {
        let off = k * 12;
        let pto = k * 24;
        let bvk = bv.add(k * 6);
        for (m, sfu) in sf.iter_mut().enumerate() {
            let uo = off + m * 2;
            let src = s_pt.add(pto + m * 4);
            let pr = simd.load_f64x2(src) * *sfu;
            *sfu *= simd.load_f64x2(src.add(2));
            let z = simd.load_f64x2(z_src.add(uo));
            let zn = eval_zc2v_x2::<S, IS_LAST, true>(simd, pr, z, v_one, v_lo, v_hi);
            if !IS_LAST {
                simd.store_f64x2(z_ptr.add(uo), zn);
            }
            let cp = z_total_cur.add(*bvk.add(m) as usize);
            simd.store_f64x2(cp, simd.load_f64x2(cp) * zn);
        }
    }
}

#[inline(always)]
unsafe fn exec_contig15_slice<S: BSDSimd, const IS_INIT: bool, const IS_LAST: bool>(
    simd: S,
    groups: &[ContigGroup<15>],
    ctx: &DenseIterCtx<'_>,
    s_pt: *mut f64,
    s_zold: *mut f64,
) {
    for g in groups {
        let mut signs = [1.0_f64; 16];
        let mut fired_bits = 0u32;
        for lane in 0..15 {
            let c = g.checks[lane] as usize;
            if *ctx.syndrome.get_unchecked(c) != 0 {
                signs[lane] = -1.0;
                fired_bits |= 1u32 << lane;
            }
        }
        let bv = ctx.bv_all.add(g.base_start);
        let zp = ctx.z_base.add(g.edge_start);
        let z0p = ctx.zero_z0_base.add(g.edge_start);
        match S::f64s::LEN {
            8 => run_group_contig15_native::<S, 2, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            4 => run_group_contig15_native::<S, 4, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            _ => run_group_contig15_native::<S, 8, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
        }
    }
}

#[inline(always)]
unsafe fn exec_contig_slice<
    S: BSDSimd,
    const W: usize,
    const IS_INIT: bool,
    const IS_LAST: bool,
>(
    simd: S,
    groups: &[ContigGroup<W>],
    ctx: &DenseIterCtx<'_>,
    s_pt: *mut f64,
    s_zold: *mut f64,
) {
    for g in groups {
        let mut signs = [1.0_f64; W];
        let mut fired_bits = 0u32;
        for lane in 0..W {
            let c = g.checks[lane] as usize;
            if *ctx.syndrome.get_unchecked(c) != 0 {
                signs[lane] = -1.0;
                fired_bits |= 1u32 << lane;
            }
        }
        let bv = ctx.bv_all.add(g.base_start);
        let zp = ctx.z_base.add(g.edge_start);
        let z0p = ctx.zero_z0_base.add(g.edge_start);
        match (W, S::f64s::LEN) {
            (14, 2) => run_group_contig_native::<S, 7, W, false, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (14, 4) => run_group_contig_native::<S, 3, W, true, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (14, _) => run_group_contig_x2::<S, 7, W, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (12, 2) => run_group_contig_native::<S, 6, W, false, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (12, 4) => run_group_contig_native::<S, 3, W, false, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (12, _) => run_group_contig_x2::<S, 6, W, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (8, 2) => run_group_contig_native::<S, 4, W, false, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (8, 4) => run_group_contig_native::<S, 2, W, false, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (8, _) => run_group_contig_native::<S, 1, W, false, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (6, 2) => run_group_contig_native::<S, 3, W, false, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (6, 4) => run_group_contig_native::<S, 1, W, true, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            _ => run_group_contig_x2::<S, 3, W, IS_INIT, IS_LAST>(
                simd,
                g.deg,
                bv,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
        }
    }
}

#[inline(always)]
unsafe fn exec_g12_slice<S: BSDSimd, const IS_INIT: bool, const IS_LAST: bool>(
    simd: S,
    groups: &[DenseGroup12],
    ctx: &DenseIterCtx<'_>,
    s_pt: *mut f64,
    s_zold: *mut f64,
) {
    for g in groups {
        #[cfg(target_arch = "x86_64")]
        let (signs, fired_bits) = (group_signs(g.fired_bits), g.fired_bits);
        #[cfg(not(target_arch = "x86_64"))]
        let (signs, fired_bits) = {
            let mut signs = [1.0_f64; 12];
            let mut fired_bits = 0u32;
            for lane in 0..12 {
                let c = g.checks[lane] as usize;
                if *ctx.syndrome.get_unchecked(c) != 0 {
                    signs[lane] = -1.0;
                    fired_bits |= 1u32 << lane;
                }
            }
            (signs, fired_bits)
        };
        let vp = ctx.vars_base.add(g.edge_start - ctx.var_off);
        let zp = ctx.z_base.add(g.edge_start);
        let z0p = ctx.zero_z0_base.add(g.edge_start);
        let no_clamp = g.deg >= 5;
        match (S::f64s::LEN, no_clamp) {
            (2, true) => run_group_w12_native::<S, 6, IS_INIT, IS_LAST, true>(
                simd,
                g.deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (2, false) => run_group_w12_native::<S, 6, IS_INIT, IS_LAST, false>(
                simd,
                g.deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (4, true) => run_group_w12_native::<S, 3, IS_INIT, IS_LAST, true>(
                simd,
                g.deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (4, false) => run_group_w12_native::<S, 3, IS_INIT, IS_LAST, false>(
                simd,
                g.deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (_, true) => run_group_w12_x4::<S, IS_INIT, IS_LAST, true>(
                simd,
                g.deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (_, false) => run_group_w12_x4::<S, IS_INIT, IS_LAST, false>(
                simd,
                g.deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
        }
    }
}

#[inline(always)]
unsafe fn exec_small_slice<S: BSDSimd, const IS_INIT: bool, const IS_LAST: bool>(
    simd: S,
    groups: &[DenseGroupSmall],
    ctx: &DenseIterCtx<'_>,
    s_pt: *mut f64,
    s_zold: *mut f64,
) {
    for g in groups {
        #[cfg(target_arch = "x86_64")]
        let (signs, fired_bits) = (group_signs(g.fired_bits), g.fired_bits);
        #[cfg(not(target_arch = "x86_64"))]
        let (signs, fired_bits) = {
            let w = if g.is_w4 { 4 } else { 8 };
            let mut signs = [1.0_f64; 8];
            let mut fired_bits = 0u32;
            for lane in 0..w {
                let c = g.checks[lane] as usize;
                if c < ctx.n_x && *ctx.syndrome.get_unchecked(c) != 0 {
                    signs[lane] = -1.0;
                    fired_bits |= 1u32 << lane;
                }
            }
            (signs, fired_bits)
        };
        let vp = ctx.vars_base.add(g.edge_start - ctx.var_off);
        let zp = ctx.z_base.add(g.edge_start);
        let z0p = ctx.zero_z0_base.add(g.edge_start);
        let tm = ctx.tail_base.add(g.tail_mask_offset);
        let no_clamp = g.min_deg >= 5;
        match (g.is_w4, S::f64s::LEN, no_clamp) {
            (true, 2, true) => run_group_small_native::<S, 2, 4, IS_INIT, IS_LAST, true>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (true, 2, false) => run_group_small_native::<S, 2, 4, IS_INIT, IS_LAST, false>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (true, 4, true) => run_group_small_native::<S, 1, 4, IS_INIT, IS_LAST, true>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (true, 4, false) => run_group_small_native::<S, 1, 4, IS_INIT, IS_LAST, false>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (true, _, true) => run_group_small_w4_x4::<S, IS_INIT, IS_LAST, true>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (true, _, false) => run_group_small_w4_x4::<S, IS_INIT, IS_LAST, false>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (false, 2, true) => run_group_small_native::<S, 4, 8, IS_INIT, IS_LAST, true>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (false, 2, false) => run_group_small_native::<S, 4, 8, IS_INIT, IS_LAST, false>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (false, 4, true) => run_group_small_native::<S, 2, 8, IS_INIT, IS_LAST, true>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (false, 4, false) => run_group_small_native::<S, 2, 8, IS_INIT, IS_LAST, false>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (false, _, true) => run_group_small_native::<S, 1, 8, IS_INIT, IS_LAST, true>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
            (false, _, false) => run_group_small_native::<S, 1, 8, IS_INIT, IS_LAST, false>(
                simd,
                g.max_deg,
                g.min_deg,
                vp,
                zp,
                z0p,
                ctx.z_prev_ptr,
                ctx.z_cur_ptr,
                tm,
                signs,
                fired_bits,
                s_pt,
                s_zold,
                ctx.tanh_18,
            ),
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run_dense_iter_stack<
    S: BSDSimd,
    const IS_INIT: bool,
    const IS_LAST: bool,
>(
    simd: S,
    ctx: &DenseIterCtx<'_>,
) {
    let mut stack_pt = MaybeUninit::<AlignedScratch<{ MAX_STACK_DEG * 32 }>>::uninit();
    let mut stack_zold_init = MaybeUninit::<AlignedScratch<{ MAX_STACK_DEG * 16 }>>::uninit();
    let mut stack_zold_dummy = 0.0_f64;
    let s_pt = stack_pt.as_mut_ptr() as *mut f64;
    let s_zold = if IS_INIT {
        stack_zold_init.as_mut_ptr() as *mut f64
    } else {
        &mut stack_zold_dummy as *mut f64
    };

    if !ctx.contig_blocks.is_empty() {
        match ctx.contig_block_width {
            15 => {
                for blk in ctx.contig_blocks {
                    exec_contig15_slice::<S, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.contig_g15[blk.c_start..blk.c_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                    exec_g12_slice::<S, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.dense_groups12[blk.g12_start..blk.g12_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                }
            }
            14 => {
                for blk in ctx.contig_blocks {
                    exec_contig_slice::<S, 14, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.contig_g14[blk.c_start..blk.c_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                    exec_g12_slice::<S, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.dense_groups12[blk.g12_start..blk.g12_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                }
            }
            12 => {
                for blk in ctx.contig_blocks {
                    exec_contig_slice::<S, 12, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.contig_g12[blk.c_start..blk.c_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                    exec_g12_slice::<S, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.dense_groups12[blk.g12_start..blk.g12_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                }
            }
            8 => {
                for blk in ctx.contig_blocks {
                    exec_contig_slice::<S, 8, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.contig_g8[blk.c_start..blk.c_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                    exec_g12_slice::<S, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.dense_groups12[blk.g12_start..blk.g12_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                }
            }
            6 => {
                for blk in ctx.contig_blocks {
                    exec_contig_slice::<S, 6, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.contig_g6[blk.c_start..blk.c_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                    exec_g12_slice::<S, IS_INIT, IS_LAST>(
                        simd,
                        &ctx.dense_groups12[blk.g12_start..blk.g12_end],
                        ctx,
                        s_pt,
                        s_zold,
                    );
                }
            }
            _ => unreachable!(),
        }
    } else {
        if !ctx.contig_g15.is_empty() {
            exec_contig15_slice::<S, IS_INIT, IS_LAST>(simd, ctx.contig_g15, ctx, s_pt, s_zold);
        }
        if !ctx.contig_g14.is_empty() {
            exec_contig_slice::<S, 14, IS_INIT, IS_LAST>(simd, ctx.contig_g14, ctx, s_pt, s_zold);
        }
        if !ctx.contig_g12.is_empty() {
            exec_contig_slice::<S, 12, IS_INIT, IS_LAST>(simd, ctx.contig_g12, ctx, s_pt, s_zold);
        }
        if !ctx.contig_g8.is_empty() {
            exec_contig_slice::<S, 8, IS_INIT, IS_LAST>(simd, ctx.contig_g8, ctx, s_pt, s_zold);
        }
        if !ctx.contig_g6.is_empty() {
            exec_contig_slice::<S, 6, IS_INIT, IS_LAST>(simd, ctx.contig_g6, ctx, s_pt, s_zold);
        }
        for g in ctx.contig_m6x2 {
            #[cfg(target_arch = "x86_64")]
            let (signs, fired_bits) = (group_signs(g.fired_bits), g.fired_bits);
            #[cfg(not(target_arch = "x86_64"))]
            let (signs, fired_bits) = {
                let mut signs = [1.0_f64; 12];
                let mut fired_bits = 0u32;
                for (m, pair_checks) in g.checks.iter().enumerate() {
                    for (l, &chk) in pair_checks.iter().enumerate() {
                        let lane = m * 2 + l;
                        if *ctx.syndrome.get_unchecked(chk as usize) != 0 {
                            signs[lane] = -1.0;
                            fired_bits |= 1u32 << lane;
                        }
                    }
                }
                (signs, fired_bits)
            };
            let bv = ctx.bv_all.add(g.base_start);
            let zp = ctx.z_base.add(g.edge_start);
            let z0p = ctx.zero_z0_base.add(g.edge_start);
            match S::f64s::LEN {
                2 => run_group_m6x2_native::<S, 6, IS_INIT, IS_LAST>(
                    simd,
                    g.deg,
                    bv,
                    zp,
                    z0p,
                    ctx.z_prev_ptr,
                    ctx.z_cur_ptr,
                    signs,
                    fired_bits,
                    s_pt,
                    s_zold,
                    ctx.tanh_18,
                ),
                4 => run_group_m6x2_native::<S, 3, IS_INIT, IS_LAST>(
                    simd,
                    g.deg,
                    bv,
                    zp,
                    z0p,
                    ctx.z_prev_ptr,
                    ctx.z_cur_ptr,
                    signs,
                    fired_bits,
                    s_pt,
                    s_zold,
                    ctx.tanh_18,
                ),
                _ => run_group_m6x2_x2::<S, IS_INIT, IS_LAST>(
                    simd,
                    g.deg,
                    bv,
                    zp,
                    z0p,
                    ctx.z_prev_ptr,
                    ctx.z_cur_ptr,
                    signs,
                    fired_bits,
                    s_pt,
                    s_zold,
                    ctx.tanh_18,
                ),
            }
        }
    }

    if ctx.contig_block_g12_end < ctx.dense_groups12.len() {
        exec_g12_slice::<S, IS_INIT, IS_LAST>(
            simd,
            &ctx.dense_groups12[ctx.contig_block_g12_end..],
            ctx,
            s_pt,
            s_zold,
        );
    }
    if !ctx.dense_groups_small.is_empty() {
        exec_small_slice::<S, IS_INIT, IS_LAST>(simd, ctx.dense_groups_small, ctx, s_pt, s_zold);
    }
}

#[inline(always)]
pub(crate) unsafe fn run_dense_iter_heap<
    S: BSDSimd,
    const IS_INIT: bool,
    const IS_LAST: bool,
>(
    simd: S,
    ctx: &DenseIterCtx<'_>,
    s_pt: *mut f64,
    s_zold: *mut f64,
) {
    exec_g12_slice::<S, IS_INIT, IS_LAST>(simd, ctx.dense_groups12, ctx, s_pt, s_zold);
    exec_small_slice::<S, IS_INIT, IS_LAST>(simd, ctx.dense_groups_small, ctx, s_pt, s_zold);
}

// ============================================================================
// Undamped (damping == 0.0) ratio-domain SIMD check-group kernels (BeliefMatching)
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_w12_undamped_native<S: BSDSimd, const V: usize, const IS_INIT: bool>(
    simd: S,
    deg: usize,
    vars_ptr: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    signs: [f64; 12],
    fired_bits: u32,
    s_pt: *mut f64,
    tanh_18: f64,
) {
    let lanes = S::f64s::LEN;
    let v_one = S::f64s::splat(simd, 1.0);
    let v_two = S::f64s::splat(simd, 2.0);
    let v_t18 = S::f64s::splat(simd, tanh_18);
    let v_lo = S::f64s::splat(simd, -RATIO_LIMIT);
    let v_hi = S::f64s::splat(simd, RATIO_LIMIT);

    let mut p = [v_one; V];
    for (u, slot) in p.iter_mut().enumerate() {
        *slot = simd.load_f64s(signs.as_ptr().add(u * lanes));
    }

    if IS_INIT && fired_bits != 0 {
        let lane_mask = (1u32 << lanes) - 1;
        let mut fm = [<S::f64s as SimdBase<S>>::Mask::splat(simd, false); V];
        let mut vec_fired = 0u32;
        for (u, slot) in fm.iter_mut().enumerate() {
            let bits = (fired_bits >> (u * lanes)) & lane_mask;
            if bits != 0 {
                vec_fired |= 1u32 << u;
                *slot = <S::f64s as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(bits));
            }
        }
        for k in 0..deg {
            let off = k * 12;
            let pto = k * 24;
            let vp = vars_ptr.add(off);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b0 = simd.load_f64s(zero_z0_ptr.add(uo));
                let b = if (vec_fired & (1u32 << u)) != 0 {
                    fm[u].select(v_one / b0, b0)
                } else {
                    b0
                };
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
    } else {
        let z_src: *const f64 = if IS_INIT {
            zero_z0_ptr
        } else {
            z_ptr as *const f64
        };
        for k in 0..deg {
            let off = k * 12;
            let pto = k * 24;
            let vp = vars_ptr.add(off);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b = simd.load_f64s(z_src.add(uo));
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
    }

    let mut sf = [v_one; V];
    for k in (0..deg).rev() {
        let off = k * 12;
        let pto = k * 24;
        let vp = vars_ptr.add(off);
        for (u, sfu) in sf.iter_mut().enumerate() {
            let uo = off + u * lanes;
            let src = s_pt.add(pto + u * (lanes * 2));
            let pr = simd.load_f64s(src) * *sfu;
            *sfu *= simd.load_f64s(src.add(lanes));
            let zn = simd.update_zc2v_sq::<false>(u, pr, v_one, v_one, v_lo, v_hi);
            simd.store_f64s(z_ptr.add(uo), zn);
            simd.scatter_mul_f64s(z_total_cur, vp.add(u * lanes), zn);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_w12_undamped_x4<S: BSDSimd, const IS_INIT: bool>(
    simd: S,
    deg: usize,
    vars_ptr: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    signs: [f64; 12],
    fired_bits: u32,
    s_pt: *mut f64,
    tanh_18: f64,
) {
    let v_one = f64x4::splat(simd, 1.0);
    let v_two = f64x4::splat(simd, 2.0);
    let v_t18 = f64x4::splat(simd, tanh_18);
    let v_lo = f64x4::splat(simd, -RATIO_LIMIT);
    let v_hi = f64x4::splat(simd, RATIO_LIMIT);

    let load4 = |p: *const f64| f64x4::from_slice(simd, std::slice::from_raw_parts(p, 4));
    let store4 = |p: *mut f64, v: f64x4<S>| v.store_slice(std::slice::from_raw_parts_mut(p, 4));
    let gather4 = |vp: *const u32| -> f64x4<S> {
        f64x4::simd_from(
            simd,
            [
                *z_total_prev.add(*vp as usize),
                *z_total_prev.add(*vp.add(1) as usize),
                *z_total_prev.add(*vp.add(2) as usize),
                *z_total_prev.add(*vp.add(3) as usize),
            ],
        )
    };
    let tanh4 = |a: f64x4<S>, b: f64x4<S>| -> f64x4<S> {
        let mn = a.min(b);
        let q = mn / (a + b);
        ((-v_two).mul_add(q, v_one)).min(v_t18).copysign(b - a)
    };

    let mut p = [
        load4(signs.as_ptr()),
        load4(signs.as_ptr().add(4)),
        load4(signs.as_ptr().add(8)),
    ];
    let z_src: *const f64 = if IS_INIT {
        zero_z0_ptr
    } else {
        z_ptr as *const f64
    };
    let fm = [
        <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(fired_bits & 0xF)),
        <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from((fired_bits >> 4) & 0xF)),
        <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from((fired_bits >> 8) & 0xF)),
    ];
    for k in 0..deg {
        let off = k * 12;
        let pto = k * 24;
        let vp = vars_ptr.add(off);
        for (u, pu) in p.iter_mut().enumerate() {
            let uo = off + u * 4;
            let a = gather4(vp.add(u * 4));
            let b = if IS_INIT && fired_bits != 0 {
                let b0 = load4(zero_z0_ptr.add(uo));
                fm[u].select(v_one / b0, b0)
            } else {
                load4(z_src.add(uo))
            };
            let t = tanh4(a, b);
            let dst = s_pt.add(pto + u * 8);
            store4(dst, *pu);
            store4(dst.add(4), t);
            *pu *= t;
        }
    }
    let mut sf = [v_one; 3];
    for k in (0..deg).rev() {
        let off = k * 12;
        let pto = k * 24;
        let vp = vars_ptr.add(off);
        for (u, sfu) in sf.iter_mut().enumerate() {
            let uo = off + u * 4;
            let src = s_pt.add(pto + u * 8);
            let pr = load4(src) * *sfu;
            *sfu *= load4(src.add(4));
            let pc = pr.max(v_lo).min(v_hi);
            let zn = (v_one - pc) / (v_one + pc);
            store4(z_ptr.add(uo), zn);
            let s = zn.as_slice();
            for (i, &val) in s.iter().enumerate() {
                *z_total_cur.add(*vp.add(u * 4 + i) as usize) *= val;
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_small_undamped_native<
    S: BSDSimd,
    const V: usize,
    const W: usize,
    const IS_INIT: bool,
>(
    simd: S,
    deg: usize,
    min_deg: usize,
    vars_ptr: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    tail_masks_ptr: *const [u64; 8],
    signs: [f64; 8],
    fired_bits: u32,
    s_pt: *mut f64,
    tanh_18: f64,
) {
    let lanes = S::f64s::LEN;
    let v_one = S::f64s::splat(simd, 1.0);
    let v_two = S::f64s::splat(simd, 2.0);
    let v_t18 = S::f64s::splat(simd, tanh_18);
    let v_lo = S::f64s::splat(simd, -RATIO_LIMIT);
    let v_hi = S::f64s::splat(simd, RATIO_LIMIT);

    let mut p = [v_one; V];
    for (u, slot) in p.iter_mut().enumerate() {
        *slot = simd.load_f64s(signs.as_ptr().add(u * lanes));
    }

    let load_tail_mask = |tm: *const u64, u: usize| -> <S::f64s as SimdBase<S>>::Mask {
        #[cfg(target_arch = "x86_64")]
        {
            let mask = std::slice::from_raw_parts(tm.add(u * lanes).cast::<i64>(), lanes);
            <S::f64s as SimdBase<S>>::Mask::from_vector(SimdBase::from_slice(simd, mask))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut bits = 0u64;
            for l in 0..lanes {
                if *tm.add(u * lanes + l) != 0 {
                    bits |= 1u64 << l;
                }
            }
            <S::f64s as SimdBase<S>>::Mask::from_bitmask(simd, bits)
        }
    };

    if IS_INIT && fired_bits != 0 {
        let lane_mask = (1u32 << lanes) - 1;
        let mut fm = [<S::f64s as SimdBase<S>>::Mask::splat(simd, false); V];
        let mut vec_fired = 0u32;
        for (u, slot) in fm.iter_mut().enumerate() {
            let bits = (fired_bits >> (u * lanes)) & lane_mask;
            if bits != 0 {
                vec_fired |= 1u32 << u;
                *slot = <S::f64s as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(bits));
            }
        }
        for k in 0..min_deg {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b0 = simd.load_f64s(zero_z0_ptr.add(uo));
                let b = if (vec_fired & (1u32 << u)) != 0 {
                    fm[u].select(v_one / b0, b0)
                } else {
                    b0
                };
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        for k in min_deg..deg {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            let tm = tail_masks_ptr.add(k - min_deg) as *const u64;
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b0 = simd.load_f64s(zero_z0_ptr.add(uo));
                let b = if (vec_fired & (1u32 << u)) != 0 {
                    fm[u].select(v_one / b0, b0)
                } else {
                    b0
                };
                let raw_t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let t = load_tail_mask(tm, u).select(raw_t, v_one);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
    } else {
        let z_src: *const f64 = if IS_INIT {
            zero_z0_ptr
        } else {
            z_ptr as *const f64
        };
        for k in 0..min_deg {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b = simd.load_f64s(z_src.add(uo));
                let t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
        for k in min_deg..deg {
            let off = k * W;
            let pto = k * (W * 2);
            let vp = vars_ptr.add(off);
            let tm = tail_masks_ptr.add(k - min_deg) as *const u64;
            for (u, pu) in p.iter_mut().enumerate() {
                let uo = off + u * lanes;
                let a = simd.gather_f64s(z_total_prev, vp.add(u * lanes));
                let b = simd.load_f64s(z_src.add(uo));
                let raw_t = simd.tanh_ab(u, a, b, v_one, v_two, v_t18);
                let t = load_tail_mask(tm, u).select(raw_t, v_one);
                let dst = s_pt.add(pto + u * (lanes * 2));
                simd.store_f64s(dst, *pu);
                simd.store_f64s(dst.add(lanes), t);
                *pu *= t;
            }
        }
    }

    let mut sf = [v_one; V];
    for k in (0..deg).rev() {
        let off = k * W;
        let pto = k * (W * 2);
        let vp = vars_ptr.add(off);
        for (u, sfu) in sf.iter_mut().enumerate() {
            let uo = off + u * lanes;
            let src = s_pt.add(pto + u * (lanes * 2));
            let pr = simd.load_f64s(src) * *sfu;
            *sfu *= simd.load_f64s(src.add(lanes));
            let zn = simd.update_zc2v_sq::<false>(if V == 1 { 1 } else { u }, pr, v_one, v_one, v_lo, v_hi);
            simd.store_f64s(z_ptr.add(uo), zn);
            simd.scatter_mul_f64s(z_total_cur, vp.add(u * lanes), zn);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_group_small_undamped_w4_x4<S: BSDSimd, const IS_INIT: bool>(
    simd: S,
    deg: usize,
    min_deg: usize,
    vars_ptr: *const u32,
    z_ptr: *mut f64,
    zero_z0_ptr: *const f64,
    z_total_prev: *const f64,
    z_total_cur: *mut f64,
    tail_masks_ptr: *const [u64; 8],
    signs: [f64; 8],
    fired_bits: u32,
    s_pt: *mut f64,
    tanh_18: f64,
) {
    let v_one = f64x4::splat(simd, 1.0);
    let v_two = f64x4::splat(simd, 2.0);
    let v_t18 = f64x4::splat(simd, tanh_18);
    let v_lo = f64x4::splat(simd, -RATIO_LIMIT);
    let v_hi = f64x4::splat(simd, RATIO_LIMIT);

    let load4 = |p: *const f64| f64x4::from_slice(simd, std::slice::from_raw_parts(p, 4));
    let store4 = |p: *mut f64, v: f64x4<S>| v.store_slice(std::slice::from_raw_parts_mut(p, 4));
    let mut p = load4(signs.as_ptr());
    let fm = <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, u64::from(fired_bits & 0xF));
    let z_src: *const f64 = if IS_INIT {
        zero_z0_ptr
    } else {
        z_ptr as *const f64
    };
    for k in 0..deg {
        let off = k * 4;
        let pto = k * 8;
        let vp = vars_ptr.add(off);
        let a = f64x4::simd_from(
            simd,
            [
                *z_total_prev.add(*vp as usize),
                *z_total_prev.add(*vp.add(1) as usize),
                *z_total_prev.add(*vp.add(2) as usize),
                *z_total_prev.add(*vp.add(3) as usize),
            ],
        );
        let b = if IS_INIT && fired_bits != 0 {
            let b0 = load4(zero_z0_ptr.add(off));
            fm.select(v_one / b0, b0)
        } else {
            load4(z_src.add(off))
        };
        let mn = a.min(b);
        let q = mn / (a + b);
        let raw_t = ((-v_two).mul_add(q, v_one)).min(v_t18).copysign(b - a);
        let t = if k >= min_deg {
            let tm = tail_masks_ptr.add(k - min_deg) as *const u64;
            let mut bits = 0u64;
            for l in 0..4 {
                if *tm.add(l) != 0 {
                    bits |= 1u64 << l;
                }
            }
            <f64x4<S> as SimdBase<S>>::Mask::from_bitmask(simd, bits).select(raw_t, v_one)
        } else {
            raw_t
        };
        store4(s_pt.add(pto), p);
        store4(s_pt.add(pto + 4), t);
        p *= t;
    }
    let mut sf = v_one;
    for k in (0..deg).rev() {
        let off = k * 4;
        let pto = k * 8;
        let vp = vars_ptr.add(off);
        let pr = load4(s_pt.add(pto)) * sf;
        sf *= load4(s_pt.add(pto + 4));
        let pc = pr.max(v_lo).min(v_hi);
        let zn = (v_one - pc) / (v_one + pc);
        store4(z_ptr.add(off), zn);
        let s = zn.as_slice();
        for (i, &val) in s.iter().enumerate() {
            *z_total_cur.add(*vp.add(i) as usize) *= val;
        }
    }
}

#[inline(always)]
unsafe fn exec_undamped_slices<S: BSDSimd, const IS_INIT: bool>(
    simd: S,
    ctx: &DenseIterCtx<'_>,
    s_pt: *mut f64,
) {
    for g in ctx.dense_groups12 {
        #[cfg(target_arch = "x86_64")]
        let (signs, fired_bits) = (group_signs(g.fired_bits), g.fired_bits);
        #[cfg(not(target_arch = "x86_64"))]
        let (signs, fired_bits) = {
            let mut signs = [1.0_f64; 12];
            let mut fired_bits = 0u32;
            for lane in 0..12 {
                let c = g.checks[lane] as usize;
                if *ctx.syndrome.get_unchecked(c) != 0 {
                    signs[lane] = -1.0;
                    fired_bits |= 1u32 << lane;
                }
            }
            (signs, fired_bits)
        };
        let vp = ctx.vars_base.add(g.edge_start - ctx.var_off);
        let zp = ctx.z_base.add(g.edge_start);
        let z0p = ctx.zero_z0_base.add(g.edge_start);
        match S::f64s::LEN {
            2 => run_group_w12_undamped_native::<S, 6, IS_INIT>(
                simd, g.deg, vp, zp, z0p, ctx.z_prev_ptr, ctx.z_cur_ptr, signs, fired_bits, s_pt, ctx.tanh_18,
            ),
            4 => run_group_w12_undamped_native::<S, 3, IS_INIT>(
                simd, g.deg, vp, zp, z0p, ctx.z_prev_ptr, ctx.z_cur_ptr, signs, fired_bits, s_pt, ctx.tanh_18,
            ),
            _ => run_group_w12_undamped_x4::<S, IS_INIT>(
                simd, g.deg, vp, zp, z0p, ctx.z_prev_ptr, ctx.z_cur_ptr, signs, fired_bits, s_pt, ctx.tanh_18,
            ),
        }
    }
    for g in ctx.dense_groups_small {
        #[cfg(target_arch = "x86_64")]
        let (signs, fired_bits) = (group_signs(g.fired_bits), g.fired_bits);
        #[cfg(not(target_arch = "x86_64"))]
        let (signs, fired_bits) = {
            let w = if g.is_w4 { 4 } else { 8 };
            let mut signs = [1.0_f64; 8];
            let mut fired_bits = 0u32;
            for lane in 0..w {
                let c = g.checks[lane] as usize;
                if c < ctx.n_x && *ctx.syndrome.get_unchecked(c) != 0 {
                    signs[lane] = -1.0;
                    fired_bits |= 1u32 << lane;
                }
            }
            (signs, fired_bits)
        };
        let vp = ctx.vars_base.add(g.edge_start - ctx.var_off);
        let zp = ctx.z_base.add(g.edge_start);
        let z0p = ctx.zero_z0_base.add(g.edge_start);
        let tm = ctx.tail_base.add(g.tail_mask_offset);
        match (g.is_w4, S::f64s::LEN) {
            (true, 2) => run_group_small_undamped_native::<S, 2, 4, IS_INIT>(
                simd, g.max_deg, g.min_deg, vp, zp, z0p, ctx.z_prev_ptr, ctx.z_cur_ptr, tm, signs, fired_bits, s_pt, ctx.tanh_18,
            ),
            (true, 4) => run_group_small_undamped_native::<S, 1, 4, IS_INIT>(
                simd, g.max_deg, g.min_deg, vp, zp, z0p, ctx.z_prev_ptr, ctx.z_cur_ptr, tm, signs, fired_bits, s_pt, ctx.tanh_18,
            ),
            (true, _) => run_group_small_undamped_w4_x4::<S, IS_INIT>(
                simd, g.max_deg, g.min_deg, vp, zp, z0p, ctx.z_prev_ptr, ctx.z_cur_ptr, tm, signs, fired_bits, s_pt, ctx.tanh_18,
            ),
            (false, 2) => run_group_small_undamped_native::<S, 4, 8, IS_INIT>(
                simd, g.max_deg, g.min_deg, vp, zp, z0p, ctx.z_prev_ptr, ctx.z_cur_ptr, tm, signs, fired_bits, s_pt, ctx.tanh_18,
            ),
            (false, 4) => run_group_small_undamped_native::<S, 2, 8, IS_INIT>(
                simd, g.max_deg, g.min_deg, vp, zp, z0p, ctx.z_prev_ptr, ctx.z_cur_ptr, tm, signs, fired_bits, s_pt, ctx.tanh_18,
            ),
            (false, _) => run_group_small_undamped_native::<S, 1, 8, IS_INIT>(
                simd, g.max_deg, g.min_deg, vp, zp, z0p, ctx.z_prev_ptr, ctx.z_cur_ptr, tm, signs, fired_bits, s_pt, ctx.tanh_18,
            ),
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn run_dense_iter_undamped_stack<S: BSDSimd, const IS_INIT: bool>(
    simd: S,
    ctx: &DenseIterCtx<'_>,
) {
    let mut stack_pt = MaybeUninit::<AlignedScratch<{ MAX_STACK_DEG * 32 }>>::uninit();
    let s_pt = stack_pt.as_mut_ptr() as *mut f64;
    exec_undamped_slices::<S, IS_INIT>(simd, ctx, s_pt);
}

#[inline(always)]
pub(crate) unsafe fn run_dense_iter_undamped_heap<S: BSDSimd, const IS_INIT: bool>(
    simd: S,
    ctx: &DenseIterCtx<'_>,
    s_pt: *mut f64,
) {
    exec_undamped_slices::<S, IS_INIT>(simd, ctx, s_pt);
}

// ============================================================================
// Portable Chebyshev-economized SIMD pow(x, beta) & dense cavity readout
// ============================================================================

/// Chebyshev-economized degree-11 `log2` + degree-9 `exp2` native-width SIMD `exp(beta * ln(x))`.
/// Uses pure IEEE-754 integer+FP bit magic (`max_rel_err <= 2.4e-14`, zero `i64 <-> f64` conversions).
#[inline(always)]
fn pow_remez<S: BSDSimd, const USE_NR_DIV: bool>(
    simd: S,
    x: S::f64s,
    v_beta: S::f64s,
) -> S::f64s {
    const L0: f64 = 2.885_390_081_777_855;
    const L1: f64 = 0.961_796_694_110_022_3;
    const L2: f64 = 0.577_077_942_972_984_5;
    const L3: f64 = 0.412_209_203_627_190_55;
    const L4: f64 = 0.319_907_486_045_644_5;
    const L5: f64 = 0.282_875_895_808_287_1;

    const E0: f64 = 1.000_000_000_000_013_5;
    const E1: f64 = 0.693_147_180_559_947;
    const E2: f64 = 0.240_226_506_956_405_77;
    const E3: f64 = 0.055_504_108_664_620_196;
    const E4: f64 = 0.009_618_129_193_851_792;
    const E5: f64 = 0.001_333_355_820_429_799;
    const E6: f64 = 0.000_154_034_338_136_572_48;
    const E7: f64 = 1.525_267_137_268_466_9e-5;
    const E8: f64 = 1.325_963_196_044_557_3e-6;
    const E9: f64 = 1.020_614_565_107_620_7e-7;

    type Bits<S> = <<S as Simd>::f64s as SimdFloat<S>>::Bits;
    let bits = x.to_bits();
    let offset = Bits::<S>::splat(simd, 0x3fe6_a09e_667f_3bcd); // sqrt(0.5)
    let add_const = Bits::<S>::splat(simd, 0x0009_5f61_9980_c433); // 0x3ff0... - offset
    let mant_mask = Bits::<S>::splat(simd, 0x000f_ffff_ffff_ffff);
    let magic_2p52 = Bits::<S>::splat(simd, 0x4330_0000_0000_0000);
    let adj = bits + add_const;
    let e_u64 = adj >> 52;
    let e_f64 = S::f64s::from_bits(e_u64 | magic_2p52) - S::f64s::splat(simd, 4503599627371519.0);
    let m = S::f64s::from_bits((adj & mant_mask) + offset);

    let v1 = S::f64s::splat(simd, 1.0);
    let u = if USE_NR_DIV {
        simd.div_pow_u(m - v1, m + v1, v1)
    } else {
        (m - v1) / (m + v1)
    };
    let u2 = u * u;
    let u4 = u2 * u2;

    let mut pe = u4.mul_add(S::f64s::splat(simd, L4), S::f64s::splat(simd, L2));
    let mut po = u4.mul_add(S::f64s::splat(simd, L5), S::f64s::splat(simd, L3));
    pe = u4.mul_add(pe, S::f64s::splat(simd, L0));
    po = u4.mul_add(po, S::f64s::splat(simd, L1));
    let log2_x = u.mul_add(u2.mul_add(po, pe), e_f64);

    let y = v_beta * log2_x;
    let magic_rnd = S::f64s::splat(simd, 6755399441055744.0); // 1.5 * 2^52
    let t = y + magic_rnd;
    let n_f = t - magic_rnd;
    let f = y - n_f;
    let f2 = f * f;

    let mut ee = f2.mul_add(S::f64s::splat(simd, E8), S::f64s::splat(simd, E6));
    let mut eo = f2.mul_add(S::f64s::splat(simd, E9), S::f64s::splat(simd, E7));
    ee = f2.mul_add(ee, S::f64s::splat(simd, E4));
    eo = f2.mul_add(eo, S::f64s::splat(simd, E5));
    ee = f2.mul_add(ee, S::f64s::splat(simd, E2));
    eo = f2.mul_add(eo, S::f64s::splat(simd, E3));
    ee = f2.mul_add(ee, S::f64s::splat(simd, E0));
    eo = f2.mul_add(eo, S::f64s::splat(simd, E1));
    let exp2_f = f.mul_add(eo, ee);

    let scale = S::f64s::from_bits((t.to_bits() + Bits::<S>::splat(simd, 1023)) << 52);
    exp2_f * scale
}

#[inline(always)]
unsafe fn readout_dense_beta1_spec<S: BSDSimd, const Z_IS_SQ: bool, const USE_PULL: bool>(
    simd: S,
    ctx: &mut ReadoutBeta1Ctx<'_>,
) -> usize {
    let lanes = S::f64s::LEN;
    let n_fp = ctx.n_fp;
    let e_neg12 = ctx.e_neg12;
    let e_pos12 = ctx.e_pos12;
    let mut d_len = 0usize;
    let e_neg24 = e_neg12 * e_neg12;
    let e_pos24 = e_pos12 * e_pos12;
    let v_lo = S::f64s::splat(simd, e_neg12);
    let v_hi = S::f64s::splat(simd, e_pos12);
    let v_lo_sq = S::f64s::splat(simd, e_neg24);
    let v_hi_sq = S::f64s::splat(simd, e_pos24);
    let zt_ptr = ctx.z_total_prev.as_ptr();
    let zwi_ptr = ctx.z_w_inv.as_ptr();
    let cav_ptr = ctx.cav_r.as_mut_ptr();
    let rlo_ptr = ctx.r_zero_lo.as_ptr();
    let rhi_ptr = ctx.r_zero_hi.as_ptr();
    let dfp_ptr = ctx.dirty_fp.as_mut_ptr();
    let dlist_ptr = ctx.dirty_fp_list.as_mut_ptr();

    let mut v = 0;
    while v + lanes <= n_fp {
        let r = if Z_IS_SQ {
            simd.load_f64s(zt_ptr.add(v))
                .max(v_lo_sq)
                .min(v_hi_sq)
                .sqrt()
        } else {
            (simd.load_f64s(zt_ptr.add(v)) * simd.load_f64s(zwi_ptr.add(v)))
                .max(v_lo)
                .min(v_hi)
        };
        simd.store_f64s(cav_ptr.add(v), r);

        let d =
            r.simd_lt(simd.load_f64s(rlo_ptr.add(v))) | r.simd_gt(simd.load_f64s(rhi_ptr.add(v)));
        let mut mask = d.to_bitmask();
        if USE_PULL {
            simd.store_dirty_bytes(dfp_ptr.add(v), mask);
        } else {
            while mask != 0 {
                let tz = mask.trailing_zeros();
                *dlist_ptr.add(d_len) = (v as u32) + tz;
                d_len += 1;
                mask &= mask - 1;
            }
        }
        v += lanes;
    }
    while v < n_fp {
        let r = if Z_IS_SQ {
            (*zt_ptr.add(v)).clamp(e_neg24, e_pos24).sqrt()
        } else {
            (*zt_ptr.add(v) * *zwi_ptr.add(v)).clamp(e_neg12, e_pos12)
        };
        *cav_ptr.add(v) = r;
        let is_d = r < *rlo_ptr.add(v) || r > *rhi_ptr.add(v);
        if USE_PULL {
            *dfp_ptr.add(v) = if is_d { 0xFF } else { 0 };
        } else if is_d {
            *dlist_ptr.add(d_len) = v as u32;
            d_len += 1;
        }
        v += 1;
    }
    d_len
}

#[inline(always)]
pub(crate) unsafe fn readout_dense_beta1<S: BSDSimd>(
    simd: S,
    ctx: &mut ReadoutBeta1Ctx<'_>,
) -> usize {
    match (ctx.z_total_is_sq, ctx.use_pull) {
        (true, true) => readout_dense_beta1_spec::<S, true, true>(simd, ctx),
        (true, false) => readout_dense_beta1_spec::<S, true, false>(simd, ctx),
        (false, true) => readout_dense_beta1_spec::<S, false, true>(simd, ctx),
        (false, false) => readout_dense_beta1_spec::<S, false, false>(simd, ctx),
    }
}

#[inline(always)]
fn readout_pow<S: BSDSimd, const USE_TABLE: bool, const NR: bool>(
    simd: S,
    x: S::f64s,
    v_beta: S::f64s,
    _ctx: &ReadoutBetaGeneralCtx<'_>,
) -> S::f64s {
    #[cfg(target_arch = "x86_64")]
    if USE_TABLE {
        let table = _ctx.pow_table.unwrap();
        type Bits<S> = <<S as Simd>::f64s as SimdFloat<S>>::Bits;
        let buckets = x.to_bits() >> 48;
        let center = S::f64s::from_bits((buckets << 48) | Bits::<S>::splat(simd, 1 << 47));
        let r = (x - center) / center;
        let i = buckets.as_slice();
        let scales = std::array::from_fn::<_, 4, _>(|lane| table.scales[(i[lane] & 2047) as usize]);
        // |r| <= 1/33. The degree-nine binomial remainder is below 2e-17.
        let mut p = S::f64s::splat(simd, table.coeff[9]);
        for &c in table.coeff[..9].iter().rev() {
            p = p.mul_add(r, S::f64s::splat(simd, c));
        }
        let mut result = p * S::f64s::from_slice(simd, &scales);
        // At large output magnitudes a few ulps can exceed the absolute tolerance.
        let exact = x.simd_gt(S::f64s::splat(simd, table.scalar_threshold))
            & x.simd_lt(S::f64s::splat(simd, _ctx.raw_max));
        let mut mask = exact.to_bitmask();
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            result.as_mut_slice()[i] = (_ctx.beta * x.as_slice()[i].ln()).exp();
            mask &= mask - 1;
        }
        return result;
    }
    pow_remez::<S, NR>(simd, x, v_beta)
}

#[inline(always)]
unsafe fn readout_dense_beta_general_spec<
    S: BSDSimd,
    const Z_IS_RAW: bool,
    const USE_PULL: bool,
    const USE_TABLE: bool,
>(
    simd: S,
    ctx: &mut ReadoutBetaGeneralCtx<'_>,
) -> usize {
    let lanes = S::f64s::LEN;
    let n_fp = ctx.n_fp;
    let beta = ctx.beta;
    let raw_min = ctx.raw_min;
    let raw_max = ctx.raw_max;
    let e_neg12 = ctx.e_neg12;
    let e_pos12 = ctx.e_pos12;
    let mut d_len = 0usize;
    let v_rmin = S::f64s::splat(simd, raw_min);
    let v_rmax = S::f64s::splat(simd, raw_max);
    let v_eneg = S::f64s::splat(simd, e_neg12);
    let v_epos = S::f64s::splat(simd, e_pos12);
    let v_beta = S::f64s::splat(simd, beta);
    let zt_ptr = ctx.z_total_prev.as_ptr();
    let zwi_ptr = ctx.z_w_inv.as_ptr();
    let cav_ptr = ctx.cav_r.as_mut_ptr();
    let rlo_ptr = ctx.raw_zero_lo.as_ptr();
    let rhi_ptr = ctx.raw_zero_hi.as_ptr();
    let dfp_ptr = ctx.dirty_fp.as_mut_ptr();
    let dlist_ptr = ctx.dirty_fp_list.as_mut_ptr();

    // 2x unrolled, 100% branchless in-place pow_remez with 1:1 divider/FMA-NR co-scheduling.
    let mut v = 0;
    while v + lanes * 2 <= n_fp {
        let raw0 = if Z_IS_RAW {
            simd.load_f64s(zt_ptr.add(v))
        } else {
            simd.load_f64s(zt_ptr.add(v)) * simd.load_f64s(zwi_ptr.add(v))
        };
        let raw1 = if Z_IS_RAW {
            simd.load_f64s(zt_ptr.add(v + lanes))
        } else {
            simd.load_f64s(zt_ptr.add(v + lanes)) * simd.load_f64s(zwi_ptr.add(v + lanes))
        };
        let d0 = raw0.simd_lt(simd.load_f64s(rlo_ptr.add(v)))
            | raw0.simd_gt(simd.load_f64s(rhi_ptr.add(v)));
        let d1 = raw1.simd_lt(simd.load_f64s(rlo_ptr.add(v + lanes)))
            | raw1.simd_gt(simd.load_f64s(rhi_ptr.add(v + lanes)));
        let mut dm0 = d0.to_bitmask();
        let mut dm1 = d1.to_bitmask();
        if USE_PULL {
            simd.store_dirty_bytes(dfp_ptr.add(v), dm0);
            simd.store_dirty_bytes(dfp_ptr.add(v + lanes), dm1);
        } else {
            while dm0 != 0 {
                let tz = dm0.trailing_zeros();
                *dlist_ptr.add(d_len) = (v as u32) + tz;
                d_len += 1;
                dm0 &= dm0 - 1;
            }
            while dm1 != 0 {
                let tz = dm1.trailing_zeros();
                *dlist_ptr.add(d_len) = ((v + lanes) as u32) + tz;
                d_len += 1;
                dm1 &= dm1 - 1;
            }
        }

        let lo0 = raw0.simd_le(v_rmin);
        let hi0 = raw0.simd_ge(v_rmax);
        let lo1 = raw1.simd_le(v_rmin);
        let hi1 = raw1.simd_ge(v_rmax);
        let c0 = raw0.max(v_rmin).min(v_rmax);
        let c1 = raw1.max(v_rmin).min(v_rmax);
        let p0 = readout_pow::<S, USE_TABLE, false>(simd, c0, v_beta, ctx);
        let p1 = readout_pow::<S, USE_TABLE, true>(simd, c1, v_beta, ctx);
        simd.store_f64s(cav_ptr.add(v), hi0.select(v_epos, lo0.select(v_eneg, p0)));
        simd.store_f64s(
            cav_ptr.add(v + lanes),
            hi1.select(v_epos, lo1.select(v_eneg, p1)),
        );
        v += lanes * 2;
    }
    while v + lanes <= n_fp {
        let raw = if Z_IS_RAW {
            simd.load_f64s(zt_ptr.add(v))
        } else {
            simd.load_f64s(zt_ptr.add(v)) * simd.load_f64s(zwi_ptr.add(v))
        };
        let d = raw.simd_lt(simd.load_f64s(rlo_ptr.add(v)))
            | raw.simd_gt(simd.load_f64s(rhi_ptr.add(v)));
        let mut d_mask = d.to_bitmask();
        if USE_PULL {
            simd.store_dirty_bytes(dfp_ptr.add(v), d_mask);
        } else {
            while d_mask != 0 {
                let tz = d_mask.trailing_zeros();
                *dlist_ptr.add(d_len) = (v as u32) + tz;
                d_len += 1;
                d_mask &= d_mask - 1;
            }
        }
        let lo_sat = raw.simd_le(v_rmin);
        let hi_sat = raw.simd_ge(v_rmax);
        let clamped = raw.max(v_rmin).min(v_rmax);
        let p_val = readout_pow::<S, USE_TABLE, false>(simd, clamped, v_beta, ctx);
        simd.store_f64s(
            cav_ptr.add(v),
            hi_sat.select(v_epos, lo_sat.select(v_eneg, p_val)),
        );
        v += lanes;
    }
    while v < n_fp {
        let raw_r = if Z_IS_RAW {
            *zt_ptr.add(v)
        } else {
            *zt_ptr.add(v) * *zwi_ptr.add(v)
        };
        let is_d = raw_r < *rlo_ptr.add(v) || raw_r > *rhi_ptr.add(v);
        if USE_PULL {
            *dfp_ptr.add(v) = if is_d { 0xFF } else { 0 };
        } else if is_d {
            *dlist_ptr.add(d_len) = v as u32;
            d_len += 1;
        }
        *cav_ptr.add(v) = if raw_r <= raw_min {
            e_neg12
        } else if raw_r >= raw_max {
            e_pos12
        } else {
            (beta * raw_r.ln()).exp()
        };
        v += 1;
    }
    d_len
}

#[inline(always)]
pub(crate) unsafe fn readout_dense_beta_general<S: BSDSimd>(
    simd: S,
    ctx: &mut ReadoutBetaGeneralCtx<'_>,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if S::f64s::LEN == 4 && ctx.z_total_is_raw && ctx.use_pull && ctx.pow_table.is_some() {
        return readout_dense_beta_general_spec::<S, true, true, true>(simd, ctx);
    }
    match (ctx.z_total_is_raw, ctx.use_pull) {
        (true, true) => readout_dense_beta_general_spec::<S, true, true, false>(simd, ctx),
        (true, false) => readout_dense_beta_general_spec::<S, true, false, false>(simd, ctx),
        (false, true) => readout_dense_beta_general_spec::<S, false, true, false>(simd, ctx),
        (false, false) => readout_dense_beta_general_spec::<S, false, false, false>(simd, ctx),
    }
}

// ============================================================================
// Walsh-Hadamard (S, D) bridge evaluation & time-vectorized Z-chain export
// ============================================================================

#[inline(always)]
pub(crate) unsafe fn pull_dirty_z_packed<S: BSDSimd>(
    _simd: S,
    n_z_cols: usize,
    bridge_ptr_u32: &[u32],
    bridge_packed: &[u32],
    dirty_fp: &[u8],
    dirty_z: &mut Vec<u32>,
) {
    dirty_z.clear();
    dirty_z.reserve(n_z_cols + 4);
    let bp = bridge_ptr_u32.as_ptr();
    let pk = bridge_packed.as_ptr();
    let dfp = dirty_fp.as_ptr();
    let dz = dirty_z.as_mut_ptr();
    let mut len = 0usize;
    let mut j = *bp as usize;
    for u in 0..n_z_cols {
        let e = *bp.add(u + 1) as usize;
        let mut any = 0u8;
        while j + 4 <= e {
            let a0 = *dfp.add((*pk.add(j) & 0xFFFF) as usize);
            let a1 = *dfp.add((*pk.add(j + 1) & 0xFFFF) as usize);
            let a2 = *dfp.add((*pk.add(j + 2) & 0xFFFF) as usize);
            let a3 = *dfp.add((*pk.add(j + 3) & 0xFFFF) as usize);
            any |= (a0 | a1) | (a2 | a3);
            j += 4;
        }
        while j < e {
            any |= *dfp.add((*pk.add(j) & 0xFFFF) as usize);
            j += 1;
        }
        *dz.add(len) = u as u32;
        len += usize::from(any != 0);
    }
    dirty_z.set_len(len);
}

#[inline(always)]
unsafe fn eval_one_col_sd_fast<S: BSDSimd>(
    simd: S,
    mut j: usize,
    e: usize,
    pb: *const [f64; 2],
    pk: *const u32,
    lt: *const SdCoeffs,
    cav: *const f64,
) -> f64x2<S> {
    let mut sd = simd.load_f64x2(pb as *const f64);
    while j + 4 <= e {
        let p0 = *pk.add(j);
        let p1 = *pk.add(j + 1);
        let p2 = *pk.add(j + 2);
        let p3 = *pk.add(j + 3);
        let r0 = f64x2::splat(simd, *cav.add((p0 & 0xFFFF) as usize));
        let r1 = f64x2::splat(simd, *cav.add((p1 & 0xFFFF) as usize));
        let r2 = f64x2::splat(simd, *cav.add((p2 & 0xFFFF) as usize));
        let r3 = f64x2::splat(simd, *cav.add((p3 & 0xFFFF) as usize));
        let c0 = lt.add((p0 >> 16) as usize);
        let c1 = lt.add((p1 >> 16) as usize);
        let c2 = lt.add((p2 >> 16) as usize);
        let c3 = lt.add((p3 >> 16) as usize);
        let b0 = simd
            .load_f64x2((*c0).sd1.as_ptr())
            .mul_add(r0, simd.load_f64x2((*c0).sd0.as_ptr()));
        let b1 = simd
            .load_f64x2((*c1).sd1.as_ptr())
            .mul_add(r1, simd.load_f64x2((*c1).sd0.as_ptr()));
        let b2 = simd
            .load_f64x2((*c2).sd1.as_ptr())
            .mul_add(r2, simd.load_f64x2((*c2).sd0.as_ptr()));
        let b3 = simd
            .load_f64x2((*c3).sd1.as_ptr())
            .mul_add(r3, simd.load_f64x2((*c3).sd0.as_ptr()));
        sd *= (b0 * b1) * (b2 * b3);
        j += 4;
    }
    while j + 2 <= e {
        let p0 = *pk.add(j);
        let p1 = *pk.add(j + 1);
        let r0 = f64x2::splat(simd, *cav.add((p0 & 0xFFFF) as usize));
        let r1 = f64x2::splat(simd, *cav.add((p1 & 0xFFFF) as usize));
        let c0 = lt.add((p0 >> 16) as usize);
        let c1 = lt.add((p1 >> 16) as usize);
        let b0 = simd
            .load_f64x2((*c0).sd1.as_ptr())
            .mul_add(r0, simd.load_f64x2((*c0).sd0.as_ptr()));
        let b1 = simd
            .load_f64x2((*c1).sd1.as_ptr())
            .mul_add(r1, simd.load_f64x2((*c1).sd0.as_ptr()));
        sd *= b0 * b1;
        j += 2;
    }
    if j < e {
        let p0 = *pk.add(j);
        let r0 = f64x2::splat(simd, *cav.add((p0 & 0xFFFF) as usize));
        let c0 = lt.add((p0 >> 16) as usize);
        let b0 = simd
            .load_f64x2((*c0).sd1.as_ptr())
            .mul_add(r0, simd.load_f64x2((*c0).sd0.as_ptr()));
        sd *= b0;
    }
    sd
}

#[inline(always)]
unsafe fn eval_one_col_sd_chunked<S: BSDSimd>(
    simd: S,
    mut j: usize,
    e: usize,
    pb: *const [f64; 2],
    pk: *const u32,
    lt: *const SdCoeffs,
    cav: *const f64,
) -> f64x2<S> {
    let mut sd = simd.load_f64x2(pb as *const f64);
    while j < e {
        let chunk_end = (j + 32).min(e);
        while j < chunk_end {
            let p0 = *pk.add(j);
            let r0 = f64x2::splat(simd, *cav.add((p0 & 0xFFFF) as usize));
            let c0 = lt.add((p0 >> 16) as usize);
            let b0 = simd
                .load_f64x2((*c0).sd1.as_ptr())
                .mul_add(r0, simd.load_f64x2((*c0).sd0.as_ptr()));
            sd *= b0;
            j += 1;
        }
        if chunk_end < e {
            let s = f64x2::splat(simd, sd[0]);
            sd /= s;
        }
    }
    sd
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn finalize_4_sd<S: BSDSimd>(
    simd: S,
    sd0: f64x2<S>,
    sd1: f64x2<S>,
    sd2: f64x2<S>,
    sd3: f64x2<S>,
    v_half: f64x4<S>,
    v_zero: f64x4<S>,
    v_one: f64x4<S>,
) -> f64x4<S> {
    let s01 = simd.unzip_low_f64x2(sd0, sd1);
    let d01 = simd.unzip_high_f64x2(sd0, sd1);
    let s23 = simd.unzip_low_f64x2(sd2, sd3);
    let d23 = simd.unzip_high_f64x2(sd2, sd3);
    let s = s01.combine(s23);
    let d = d01.combine(d23);
    (v_half * ((s - d) / s)).max(v_zero).min(v_one)
}

#[inline(always)]
pub(crate) unsafe fn finish_bridges_sd_packed<S: BSDSimd>(
    simd: S,
    ctx: &mut BridgeExportCtx<'_>,
) {
    let dirty_z = ctx.dirty_z;
    let n = dirty_z.len();
    ctx.dirty_p.reserve(n);
    let out_ptr = ctx.dirty_p.as_mut_ptr();
    let pb = ctx.p_base_sd.as_ptr();
    let bp = ctx.bridge_ptr_u32.as_ptr();
    let pk = ctx.bridge_packed.as_ptr();
    let lt = ctx.bridge_lut.as_ptr();
    let cav = ctx.cav_r.as_ptr();
    let safe_no_norm = ctx.safe_no_norm;
    let v_half4 = f64x4::splat(simd, 0.5);
    let v_zero4 = f64x4::splat(simd, 0.0);
    let v_one4 = f64x4::splat(simd, 1.0);
    let v_half2 = f64x2::splat(simd, 0.5);
    let v_zero2 = f64x2::splat(simd, 0.0);
    let v_one2 = f64x2::splat(simd, 1.0);

    let mut i = 0;
    if safe_no_norm {
        if S::f64s::LEN >= 4 {
            while i + 4 <= n {
                let u0 = *dirty_z.get_unchecked(i) as usize;
                let u1 = *dirty_z.get_unchecked(i + 1) as usize;
                let u2 = *dirty_z.get_unchecked(i + 2) as usize;
                let u3 = *dirty_z.get_unchecked(i + 3) as usize;
                let sd0 = eval_one_col_sd_fast(
                    simd,
                    *bp.add(u0) as usize,
                    *bp.add(u0 + 1) as usize,
                    pb.add(u0),
                    pk,
                    lt,
                    cav,
                );
                let sd1 = eval_one_col_sd_fast(
                    simd,
                    *bp.add(u1) as usize,
                    *bp.add(u1 + 1) as usize,
                    pb.add(u1),
                    pk,
                    lt,
                    cav,
                );
                let sd2 = eval_one_col_sd_fast(
                    simd,
                    *bp.add(u2) as usize,
                    *bp.add(u2 + 1) as usize,
                    pb.add(u2),
                    pk,
                    lt,
                    cav,
                );
                let sd3 = eval_one_col_sd_fast(
                    simd,
                    *bp.add(u3) as usize,
                    *bp.add(u3 + 1) as usize,
                    pb.add(u3),
                    pk,
                    lt,
                    cav,
                );
                finalize_4_sd(simd, sd0, sd1, sd2, sd3, v_half4, v_zero4, v_one4)
                    .store_slice(std::slice::from_raw_parts_mut(out_ptr.add(i), 4));
                i += 4;
            }
        }
        while i + 2 <= n {
            let u0 = *dirty_z.get_unchecked(i) as usize;
            let u1 = *dirty_z.get_unchecked(i + 1) as usize;
            let sd0 = eval_one_col_sd_fast(
                simd,
                *bp.add(u0) as usize,
                *bp.add(u0 + 1) as usize,
                pb.add(u0),
                pk,
                lt,
                cav,
            );
            let sd1 = eval_one_col_sd_fast(
                simd,
                *bp.add(u1) as usize,
                *bp.add(u1 + 1) as usize,
                pb.add(u1),
                pk,
                lt,
                cav,
            );
            let s = simd.unzip_low_f64x2(sd0, sd1);
            let d = simd.unzip_high_f64x2(sd0, sd1);
            let pr = (v_half2 * ((s - d) / s)).max(v_zero2).min(v_one2);
            simd.store_f64x2(out_ptr.add(i), pr);
            i += 2;
        }
        if i < n {
            let u0 = *dirty_z.get_unchecked(i) as usize;
            let sd0 = eval_one_col_sd_fast(
                simd,
                *bp.add(u0) as usize,
                *bp.add(u0 + 1) as usize,
                pb.add(u0),
                pk,
                lt,
                cav,
            );
            *out_ptr.add(i) = (0.5 * (sd0[0] - sd0[1]) / sd0[0]).clamp(0.0, 1.0);
        }
    } else {
        while i + 2 <= n {
            let u0 = *dirty_z.get_unchecked(i) as usize;
            let u1 = *dirty_z.get_unchecked(i + 1) as usize;
            let sd0 = eval_one_col_sd_chunked(
                simd,
                *bp.add(u0) as usize,
                *bp.add(u0 + 1) as usize,
                pb.add(u0),
                pk,
                lt,
                cav,
            );
            let sd1 = eval_one_col_sd_chunked(
                simd,
                *bp.add(u1) as usize,
                *bp.add(u1 + 1) as usize,
                pb.add(u1),
                pk,
                lt,
                cav,
            );
            let s = simd.unzip_low_f64x2(sd0, sd1);
            let d = simd.unzip_high_f64x2(sd0, sd1);
            let pr = (v_half2 * ((s - d) / s)).max(v_zero2).min(v_one2);
            simd.store_f64x2(out_ptr.add(i), pr);
            i += 2;
        }
        if i < n {
            let u0 = *dirty_z.get_unchecked(i) as usize;
            let sd0 = eval_one_col_sd_chunked(
                simd,
                *bp.add(u0) as usize,
                *bp.add(u0 + 1) as usize,
                pb.add(u0),
                pk,
                lt,
                cav,
            );
            *out_ptr.add(i) = (0.5 * (sd0[0] - sd0[1]) / sd0[0]).clamp(0.0, 1.0);
        }
    }
    ctx.dirty_p.set_len(n);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_zc_compact_native<
    S: BSDSimd,
    const V: usize,
    const W: usize,
    const VALID: usize,
>(
    simd: S,
    chains: &[ZChainCompact<W>],
    fp_base: &[u16],
    cids: &[u16],
    lut: &[SdScalar],
    dfp: &[u8],
    cav_r: &[f64],
    dzb: &mut [u64],
    p_tmp: &mut [f64],
) {
    let lanes = S::f64s::LEN;
    let v_one = S::f64s::splat(simd, 1.0);
    let v_half = S::f64s::splat(simd, 0.5);
    let v_zero = S::f64s::splat(simd, 0.0);
    let df = dfp.as_ptr();
    let cav = cav_r.as_ptr();
    let fb = fp_base.as_ptr();
    let cp = cids.as_ptr();
    let lt = lut.as_ptr();
    let dzbp = dzb.as_mut_ptr();
    let pt = p_tmp.as_mut_ptr();
    let valid_mask: u32 = (1u32 << VALID) - 1;

    for ch in chains {
        let es = ch.edge_start as usize;
        let deg = ch.deg as usize;
        let mut d_mask = simd.zchain_dirty_mask(df, fb, es, deg, W, valid_mask);
        if d_mask == 0 {
            continue;
        }

        let mut s = [v_one; V];
        let mut d = [S::f64s::splat(simd, ch.p_base_d); V];
        // Peel k = 0
        {
            let f0 = *fb.add(es) as usize;
            let c = &*lt.add(*cp.add(es) as usize);
            let vs1 = S::f64s::splat(simd, c.s1);
            let vs0 = S::f64s::splat(simd, c.s0);
            let vd1 = S::f64s::splat(simd, c.d1);
            let vd0 = S::f64s::splat(simd, c.d0);
            let rp = cav.add(f0);
            for u in 0..V {
                let r = simd.load_f64s(rp.add(u * lanes));
                s[u] = vs1.mul_add(r, vs0);
                d[u] *= vd1.mul_add(r, vd0);
            }
        }
        for k in 1..deg {
            let f0 = *fb.add(es + k) as usize;
            let c = &*lt.add(*cp.add(es + k) as usize);
            let vs1 = S::f64s::splat(simd, c.s1);
            let vs0 = S::f64s::splat(simd, c.s0);
            let vd1 = S::f64s::splat(simd, c.d1);
            let vd0 = S::f64s::splat(simd, c.d0);
            let rp = cav.add(f0);
            for u in 0..V {
                let r = simd.load_f64s(rp.add(u * lanes));
                s[u] *= vs1.mul_add(r, vs0);
                d[u] *= vd1.mul_add(r, vd0);
            }
        }
        let mut probs = [0.0_f64; 24];
        for u in 0..V {
            let pr = (v_half * ((s[u] - d[u]) / s[u])).max(v_zero).min(v_one);
            simd.store_f64s(probs.as_mut_ptr().add(u * lanes), pr);
        }
        while d_mask != 0 {
            let lane = d_mask.trailing_zeros() as usize;
            d_mask &= d_mask - 1;
            let u = *ch.z_cols.get_unchecked(lane) as usize;
            *pt.add(u) = *probs.get_unchecked(lane);
            *dzbp.add(u >> 6) |= 1u64 << (u & 63);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_zc<S: BSDSimd, const W: usize, const VALID: usize>(
    simd: S,
    chains: &[ZChainCompact<W>],
    fb: &[u16],
    cp: &[u16],
    lt: &[SdScalar],
    dfp: &[u8],
    cav_r: &[f64],
    dzb: &mut [u64],
    p_tmp: &mut [f64],
) {
    if chains.is_empty() {
        return;
    }
    match (W, S::f64s::LEN) {
        (18, 2) => eval_zc_compact_native::<S, 9, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (18, 4) => eval_zc_compact_native::<S, 5, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (18, _) => eval_zc_compact_native::<S, 3, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (16, 2) => eval_zc_compact_native::<S, 8, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (16, 4) => eval_zc_compact_native::<S, 4, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (16, _) => eval_zc_compact_native::<S, 2, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (12, 2) => eval_zc_compact_native::<S, 6, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (12, 4) => eval_zc_compact_native::<S, 3, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (12, _) => eval_zc_compact_native::<S, 2, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (10, 2) => eval_zc_compact_native::<S, 5, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (10, 4) => eval_zc_compact_native::<S, 3, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (10, _) => eval_zc_compact_native::<S, 2, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (8, 2) => eval_zc_compact_native::<S, 4, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (8, 4) => eval_zc_compact_native::<S, 2, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (8, _) => eval_zc_compact_native::<S, 1, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (6, 2) => eval_zc_compact_native::<S, 3, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (6, 4) => eval_zc_compact_native::<S, 2, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (6, _) => eval_zc_compact_native::<S, 1, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        (4, 2) => eval_zc_compact_native::<S, 2, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
        _ => eval_zc_compact_native::<S, 1, W, VALID>(
            simd, chains, fb, cp, lt, dfp, cav_r, dzb, p_tmp,
        ),
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_tail_fixed_deg<S: BSDSimd, const D: usize>(
    simd: S,
    bucket: &TailBucket,
    lut: &[SdCoeffs],
    dfp: &[u8],
    cav_r: &[f64],
    dzb: &mut [u64],
    p_tmp: &mut [f64],
    tmp_di: &mut [u32],
) {
    let n = bucket.zs.len();
    if n == 0 {
        return;
    }
    let df = dfp.as_ptr();
    let pk = bucket.pks.as_ptr();
    let mut cnt = 0usize;
    for i in 0..n {
        let base = i * D;
        let mut any = 0u8;
        for k in 0..D {
            any |= *df.add((*pk.add(base + k) & 0xFFFF) as usize);
        }
        *tmp_di.get_unchecked_mut(cnt) = i as u32;
        cnt += (any & 1) as usize;
    }
    let pb = bucket.pbs.as_ptr();
    let lt = lut.as_ptr();
    let cav = cav_r.as_ptr();
    let dzbp = dzb.as_mut_ptr();
    let pt = p_tmp.as_mut_ptr();
    let zs = bucket.zs.as_ptr();
    let v_half4 = f64x4::splat(simd, 0.5);
    let v_zero4 = f64x4::splat(simd, 0.0);
    let v_one4 = f64x4::splat(simd, 1.0);
    let v_half2 = f64x2::splat(simd, 0.5);
    let v_zero2 = f64x2::splat(simd, 0.0);
    let v_one2 = f64x2::splat(simd, 1.0);

    let mut idx = 0;
    // AVX2 uses two independent S/D pairs to avoid joining scattered LUT entries.
    if S::f64s::LEN > 4 {
        while idx + 4 <= cnt {
            let i0 = *tmp_di.get_unchecked(idx) as usize;
            let i1 = *tmp_di.get_unchecked(idx + 1) as usize;
            let i2 = *tmp_di.get_unchecked(idx + 2) as usize;
            let i3 = *tmp_di.get_unchecked(idx + 3) as usize;
            let mut sd01 = simd
                .load_f64x2(pb.add(i0) as *const f64)
                .combine(simd.load_f64x2(pb.add(i1) as *const f64));
            let mut sd23 = simd
                .load_f64x2(pb.add(i2) as *const f64)
                .combine(simd.load_f64x2(pb.add(i3) as *const f64));
            let b0 = i0 * D;
            let b1 = i1 * D;
            let b2 = i2 * D;
            let b3 = i3 * D;
            for k in 0..D {
                let p0 = *pk.add(b0 + k);
                let p1 = *pk.add(b1 + k);
                let p2 = *pk.add(b2 + k);
                let p3 = *pk.add(b3 + k);
                let c0 = lt.add((p0 >> 16) as usize);
                let c1 = lt.add((p1 >> 16) as usize);
                let c2 = lt.add((p2 >> 16) as usize);
                let c3 = lt.add((p3 >> 16) as usize);

                let r01 = f64x2::splat(simd, *cav.add((p0 & 0xFFFF) as usize))
                    .combine(f64x2::splat(simd, *cav.add((p1 & 0xFFFF) as usize)));
                let sd1_01 = simd
                    .load_f64x2((*c0).sd1.as_ptr())
                    .combine(simd.load_f64x2((*c1).sd1.as_ptr()));
                let sd0_01 = simd
                    .load_f64x2((*c0).sd0.as_ptr())
                    .combine(simd.load_f64x2((*c1).sd0.as_ptr()));
                sd01 *= sd1_01.mul_add(r01, sd0_01);

                let r23 = f64x2::splat(simd, *cav.add((p2 & 0xFFFF) as usize))
                    .combine(f64x2::splat(simd, *cav.add((p3 & 0xFFFF) as usize)));
                let sd1_23 = simd
                    .load_f64x2((*c2).sd1.as_ptr())
                    .combine(simd.load_f64x2((*c3).sd1.as_ptr()));
                let sd0_23 = simd
                    .load_f64x2((*c2).sd0.as_ptr())
                    .combine(simd.load_f64x2((*c3).sd0.as_ptr()));
                sd23 *= sd1_23.mul_add(r23, sd0_23);
            }
            let (sd0, sd1) = sd01.split();
            let (sd2, sd3) = sd23.split();
            let pr = finalize_4_sd(simd, sd0, sd1, sd2, sd3, v_half4, v_zero4, v_one4);
            let out = pr.as_slice();
            let u0 = *zs.add(i0) as usize;
            let u1 = *zs.add(i1) as usize;
            let u2 = *zs.add(i2) as usize;
            let u3 = *zs.add(i3) as usize;
            *pt.add(u0) = out[0];
            *pt.add(u1) = out[1];
            *pt.add(u2) = out[2];
            *pt.add(u3) = out[3];
            *dzbp.add(u0 >> 6) |= 1u64 << (u0 & 63);
            *dzbp.add(u1 >> 6) |= 1u64 << (u1 & 63);
            *dzbp.add(u2 >> 6) |= 1u64 << (u2 & 63);
            *dzbp.add(u3 >> 6) |= 1u64 << (u3 & 63);
            idx += 4;
        }
    }
    while idx + 2 <= cnt {
        let i0 = *tmp_di.get_unchecked(idx) as usize;
        let i1 = *tmp_di.get_unchecked(idx + 1) as usize;
        let mut sd0 = simd.load_f64x2(pb.add(i0) as *const f64);
        let mut sd1 = simd.load_f64x2(pb.add(i1) as *const f64);
        let b0 = i0 * D;
        let b1 = i1 * D;
        for k in 0..D {
            let p0 = *pk.add(b0 + k);
            let p1 = *pk.add(b1 + k);
            let r0 = f64x2::splat(simd, *cav.add((p0 & 0xFFFF) as usize));
            let r1 = f64x2::splat(simd, *cav.add((p1 & 0xFFFF) as usize));
            let c0 = lt.add((p0 >> 16) as usize);
            let c1 = lt.add((p1 >> 16) as usize);
            sd0 *= simd
                .load_f64x2((*c0).sd1.as_ptr())
                .mul_add(r0, simd.load_f64x2((*c0).sd0.as_ptr()));
            sd1 *= simd
                .load_f64x2((*c1).sd1.as_ptr())
                .mul_add(r1, simd.load_f64x2((*c1).sd0.as_ptr()));
        }
        let s = simd.unzip_low_f64x2(sd0, sd1);
        let d = simd.unzip_high_f64x2(sd0, sd1);
        let pr = (v_half2 * ((s - d) / s)).max(v_zero2).min(v_one2);
        let u0 = *zs.add(i0) as usize;
        let u1 = *zs.add(i1) as usize;
        *pt.add(u0) = pr[0];
        *pt.add(u1) = pr[1];
        *dzbp.add(u0 >> 6) |= 1u64 << (u0 & 63);
        *dzbp.add(u1 >> 6) |= 1u64 << (u1 & 63);
        idx += 2;
    }
    if idx < cnt {
        let i0 = *tmp_di.get_unchecked(idx) as usize;
        let mut sd0 = simd.load_f64x2(pb.add(i0) as *const f64);
        let b0 = i0 * D;
        for k in 0..D {
            let p0 = *pk.add(b0 + k);
            let r0 = f64x2::splat(simd, *cav.add((p0 & 0xFFFF) as usize));
            let c0 = lt.add((p0 >> 16) as usize);
            sd0 *= simd
                .load_f64x2((*c0).sd1.as_ptr())
                .mul_add(r0, simd.load_f64x2((*c0).sd0.as_ptr()));
        }
        let u0 = *zs.add(i0) as usize;
        *pt.add(u0) = (0.5 * (sd0[0] - sd0[1]) / sd0[0]).clamp(0.0, 1.0);
        *dzbp.add(u0 >> 6) |= 1u64 << (u0 & 63);
    }
}

/// 2-way parallel `(lo32 / hi32)` sorted extraction of `(dirty_z, dirty_p)` from `(dzb, p_tmp)`.
#[inline(always)]
unsafe fn extract_zchain_2way<S: BSDSimd>(
    simd: S,
    dzb: &[u64],
    p_tmp: &[f64],
    dirty_z: &mut Vec<u32>,
    dirty_p: &mut Vec<f64>,
    n_z_cols: usize,
) {
    dirty_z.clear();
    dirty_p.clear();
    dirty_z.reserve(n_z_cols + 4);
    dirty_p.reserve(n_z_cols + 4);
    let dz_ptr = dirty_z.as_mut_ptr();
    let dp_ptr = dirty_p.as_mut_ptr();
    let pt = p_tmp.as_ptr();
    let mut len = 0usize;
    for (wi, &w) in dzb.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let base = (wi << 6) as u32;
        // Full SIMD stores may overlap unused output lanes. The scalar path handles the final partial word.
        if cfg!(target_arch = "x86_64")
            && (wi + 1) * 64 <= n_z_cols
            && w.count_ones() >= 16
            && simd.pack_dirty_word(w, base, pt.add(wi * 64), dz_ptr.add(len), dp_ptr.add(len))
        {
            len += w.count_ones() as usize;
            continue;
        }
        let mut lo = w as u32;
        let mut hi = (w >> 32) as u32;
        let n_lo = lo.count_ones() as usize;
        let mut zlo = dz_ptr.add(len);
        let mut plo = dp_ptr.add(len);
        let mut zhi = zlo.add(n_lo);
        let mut phi = plo.add(n_lo);
        let base_hi = base + 32;
        while lo != 0 && hi != 0 {
            let u0 = base + lo.trailing_zeros();
            let u1 = base_hi + hi.trailing_zeros();
            *zlo = u0;
            *plo = *pt.add(u0 as usize);
            *zhi = u1;
            *phi = *pt.add(u1 as usize);
            zlo = zlo.add(1);
            plo = plo.add(1);
            lo &= lo - 1;
            zhi = zhi.add(1);
            phi = phi.add(1);
            hi &= hi - 1;
        }
        while lo != 0 {
            let u0 = base + lo.trailing_zeros();
            *zlo = u0;
            *plo = *pt.add(u0 as usize);
            zlo = zlo.add(1);
            plo = plo.add(1);
            lo &= lo - 1;
        }
        while hi != 0 {
            let u1 = base_hi + hi.trailing_zeros();
            *zhi = u1;
            *phi = *pt.add(u1 as usize);
            zhi = zhi.add(1);
            phi = phi.add(1);
            hi &= hi - 1;
        }
        len += w.count_ones() as usize;
    }
    dirty_z.set_len(len);
    dirty_p.set_len(len);
}

#[inline(always)]
pub(crate) unsafe fn run_zchain_export<S: BSDSimd>(simd: S, ctx: &mut ZChainExportCtx<'_>) {
    let plan = ctx.plan;
    let lut_sd = ctx.lut_sd;
    let dfp = ctx.dfp;
    let cav_r = ctx.cav_r;
    let dzb: &mut [u64] = ctx.dzb;
    let p_tmp: &mut [f64] = ctx.p_tmp;
    let tmp_di: &mut [u32] = ctx.tmp_di;

    dzb.fill(0);
    let fb = &plan.fp_base;
    let cp = &plan.cids;
    let lt = &plan.lut_sc;

    eval_zc::<S, 18, 18>(simd, &plan.c18_18, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 18, 17>(simd, &plan.c18_17, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 16, 16>(simd, &plan.c16_16, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 16, 15>(simd, &plan.c16_15, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 12, 12>(simd, &plan.c12_12, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 12, 11>(simd, &plan.c12_11, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 10, 10>(simd, &plan.c10_10, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 10, 9>(simd, &plan.c10_9, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 8, 8>(simd, &plan.c8_8, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 8, 7>(simd, &plan.c8_7, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 6, 6>(simd, &plan.c6_6, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 6, 5>(simd, &plan.c6_5, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 4, 4>(simd, &plan.c4_4, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 4, 3>(simd, &plan.c4_3, fb, cp, lt, dfp, cav_r, dzb, p_tmp);
    eval_zc::<S, 2, 2>(simd, &plan.c2_2, fb, cp, lt, dfp, cav_r, dzb, p_tmp);

    eval_tail_fixed_deg::<S, 1>(
        simd,
        &plan.tail_buckets[0],
        lut_sd,
        dfp,
        cav_r,
        dzb,
        p_tmp,
        tmp_di,
    );
    eval_tail_fixed_deg::<S, 2>(
        simd,
        &plan.tail_buckets[1],
        lut_sd,
        dfp,
        cav_r,
        dzb,
        p_tmp,
        tmp_di,
    );
    eval_tail_fixed_deg::<S, 3>(
        simd,
        &plan.tail_buckets[2],
        lut_sd,
        dfp,
        cav_r,
        dzb,
        p_tmp,
        tmp_di,
    );
    eval_tail_fixed_deg::<S, 4>(
        simd,
        &plan.tail_buckets[3],
        lut_sd,
        dfp,
        cav_r,
        dzb,
        p_tmp,
        tmp_di,
    );
    eval_tail_fixed_deg::<S, 5>(
        simd,
        &plan.tail_buckets[4],
        lut_sd,
        dfp,
        cav_r,
        dzb,
        p_tmp,
        tmp_di,
    );
    eval_tail_fixed_deg::<S, 6>(
        simd,
        &plan.tail_buckets[5],
        lut_sd,
        dfp,
        cav_r,
        dzb,
        p_tmp,
        tmp_di,
    );
    eval_tail_fixed_deg::<S, 7>(
        simd,
        &plan.tail_buckets[6],
        lut_sd,
        dfp,
        cav_r,
        dzb,
        p_tmp,
        tmp_di,
    );
    eval_tail_fixed_deg::<S, 15>(
        simd,
        &plan.tail_buckets[7],
        lut_sd,
        dfp,
        cav_r,
        dzb,
        p_tmp,
        tmp_di,
    );

    let n_other = plan.tail_other_z.len();
    if n_other > 0 {
        let df = dfp.as_ptr();
        let tp = plan.tail_other_ptr.as_ptr();
        let tpk = plan.tail_other_pk.as_ptr();
        let mut cnt = 0usize;
        let mut j = *tp as usize;
        for i in 0..n_other {
            let e = *tp.add(i + 1) as usize;
            let mut any = 0u8;
            while j < e {
                any |= *df.add((*tpk.add(j) & 0xFFFF) as usize);
                j += 1;
            }
            *tmp_di.get_unchecked_mut(cnt) = i as u32;
            cnt += (any & 1) as usize;
        }
        let pb = plan.tail_other_pb.as_ptr();
        let lt_sd = lut_sd.as_ptr();
        let cav = cav_r.as_ptr();
        let dzbp = dzb.as_mut_ptr();
        let pt = p_tmp.as_mut_ptr();
        let v_half2 = f64x2::splat(simd, 0.5);
        let v_zero2 = f64x2::splat(simd, 0.0);
        let v_one2 = f64x2::splat(simd, 1.0);
        let mut k = 0;
        while k + 2 <= cnt {
            let i0 = *tmp_di.get_unchecked(k) as usize;
            let i1 = *tmp_di.get_unchecked(k + 1) as usize;
            let sd0 = eval_one_col_sd_fast(
                simd,
                *tp.add(i0) as usize,
                *tp.add(i0 + 1) as usize,
                pb.add(i0),
                tpk,
                lt_sd,
                cav,
            );
            let sd1 = eval_one_col_sd_fast(
                simd,
                *tp.add(i1) as usize,
                *tp.add(i1 + 1) as usize,
                pb.add(i1),
                tpk,
                lt_sd,
                cav,
            );
            let s = simd.unzip_low_f64x2(sd0, sd1);
            let d = simd.unzip_high_f64x2(sd0, sd1);
            let pr = (v_half2 * ((s - d) / s)).max(v_zero2).min(v_one2);
            let u0 = *plan.tail_other_z.get_unchecked(i0) as usize;
            let u1 = *plan.tail_other_z.get_unchecked(i1) as usize;
            *pt.add(u0) = pr[0];
            *pt.add(u1) = pr[1];
            *dzbp.add(u0 >> 6) |= 1u64 << (u0 & 63);
            *dzbp.add(u1 >> 6) |= 1u64 << (u1 & 63);
            k += 2;
        }
        if k < cnt {
            let i0 = *tmp_di.get_unchecked(k) as usize;
            let sd0 = eval_one_col_sd_fast(
                simd,
                *tp.add(i0) as usize,
                *tp.add(i0 + 1) as usize,
                pb.add(i0),
                tpk,
                lt_sd,
                cav,
            );
            let u0 = *plan.tail_other_z.get_unchecked(i0) as usize;
            *pt.add(u0) = (0.5 * (sd0[0] - sd0[1]) / sd0[0]).clamp(0.0, 1.0);
            *dzbp.add(u0 >> 6) |= 1u64 << (u0 & 63);
        }
    }

    extract_zchain_2way(simd, dzb, p_tmp, ctx.dirty_z, ctx.dirty_p, ctx.n_z_cols);
}
