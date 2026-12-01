//! Portable multi-architecture SIMD layer powered by `fearless_simd`.
//!
//! A single generic kernel suite in [`kernels`] runs across:
//! - `x86_64`: Ice Lake+ AVX-512 (`f64x8`), AVX2+FMA (`f64x4`), SSE4.2 (`f64x2`), SSE2 (`f64x2`)
//! - `aarch64`: baseline ARMv8-A NEON (`f64x2`)
//! - Portable scalar fallback (`Fallback`)
//!
//! Runtime dispatch uses `fearless_simd::Level` cached once in `CavityEngine`.
//! Minimal ISA specializations in [`x86`] and [`neon`] inject hardware-specific wins
//! (e.g. AVX2 heterogeneous Port-0 divider + FMA-NR co-scheduling, AVX-512 `vrcp14pd`/`vrsqrt14pd`).

pub(crate) mod kernels;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;

use fearless_simd::{f64x2, prelude::*, Level, Simd};

pub(crate) const MAX_STACK_DEG: usize = 40;
pub(crate) const RATIO_LIMIT: f64 = 1.0 - 1e-15;

/// 64-byte cache-line-aligned stack scratch buffer (prevents split-line AVX2/AVX-512 accesses).
#[repr(C, align(64))]
pub(crate) struct AlignedScratch<const N: usize>(pub [f64; N]);

/// Whether the active runtime SIMD level favors 15-wide padded contiguous check chains (`4 x f64x4`
/// on AVX2 or `2 x f64x8` masked on AVX-512) over 14-wide chains (`7 x f64x2` on NEON/SSE).
#[inline]
pub(crate) fn prefers_contig15(level: Level) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        level.as_avx2().is_some()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = level;
        false
    }
}

/// Enumerate every SIMD backend supported by the current host CPU (for multi-backend parity tests).
#[cfg(test)]
pub(crate) fn supported_levels() -> Vec<(&'static str, Level)> {
    let mut levels = vec![("fallback", Level::fallback())];
    let native = Level::new();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(s) = native.as_sse2() {
            levels.push(("sse2", Level::Sse2(s)));
        }
        if let Some(s) = native.as_sse4_2() {
            levels.push(("sse4_2", Level::Sse4_2(s)));
        }
        if let Some(s) = native.as_avx2() {
            levels.push(("avx2", Level::Avx2(s)));
        }
        if let Some(s) = native.as_avx512() {
            levels.push(("avx512", Level::Avx512(s)));
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if let Some(s) = native.as_neon() {
            levels.push(("neon", Level::Neon(s)));
        }
    }
    levels
}

#[inline(always)]
pub(crate) fn tanh_from_ab(a: f64, b: f64, tanh_18: f64) -> f64 {
    // Use the smaller mass for the tail. Computing (b-a)/(b+a) can lose an
    // ulp near +/-1, which the subsequent atanh amplifies by orders of magnitude.
    let mn = if a < b { a } else { b };
    let tail = (2.0 * mn) / (a + b);
    let mag = 1.0 - tail;
    let clamped = if mag < tanh_18 { mag } else { tanh_18 };
    clamped.copysign(b - a)
}

/// Precomputed Walsh-Hadamard `(S, D)` linear coefficients for exact division-free bridge XOR:
///   `S_j(r) = s1 * r + s0`,  `D_j(r) = d1 * r + d0`.
/// Stored 32-byte aligned in a tiny deduplicated LUT (typically 2-9 KB, L1D resident).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct SdCoeffs {
    pub sd1: [f64; 2], // [s1, d1]
    pub sd0: [f64; 2], // [s0, d0]
}

impl SdCoeffs {
    #[inline]
    pub(crate) fn from_bc(b: f64, c: f64) -> Self {
        let omb = 1.0 - b;
        let omc = 1.0 - c;
        let a = b * omc;
        let e = omb * c;
        let bc = b * c;
        let f = omb * omc;
        Self {
            sd1: [a + e, e - a],
            sd0: [bc + f, f - bc],
        }
    }

    #[cfg(test)]
    pub(crate) fn competing(&self) -> f64 {
        0.5 * (self.sd1[0] + self.sd1[1] + self.sd0[0] - self.sd0[1])
    }
}

/// Scalar-broadcast Walsh-Hadamard `(S, D)` entry for time-vectorized Z-chain export.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct SdScalar {
    pub s1: f64,
    pub s0: f64,
    pub d1: f64,
    pub d0: f64,
}

impl SdScalar {
    #[inline]
    pub(crate) fn from_sd(c: SdCoeffs) -> Self {
        Self {
            s1: c.sd1[0],
            s0: c.sd0[0],
            d1: c.sd1[1],
            d0: c.sd0[1],
        }
    }
}

/// Time-contiguous check-chain group of width `W` (zero gather/scatter, `deg >= 5` guaranteed).
#[derive(Clone, Copy)]
pub(crate) struct ContigGroup<const W: usize> {
    pub checks: [u32; W],
    pub edge_start: usize,
    pub base_start: usize,
    pub deg: usize,
}

/// Fused 6 x (W=2) contiguous check-pair group (12 checks, zero gather/scatter).
#[derive(Clone, Copy)]
pub(crate) struct MultiContig6x2 {
    #[cfg(target_arch = "x86_64")]
    pub fired_bits: u32,
    pub checks: [[u32; 2]; 6],
    pub edge_start: usize,
    pub base_start: usize,
    pub deg: usize,
}

/// Interleaved L1D-hot block pairing spatial `ContigGroup`s with their boundary `DenseGroup12`s.
#[derive(Clone, Copy)]
pub(crate) struct ContigBlock {
    pub c_start: usize,
    pub c_end: usize,
    pub g12_start: usize,
    pub g12_end: usize,
}

/// Homogeneous 12-check SIMD group (zero padding).
#[derive(Clone, Copy)]
pub(crate) struct DenseGroup12 {
    #[cfg(target_arch = "x86_64")]
    pub fired_bits: u32,
    pub checks: [u32; 12],
    pub edge_start: usize,
    pub deg: usize,
}

/// General 8-check or 4-check SIMD group (handles arbitrary degree distributions).
#[derive(Clone, Copy)]
pub(crate) struct DenseGroupSmall {
    #[cfg(target_arch = "x86_64")]
    pub fired_bits: u32,
    pub checks: [u32; 8], // Valid entries in 0..width; dummy lanes use n_x
    pub edge_start: usize,
    pub min_deg: usize,
    pub max_deg: usize,
    pub tail_mask_offset: usize,
    pub is_w4: bool,
}

/// Compact time-vectorized Z-column chain (uniform `p_base_d`, `u16` z_cols).
#[derive(Clone, Copy)]
pub(crate) struct ZChainCompact<const W: usize> {
    pub p_base_d: f64,
    pub z_cols: [u16; W],
    pub edge_start: u32,
    pub deg: u16,
}

/// Fixed-degree zero-branch tail bucket for `ZChainExportPlan`.
#[derive(Default)]
pub(crate) struct TailBucket {
    pub zs: Vec<u32>,
    pub pbs: Vec<[f64; 2]>,
    pub pks: Vec<u32>,
}

/// End-to-end time-vectorized Z-column export plan (used when time-chains cover >= 50% of bridged Z-cols).
pub(crate) struct ZChainExportPlan {
    pub c18_18: Vec<ZChainCompact<18>>,
    pub c18_17: Vec<ZChainCompact<18>>,
    pub c16_16: Vec<ZChainCompact<16>>,
    pub c16_15: Vec<ZChainCompact<16>>,
    pub c12_12: Vec<ZChainCompact<12>>,
    pub c12_11: Vec<ZChainCompact<12>>,
    pub c10_10: Vec<ZChainCompact<10>>,
    pub c10_9: Vec<ZChainCompact<10>>,
    pub c8_8: Vec<ZChainCompact<8>>,
    pub c8_7: Vec<ZChainCompact<8>>,
    pub c6_6: Vec<ZChainCompact<6>>,
    pub c6_5: Vec<ZChainCompact<6>>,
    pub c4_4: Vec<ZChainCompact<4>>,
    pub c4_3: Vec<ZChainCompact<4>>,
    pub c2_2: Vec<ZChainCompact<2>>,
    pub fp_base: Vec<u16>,
    pub cids: Vec<u16>,
    pub lut_sc: Vec<SdScalar>,
    /// Fixed-degree buckets for degrees `[1, 2, 3, 4, 5, 6, 7, 15]`.
    pub tail_buckets: [TailBucket; 8],
    /// General paired fallback for any other tail degrees.
    pub tail_other_z: Vec<u32>,
    pub tail_other_pb: Vec<[f64; 2]>,
    pub tail_other_ptr: Vec<u32>,
    pub tail_other_pk: Vec<u32>,
}

/// Immutable graph & workspace pointers for one dense ratio-domain SP iteration.
pub(crate) struct DenseIterCtx<'a> {
    #[cfg(not(target_arch = "x86_64"))]
    pub n_x: usize,
    pub tanh_18: f64,
    pub contig_g15: &'a [ContigGroup<15>],
    pub contig_g14: &'a [ContigGroup<14>],
    pub contig_g12: &'a [ContigGroup<12>],
    pub contig_g8: &'a [ContigGroup<8>],
    pub contig_g6: &'a [ContigGroup<6>],
    pub contig_m6x2: &'a [MultiContig6x2],
    pub contig_blocks: &'a [ContigBlock],
    pub contig_block_width: u8,
    pub contig_block_g12_end: usize,
    pub dense_groups12: &'a [DenseGroup12],
    pub dense_groups_small: &'a [DenseGroupSmall],
    pub bv_all: *const u32,
    pub vars_base: *const u32,
    pub var_off: usize,
    pub z_base: *mut f64,
    pub zero_z0_base: *const f64,
    pub z_prev_ptr: *const f64,
    pub z_cur_ptr: *mut f64,
    pub tail_base: *const [u64; 8],
    pub syndrome: &'a [u8],
}

/// Parameters & workspace slices for dense cavity readout (`beta_cal == 1.0`).
pub(crate) struct ReadoutBeta1Ctx<'a> {
    pub n_fp: usize,
    pub z_total_is_sq: bool,
    pub use_pull: bool,
    pub e_neg12: f64,
    pub e_pos12: f64,
    pub z_total_prev: &'a [f64],
    pub z_w_inv: &'a [f64],
    pub r_zero_lo: &'a [f64],
    pub r_zero_hi: &'a [f64],
    pub cav_r: &'a mut [f64],
    pub dirty_fp: &'a mut [u8],
    pub dirty_fp_list: &'a mut [u32],
}

/// Midpoint powers for sixteen equal mantissa bins per binary exponent.
#[cfg(target_arch = "x86_64")]
pub(crate) struct PowTable {
    scales: Box<[f64; 2048]>,
    coeff: [f64; 10],
    scalar_threshold: f64,
}

#[cfg(target_arch = "x86_64")]
impl PowTable {
    pub(crate) fn new(beta: f64) -> Option<Self> {
        // The low eleven index bits distinguish exponents from -64 through +63.
        if 12.0 / beta >= 64.0 * std::f64::consts::LN_2 {
            return None;
        }
        let mut scales = Box::new([0.0; 2048]);
        for exponent in -64..64 {
            for bin in 0..16u64 {
                let bucket = (((exponent + 1023) as u64) << 4) | bin;
                let center = f64::from_bits((bucket << 48) | (1 << 47));
                scales[(bucket & 2047) as usize] = center.powf(beta);
            }
        }
        let mut coeff = [1.; 10];
        for i in 1..coeff.len() {
            coeff[i] = coeff[i - 1] * (beta - (i - 1) as f64) / i as f64;
        }
        Some(Self {
            scales,
            coeff,
            scalar_threshold: (128f64.ln() / beta).exp(),
        })
    }
}

/// Parameters & workspace slices for dense cavity readout (`beta_cal != 1.0`).
pub(crate) struct ReadoutBetaGeneralCtx<'a> {
    pub n_fp: usize,
    pub z_total_is_raw: bool,
    pub use_pull: bool,
    pub beta: f64,
    #[cfg(target_arch = "x86_64")]
    pub pow_table: Option<&'a PowTable>,
    pub raw_min: f64,
    pub raw_max: f64,
    pub e_neg12: f64,
    pub e_pos12: f64,
    pub z_total_prev: &'a [f64],
    pub z_w_inv: &'a [f64],
    pub raw_zero_lo: &'a [f64],
    pub raw_zero_hi: &'a [f64],
    pub cav_r: &'a mut [f64],
    pub dirty_fp: &'a mut [u8],
    pub dirty_fp_list: &'a mut [u32],
}

/// Parameters & workspace slices for packed Walsh-Hadamard `(S, D)` bridge evaluation.
pub(crate) struct BridgeExportCtx<'a> {
    pub dirty_z: &'a [u32],
    pub dirty_p: &'a mut Vec<f64>,
    pub p_base_sd: &'a [[f64; 2]],
    pub bridge_ptr_u32: &'a [u32],
    pub bridge_packed: &'a [u32],
    pub bridge_lut: &'a [SdCoeffs],
    pub cav_r: &'a [f64],
    pub safe_no_norm: bool,
}

/// Parameters & workspace slices for time-vectorized Z-chain prior export.
pub(crate) struct ZChainExportCtx<'a> {
    pub plan: &'a ZChainExportPlan,
    pub lut_sd: &'a [SdCoeffs],
    pub dfp: &'a [u8],
    pub cav_r: &'a [f64],
    pub dzb: &'a mut [u64],
    pub p_tmp: &'a mut [f64],
    pub tmp_di: &'a mut [u32],
    pub dirty_z: &'a mut Vec<u32>,
    pub dirty_p: &'a mut Vec<f64>,
    pub n_z_cols: usize,
}

/// Thin extension trait over `fearless_simd::Simd` providing zero-cost ISA-specialized hooks
/// while sharing all check-group, readout, and Z-chain algorithms in [`kernels`].
pub(crate) trait BSDSimd: Simd {
    /// Hint hardware to prefetch cache line at `ptr` into L1D.
    #[inline(always)]
    unsafe fn prefetch_t0(self, _ptr: *const f64) {}

    /// Load `Self::f64s::LEN` contiguous `f64`s from raw pointer `ptr`.
    #[inline(always)]
    unsafe fn load_f64s(self, ptr: *const f64) -> Self::f64s {
        Self::f64s::from_slice(self, std::slice::from_raw_parts(ptr, Self::f64s::LEN))
    }

    /// Store `Self::f64s::LEN` contiguous `f64`s to raw pointer `ptr`.
    #[inline(always)]
    unsafe fn store_f64s(self, ptr: *mut f64, v: Self::f64s) {
        v.store_slice(std::slice::from_raw_parts_mut(ptr, Self::f64s::LEN));
    }

    /// Gather `Self::f64s::LEN` `f64`s from `base[vars[0..LEN]]`.
    #[inline(always)]
    unsafe fn gather_f64s(self, base: *const f64, vars: *const u32) -> Self::f64s {
        let mut tmp = [0.0_f64; 8];
        let n = Self::f64s::LEN;
        for (i, slot) in tmp.iter_mut().take(n).enumerate() {
            *slot = *base.add(*vars.add(i) as usize);
        }
        Self::f64s::from_slice(self, &tmp[..n])
    }

    /// Multiply-accumulate `Self::f64s::LEN` lanes into `base[vars[0..LEN]]`.
    #[inline(always)]
    unsafe fn scatter_mul_f64s(self, base: *mut f64, vars: *const u32, v: Self::f64s) {
        let s = v.as_slice();
        for (i, &val) in s.iter().enumerate() {
            let idx = *vars.add(i) as usize;
            *base.add(idx) *= val;
        }
    }

    /// Load `f64x2` from raw pointer `ptr`.
    #[inline(always)]
    unsafe fn load_f64x2(self, ptr: *const f64) -> f64x2<Self> {
        f64x2::from_slice(self, std::slice::from_raw_parts(ptr, 2))
    }

    /// Store `f64x2` to raw pointer `ptr`.
    #[inline(always)]
    unsafe fn store_f64x2(self, ptr: *mut f64, v: f64x2<Self>) {
        v.store_slice(std::slice::from_raw_parts_mut(ptr, 2));
    }

    /// Load `a` for one vector `u` of `MultiContig6x2` (`6` pairs of `2` contiguous `f64`s).
    #[inline(always)]
    unsafe fn load_m6x2_a(self, z_prev: *const f64, bvk: *const u32, u: usize) -> Self::f64s {
        let n = Self::f64s::LEN;
        let pairs_per_vec = n / 2;
        let mut tmp = [0.0_f64; 8];
        for p in 0..pairs_per_vec {
            let base = *bvk.add(u * pairs_per_vec + p) as usize;
            tmp[p * 2] = *z_prev.add(base);
            tmp[p * 2 + 1] = *z_prev.add(base + 1);
        }
        Self::f64s::from_slice(self, &tmp[..n])
    }

    /// Multiply-store `zn` for one vector `u` of `MultiContig6x2`.
    #[inline(always)]
    unsafe fn scatter_m6x2_mul(self, z_cur: *mut f64, bvk: *const u32, u: usize, val: Self::f64s) {
        let s = val.as_slice();
        let pairs_per_vec = Self::f64s::LEN / 2;
        for p in 0..pairs_per_vec {
            let cp = z_cur.add(*bvk.add(u * pairs_per_vec + p) as usize);
            *cp *= s[p * 2];
            *cp.add(1) *= s[p * 2 + 1];
        }
    }

    /// Non-destructive multiply-store for the last vector of `ContigGroup<15>` (writes only valid lanes `< 15`).
    #[inline(always)]
    unsafe fn store_contig15_tail_mul(
        self,
        cp_tail: *mut f64,
        val: Self::f64s,
        valid_lanes: usize,
    ) {
        let s = val.as_slice();
        for (i, &v) in s.iter().take(valid_lanes).enumerate() {
            *cp_tail.add(i) *= v;
        }
    }

    /// `tanh_from_ab(a, b, tanh_18)` for vector lane index `vec_idx`.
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
        let mn = a.min(b);
        let q = mn / (a + b);
        let mag = ((-v_two).mul_add(q, v_one)).min(v_t18);
        mag.copysign(b - a)
    }

    /// `sqrt(z * (1 - pc) / (1 + pc))` for vector lane index `vec_idx`.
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
        let pc = if NO_CLAMP { p } else { p.max(v_lo).min(v_hi) };
        let zn = z * (v_one - pc);
        (zn / (v_one + pc)).sqrt()
    }

    /// `tanh_from_ab` for 2-wide tail vector (`W = 14`, `W = 6`).
    #[inline(always)]
    fn tanh_ab_x2(
        self,
        a: f64x2<Self>,
        b: f64x2<Self>,
        v_one: f64x2<Self>,
        v_two: f64x2<Self>,
        v_t18: f64x2<Self>,
    ) -> f64x2<Self> {
        let mn = a.min(b);
        let q = mn / (a + b);
        let mag = ((-v_two).mul_add(q, v_one)).min(v_t18);
        mag.copysign(b - a)
    }

    /// `update_zc2v` for 2-wide tail vector (`W = 14`, `W = 6`).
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
        let zn = z * (v_one - pc);
        (zn / (v_one + pc)).sqrt()
    }

    /// Sqrt-free final-iteration edge update: `z * (1 - pc) / (1 + pc) = z_new^2`.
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
        let pc = if NO_CLAMP { p } else { p.max(v_lo).min(v_hi) };
        (z * (v_one - pc)) / (v_one + pc)
    }

    /// Sqrt-free final-iteration edge update for 2-wide tail (`W = 14`, `W = 6`).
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
        (z * (v_one - pc)) / (v_one + pc)
    }

    /// Fast `num / den` for `pow_remez` (`den in [1.7, 2.5]` guaranteed).
    #[inline(always)]
    fn div_pow_u(self, num: Self::f64s, den: Self::f64s, _v_one: Self::f64s) -> Self::f64s {
        num / den
    }

    /// Store `0xFF`/`0x00` dirty bytes from `mask_bits` (low `LEN` bits) into `dfp_ptr`.
    #[inline(always)]
    unsafe fn store_dirty_bytes(self, dfp_ptr: *mut u8, mask_bits: u64) {
        let n = Self::f64s::LEN;
        for i in 0..n {
            *dfp_ptr.add(i) = if ((mask_bits >> i) & 1) != 0 { 0xFF } else { 0 };
        }
    }

    /// Pack one full 64-column word into the output prefix when the backend supports it.
    #[inline(always)]
    unsafe fn pack_dirty_word(
        self,
        _bits: u64,
        _base: u32,
        _p: *const f64,
        _out_z: *mut u32,
        _out_p: *mut f64,
    ) -> bool {
        false
    }

    /// Compute `VALID`-bit dirty mask over `deg` footprints in `ZChainCompact<W>` (each `dirty_fp` byte is `0xFF` or `0x00`).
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
        let mut mask = 0u32;
        if w <= 8 {
            let mut dv = 0u64;
            for k in 0..deg {
                dv |= df
                    .add(*fb.add(es + k) as usize)
                    .cast::<u64>()
                    .read_unaligned()
                    .to_le();
            }
            if dv != 0 {
                for lane in 0..w {
                    if ((dv >> (lane * 8)) & 0xFF) != 0 {
                        mask |= 1u32 << lane;
                    }
                }
            }
        } else {
            let mut dv0 = 0u64;
            let mut dv1 = 0u64;
            let mut dv2 = 0u16;
            for k in 0..deg {
                let p = df.add(*fb.add(es + k) as usize);
                dv0 |= p.cast::<u64>().read_unaligned().to_le();
                dv1 |= p.add(8).cast::<u64>().read_unaligned().to_le();
                if w > 16 {
                    dv2 |= p.add(16).cast::<u16>().read_unaligned().to_le();
                }
            }
            if (dv0 | dv1 | u64::from(dv2)) != 0 {
                for lane in 0..8 {
                    if ((dv0 >> (lane * 8)) & 0xFF) != 0 {
                        mask |= 1u32 << lane;
                    }
                }
                for lane in 0..(w.min(16) - 8) {
                    if ((dv1 >> (lane * 8)) & 0xFF) != 0 {
                        mask |= 1u32 << (8 + lane);
                    }
                }
                if w > 16 {
                    if (dv2 & 0xFF) != 0 {
                        mask |= 1u32 << 16;
                    }
                    if (dv2 >> 8) != 0 {
                        mask |= 1u32 << 17;
                    }
                }
            }
        }
        mask & valid_mask
    }
}

impl BSDSimd for fearless_simd::Fallback {}

// ============================================================================
// Top-level runtime-dispatched entry points (one target-feature boundary per call)
// ============================================================================

macro_rules! dispatch_bsd {
    ($level:expr, $simd:ident => $body:expr) => {{
        match $level {
            #[cfg(target_arch = "x86_64")]
            Level::Avx512($simd) => $simd.vectorize(
                #[inline(always)]
                || $body,
            ),
            #[cfg(target_arch = "x86_64")]
            Level::Avx2($simd) => $simd.vectorize(
                #[inline(always)]
                || $body,
            ),
            #[cfg(target_arch = "x86_64")]
            Level::Sse4_2($simd) => $simd.vectorize(
                #[inline(always)]
                || $body,
            ),
            #[cfg(target_arch = "x86_64")]
            Level::Sse2($simd) => $simd.vectorize(
                #[inline(always)]
                || $body,
            ),
            #[cfg(target_arch = "aarch64")]
            Level::Neon($simd) => $simd.vectorize(
                #[inline(always)]
                || $body,
            ),
            Level::Fallback($simd) => $simd.vectorize(
                #[inline(always)]
                || $body,
            ),
            _ => {
                let $simd = fearless_simd::Fallback::new();
                $simd.vectorize(
                    #[inline(always)]
                    || $body,
                )
            }
        }
    }};
}

#[inline(never)]
pub(crate) unsafe fn dispatch_dense_iter_stack<const IS_INIT: bool, const IS_LAST: bool>(
    level: Level,
    ctx: &DenseIterCtx<'_>,
) {
    dispatch_bsd!(level, simd => kernels::run_dense_iter_stack::<_, IS_INIT, IS_LAST>(simd, ctx));
}

#[inline(never)]
pub(crate) unsafe fn dispatch_dense_iter_heap<const IS_INIT: bool, const IS_LAST: bool>(
    level: Level,
    ctx: &DenseIterCtx<'_>,
    s_pt: *mut f64,
    s_zold: *mut f64,
) {
    dispatch_bsd!(level, simd => kernels::run_dense_iter_heap::<_, IS_INIT, IS_LAST>(simd, ctx, s_pt, s_zold));
}

#[inline(never)]
pub(crate) unsafe fn dispatch_dense_iter_undamped_stack<const IS_INIT: bool>(
    level: Level,
    ctx: &DenseIterCtx<'_>,
) {
    dispatch_bsd!(level, simd => kernels::run_dense_iter_undamped_stack::<_, IS_INIT>(simd, ctx));
}

#[inline(never)]
pub(crate) unsafe fn dispatch_dense_iter_undamped_heap<const IS_INIT: bool>(
    level: Level,
    ctx: &DenseIterCtx<'_>,
    s_pt: *mut f64,
) {
    dispatch_bsd!(level, simd => kernels::run_dense_iter_undamped_heap::<_, IS_INIT>(simd, ctx, s_pt));
}

#[inline(never)]
pub(crate) unsafe fn dispatch_readout_beta1(level: Level, ctx: &mut ReadoutBeta1Ctx<'_>) -> usize {
    dispatch_bsd!(level, simd => kernels::readout_dense_beta1(simd, ctx))
}

#[inline(never)]
pub(crate) unsafe fn dispatch_readout_beta_general(
    level: Level,
    ctx: &mut ReadoutBetaGeneralCtx<'_>,
) -> usize {
    dispatch_bsd!(level, simd => kernels::readout_dense_beta_general(simd, ctx))
}

#[inline(never)]
pub(crate) unsafe fn dispatch_pull_dirty_z_packed(
    level: Level,
    n_z_cols: usize,
    bridge_ptr_u32: &[u32],
    bridge_packed: &[u32],
    dirty_fp: &[u8],
    dirty_z: &mut Vec<u32>,
) {
    dispatch_bsd!(level, simd => kernels::pull_dirty_z_packed(
        simd, n_z_cols, bridge_ptr_u32, bridge_packed, dirty_fp, dirty_z,
    ));
}

#[inline(never)]
pub(crate) unsafe fn dispatch_finish_bridges_sd_packed(
    level: Level,
    ctx: &mut BridgeExportCtx<'_>,
) {
    dispatch_bsd!(level, simd => kernels::finish_bridges_sd_packed(simd, ctx));
}

#[inline(never)]
pub(crate) unsafe fn dispatch_zchain_export(level: Level, ctx: &mut ZChainExportCtx<'_>) {
    dispatch_bsd!(level, simd => kernels::run_zchain_export(simd, ctx));
}

#[cfg(all(test, target_arch = "x86_64"))]
mod pow_tests {
    use super::*;

    #[test]
    fn avx2_power_table_matches_scalar_readout() {
        let Some(avx) = Level::new().as_avx2() else {
            return;
        };
        assert!(PowTable::new(0.25).is_none());
        for beta in [0.271, 0.3, 0.4, 0.5] {
            let Some(table) = PowTable::new(beta) else {
                continue;
            };
            let lo = (-12. / beta).exp();
            let hi = (12. / beta).exp();
            let mut x = vec![0.0, f64::from_bits(1), lo, hi, f64::INFINITY];
            for bucket in lo.to_bits() >> 48..=hi.to_bits() >> 48 {
                for offset in [0, (1 << 47) - 1, 1 << 47, (1 << 48) - 1] {
                    x.push(f64::from_bits((bucket << 48) + offset));
                }
            }
            let n = x.len();
            let zeros = vec![0.; n];
            let mut cav = vec![0.; n];
            let mut dirty = vec![0; n];
            let mut ctx = ReadoutBetaGeneralCtx {
                n_fp: n,
                z_total_is_raw: true,
                use_pull: true,
                beta,
                pow_table: Some(&table),
                raw_min: lo,
                raw_max: hi,
                e_neg12: (-12f64).exp(),
                e_pos12: 12f64.exp(),
                z_total_prev: &x,
                z_w_inv: &[],
                raw_zero_lo: &zeros,
                raw_zero_hi: &zeros,
                cav_r: &mut cav,
                dirty_fp: &mut dirty,
                dirty_fp_list: &mut [],
            };
            unsafe {
                dispatch_readout_beta_general(Level::Avx2(avx), &mut ctx);
            }
            for (&x, r) in x.iter().zip(cav) {
                let reference = (beta * x.ln()).clamp(-12., 12.).exp();
                assert!(
                    (r - reference).abs() < 1e-12,
                    "beta={beta}, x={x}, {r} vs {reference}"
                );
            }
        }
    }
}
