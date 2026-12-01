//! ARM64 NEON specializations for [`BSDSimd`].

use fearless_simd::{f64x2, prelude::*};

use super::BSDSimd;

impl BSDSimd for fearless_simd::Neon {
    #[inline(always)]
    unsafe fn gather_f64s(self, base: *const f64, vars: *const u32) -> Self::f64s {
        f64x2::simd_from(
            self,
            [*base.add(*vars as usize), *base.add(*vars.add(1) as usize)],
        )
    }

    #[inline(always)]
    unsafe fn load_m6x2_a(self, z_prev: *const f64, bvk: *const u32, u: usize) -> Self::f64s {
        self.load_f64x2(z_prev.add(*bvk.add(u) as usize))
    }

    #[inline(always)]
    unsafe fn scatter_m6x2_mul(self, z_cur: *mut f64, bvk: *const u32, u: usize, val: Self::f64s) {
        let cp = z_cur.add(*bvk.add(u) as usize);
        let cur = self.load_f64x2(cp);
        self.store_f64x2(cp, cur * val);
    }

    #[inline(always)]
    unsafe fn store_dirty_bytes(self, dfp_ptr: *mut u8, mask_bits: u64) {
        const LUT2: [u16; 4] = [0x0000, 0x00FF, 0xFF00, 0xFFFF];
        *(dfp_ptr as *mut u16) = *LUT2.get_unchecked((mask_bits & 3) as usize);
    }
}
