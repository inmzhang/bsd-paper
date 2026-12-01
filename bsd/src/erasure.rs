//! Zero-allocation 4-outcome (`I, X, Z, Y` uniform `1/4`) erasure-flag prior exporter.
//!
//! Each heralded erasure site `k` decomposes identically into two independent `p = 0.5`
//! Pauli generators `(d_x, l_x)` and `(d_z, l_z)` (whose product generates `I, X, Z, Y`
//! each with probability `1/4`).
//!
//! When a generator matches an existing static DEM column `u`, XORing `p = 0.5` into
//! `p_base[u]` sets `p_dyn[u] = 0.5` identically (`p * 0.5 + (1 - p) * 0.5 = 0.5`).
//! Unmatched generators are returned cleanly as dynamic `p = 0.5` indices for backends
//! that append per-shot columns.

pub struct ErasureEngine {
    n_flags: usize,
    n_cols: usize,
    /// Matched static column index for the X generator of each flag (`u32::MAX` if unmatched/trivial).
    x_static_col: Vec<u32>,
    /// Matched static column index for the Z generator of each flag (`u32::MAX` if unmatched/trivial).
    z_static_col: Vec<u32>,
    /// Dynamic generator ID for unmatched non-trivial X/Z generators (`u32::MAX` if matched or trivial).
    x_extra_gen: Vec<u32>,
    z_extra_gen: Vec<u32>,
    /// Static baseline priors for incremental O(|dirty|) updates.
    base_priors: Vec<f64>,

    // Reusable per-shot buffers
    col_stamp: Vec<u32>,
    gen_stamp: Vec<u32>,
    shot_gen: u32,
    dirty_cols: Vec<u32>,
    dirty_priors: Vec<f64>,
    extra_gens: Vec<u32>,
    last_dirty: Vec<u32>,
}

impl ErasureEngine {
    #[inline(always)]
    pub fn n_flags(&self) -> usize {
        self.n_flags
    }

    #[inline(always)]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_flags: usize,
        n_cols: usize,
        n_extra_gens: usize,
        x_static_col: Vec<u32>,
        z_static_col: Vec<u32>,
        x_extra_gen: Vec<u32>,
        z_extra_gen: Vec<u32>,
        base_priors: Vec<f64>,
    ) -> Result<Self, String> {
        if x_static_col.len() != n_flags
            || z_static_col.len() != n_flags
            || x_extra_gen.len() != n_flags
            || z_extra_gen.len() != n_flags
        {
            return Err("erasure generator index vectors must have length n_flags".to_string());
        }
        if base_priors.len() != n_cols {
            return Err("base_priors length must equal n_cols".to_string());
        }
        if !base_priors.iter().all(|p| (0.0..=1.0).contains(p)) {
            return Err("invalid base probability".into());
        }
        for (cols, gens) in [(&x_static_col, &x_extra_gen), (&z_static_col, &z_extra_gen)] {
            for (&col, &id) in cols.iter().zip(gens) {
                if (col != u32::MAX && col as usize >= n_cols)
                    || (id != u32::MAX && id as usize >= n_extra_gens)
                    || (col != u32::MAX && id != u32::MAX)
                {
                    return Err("invalid static or extra generator mapping".into());
                }
            }
        }
        Ok(Self {
            n_flags,
            n_cols,
            x_static_col,
            z_static_col,
            x_extra_gen,
            z_extra_gen,
            base_priors,
            col_stamp: vec![0; n_cols],
            gen_stamp: vec![0; n_extra_gens],
            shot_gen: 0,
            dirty_cols: Vec::with_capacity(64),
            dirty_priors: Vec::with_capacity(64),
            extra_gens: Vec::with_capacity(64),
            last_dirty: Vec::with_capacity(64),
        })
    }

    #[inline]
    fn next_generation(&mut self) -> u32 {
        self.shot_gen = self.shot_gen.wrapping_add(1);
        if self.shot_gen == 0 {
            self.col_stamp.fill(0);
            self.gen_stamp.fill(0);
            self.shot_gen = 1;
        }
        self.shot_gen
    }

    /// Map per-shot herald flags (`0` or `1`, length `n_flags`) to:
    /// - `(dirty_cols, dirty_priors)` where each matched static column is promoted to `0.5`
    /// - `extra_gens` (deduplicated indices of unmatched `p = 0.5` Pauli generators)
    pub fn condition_flags(&mut self, flags: &[u8]) -> (&[u32], &[f64], &[u32]) {
        debug_assert_eq!(flags.len(), self.n_flags);
        let gen = self.next_generation();
        self.dirty_cols.clear();
        self.dirty_priors.clear();
        self.extra_gens.clear();

        let n_flags = flags.len();
        let mut k = 0usize;
        while k + 8 <= n_flags {
            let mut word =
                u64::from_le_bytes(unsafe { *(flags.as_ptr().add(k) as *const [u8; 8]) });
            while word != 0 {
                let off = (word.trailing_zeros() >> 3) as usize;
                word &= !(0xFFu64 << (off << 3));
                let idx = k + off;
                for col in [self.x_static_col[idx], self.z_static_col[idx]] {
                    if col != u32::MAX {
                        let ci = col as usize;
                        if self.col_stamp[ci] != gen {
                            self.col_stamp[ci] = gen;
                            self.dirty_cols.push(col);
                        }
                    }
                }
                for gid in [self.x_extra_gen[idx], self.z_extra_gen[idx]] {
                    if gid != u32::MAX {
                        let gi = gid as usize;
                        if self.gen_stamp[gi] != gen {
                            self.gen_stamp[gi] = gen;
                            self.extra_gens.push(gid);
                        }
                    }
                }
            }
            k += 8;
        }
        while k < n_flags {
            if flags[k] != 0 {
                for col in [self.x_static_col[k], self.z_static_col[k]] {
                    if col != u32::MAX {
                        let ci = col as usize;
                        if self.col_stamp[ci] != gen {
                            self.col_stamp[ci] = gen;
                            self.dirty_cols.push(col);
                        }
                    }
                }
                for gid in [self.x_extra_gen[k], self.z_extra_gen[k]] {
                    if gid != u32::MAX {
                        let gi = gid as usize;
                        if self.gen_stamp[gi] != gen {
                            self.gen_stamp[gi] = gen;
                            self.extra_gens.push(gid);
                        }
                    }
                }
            }
            k += 1;
        }
        self.dirty_cols.sort_unstable();
        self.dirty_priors.resize(self.dirty_cols.len(), 0.5_f64);
        self.extra_gens.sort_unstable();
        (&self.dirty_cols, &self.dirty_priors, &self.extra_gens)
    }

    /// Update caller-provided `out_p` in place in O(|dirty|) time, returning active `extra_gens`.
    pub fn condition_into(&mut self, flags: &[u8], out_p: &mut [f64], reset_full: bool) -> &[u32] {
        debug_assert_eq!(out_p.len(), self.n_cols);
        if reset_full {
            out_p.copy_from_slice(&self.base_priors);
        } else {
            for &c in &self.last_dirty {
                out_p[c as usize] = self.base_priors[c as usize];
            }
        }
        self.last_dirty.clear();
        self.condition_flags(flags);
        for &c in &self.dirty_cols {
            out_p[c as usize] = 0.5_f64;
            self.last_dirty.push(c);
        }
        &self.extra_gens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_erasure_flag_conditioning_and_undo() {
        let base = vec![0.01, 0.02, 0.03, 0.04];
        let mut eng = ErasureEngine::new(
            3,
            4,
            2,
            vec![1, 3, u32::MAX],
            vec![2, u32::MAX, 1],
            vec![u32::MAX, u32::MAX, 0],
            vec![u32::MAX, 1, u32::MAX],
            base.clone(),
        )
        .unwrap();

        let mut p_buf = base.clone();
        let extra = eng.condition_into(&[1, 0, 1], &mut p_buf, false).to_vec();
        assert_eq!(p_buf, vec![0.01, 0.5, 0.5, 0.04]);
        assert_eq!(extra, vec![0]);

        // Next shot with different flag resets previous dirty columns cleanly to base_priors!
        eng.shot_gen = u32::MAX;
        let extra2 = eng.condition_into(&[0, 1, 0], &mut p_buf, false).to_vec();
        assert_eq!(p_buf, vec![0.01, 0.02, 0.03, 0.5]);
        assert_eq!(extra2, vec![1]);

        // Zero-flag shot restores everything to exact base_priors.
        let extra3 = eng.condition_into(&[0, 0, 0], &mut p_buf, false).to_vec();
        assert_eq!(p_buf, base);
        assert!(extra3.is_empty());
    }
}
