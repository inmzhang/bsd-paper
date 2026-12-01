//! Unified SIMD + sparse-cone ratio-domain BP engine for BeliefMatching.
//!
//! Uses the exact same `fearless_simd` AVX-512/AVX2/NEON dense check-group kernels
//! (`DenseGroup12`, `DenseGroupSmall`), locality-ordered variable renumbering,
//! zero-syndrome trajectory caching, and exact sparse active-cone early propagation
//! as [`crate::cavity_sp::CavityEngine`]:
//! - Parallel product-sum BP (`max_iter = 20`, undamped) over the merged DEM check matrix `D`.
//! - Early stopping as soon as the hard decision `z_post > 1` satisfies `D @ e = s`.
//! - On non-convergence, projects hyperedge posteriors `p_h = z_h / (1 + z_h)` via `H2E @ p_h`,
//!   clips to `[1e-14, 1 - 1e-14]`, and writes `-ln(p_e)` edge weights for in-place PyMatching mutation.

use crate::simd::{
    dispatch_dense_iter_undamped_heap, dispatch_dense_iter_undamped_stack, tanh_from_ab,
    DenseGroup12, DenseGroupSmall, DenseIterCtx, MAX_STACK_DEG, RATIO_LIMIT,
};
use fearless_simd::Level;

#[inline(always)]
fn syndrome_is_all_zero(s: &[u8]) -> bool {
    let (chunks, rem) = s.as_chunks::<8>();
    for c in chunks {
        if u64::from_ne_bytes(*c) != 0 {
            return false;
        }
    }
    rem.iter().all(|&b| b == 0)
}

#[inline(always)]
fn count_fired(s: &[u8]) -> usize {
    let mut count = 0usize;
    for &b in s {
        count += usize::from(b != 0);
    }
    count
}

pub struct BeliefMatchingEngine {
    pub n_checks: usize,
    pub n_vars: usize,
    pub n_edges_pm: usize,
    pub n_obs: usize,
    pub max_iter: usize,

    // CSR / CSC in locality-renumbered internal variable order
    check_ptr: Vec<usize>,
    edge_var_int: Vec<u32>,
    edge_check: Vec<u32>,
    n_tanner_edges: usize,
    var_ptr: Vec<usize>,
    var_edge: Vec<u32>,

    // Prior odds & observable masks in internal variable order (+16 sentinels = 1.0)
    z_w: Vec<f64>,
    var_obs_mask_int: Vec<u64>,

    // Hyperedge-to-matching-edge CSR (in internal variable order)
    h2e_ptr: Vec<usize>,
    h2e_var_int: Vec<u32>,

    // Shared `crate::simd` dense check-group layout
    dense_groups12: Vec<DenseGroup12>,
    dense_groups_small: Vec<DenseGroupSmall>,
    dense_edge_var: Vec<u32>,
    dense_z_c2v: Vec<f64>,
    dense_zero_z_c2v0: Vec<f64>,
    dense_tail_masks: Vec<[u64; 8]>,
    csr_to_dense: Vec<usize>,
    max_check_deg: usize,
    dense_scratch_pt: Vec<f64>,
    simd_level: Level,
    tanh_18: f64,

    // Precomputed zero-syndrome caches for exact sparse active-cone early iterations
    cached_iters: usize,
    can_use_sparse: bool,
    zero_z_c2v: Vec<f64>,
    zero_z_c2v_inv0: Vec<f64>,
    zero_z_total: Vec<f64>,
    zero_tanh: Vec<f64>,

    // Reusable per-shot workspaces (zero heap allocation in hot path)
    z_c2v: Vec<f64>,
    z_total_prev: Vec<f64>,
    z_total_cur: Vec<f64>,
    hard: Vec<u8>,
    prefix: Vec<f64>,
    local_tanh: Vec<f64>,
    check_stamp: Vec<u32>,
    next_check_stamp: Vec<u32>,
    var_stamp: Vec<u32>,
    shot_gen: u32,
    iter_gen: u32,
    next_active_checks: Vec<u32>,
    active_vars: Vec<u32>,
}

impl BeliefMatchingEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_checks: usize,
        n_vars: usize,
        n_edges_pm: usize,
        n_obs: usize,
        check_ptr: Vec<usize>,
        check_var: Vec<u32>,
        priors: Vec<f64>,
        var_obs_mask: Vec<u64>,
        h2e_ptr: Vec<usize>,
        h2e_var: Vec<u32>,
        max_iter: usize,
    ) -> Result<Self, String> {
        if check_ptr.len() != n_checks + 1 {
            return Err("check_ptr length mismatch".into());
        }
        if priors.len() != n_vars || var_obs_mask.len() != n_vars {
            return Err("priors or var_obs_mask length mismatch".into());
        }
        if h2e_ptr.len() != n_edges_pm + 1 {
            return Err("h2e_ptr length mismatch".into());
        }
        let n_tanner_edges = check_var.len();
        if check_ptr[n_checks] != n_tanner_edges || !check_ptr.is_sorted() || check_ptr[0] != 0 {
            return Err("invalid check_ptr CSR".into());
        }
        if h2e_ptr[n_edges_pm] != h2e_var.len() || !h2e_ptr.is_sorted() || h2e_ptr[0] != 0 {
            return Err("invalid h2e_ptr CSR".into());
        }

        let tanh_18 = 18.0_f64.tanh();
        let mut edge_check = vec![0u32; n_tanner_edges];
        let mut max_check_deg = 0usize;
        for c in 0..n_checks {
            let a = check_ptr[c];
            let b = check_ptr[c + 1];
            max_check_deg = max_check_deg.max(b - a);
            for e in a..b {
                let v = check_var[e] as usize;
                if v >= n_vars {
                    return Err("check_var index out of range".into());
                }
                edge_check[e] = c as u32;
            }
        }
        for &h in &h2e_var {
            if (h as usize) >= n_vars {
                return Err("h2e_var index out of range".into());
            }
        }

        // Locality-ordered variable renumbering (matching CavityEngine / JointBPEngine)
        let mut nonempty_checks: Vec<(usize, u32)> = (0..n_checks)
            .filter_map(|c| {
                let d = check_ptr[c + 1] - check_ptr[c];
                (d > 0).then_some((d, c as u32))
            })
            .collect();
        nonempty_checks.sort_unstable();

        let mut var_orig_to_int = vec![u32::MAX; n_vars];
        let mut var_int_to_orig = Vec::with_capacity(n_vars);
        for &(_, c_u32) in &nonempty_checks {
            let c = c_u32 as usize;
            for &v_u32 in &check_var[check_ptr[c]..check_ptr[c + 1]] {
                let v = v_u32 as usize;
                if var_orig_to_int[v] == u32::MAX {
                    var_orig_to_int[v] = var_int_to_orig.len() as u32;
                    var_int_to_orig.push(v as u32);
                }
            }
        }
        for (v, slot) in var_orig_to_int.iter_mut().enumerate() {
            if *slot == u32::MAX {
                *slot = var_int_to_orig.len() as u32;
                var_int_to_orig.push(v as u32);
            }
        }

        let edge_var_int: Vec<u32> = check_var
            .iter()
            .map(|&v| var_orig_to_int[v as usize])
            .collect();
        let h2e_var_int: Vec<u32> = h2e_var
            .iter()
            .map(|&h| var_orig_to_int[h as usize])
            .collect();

        // Build CSC in internal variable order
        let mut var_deg = vec![0usize; n_vars];
        for &vi in &edge_var_int {
            var_deg[vi as usize] += 1;
        }
        let mut var_ptr = vec![0usize; n_vars + 1];
        for v in 0..n_vars {
            var_ptr[v + 1] = var_ptr[v] + var_deg[v];
        }
        let mut cursor = var_ptr[..n_vars].to_vec();
        let mut var_edge = vec![0u32; n_tanner_edges];
        for (e, &vi) in edge_var_int.iter().enumerate() {
            let slot = &mut cursor[vi as usize];
            var_edge[*slot] = e as u32;
            *slot += 1;
        }

        let z0_orig: Vec<f64> = priors
            .iter()
            .map(|&p| {
                let pc = p.clamp(1e-15, 1.0 - 1e-15);
                pc / (1.0 - pc)
            })
            .collect();
        let mut z_w = Vec::with_capacity(n_vars + 16);
        let mut var_obs_mask_int = Vec::with_capacity(n_vars);
        for &vo in &var_int_to_orig {
            z_w.push(z0_orig[vo as usize]);
            var_obs_mask_int.push(var_obs_mask[vo as usize]);
        }
        z_w.resize(n_vars + 16, 1.0);

        // Pack non-empty checks into DenseGroup12 / DenseGroupSmall for `crate::simd`
        let mut dense_groups12 = Vec::new();
        let mut dense_groups_small = Vec::new();
        let mut dense_edge_var = Vec::new();
        let mut dense_tail_masks = Vec::new();
        let mut csr_to_dense = vec![0usize; n_tanner_edges];

        let mut idx = 0;
        let total_nonempty = nonempty_checks.len();
        while idx < total_nonempty {
            if idx + 12 <= total_nonempty && nonempty_checks[idx].0 == nonempty_checks[idx + 11].0 {
                let deg = nonempty_checks[idx].0;
                let edge_start = dense_edge_var.len();
                dense_edge_var.resize(edge_start + deg * 12, n_vars as u32);
                let mut checks = [n_checks as u32; 12];
                for lane in 0..12 {
                    let c_u32 = nonempty_checks[idx + lane].1;
                    checks[lane] = c_u32;
                    let a = check_ptr[c_u32 as usize];
                    for k in 0..deg {
                        let e = a + k;
                        dense_edge_var[edge_start + k * 12 + lane] = edge_var_int[e];
                        csr_to_dense[e] = edge_start + k * 12 + lane;
                    }
                }
                dense_groups12.push(DenseGroup12 {
                    #[cfg(target_arch = "x86_64")]
                    fired_bits: 0,
                    checks,
                    edge_start,
                    deg,
                });
                idx += 12;
            } else {
                let rem = total_nonempty - idx;
                let take = if rem <= 4 {
                    rem
                } else if rem >= 12 {
                    let mut split = 8;
                    for off in 1..8 {
                        if idx + off + 12 <= total_nonempty
                            && nonempty_checks[idx + off].0 == nonempty_checks[idx + off + 11].0
                        {
                            split = off;
                            break;
                        }
                    }
                    split
                } else {
                    rem.min(8)
                };
                let is_w4 = take <= 4;
                let w = if is_w4 { 4 } else { 8 };
                let chunk = &nonempty_checks[idx..idx + take];
                let mut checks = [n_checks as u32; 8];
                let mut lane_deg = [0usize; 8];
                for (lane, &(d, c)) in chunk.iter().enumerate() {
                    checks[lane] = c;
                    lane_deg[lane] = d;
                }
                let min_deg = lane_deg[..w].iter().copied().min().unwrap_or(0);
                let max_deg = lane_deg[..w].iter().copied().max().unwrap_or(0);
                let edge_start = dense_edge_var.len();
                dense_edge_var.reserve(max_deg * w);
                for _k in 0..max_deg {
                    for lane in 0..w {
                        dense_edge_var.push((n_vars + lane) as u32);
                    }
                }
                for (lane, &(d, c_u32)) in chunk.iter().enumerate() {
                    let a = check_ptr[c_u32 as usize];
                    for k in 0..d {
                        let e = a + k;
                        dense_edge_var[edge_start + k * w + lane] = edge_var_int[e];
                        csr_to_dense[e] = edge_start + k * w + lane;
                    }
                }
                let tail_mask_offset = dense_tail_masks.len();
                for k in min_deg..max_deg {
                    let mut m = [0u64; 8];
                    for lane in 0..w {
                        if k < lane_deg[lane] {
                            m[lane] = u64::MAX;
                        }
                    }
                    dense_tail_masks.push(m);
                }
                dense_groups_small.push(DenseGroupSmall {
                    #[cfg(target_arch = "x86_64")]
                    fired_bits: 0,
                    checks,
                    edge_start,
                    min_deg,
                    max_deg,
                    tail_mask_offset,
                    is_w4,
                });
                idx += take;
            }
        }
        let dense_slots = dense_edge_var.len();

        // Precompute zero-syndrome trajectory for exact sparse active-cone early iterations
        let cached_iters = if max_iter == 0 {
            0
        } else if n_tanner_edges <= 8192 {
            max_iter.min(6)
        } else {
            max_iter.min(4)
        };
        let mut zero_z_c2v = vec![1.0_f64; cached_iters * n_tanner_edges];
        let mut zero_z_total = vec![0.0_f64; cached_iters * n_vars];
        let mut zero_tanh = vec![0.0_f64; cached_iters * n_tanner_edges];

        let mut zc_cur = vec![1.0_f64; n_tanner_edges];
        let mut zt_prev = z_w[..n_vars].to_vec();
        let mut pref_tmp = vec![1.0_f64; max_check_deg + 1];
        let mut ltanh_tmp = vec![0.0_f64; max_check_deg];

        for it in 0..cached_iters {
            let e_base = it * n_tanner_edges;
            let v_base = it * n_vars;
            let mut zt_cur = z_w[..n_vars].to_vec();
            for c in 0..n_checks {
                let a = check_ptr[c];
                let b = check_ptr[c + 1];
                let deg = b - a;
                if deg == 0 {
                    continue;
                }
                pref_tmp[0] = 1.0;
                for k in 0..deg {
                    let e = a + k;
                    let v = edge_var_int[e] as usize;
                    let t = tanh_from_ab(zt_prev[v], zc_cur[e], tanh_18);
                    ltanh_tmp[k] = t;
                    pref_tmp[k + 1] = pref_tmp[k] * t;
                    zero_tanh[e_base + e] = t;
                }
                let mut suf = 1.0_f64;
                for k in (0..deg).rev() {
                    let e = a + k;
                    let pr = (pref_tmp[k] * suf).clamp(-RATIO_LIMIT, RATIO_LIMIT);
                    let zn = (1.0 - pr) / (1.0 + pr);
                    zc_cur[e] = zn;
                    zt_cur[edge_var_int[e] as usize] *= zn;
                    suf *= ltanh_tmp[k];
                }
            }
            zero_z_c2v[e_base..e_base + n_tanner_edges].copy_from_slice(&zc_cur);
            zero_z_total[v_base..v_base + n_vars].copy_from_slice(&zt_cur);
            zt_prev = zt_cur;
        }

        let zero_z_c2v_inv0: Vec<f64> = if cached_iters >= 1 {
            zero_z_c2v[..n_tanner_edges].iter().map(|&z| 1.0 / z).collect()
        } else {
            Vec::new()
        };
        let mut dense_zero_z_c2v0 = vec![1.0_f64; dense_slots];
        if cached_iters >= 1 {
            for e in 0..n_tanner_edges {
                dense_zero_z_c2v0[csr_to_dense[e]] = zero_z_c2v[e];
            }
        }

        // Sparse active-cone guarantees hard == 0 outside the cone iff all zero_z_total < 1.0
        let can_use_sparse = cached_iters >= 1
            && z_w[..n_vars].iter().all(|&z| z < 1.0)
            && zero_z_total
                .iter()
                .all(|&z| z.is_finite() && (1e-250..1.0).contains(&z))
            && zero_z_c2v_inv0
                .iter()
                .all(|&z| z.is_finite() && (1e-100..=1e100).contains(&z));

        let scratch_len = if max_check_deg > MAX_STACK_DEG {
            max_check_deg * 32
        } else {
            0
        };

        Ok(Self {
            n_checks,
            n_vars,
            n_edges_pm,
            n_obs,
            max_iter,
            check_ptr,
            edge_var_int,
            edge_check,
            n_tanner_edges,
            var_ptr,
            var_edge,
            z_w,
            var_obs_mask_int,
            h2e_ptr,
            h2e_var_int,
            dense_groups12,
            dense_groups_small,
            dense_edge_var,
            dense_z_c2v: vec![1.0; dense_slots],
            dense_zero_z_c2v0,
            dense_tail_masks,
            csr_to_dense,
            max_check_deg,
            dense_scratch_pt: vec![0.0; scratch_len],
            simd_level: Level::new(),
            tanh_18,
            cached_iters,
            can_use_sparse,
            zero_z_c2v,
            zero_z_c2v_inv0,
            zero_z_total,
            zero_tanh,
            z_c2v: vec![1.0; n_tanner_edges],
            z_total_prev: vec![1.0; n_vars + 16],
            z_total_cur: vec![1.0; n_vars + 16],
            hard: vec![0u8; n_vars],
            prefix: vec![1.0; max_check_deg.max(1) + 1],
            local_tanh: vec![0.0; max_check_deg.max(1)],
            check_stamp: vec![0; n_checks],
            next_check_stamp: vec![0; n_checks],
            var_stamp: vec![0; n_vars],
            shot_gen: 0,
            iter_gen: 0,
            next_active_checks: Vec::with_capacity(n_checks),
            active_vars: Vec::with_capacity(n_vars),
        })
    }

    #[inline]
    fn next_generation(&mut self) -> u32 {
        self.shot_gen = self.shot_gen.wrapping_add(1);
        if self.shot_gen == 0 {
            self.check_stamp.fill(0);
            self.var_stamp.fill(0);
            self.shot_gen = 1;
        }
        self.shot_gen
    }

    #[inline]
    fn next_iter_generation(&mut self) -> u32 {
        self.iter_gen = self.iter_gen.wrapping_add(1);
        if self.iter_gen == 0 {
            self.next_check_stamp.fill(0);
            self.iter_gen = 1;
        }
        self.iter_gen
    }

    #[inline]
    fn update_fired_bits(&mut self, syndrome: &[u8]) {
        #[cfg(target_arch = "x86_64")]
        {
            let fired_mask = |checks: &[u32]| {
                let mut mask = 0u32;
                for (lane, &check) in checks.iter().enumerate() {
                    let fired = syndrome.get(check as usize).is_some_and(|&b| b != 0);
                    mask |= u32::from(fired) << lane;
                }
                mask
            };
            for g in &mut self.dense_groups_small {
                g.fired_bits = fired_mask(&g.checks);
            }
            for g in &mut self.dense_groups12 {
                g.fired_bits = fired_mask(&g.checks);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = syndrome;
    }

    #[inline]
    fn run_dense_step<const IS_INIT: bool>(&mut self, syndrome: &[u8]) {
        self.z_total_cur.copy_from_slice(&self.z_w);
        let ctx = DenseIterCtx {
            #[cfg(not(target_arch = "x86_64"))]
            n_x: self.n_checks,
            tanh_18: self.tanh_18,
            contig_g15: &[],
            contig_g14: &[],
            contig_g12: &[],
            contig_g8: &[],
            contig_g6: &[],
            contig_m6x2: &[],
            contig_blocks: &[],
            contig_block_width: 0,
            contig_block_g12_end: 0,
            dense_groups12: &self.dense_groups12,
            dense_groups_small: &self.dense_groups_small,
            bv_all: std::ptr::null(),
            vars_base: self.dense_edge_var.as_ptr(),
            var_off: 0,
            z_base: self.dense_z_c2v.as_mut_ptr(),
            zero_z0_base: self.dense_zero_z_c2v0.as_ptr(),
            z_prev_ptr: self.z_total_prev.as_ptr(),
            z_cur_ptr: self.z_total_cur.as_mut_ptr(),
            tail_base: self.dense_tail_masks.as_ptr(),
            syndrome,
        };
        unsafe {
            if self.max_check_deg <= MAX_STACK_DEG {
                dispatch_dense_iter_undamped_stack::<IS_INIT>(self.simd_level, &ctx);
            } else {
                let s_pt = self.dense_scratch_pt.as_mut_ptr();
                dispatch_dense_iter_undamped_heap::<IS_INIT>(self.simd_level, &ctx, s_pt);
            }
        }
        std::mem::swap(&mut self.z_total_prev, &mut self.z_total_cur);
    }

    #[inline]
    fn check_dense_convergence(&mut self, syndrome: &[u8], impossible: bool) -> Option<u64> {
        if impossible {
            return None;
        }
        for v in 0..self.n_vars {
            let z = unsafe { *self.z_total_prev.get_unchecked(v) };
            unsafe {
                *self.hard.get_unchecked_mut(v) = u8::from(z > 1.0);
            }
        }
        for c in 0..self.n_checks {
            let a = unsafe { *self.check_ptr.get_unchecked(c) };
            let b = unsafe { *self.check_ptr.get_unchecked(c + 1) };
            let mut par = 0u8;
            for e in a..b {
                let v = unsafe { *self.edge_var_int.get_unchecked(e) as usize };
                par ^= unsafe { *self.hard.get_unchecked(v) };
            }
            if par != unsafe { *syndrome.get_unchecked(c) } {
                return None;
            }
        }
        let mut obs_mask = 0u64;
        for v in 0..self.n_vars {
            if unsafe { *self.hard.get_unchecked(v) } != 0 {
                obs_mask ^= unsafe { *self.var_obs_mask_int.get_unchecked(v) };
            }
        }
        Some(obs_mask)
    }

    /// Run parallel product-sum BP on `syndrome` using the shared SIMD + sparse-cone engine.
    pub fn decode_bp_into(
        &mut self,
        syndrome: &[u8],
        out_weights: &mut [f64],
    ) -> (bool, u64, usize) {
        debug_assert_eq!(syndrome.len(), self.n_checks);
        debug_assert_eq!(out_weights.len(), self.n_edges_pm);

        if syndrome_is_all_zero(syndrome) {
            return (true, 0, 0);
        }

        let n_edges = self.n_tanner_edges;
        let n_vars = self.n_vars;
        let tanh_18 = self.tanh_18;
        let mut impossible = false;
        for (c, &bit) in syndrome.iter().enumerate() {
            if bit != 0 && self.check_ptr[c] == self.check_ptr[c + 1] {
                impossible = true;
                break;
            }
        }

        let fired = count_fired(syndrome);
        let mut start_dense_it = 0usize;

        if self.can_use_sparse && self.max_iter >= 1 && fired * 16 < self.n_checks {
            let gen = self.next_generation();
            self.active_vars.clear();
            for (c, &s) in syndrome.iter().enumerate() {
                if s != 0 {
                    let a = self.check_ptr[c];
                    let b = self.check_ptr[c + 1];
                    if a == b {
                        continue;
                    }
                    self.check_stamp[c] = gen;
                    for e in a..b {
                        self.z_c2v[e] = self.zero_z_c2v_inv0[e];
                        let v = self.edge_var_int[e] as usize;
                        if self.var_stamp[v] != gen {
                            self.var_stamp[v] = gen;
                            self.active_vars.push(v as u32);
                        }
                    }
                }
            }

            let mut it = 0usize;
            loop {
                let e_base = it * n_edges;
                let igen = self.next_iter_generation();
                self.next_active_checks.clear();

                for &v_u32 in &self.active_vars {
                    let v = v_u32 as usize;
                    let vs = self.var_ptr[v];
                    let ve = self.var_ptr[v + 1];
                    let mut zt = self.z_w[v];
                    for &e_u32 in &self.var_edge[vs..ve] {
                        let e = e_u32 as usize;
                        let c = self.edge_check[e] as usize;
                        zt *= if self.check_stamp[c] == gen {
                            self.z_c2v[e]
                        } else {
                            self.zero_z_c2v[e_base + e]
                        };
                        if self.next_check_stamp[c] != igen {
                            self.next_check_stamp[c] = igen;
                            self.next_active_checks.push(c as u32);
                        }
                    }
                    if !zt.is_finite() {
                        zt = 1e300;
                    }
                    self.z_total_prev[v] = zt;
                }

                // Exact sparse syndrome check on active cone
                if !impossible {
                    let mut conv = true;
                    for &c_u32 in &self.next_active_checks {
                        let c = c_u32 as usize;
                        let a = self.check_ptr[c];
                        let b = self.check_ptr[c + 1];
                        let mut par = 0u8;
                        for &v_u32 in &self.edge_var_int[a..b] {
                            let v = v_u32 as usize;
                            if self.var_stamp[v] == gen && self.z_total_prev[v] > 1.0 {
                                par ^= 1;
                            }
                        }
                        if par != syndrome[c] {
                            conv = false;
                            break;
                        }
                    }
                    if conv {
                        let mut obs_mask = 0u64;
                        for &v_u32 in &self.active_vars {
                            let v = v_u32 as usize;
                            if self.z_total_prev[v] > 1.0 {
                                obs_mask ^= self.var_obs_mask_int[v];
                            }
                        }
                        return (true, obs_mask, it + 1);
                    }
                }

                let next_it = it + 1;
                if next_it >= self.max_iter {
                    // Finished all max_iter steps inside sparse cone without converging;
                    // materialize full z_total_prev for edge projection.
                    let v_base = it * n_vars;
                    for v in 0..n_vars {
                        if self.var_stamp[v] != gen {
                            self.z_total_prev[v] = self.zero_z_total[v_base + v];
                        }
                    }
                    start_dense_it = self.max_iter;
                    break;
                }

                if next_it >= self.cached_iters || self.next_active_checks.len() * 4 >= self.n_checks
                {
                    if next_it > 1 {
                        for c in 0..self.n_checks {
                            let a = self.check_ptr[c];
                            let b = self.check_ptr[c + 1];
                            if self.check_stamp[c] == gen {
                                for e in a..b {
                                    self.dense_z_c2v[self.csr_to_dense[e]] = self.z_c2v[e];
                                }
                            } else {
                                for e in a..b {
                                    self.dense_z_c2v[self.csr_to_dense[e]] =
                                        self.zero_z_c2v[e_base + e];
                                }
                            }
                        }
                    }
                    let v_base = it * n_vars;
                    for v in 0..n_vars {
                        if self.var_stamp[v] != gen {
                            self.z_total_prev[v] = self.zero_z_total[v_base + v];
                        }
                    }
                    self.z_total_prev[n_vars..n_vars + 16].fill(1.0);
                    start_dense_it = next_it;
                    break;
                }

                // Sparse check pass for iteration `next_it`
                let next_e_base = next_it * n_edges;
                for &c_u32 in &self.next_active_checks {
                    let c = c_u32 as usize;
                    let a = self.check_ptr[c];
                    let b = self.check_ptr[c + 1];
                    let deg = b - a;
                    let was_active = self.check_stamp[c] == gen;
                    let sign = if syndrome[c] != 0 { -1.0_f64 } else { 1.0_f64 };
                    let pref = &mut self.prefix[..=deg];
                    let ltanh = &mut self.local_tanh[..deg];
                    pref[0] = sign;
                    if !was_active {
                        self.z_c2v[a..b].copy_from_slice(&self.zero_z_c2v[e_base + a..e_base + b]);
                    }
                    let z_c2v_c = &mut self.z_c2v[a..b];
                    let evar_c = &self.edge_var_int[a..b];
                    for k in 0..deg {
                        let v = evar_c[k] as usize;
                        let t = if self.var_stamp[v] == gen {
                            tanh_from_ab(self.z_total_prev[v], z_c2v_c[k], tanh_18)
                        } else {
                            self.zero_tanh[next_e_base + a + k]
                        };
                        ltanh[k] = t;
                        pref[k + 1] = pref[k] * t;
                    }
                    let mut suffix = 1.0_f64;
                    for k in (0..deg).rev() {
                        let pr = (pref[k] * suffix).clamp(-RATIO_LIMIT, RATIO_LIMIT);
                        z_c2v_c[k] = (1.0 - pr) / (1.0 + pr);
                        suffix *= ltanh[k];
                    }
                }
                for &c_u32 in &self.next_active_checks {
                    let c = c_u32 as usize;
                    if self.check_stamp[c] != gen {
                        self.check_stamp[c] = gen;
                        let a = self.check_ptr[c];
                        let b = self.check_ptr[c + 1];
                        for &v_u32 in &self.edge_var_int[a..b] {
                            let v = v_u32 as usize;
                            if self.var_stamp[v] != gen {
                                self.var_stamp[v] = gen;
                                self.active_vars.push(v_u32);
                            }
                        }
                    }
                }
                it = next_it;
            }
        } else {
            self.z_total_prev.copy_from_slice(&self.z_w);
            self.dense_z_c2v.fill(1.0);
        }

        if start_dense_it < self.max_iter {
            self.update_fired_bits(syndrome);
            let mut it = start_dense_it;
            if it == 1 {
                self.run_dense_step::<true>(syndrome);
                if let Some(obs_mask) = self.check_dense_convergence(syndrome, impossible) {
                    return (true, obs_mask, 2);
                }
                it += 1;
            }
            while it < self.max_iter {
                self.run_dense_step::<false>(syndrome);
                if let Some(obs_mask) = self.check_dense_convergence(syndrome, impossible) {
                    return (true, obs_mask, it + 1);
                }
                it += 1;
            }
        }

        // Non-converged: project hyperedge posteriors p_h = z / (1 + z) onto matching edges via H2E @ p_h
        for e in 0..self.n_edges_pm {
            let hs = unsafe { *self.h2e_ptr.get_unchecked(e) };
            let he = unsafe { *self.h2e_ptr.get_unchecked(e + 1) };
            let mut ps_e = 0.0_f64;
            for idx in hs..he {
                let h = unsafe { *self.h2e_var_int.get_unchecked(idx) as usize };
                let z = unsafe { *self.z_total_prev.get_unchecked(h) };
                let ps_h = if z <= 1.0 {
                    z / (1.0 + z)
                } else if z.is_finite() {
                    1.0 / (1.0 + 1.0 / z)
                } else {
                    1.0
                };
                ps_e += ps_h;
            }
            let pe_clamped = ps_e.clamp(1e-14, 1.0 - 1e-14);
            unsafe {
                *out_weights.get_unchecked_mut(e) = -pe_clamped.ln();
            }
        }
        (false, 0, self.max_iter)
    }
}
