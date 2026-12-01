//! Damped sum-product over the opposite-sector factor graph. Half damping can be
//! evaluated in odds space: a check sends (1-p)/(1+p) for signed tanh product
//! p, and damping takes the geometric mean of the old and new messages.
//! The check product clamp bounds |LLR| below 36. With at most 14 incoming
//! messages and |log(prior odds)| <= log(1e20), products and reciprocals
//! stay within the normal f64 range. Other parameters use the LLR kernel.

use crate::simd::{
    dispatch_dense_iter_heap, dispatch_dense_iter_stack, dispatch_finish_bridges_sd_packed,
    dispatch_pull_dirty_z_packed, dispatch_readout_beta1, dispatch_readout_beta_general,
    dispatch_zchain_export, prefers_contig15, tanh_from_ab, BridgeExportCtx, ContigBlock,
    ContigGroup, DenseGroup12, DenseGroupSmall, DenseIterCtx, MultiContig6x2, ReadoutBeta1Ctx,
    ReadoutBetaGeneralCtx, SdCoeffs, SdScalar, TailBucket, ZChainCompact, ZChainExportCtx,
    ZChainExportPlan, MAX_STACK_DEG, RATIO_LIMIT,
};
use fearless_simd::Level;
use std::collections::HashMap;

#[inline(always)]
pub fn xor_prob(p: f64, q: f64) -> f64 {
    p * (1.0 - q) + (1.0 - p) * q
}

#[inline(always)]
#[cfg(test)]
fn logaddexp(a: f64, b: f64) -> f64 {
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let d = lo - hi;
    if d < -36.0 {
        return hi;
    }
    hi + d.exp().ln_1p()
}

#[inline(always)]
#[cfg(test)]
fn expit(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline(always)]
fn tanh_half_clamped(v: f64, tanh_18: f64) -> f64 {
    let x = 0.5 * v;
    if x >= 18.0 {
        tanh_18
    } else if x <= -18.0 {
        -tanh_18
    } else {
        x.tanh()
    }
}

#[inline(always)]
fn two_atanh_clamped(prod: f64, two_atanh_max: f64) -> f64 {
    const LIMIT: f64 = 1.0 - 1e-15;
    if prod >= LIMIT {
        two_atanh_max
    } else if prod <= -LIMIT {
        -two_atanh_max
    } else {
        (2.0 * prod.abs().atanh()).copysign(prod)
    }
}

/// Exact algebraic bridge probability given cavity odds `r = exp(log_c[f])`,
/// competing-bridge probability `c`, and bridge prior `b`.
/// Equivalent to `expit(logit(b) + odd_j - even_j)` with ZERO transcendental calls.
#[inline(always)]
fn bridge_prob_from_ratio(r: f64, c: f64, one_minus_c: f64, b: f64, one_minus_b: f64) -> f64 {
    let num = b * (one_minus_c * r + c);
    let den = one_minus_b * (one_minus_c + c * r);
    num / (num + den)
}

/// Standalone competing-bridge / bridge-XOR prior recomputation helper.
pub fn recompute_priors_slice(
    dirty: &[u32],
    p_base_z: &[f64],
    bridge_ptr: &[usize],
    bridge_by_z: &[u32],
    bridge_probs: &[f64],
    out: &mut [f64],
) {
    assert_eq!(dirty.len(), out.len());
    for (idx, &col_u32) in dirty.iter().enumerate() {
        let col = col_u32 as usize;
        let mut p = p_base_z[col];
        let start = bridge_ptr[col];
        let end = bridge_ptr[col + 1];
        for &b in &bridge_by_z[start..end] {
            p = xor_prob(p, bridge_probs[b as usize]);
        }
        out[idx] = p;
    }
}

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

pub struct CavityEngine {
    // Opposite-sector factor graph (CSR + CSC in internal locality-permuted variable order)
    n_x: usize,
    n_fp: usize,
    n_z_cols: usize,
    n_edges: usize,
    check_ptr: Vec<usize>,
    edge_var: Vec<u32>,     // original var IDs (for LLR fallback)
    edge_var_int: Vec<u32>, // internal locality-ordered var IDs
    edge_check: Vec<u32>,
    var_ptr: Vec<usize>, // CSC in internal var order
    var_edge: Vec<u32>,
    var_orig_to_int: Vec<u32>,
    x_weights: Vec<f64>, // original var order
    z_w: Vec<f64>,       // internal var order (+16 sentinels = 1.0)
    z_w_inv: Vec<f64>,   // internal var order (+16 sentinels = 1.0)

    // Interleaved SIMD check-group dense layout:
    // Time-contiguous chains (W=15/14/12/8/6, M6x2) + block-interleaved boundary G12s + general W=12/8/4
    contig_g15: Vec<ContigGroup<15>>,
    contig_g14: Vec<ContigGroup<14>>,
    contig_g12: Vec<ContigGroup<12>>,
    contig_g8: Vec<ContigGroup<8>>,
    contig_g6: Vec<ContigGroup<6>>,
    contig_m6x2: Vec<MultiContig6x2>,
    contig_base_vars: Vec<u32>,
    contig_blocks: Vec<ContigBlock>, // if non-empty, interleaves one contig width with boundary G12s
    contig_block_width: u8,          // 15, 14, 12, 8, or 6 when contig_blocks is non-empty
    contig_block_g12_end: usize,     // first index in dense_groups12 not covered by contig_blocks
    dense_groups12: Vec<DenseGroup12>,
    dense_groups_small: Vec<DenseGroupSmall>,
    dense_edge_var: Vec<u32>, // internal var IDs (for dense_groups12/small; edge_start indices into dense_z_c2v)
    dense_g_var_off: usize,   // edge_start offset of first dense_edge_var slot inside dense_z_c2v
    dense_z_c2v: Vec<f64>,    // [dense_slots] unified across contig + G12 + small!
    dense_zero_z_c2v0: Vec<f64>, // [dense_slots] (inv computed on-the-fly for fired checks)
    dense_tail_masks: Vec<[u64; 8]>,
    csr_to_dense: Vec<usize>, // CSR edge e -> dense slot index in dense_z_c2v
    max_check_deg: usize,
    dense_scratch_pt: Vec<f64>,
    dense_scratch_zold: Vec<f64>,

    // Primary-sector & bridge tables (Walsh-Hadamard (S, D) LUT + packed u32 bridges + time-vectorized ZChains!)
    p_base_sd: Vec<[f64; 2]>, // [1.0, 1.0 - 2*p_base]
    bridge_lut: Vec<SdCoeffs>,
    bridge_packed: Vec<u32>, // (fp_int: u16) | ((cid: u16) << 16) when use_packed_bridges
    bridge_ptr_u32: Vec<u32>, // u32 CSR offsets when use_packed_bridges
    bridge_fp: Vec<u32>,     // fallback when !use_packed_bridges
    bridge_cid: Vec<u32>,    // fallback when !use_packed_bridges
    bridge_ptr: Vec<usize>,
    use_packed_bridges: bool,
    use_pull_dirty: bool,
    max_z_bridge_deg: usize,
    fp_to_zw_ptr: Vec<u32>, // SoA compressed (word, mask) dirty bitset marks per fp_int
    fp_to_zw_word: Vec<u32>,
    fp_to_zw_mask: Vec<u64>,
    zchain_plan: Option<ZChainExportPlan>,
    p_tmp: Vec<f64>,
    tail_dirty_idx: Vec<u32>,

    // Runtime-dispatched SIMD level (cached once at construction)
    simd_level: Level,

    // Hyperparameters & platform-exact constants
    beta_cal: f64,
    damping: f64,
    pub(crate) iterations: usize,
    dirty_tol: f64,
    use_ratio_domain: bool,
    use_sq_last_iter: bool,
    beta_is_one: bool,
    zero_z_total0_safe: bool,
    raw_min: f64,
    raw_max: f64,
    #[cfg(target_arch = "x86_64")]
    pow_table: Option<crate::simd::PowTable>,
    raw_sq_min: f64,
    raw_sq_max: f64,
    e_neg12: f64,
    e_pos12: f64,
    tanh_18: f64,
    two_atanh_max: f64,

    // Precomputed zero-syndrome baseline & early-iteration sparse caches
    log_c_zero: Vec<f64>, // original var order (read-only accessor)
    r_zero_lo: Vec<f64>,  // internal var order (for beta == 1.0)
    r_zero_hi: Vec<f64>,  // internal var order (for beta == 1.0)
    raw_zero_lo: Vec<f64>, // internal var order (for beta != 1.0, branchless dirty test)
    raw_zero_hi: Vec<f64>, // internal var order (for beta != 1.0, branchless dirty test)
    raw_zero_lo_sq: Vec<f64>, // squared thresholds for sqrt-free final-iter readout (beta != 1.0)
    raw_zero_hi_sq: Vec<f64>,
    quiet: Vec<f64>,
    quiet_weights: Vec<f64>,
    cached_iters: usize,
    zero_c2v: Vec<f64>,           // first check pass, LLR domain
    zero_z_c2v: Vec<f64>,         // [cached_iters * n_edges] (ratio domain, CSR order)
    zero_z_c2v_inv0: Vec<f64>,    // [n_edges] = 1.0 / zero_z_c2v[0..n_edges]
    zero_z_c2v_inv_sq0: Vec<f64>, // [n_edges] = (1.0 / zero_z_c2v[0..n_edges])^2
    zero_z_total: Vec<f64>,       // [cached_iters * n_fp] (internal var order)
    zero_tanh: Vec<f64>,          // [cached_iters * n_edges]
    zero_total_final: Vec<f64>,   // [n_fp] original var order at self.iterations
    zero_r_final: Vec<f64>,       // [n_fp] internal var order = exp(zero_log_c_final[v])
    zero_always_dirty: Vec<u32>,  // internal var IDs

    // Reusable per-shot workspaces (zero heap allocation in hot path)
    v2c: Vec<f64>,
    c2v: Vec<f64>,
    total: Vec<f64>,
    w_plus_tot: Vec<f64>,
    z_c2v: Vec<f64>,        // CSR order (for sparse path)
    z_total_prev: Vec<f64>, // internal var order (+16 sentinels = 1.0)
    z_total_cur: Vec<f64>,  // internal var order (+16 sentinels = 1.0)
    prefix: Vec<f64>,
    local_tanh: Vec<f64>,
    cav_r: Vec<f64>,         // internal var order (+24 sentinels = 1.0)
    dirty_fp: Vec<u8>,       // dense pull mode: 1 byte per internal fp (+24 pad)
    dirty_fp_list: Vec<u32>, // dense push mode: branchlessly compacted dirty fp list (+4 pad)
    check_stamp: Vec<u32>,
    next_check_stamp: Vec<u32>,
    var_stamp: Vec<u32>,    // internal var order
    dirty_z_bits: Vec<u64>, // compact 1-bit-per-Z-column dirty set
    shot_gen: u32,
    iter_gen: u32,
    next_active_checks: Vec<u32>,
    active_vars: Vec<u32>, // internal var IDs
    dirty_z: Vec<u32>,
    dirty_p: Vec<f64>,
    last_dirty: Vec<u32>,
    last_dirty_weights: bool,
    pinned_external_ptr: usize,
    last_external_dirty: Vec<u32>,
    p_dyn_buf: Vec<f64>,
    log_w_buf: Vec<f64>,
}

#[inline(always)]
fn mark_word_masks_soa(dirty_z_bits: &mut [u64], words: &[u32], masks: &[u64]) {
    debug_assert_eq!(words.len(), masks.len());
    for (&word, &mask) in words.iter().zip(masks.iter()) {
        // SAFETY: `word` is validated `< dirty_z_bits.len()` in `new()`.
        unsafe {
            *dirty_z_bits.get_unchecked_mut(word as usize) |= mask;
        }
    }
}

/// 2-way parallel (lo32 / hi32) sorted extraction of set bit indices from `dirty_z_bits`.
#[inline(always)]
fn collect_dirty_2way(dirty_z_bits: &[u64], dirty_z: &mut Vec<u32>, n_z_cols: usize) {
    dirty_z.clear();
    dirty_z.reserve(n_z_cols + 4);
    unsafe {
        let out_ptr = dirty_z.as_mut_ptr();
        let mut len = 0usize;
        for (word_idx, &w) in dirty_z_bits.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let base = (word_idx << 6) as u32;
            let mut lo = w as u32;
            let mut hi = (w >> 32) as u32;
            let n_lo = lo.count_ones() as usize;
            let mut plo = out_ptr.add(len);
            let mut phi = plo.add(n_lo);
            let base_hi = base + 32;
            while lo != 0 && hi != 0 {
                *plo = base + lo.trailing_zeros();
                plo = plo.add(1);
                lo &= lo - 1;
                *phi = base_hi + hi.trailing_zeros();
                phi = phi.add(1);
                hi &= hi - 1;
            }
            while lo != 0 {
                *plo = base + lo.trailing_zeros();
                plo = plo.add(1);
                lo &= lo - 1;
            }
            while hi != 0 {
                *phi = base_hi + hi.trailing_zeros();
                phi = phi.add(1);
                hi &= hi - 1;
            }
            len += w.count_ones() as usize;
        }
        dirty_z.set_len(len);
    }
}

impl CavityEngine {
    #[inline(always)]
    pub fn n_x(&self) -> usize {
        self.n_x
    }

    #[inline(always)]
    pub fn n_fp(&self) -> usize {
        self.n_fp
    }

    #[inline(always)]
    pub fn n_z_cols(&self) -> usize {
        self.n_z_cols
    }

    #[inline(always)]
    pub fn log_c_zero(&self) -> &[f64] {
        &self.log_c_zero
    }

    #[inline(always)]
    pub fn quiet(&self) -> &[f64] {
        &self.quiet
    }

    #[inline(always)]
    pub fn quiet_weights(&self) -> &[f64] {
        &self.quiet_weights
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_x: usize,
        n_fp: usize,
        n_z_cols: usize,
        check_ptr: Vec<usize>,
        edge_var: Vec<u32>,
        x_weights: Vec<f64>,
        p_pure: Vec<f64>,
        p_base_z: Vec<f64>,
        bridge_fp: Vec<u32>,
        bridge_z: Vec<u32>,
        bridge_p: Vec<f64>,
        bridge_ptr: Vec<usize>,
        bridge_by_z: Vec<u32>,
        beta_cal: f64,
        damping: f64,
        iterations: usize,
        zero_iterations: usize,
        dirty_tol: f64,
    ) -> Result<Self, String> {
        if check_ptr.len().checked_sub(1) != Some(n_x) {
            return Err(format!(
                "check_ptr len {} != n_x + 1 ({})",
                check_ptr.len(),
                n_x.saturating_add(1)
            ));
        }
        let n_edges = check_ptr[n_x];
        if edge_var.len() != n_edges {
            return Err(format!(
                "edge_var len {} != check_ptr[n_x] ({})",
                edge_var.len(),
                n_edges
            ));
        }
        if x_weights.len() != n_fp || p_pure.len() != n_fp {
            return Err("x_weights and p_pure must have length n_fp".to_string());
        }
        if p_base_z.len() != n_z_cols || bridge_ptr.len().checked_sub(1) != Some(n_z_cols) {
            return Err("p_base_z / bridge_ptr mismatch with n_z_cols".to_string());
        }
        let n_bridges = bridge_p.len();
        if bridge_fp.len() != n_bridges
            || bridge_z.len() != n_bridges
            || bridge_by_z.len() != n_bridges
        {
            return Err("bridge arrays must have equal length".to_string());
        }
        if !(beta_cal > 0.0 && beta_cal <= 1.0) {
            return Err("beta_cal must lie in (0, 1]".to_string());
        }

        if check_ptr[0] != 0
            || !check_ptr.is_sorted()
            || bridge_ptr[0] != 0
            || !bridge_ptr.is_sorted()
            || bridge_ptr[n_z_cols] != n_bridges
        {
            return Err("invalid CSR offsets".into());
        }
        let mut seen = vec![false; n_bridges];
        for (u, range) in bridge_ptr.windows(2).enumerate() {
            for &j in &bridge_by_z[range[0]..range[1]] {
                let j = j as usize;
                if bridge_z.get(j).copied() != Some(u as u32) || seen[j] {
                    return Err("inconsistent bridge index".into());
                }
                seen[j] = true;
            }
        }
        if !x_weights.iter().all(|w| w.is_finite())
            || !p_pure
                .iter()
                .chain(&p_base_z)
                .chain(&bridge_p)
                .all(|p| (0.0..=1.0).contains(p))
            || !(0.0..=1.0).contains(&damping)
            || !dirty_tol.is_finite()
            || dirty_tol < 0.0
        {
            return Err("invalid weights, probabilities, damping or dirty tolerance".into());
        }

        let e_neg12 = (-12.0_f64).exp();
        let e_pos12 = (12.0_f64).exp();
        let tanh_18 = 18.0_f64.tanh();
        let two_atanh_max = 2.0 * (1.0_f64 - 1e-15).atanh();

        // Validate edge_var and gather check/variable degrees.
        let mut edge_check = vec![0u32; n_edges];
        let mut var_deg_orig = vec![0usize; n_fp];
        let mut max_check_deg = 0usize;
        for c in 0..n_x {
            let a = check_ptr[c];
            let b = check_ptr[c + 1];
            max_check_deg = max_check_deg.max(b - a);
            for e in a..b {
                edge_check[e] = c as u32;
                let v = edge_var[e] as usize;
                if v >= n_fp {
                    return Err(format!("edge_var[{e}] = {v} >= n_fp ({n_fp})"));
                }
                var_deg_orig[v] += 1;
            }
        }
        let max_var_deg = var_deg_orig.iter().copied().max().unwrap_or(0);

        let z_w_orig: Vec<f64> = x_weights.iter().map(|&w| (-w).exp()).collect();
        let z_w_safe = z_w_orig
            .iter()
            .all(|&z| z.is_finite() && (1e-20..=1e20).contains(&z));
        let use_ratio_domain = (damping - 0.5).abs() == 0.0 && max_var_deg <= 14 && z_w_safe;
        let beta_is_one = (beta_cal - 1.0).abs() == 0.0;

        // Detect exact time-translation symmetry (topology-only, zero circuit-specific hardcoding)
        // for repeated-round QEC graphs to enable contiguous vector loads/stores and Z-chain export.
        let mut best_s = 0usize;
        let mut next_twin = Vec::new();
        let mut time_chains_active = false;
        if use_ratio_domain && n_x >= 36 && max_check_deg <= MAX_STACK_DEG {
            let mut var_checks: Vec<Vec<u32>> = vec![Vec::new(); n_fp];
            for c in 0..n_x {
                for &v in &edge_var[check_ptr[c]..check_ptr[c + 1]] {
                    var_checks[v as usize].push(c as u32);
                }
            }
            let mut sig_to_var: HashMap<&[u32], u32> = HashMap::with_capacity(n_fp);
            for (v, cs) in var_checks.iter().enumerate() {
                if !cs.is_empty() {
                    sig_to_var.insert(cs.as_slice(), v as u32);
                }
            }
            let mut best_pairs = 0usize;
            let mut sh_buf = Vec::with_capacity(max_var_deg);
            for s in 6..=(n_x / 4).min(512) {
                if !n_x.is_multiple_of(s) {
                    continue;
                }
                let mut same_deg = 0usize;
                for c in 0..(n_x - s) {
                    let d1 = check_ptr[c + 1] - check_ptr[c];
                    if d1 >= 5 && d1 == check_ptr[c + s + 1] - check_ptr[c + s] {
                        same_deg += 1;
                    }
                }
                if same_deg < n_x / 3 {
                    continue;
                }
                let mut exact = 0usize;
                for c in 0..(n_x - s) {
                    let a = check_ptr[c];
                    let b = check_ptr[c + 1];
                    if b - a < 5 || b - a != check_ptr[c + s + 1] - check_ptr[c + s] {
                        continue;
                    }
                    let ok = edge_var[a..b].iter().all(|&v| {
                        sh_buf.clear();
                        sh_buf.extend(var_checks[v as usize].iter().map(|&x| x + s as u32));
                        sig_to_var.contains_key(sh_buf.as_slice())
                    });
                    if ok {
                        exact += 1;
                    }
                }
                if exact > best_pairs {
                    best_pairs = exact;
                    best_s = s;
                }
            }
            if best_pairs >= n_x / 3 && best_s > 0 {
                next_twin = vec![u32::MAX; n_fp];
                let mut used_next = vec![false; n_fp];
                for v in 0..n_fp {
                    if var_checks[v].is_empty() {
                        continue;
                    }
                    sh_buf.clear();
                    sh_buf.extend(var_checks[v].iter().map(|&x| x + best_s as u32));
                    if let Some(&v2) = sig_to_var.get(sh_buf.as_slice()) {
                        if v2 as usize != v && !used_next[v2 as usize] {
                            next_twin[v] = v2;
                            used_next[v2 as usize] = true;
                        }
                    }
                }
                time_chains_active = true;
            }
        }

        // Renumber variables:
        // - When time-chains are active: chain variables consecutively (v, v+S, ...) in spatial
        //   stabilizer-first-appearance order (`st = 0..best_s`) for L1D-hot contiguous vectors.
        // - Otherwise: first-appearance order across checks sorted by `(degree, check_id)`.
        let mut var_orig_to_int = vec![u32::MAX; n_fp];
        let mut var_int_to_orig = Vec::with_capacity(n_fp);
        if time_chains_active {
            let mut has_prev = vec![false; n_fp];
            for &nt in &next_twin {
                if nt != u32::MAX {
                    has_prev[nt as usize] = true;
                }
            }
            let mut head_of = vec![0usize; n_fp];
            for (v, &hp) in has_prev.iter().enumerate() {
                if !hp {
                    let mut x = v as u32;
                    while x != u32::MAX {
                        head_of[x as usize] = v;
                        x = next_twin[x as usize];
                    }
                }
            }
            let rounds = n_x / best_s;
            let mut seen_head = vec![false; n_fp];
            for st in 0..best_s {
                for t in 0..rounds {
                    let c = st + t * best_s;
                    for &v in &edge_var[check_ptr[c]..check_ptr[c + 1]] {
                        let h = head_of[v as usize];
                        if !seen_head[h] {
                            seen_head[h] = true;
                            let mut x = h as u32;
                            while x != u32::MAX {
                                var_orig_to_int[x as usize] = var_int_to_orig.len() as u32;
                                var_int_to_orig.push(x);
                                x = next_twin[x as usize];
                            }
                        }
                    }
                }
            }
            for v in 0..n_fp {
                if !has_prev[v] && !seen_head[v] {
                    let mut x = v as u32;
                    while x != u32::MAX {
                        var_orig_to_int[x as usize] = var_int_to_orig.len() as u32;
                        var_int_to_orig.push(x);
                        x = next_twin[x as usize];
                    }
                }
            }
            debug_assert_eq!(var_int_to_orig.len(), n_fp);
        } else {
            let mut nonempty_checks: Vec<(usize, u32)> = (0..n_x)
                .filter_map(|c| {
                    let d = check_ptr[c + 1] - check_ptr[c];
                    (d > 0).then_some((d, c as u32))
                })
                .collect();
            nonempty_checks.sort_unstable();
            for &(_, c_u32) in &nonempty_checks {
                let c = c_u32 as usize;
                for &v_u32 in &edge_var[check_ptr[c]..check_ptr[c + 1]] {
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
        }

        let edge_var_int: Vec<u32> = edge_var
            .iter()
            .map(|&v| var_orig_to_int[v as usize])
            .collect();

        // Build CSC (var_ptr, var_edge) in internal variable order.
        let mut var_deg = vec![0usize; n_fp];
        for &v in &edge_var_int {
            var_deg[v as usize] += 1;
        }
        let mut var_ptr = vec![0usize; n_fp + 1];
        for v in 0..n_fp {
            var_ptr[v + 1] = var_ptr[v] + var_deg[v];
        }
        let mut var_cursor = var_ptr[..n_fp].to_vec();
        let mut var_edge = vec![0u32; n_edges];
        for (e, &v) in edge_var_int.iter().enumerate() {
            let v = v as usize;
            var_edge[var_cursor[v]] = e as u32;
            var_cursor[v] += 1;
        }

        // Pack interleaved SIMD check groups into unified `dense_z_c2v` slot space:
        // 1. Time-contiguous chains (W = 15/14, 12, 8, 6, or MultiContig6x2) when time-symmetry holds.
        // 2. Block-interleaved boundary DenseGroup12s paired with each 12-stabilizer contig block.
        // 3. Remaining non-empty checks in homogeneous DenseGroup12 + general DenseGroupSmall (W=8/4).
        let simd_level = Level::new();
        let prefer_contig15 = prefers_contig15(simd_level);
        let mut contig_g15: Vec<ContigGroup<15>> = Vec::new();
        let mut contig_g14 = Vec::new();
        let mut contig_g12 = Vec::new();
        let mut contig_g8 = Vec::new();
        let mut contig_g6 = Vec::new();
        let mut contig_m6x2 = Vec::new();
        let mut contig_base_vars = Vec::new();
        let mut contig_blocks = Vec::new();
        let mut contig_block_width = 0u8;
        let mut contig_block_g12_end = 0usize;
        let mut dense_groups12 = Vec::new();
        let mut dense_groups_small = Vec::new();
        let mut dense_edge_var = Vec::new();
        let mut dense_tail_masks = Vec::new();
        let mut csr_to_dense = vec![0usize; n_edges];
        let mut used_check = vec![false; n_x];
        let mut dense_slots = 0usize;

        if time_chains_active {
            let rounds = n_x / best_s;
            let mut lane_maps: Vec<HashMap<u32, usize>> = Vec::new();
            let try_build_contig = |c0: usize,
                                    w: usize,
                                    used: &[bool],
                                    lane_maps: &mut Vec<HashMap<u32, usize>>|
             -> Option<(Vec<u32>, Vec<u32>, Vec<usize>)> {
                let t0 = c0 / best_s;
                if t0 + w > rounds {
                    return None;
                }
                let deg = check_ptr[c0 + 1] - check_ptr[c0];
                if deg < 5 {
                    return None;
                }
                for l in 0..w {
                    let cl = c0 + l * best_s;
                    if used[cl] || check_ptr[cl + 1] - check_ptr[cl] != deg {
                        return None;
                    }
                }
                let a0 = check_ptr[c0];
                let b0 = check_ptr[c0 + 1];
                // Verify every variable v0 in check c0 has an unbroken time-chain of length >= w
                for &v0 in &edge_var[a0..b0] {
                    let mut x = v0;
                    for _ in 1..w {
                        x = next_twin[x as usize];
                        if x == u32::MAX {
                            return None;
                        }
                    }
                }
                // Verify exact 1-to-1 CSR edge matching for every lane l and collect base_vars + csr_edges
                lane_maps.clear();
                for l in 0..w {
                    let cl = c0 + l * best_s;
                    let mut m = HashMap::with_capacity(deg);
                    let start_e = check_ptr[cl];
                    for (off_e, &vi) in edge_var_int[start_e..check_ptr[cl + 1]].iter().enumerate()
                    {
                        if m.insert(vi, start_e + off_e).is_some() {
                            return None; // duplicate var in check
                        }
                    }
                    lane_maps.push(m);
                }
                let mut chs = Vec::with_capacity(w);
                for l in 0..w {
                    chs.push((c0 + l * best_s) as u32);
                }
                let mut bvs = Vec::with_capacity(deg);
                let mut edges = Vec::with_capacity(deg * w);
                for &v0_int in &edge_var_int[a0..b0] {
                    bvs.push(v0_int);
                    for (l, lmap) in lane_maps.iter().enumerate() {
                        let &el = lmap.get(&(v0_int + l as u32))?;
                        edges.push(el);
                    }
                }
                Some((chs, bvs, edges))
            };

            for st in 0..best_s {
                let mut t = 0;
                while t < rounds {
                    let c0 = st + t * best_s;
                    if prefer_contig15 {
                        if let Some((chs, bvs, edges)) =
                            try_build_contig(c0, 15, &used_check, &mut lane_maps)
                        {
                            let deg = bvs.len();
                            let es = dense_slots;
                            let bs = contig_base_vars.len();
                            contig_base_vars.extend_from_slice(&bvs);
                            for &c in &chs {
                                used_check[c as usize] = true;
                            }
                            // Padded stride-16 slot layout: lane 15 stays sentinel 1.0 in dense_z_c2v
                            for k in 0..deg {
                                for l in 0..15 {
                                    csr_to_dense[edges[k * 15 + l]] = es + k * 16 + l;
                                }
                            }
                            dense_slots += deg * 16;
                            contig_g15.push(ContigGroup {
                                checks: chs.try_into().unwrap(),
                                edge_start: es,
                                base_start: bs,
                                deg,
                            });
                            t += 15;
                            continue;
                        }
                    }
                    if let Some((chs, bvs, edges)) =
                        try_build_contig(c0, 14, &used_check, &mut lane_maps)
                    {
                        let deg = bvs.len();
                        let es = dense_slots;
                        let bs = contig_base_vars.len();
                        contig_base_vars.extend_from_slice(&bvs);
                        for &c in &chs {
                            used_check[c as usize] = true;
                        }
                        for (idx_e, &e) in edges.iter().enumerate() {
                            csr_to_dense[e] = es + idx_e;
                        }
                        dense_slots += deg * 14;
                        contig_g14.push(ContigGroup {
                            checks: chs.try_into().unwrap(),
                            edge_start: es,
                            base_start: bs,
                            deg,
                        });
                        t += 14;
                    } else if let Some((chs, bvs, edges)) =
                        try_build_contig(c0, 12, &used_check, &mut lane_maps)
                    {
                        let deg = bvs.len();
                        let es = dense_slots;
                        let bs = contig_base_vars.len();
                        contig_base_vars.extend_from_slice(&bvs);
                        for &c in &chs {
                            used_check[c as usize] = true;
                        }
                        for (idx_e, &e) in edges.iter().enumerate() {
                            csr_to_dense[e] = es + idx_e;
                        }
                        dense_slots += deg * 12;
                        contig_g12.push(ContigGroup {
                            checks: chs.try_into().unwrap(),
                            edge_start: es,
                            base_start: bs,
                            deg,
                        });
                        t += 12;
                    } else if let Some((chs, bvs, edges)) =
                        try_build_contig(c0, 8, &used_check, &mut lane_maps)
                    {
                        let deg = bvs.len();
                        let es = dense_slots;
                        let bs = contig_base_vars.len();
                        contig_base_vars.extend_from_slice(&bvs);
                        for &c in &chs {
                            used_check[c as usize] = true;
                        }
                        for (idx_e, &e) in edges.iter().enumerate() {
                            csr_to_dense[e] = es + idx_e;
                        }
                        dense_slots += deg * 8;
                        contig_g8.push(ContigGroup {
                            checks: chs.try_into().unwrap(),
                            edge_start: es,
                            base_start: bs,
                            deg,
                        });
                        t += 8;
                    } else if let Some((chs, bvs, edges)) =
                        try_build_contig(c0, 6, &used_check, &mut lane_maps)
                    {
                        let deg = bvs.len();
                        let es = dense_slots;
                        let bs = contig_base_vars.len();
                        contig_base_vars.extend_from_slice(&bvs);
                        for &c in &chs {
                            used_check[c as usize] = true;
                        }
                        for (idx_e, &e) in edges.iter().enumerate() {
                            csr_to_dense[e] = es + idx_e;
                        }
                        dense_slots += deg * 6;
                        contig_g6.push(ContigGroup {
                            checks: chs.try_into().unwrap(),
                            edge_start: es,
                            base_start: bs,
                            deg,
                        });
                        t += 6;
                    } else {
                        t += 1;
                    }
                }
            }

            // Short-round circuits (e.g. C3 with rounds=5): fuse 6 contiguous W=2 pairs into MultiContig6x2!
            if contig_g15.is_empty()
                && contig_g14.is_empty()
                && contig_g12.is_empty()
                && contig_g8.is_empty()
                && contig_g6.is_empty()
            {
                type Pair2Entry = (usize, [u32; 2], Vec<u32>, Vec<usize>);
                let mut pairs2: Vec<Pair2Entry> = Vec::new();
                for st in 0..best_s {
                    let mut t = 0;
                    while t < rounds {
                        let c0 = st + t * best_s;
                        if let Some((chs, bvs, edges)) =
                            try_build_contig(c0, 2, &used_check, &mut lane_maps)
                        {
                            used_check[chs[0] as usize] = true;
                            used_check[chs[1] as usize] = true;
                            pairs2.push((bvs.len(), [chs[0], chs[1]], bvs, edges));
                            t += 2;
                        } else {
                            t += 1;
                        }
                    }
                }
                pairs2.sort_by_key(|x| x.0);
                let mut pi = 0;
                while pi + 6 <= pairs2.len() {
                    if pairs2[pi].0 == pairs2[pi + 5].0 {
                        let deg = pairs2[pi].0;
                        let es = dense_slots;
                        let bs = contig_base_vars.len();
                        let mut chs = [[0u32; 2]; 6];
                        for m in 0..6 {
                            chs[m] = pairs2[pi + m].1;
                        }
                        for k in 0..deg {
                            for m in 0..6 {
                                contig_base_vars.push(pairs2[pi + m].2[k]);
                                let e0 = pairs2[pi + m].3[k * 2];
                                let e1 = pairs2[pi + m].3[k * 2 + 1];
                                csr_to_dense[e0] = es + k * 12 + m * 2;
                                csr_to_dense[e1] = es + k * 12 + m * 2 + 1;
                            }
                        }
                        dense_slots += deg * 12;
                        contig_m6x2.push(MultiContig6x2 {
                            #[cfg(target_arch = "x86_64")]
                            fired_bits: 0,
                            checks: chs,
                            edge_start: es,
                            base_start: bs,
                            deg,
                        });
                        pi += 6;
                    } else {
                        used_check[pairs2[pi].1[0] as usize] = false;
                        used_check[pairs2[pi].1[1] as usize] = false;
                        pi += 1;
                    }
                }
                for item in &pairs2[pi..] {
                    used_check[item.1[0] as usize] = false;
                    used_check[item.1[1] as usize] = false;
                }
            }
        }

        let dense_g_var_off = dense_slots;
        // Pad contig_base_vars so lookahead prefetch `bv[k + 2]` is always in bounds.
        contig_base_vars.resize(contig_base_vars.len() + 4, 0);

        // Try L1D-hot block interleaving when a single contiguous width covers all `best_s`
        // stabilizers cleanly and `best_s % 12 == 0`!
        if time_chains_active && best_s >= 12 && best_s.is_multiple_of(12) {
            let single_w: u8 = if contig_g15.len() == best_s
                && contig_g14.is_empty()
                && contig_g12.is_empty()
                && contig_g8.is_empty()
                && contig_g6.is_empty()
                && contig_m6x2.is_empty()
            {
                15
            } else if contig_g14.len() == best_s
                && contig_g15.is_empty()
                && contig_g12.is_empty()
                && contig_g8.is_empty()
                && contig_g6.is_empty()
                && contig_m6x2.is_empty()
            {
                14
            } else if contig_g12.len() == best_s
                && contig_g15.is_empty()
                && contig_g14.is_empty()
                && contig_g8.is_empty()
                && contig_g6.is_empty()
                && contig_m6x2.is_empty()
            {
                12
            } else if contig_g8.len() == best_s
                && contig_g15.is_empty()
                && contig_g14.is_empty()
                && contig_g12.is_empty()
                && contig_g6.is_empty()
                && contig_m6x2.is_empty()
            {
                8
            } else if contig_g6.len() == best_s
                && contig_g15.is_empty()
                && contig_g14.is_empty()
                && contig_g12.is_empty()
                && contig_g8.is_empty()
                && contig_m6x2.is_empty()
            {
                6
            } else {
                0
            };
            if single_w != 0 {
                let rounds = n_x / best_s;
                let n_blocks = best_s / 12;
                let mut blocks = Vec::with_capacity(n_blocks);
                for b in 0..n_blocks {
                    let g12_start = dense_groups12.len();
                    for t in 0..rounds {
                        let c_base = b * 12 + t * best_s;
                        let deg = check_ptr[c_base + 1] - check_ptr[c_base];
                        if deg == 0 {
                            continue;
                        }
                        let all_free_same = (0..12).all(|l| {
                            let c = c_base + l;
                            !used_check[c] && check_ptr[c + 1] - check_ptr[c] == deg
                        });
                        if all_free_same {
                            let edge_start = dense_g_var_off + dense_edge_var.len();
                            let var_start = dense_edge_var.len();
                            dense_edge_var.resize(var_start + deg * 12, n_fp as u32);
                            let mut checks = [n_x as u32; 12];
                            for (lane, chk) in checks.iter_mut().enumerate() {
                                let c = c_base + lane;
                                *chk = c as u32;
                                used_check[c] = true;
                                let a = check_ptr[c];
                                for k in 0..deg {
                                    let e = a + k;
                                    dense_edge_var[var_start + k * 12 + lane] = edge_var_int[e];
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
                        }
                    }
                    blocks.push(ContigBlock {
                        c_start: b * 12,
                        c_end: (b + 1) * 12,
                        g12_start,
                        g12_end: dense_groups12.len(),
                    });
                }
                contig_blocks = blocks;
                contig_block_width = single_w;
                contig_block_g12_end = dense_groups12.len();
            }
        }

        // Pack any remaining unused non-empty checks into DenseGroup12 / DenseGroupSmall (W=8/W=4).
        let mut rem_checks: Vec<(usize, u32)> = (0..n_x)
            .filter_map(|c| {
                let d = check_ptr[c + 1] - check_ptr[c];
                (!used_check[c] && d > 0).then_some((d, c as u32))
            })
            .collect();
        rem_checks.sort_unstable();

        let mut idx = 0;
        let total_nonempty = rem_checks.len();
        while idx < total_nonempty {
            if idx + 12 <= total_nonempty && rem_checks[idx].0 == rem_checks[idx + 11].0 {
                let deg = rem_checks[idx].0;
                let var_start = dense_edge_var.len();
                let edge_start = dense_g_var_off + var_start;
                dense_edge_var.resize(var_start + deg * 12, n_fp as u32);
                let mut checks = [n_x as u32; 12];
                for lane in 0..12 {
                    let c_u32 = rem_checks[idx + lane].1;
                    checks[lane] = c_u32;
                    let a = check_ptr[c_u32 as usize];
                    for k in 0..deg {
                        let e = a + k;
                        dense_edge_var[var_start + k * 12 + lane] = edge_var_int[e];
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
                            && rem_checks[idx + off].0 == rem_checks[idx + off + 11].0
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
                let chunk = &rem_checks[idx..idx + take];
                let mut checks = [n_x as u32; 8];
                let mut lane_deg = [0usize; 8];
                for (lane, &(d, c)) in chunk.iter().enumerate() {
                    checks[lane] = c;
                    lane_deg[lane] = d;
                }
                let min_deg = lane_deg[..w].iter().copied().min().unwrap_or(0);
                let max_deg = lane_deg[..w].iter().copied().max().unwrap_or(0);
                let var_start = dense_edge_var.len();
                let edge_start = dense_g_var_off + var_start;
                dense_edge_var.reserve(max_deg * w);
                for _k in 0..max_deg {
                    for lane in 0..w {
                        dense_edge_var.push((n_fp + lane) as u32);
                    }
                }
                for (lane, &(d, c_u32)) in chunk.iter().enumerate() {
                    let a = check_ptr[c_u32 as usize];
                    for k in 0..d {
                        let e = a + k;
                        dense_edge_var[var_start + k * w + lane] = edge_var_int[e];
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
        dense_slots = dense_g_var_off + dense_edge_var.len();

        let mut z_w = Vec::with_capacity(n_fp + 16);
        let mut z_w_inv = Vec::with_capacity(n_fp + 16);
        for &vo in &var_int_to_orig {
            let z = z_w_orig[vo as usize];
            z_w.push(z);
            z_w_inv.push(1.0 / z);
        }
        z_w.resize(n_fp + 16, 1.0); // per-lane sentinels for padded check slots
        z_w_inv.resize(n_fp + 16, 1.0);

        // Precompute competing-bridge XOR table (grouped by original footprint).
        let mut by_fp_orig: Vec<Vec<usize>> = vec![Vec::new(); n_fp];
        for (j, &f) in bridge_fp.iter().enumerate() {
            let f = f as usize;
            if f >= n_fp {
                return Err(format!("bridge_fp[{j}] = {f} >= n_fp ({n_fp})"));
            }
            by_fp_orig[f].push(j);
        }
        let mut competing_p = vec![0.0_f64; n_bridges];
        let mut prefix_buf = Vec::new();
        for (f, group) in by_fp_orig.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            prefix_buf.clear();
            prefix_buf.push(p_pure[f]);
            for &j in group {
                let prev = *prefix_buf.last().unwrap();
                prefix_buf.push(xor_prob(prev, bridge_p[j]));
            }
            let mut suffix = 0.0_f64;
            for (i, &j) in group.iter().enumerate().rev() {
                let c_prob = xor_prob(prefix_buf[i], suffix);
                competing_p[j] = c_prob;
                suffix = xor_prob(suffix, bridge_p[j]);
            }
        }

        // Build SoA compressed `(word, mask)` dirty bitset mark table per internal footprint.
        let mut fp_to_zw_ptr = vec![0u32; n_fp + 1];
        let mut fp_to_zw_word = Vec::new();
        let mut fp_to_zw_mask = Vec::new();
        let mut tmp_z = Vec::new();
        for (v_int, &vo) in var_int_to_orig.iter().enumerate() {
            tmp_z.clear();
            for &j in &by_fp_orig[vo as usize] {
                tmp_z.push(bridge_z[j]);
            }
            tmp_z.sort_unstable();
            tmp_z.dedup();
            let mut cur_word = u32::MAX;
            let mut cur_mask = 0u64;
            for &u in &tmp_z {
                let w = u >> 6;
                let bit = 1u64 << (u & 63);
                if w == cur_word {
                    cur_mask |= bit;
                } else {
                    if cur_word != u32::MAX {
                        fp_to_zw_word.push(cur_word);
                        fp_to_zw_mask.push(cur_mask);
                    }
                    cur_word = w;
                    cur_mask = bit;
                }
            }
            if cur_word != u32::MAX {
                fp_to_zw_word.push(cur_word);
                fp_to_zw_mask.push(cur_mask);
            }
            fp_to_zw_ptr[v_int + 1] = fp_to_zw_word.len() as u32;
        }

        // Cache early iterations of the zero-syndrome trajectory for exact sparse BFS skipping.
        let cached_iters = if iterations == 0 {
            0
        } else if n_edges <= 4096 {
            iterations.min(15)
        } else {
            iterations.min(4)
        };
        let mut zero_c2v = Vec::new();
        let ratio_steps = if use_ratio_domain { cached_iters } else { 0 };
        let mut zero_z_c2v = vec![0.0_f64; ratio_steps * n_edges];
        let mut zero_z_total = vec![0.0_f64; ratio_steps * n_fp];
        let mut zero_tanh = vec![0.0_f64; ratio_steps * n_edges];

        let max_zero_steps = iterations.max(zero_iterations);
        let mut c2v_tmp = vec![0.0_f64; n_edges];
        let mut v2c_tmp = vec![0.0_f64; n_edges];
        let mut total_tmp = vec![0.0_f64; n_fp];
        let mut pref_tmp = vec![0.0_f64; max_check_deg + 1];
        let mut ltanh_tmp = vec![0.0_f64; max_check_deg];
        for e in 0..n_edges {
            v2c_tmp[e] = x_weights[edge_var[e] as usize];
        }

        let mut total_at_iters = vec![0.0_f64; n_fp];
        let mut total_at_zero_iters = vec![0.0_f64; n_fp];
        let one_minus_damp = 1.0 - damping;

        for it in 0..max_zero_steps {
            total_tmp.fill(0.0);
            for c in 0..n_x {
                let a = check_ptr[c];
                let b = check_ptr[c + 1];
                let deg = b - a;
                if deg == 0 {
                    continue;
                }
                pref_tmp[0] = 1.0;
                for k in 0..deg {
                    let e = a + k;
                    let t = tanh_half_clamped(v2c_tmp[e], tanh_18);
                    ltanh_tmp[k] = t;
                    pref_tmp[k + 1] = pref_tmp[k] * t;
                    if it < ratio_steps {
                        zero_tanh[it * n_edges + e] = t;
                    }
                }
                let mut suffix = 1.0_f64;
                for k in (0..deg).rev() {
                    let e = a + k;
                    let next = two_atanh_clamped(pref_tmp[k] * suffix, two_atanh_max);
                    let updated = if it == 0 {
                        next
                    } else {
                        one_minus_damp * next + damping * c2v_tmp[e]
                    };
                    c2v_tmp[e] = updated;
                    total_tmp[edge_var[e] as usize] += updated;
                    suffix *= ltanh_tmp[k];
                }
            }
            if it < cached_iters {
                let e_base = it * n_edges;
                let v_base = it * n_fp;
                if it == 0 {
                    zero_c2v.clone_from(&c2v_tmp);
                }
                if use_ratio_domain {
                    for e in 0..n_edges {
                        zero_z_c2v[e_base + e] = (-c2v_tmp[e]).exp();
                    }
                    for (v_int, &vo) in var_int_to_orig.iter().enumerate() {
                        let vo = vo as usize;
                        zero_z_total[v_base + v_int] = (-(x_weights[vo] + total_tmp[vo])).exp();
                    }
                }
            }
            if it + 1 == iterations {
                total_at_iters.copy_from_slice(&total_tmp);
            }
            if it + 1 == zero_iterations {
                total_at_zero_iters.copy_from_slice(&total_tmp);
            }
            if it + 1 < max_zero_steps {
                for e in 0..n_edges {
                    let v = edge_var[e] as usize;
                    v2c_tmp[e] = x_weights[v] + total_tmp[v] - c2v_tmp[e];
                }
            }
        }

        let zero_z_c2v_inv0: Vec<f64> = if use_ratio_domain && cached_iters >= 1 {
            zero_z_c2v[..n_edges].iter().map(|&z| 1.0 / z).collect()
        } else {
            Vec::new()
        };
        let zero_z_c2v_inv_sq0: Vec<f64> = zero_z_c2v_inv0.iter().map(|&z| z * z).collect();

        let mut dense_zero_z_c2v0 = vec![1.0_f64; dense_slots];
        if use_ratio_domain && cached_iters >= 1 {
            for e in 0..n_edges {
                dense_zero_z_c2v0[csr_to_dense[e]] = zero_z_c2v[e];
            }
        }

        let zero_z_total0_safe = use_ratio_domain
            && cached_iters >= 1
            && zero_z_total[..n_fp]
                .iter()
                .all(|&z| z.is_finite() && (1e-250..=1e250).contains(&z))
            && zero_z_c2v_inv_sq0
                .iter()
                .all(|&z| z.is_finite() && (1e-100..=1e100).contains(&z));

        // Compute log_c_zero (original order for public getter) and internal-order thresholds.
        let log_c_zero: Vec<f64> = total_at_zero_iters
            .iter()
            .map(|&t| (beta_cal * (-t)).clamp(-12.0, -1e-12))
            .collect();

        let mut r_zero_lo = Vec::with_capacity(n_fp);
        let mut r_zero_hi = Vec::with_capacity(n_fp);
        let mut raw_zero_lo = Vec::with_capacity(n_fp);
        let mut raw_zero_hi = Vec::with_capacity(n_fp);
        let mut zero_r_final = Vec::with_capacity(n_fp);
        let mut zero_always_dirty = Vec::new();

        for (v_int, &vo) in var_int_to_orig.iter().enumerate() {
            let vo = vo as usize;
            let lcz = log_c_zero[vo];
            r_zero_lo.push((lcz - dirty_tol).exp());
            r_zero_hi.push((lcz + dirty_tol).exp());

            let lo_lc = lcz - dirty_tol;
            raw_zero_lo.push(if lo_lc <= -12.0 {
                0.0
            } else {
                (lo_lc / beta_cal).exp()
            });
            let hi_lc = lcz + dirty_tol;
            raw_zero_hi.push(if hi_lc >= 12.0 {
                f64::INFINITY
            } else {
                (hi_lc / beta_cal).exp()
            });

            let lc_it = (-beta_cal * total_at_iters[vo]).clamp(-12.0, 12.0);
            zero_r_final.push(lc_it.exp());
            if (lc_it - lcz).abs() > dirty_tol {
                zero_always_dirty.push(v_int as u32);
            }
        }

        let r_zero_orig: Vec<f64> = log_c_zero.iter().map(|&lc| lc.exp()).collect();
        // Deduplicate bridge (b, c) tuples into an L1D-resident Walsh-Hadamard (S, D) LUT.
        let mut lut_map: HashMap<(u64, u64), u32> = HashMap::new();
        let mut bridge_lut: Vec<SdCoeffs> = Vec::new();
        let mut bridge_fp_zorder = Vec::with_capacity(n_bridges);
        let mut bridge_cid_zorder = Vec::with_capacity(n_bridges);
        for &j_u32 in &bridge_by_z {
            let j = j_u32 as usize;
            let b = bridge_p[j];
            let c = competing_p[j];
            let cid = *lut_map
                .entry((b.to_bits(), c.to_bits()))
                .or_insert_with(|| {
                    let id = bridge_lut.len() as u32;
                    bridge_lut.push(SdCoeffs::from_bc(b, c));
                    id
                });
            bridge_fp_zorder.push(var_orig_to_int[bridge_fp[j] as usize]);
            bridge_cid_zorder.push(cid);
        }
        let max_z_bridge_deg = bridge_ptr
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0);
        let use_packed_bridges =
            n_fp <= 65535 && bridge_lut.len() <= 65536 && n_bridges <= u32::MAX as usize;
        let (bridge_packed, bridge_ptr_u32, bridge_fp_final, bridge_cid_final) =
            if use_packed_bridges {
                let packed: Vec<u32> = bridge_fp_zorder
                    .iter()
                    .zip(bridge_cid_zorder.iter())
                    .map(|(&fp, &cid)| (fp & 0xFFFF) | (cid << 16))
                    .collect();
                let bptr_u32: Vec<u32> = bridge_ptr.iter().map(|&x| x as u32).collect();
                (packed, bptr_u32, Vec::new(), Vec::new())
            } else {
                (Vec::new(), Vec::new(), bridge_fp_zorder, bridge_cid_zorder)
            };
        // Pull dirty Z-columns from `dirty_fp` when `fp_to_zw` exceeds L1D (~8192 entries);
        // keep push-via-SoA on small graphs where `fp_to_zw` fits completely in L1D.
        let use_pull_dirty = use_packed_bridges && fp_to_zw_word.len() > 2048;

        // Build time-vectorized ZChainExportPlan on large time-symmetric graphs (e.g. C4/C5).
        let zchain_plan: Option<ZChainExportPlan> = if time_chains_active
            && use_pull_dirty
            && use_packed_bridges
            && max_z_bridge_deg <= 32
            && n_z_cols <= 65535
            && n_fp <= 65535
        {
            let mut int_has_next = vec![false; n_fp + 1];
            for (v, &nt) in next_twin.iter().enumerate() {
                if nt != u32::MAX {
                    int_has_next[var_orig_to_int[v] as usize] = true;
                }
            }
            let mut z_sig: Vec<Vec<(u32, u16)>> = vec![Vec::new(); n_z_cols];
            let mut sig_to_z: HashMap<Vec<(u32, u16)>, Vec<u32>> = HashMap::new();
            let mut n_bridged_z = 0usize;
            for u in 0..n_z_cols {
                let s = bridge_ptr_u32[u] as usize;
                let e = bridge_ptr_u32[u + 1] as usize;
                if s == e {
                    continue;
                }
                n_bridged_z += 1;
                let mut pairs: Vec<(u32, u16)> = (s..e)
                    .map(|j| {
                        let pk = bridge_packed[j];
                        (pk & 0xFFFF, (pk >> 16) as u16)
                    })
                    .collect();
                pairs.sort_unstable();
                sig_to_z.entry(pairs.clone()).or_default().push(u as u32);
                z_sig[u] = pairs;
            }
            let mut z_next = vec![u32::MAX; n_z_cols];
            let mut z_has_prev = vec![false; n_z_cols];
            let mut z_used_next = vec![false; n_z_cols];
            for u in 0..n_z_cols {
                if z_sig[u].is_empty() || !z_sig[u].iter().all(|&(f, _)| int_has_next[f as usize]) {
                    continue;
                }
                let sh: Vec<(u32, u16)> = z_sig[u].iter().map(|&(f, c)| (f + 1, c)).collect();
                if let Some(cands) = sig_to_z.get(&sh) {
                    for &u2 in cands {
                        let u2i = u2 as usize;
                        if !z_used_next[u2i]
                            && u2i != u
                            && p_base_z[u2i].to_bits() == p_base_z[u].to_bits()
                        {
                            z_next[u] = u2;
                            z_has_prev[u2i] = true;
                            z_used_next[u2i] = true;
                            break;
                        }
                    }
                }
            }
            let mut c18_18 = Vec::new();
            let mut c18_17 = Vec::new();
            let mut c16_16 = Vec::new();
            let mut c16_15 = Vec::new();
            let mut c12_12 = Vec::new();
            let mut c12_11 = Vec::new();
            let mut c10_10 = Vec::new();
            let mut c10_9 = Vec::new();
            let mut c8_8 = Vec::new();
            let mut c8_7 = Vec::new();
            let mut c6_6 = Vec::new();
            let mut c6_5 = Vec::new();
            let mut c4_4 = Vec::new();
            let mut c4_3 = Vec::new();
            let mut c2_2 = Vec::new();
            let mut fp_base: Vec<u16> = Vec::new();
            let mut cids: Vec<u16> = Vec::new();
            let mut z_used = vec![false; n_z_cols];
            let mut covered_ge6 = 0usize;

            macro_rules! push_zchain {
                ($vec:expr, $W:expr, $slice:expr) => {{
                    let mut zc = [0u16; $W];
                    for (l, &zu) in $slice.iter().enumerate() {
                        zc[l] = zu as u16;
                        z_used[zu as usize] = true;
                    }
                    let u0 = $slice[0] as usize;
                    let es = fp_base.len() as u32;
                    let deg = z_sig[u0].len() as u16;
                    for &(f, c) in &z_sig[u0] {
                        fp_base.push(f as u16);
                        cids.push(c);
                    }
                    $vec.push(ZChainCompact {
                        p_base_d: 1.0 - 2.0 * p_base_z[u0],
                        z_cols: zc,
                        edge_start: es,
                        deg,
                    });
                }};
            }

            for u in 0..n_z_cols {
                if z_sig[u].is_empty() || z_has_prev[u] {
                    continue;
                }
                let mut chain = Vec::new();
                let mut x = u as u32;
                while x != u32::MAX {
                    chain.push(x);
                    x = z_next[x as usize];
                }
                if chain.len() >= 4 {
                    covered_ge6 += chain.len();
                }
                let mut off = 0usize;
                while off < chain.len() {
                    let rem = chain.len() - off;
                    if rem >= 18 {
                        push_zchain!(c18_18, 18, &chain[off..off + 18]);
                        off += 18;
                    } else if rem == 17 {
                        push_zchain!(c18_17, 18, &chain[off..off + 17]);
                        off += 17;
                    } else if rem >= 16 {
                        push_zchain!(c16_16, 16, &chain[off..off + 16]);
                        off += 16;
                    } else if rem == 15 {
                        push_zchain!(c16_15, 16, &chain[off..off + 15]);
                        off += 15;
                    } else if rem >= 12 {
                        push_zchain!(c12_12, 12, &chain[off..off + 12]);
                        off += 12;
                    } else if rem == 11 {
                        push_zchain!(c12_11, 12, &chain[off..off + 11]);
                        off += 11;
                    } else if rem >= 10 {
                        push_zchain!(c10_10, 10, &chain[off..off + 10]);
                        off += 10;
                    } else if rem == 9 {
                        push_zchain!(c10_9, 10, &chain[off..off + 9]);
                        off += 9;
                    } else if rem >= 8 {
                        push_zchain!(c8_8, 8, &chain[off..off + 8]);
                        off += 8;
                    } else if rem == 7 {
                        push_zchain!(c8_7, 8, &chain[off..off + 7]);
                        off += 7;
                    } else if rem >= 6 {
                        push_zchain!(c6_6, 6, &chain[off..off + 6]);
                        off += 6;
                    } else if rem == 5 {
                        push_zchain!(c6_5, 6, &chain[off..off + 5]);
                        off += 5;
                    } else if rem >= 4 {
                        push_zchain!(c4_4, 4, &chain[off..off + 4]);
                        off += 4;
                    } else if rem == 3 {
                        push_zchain!(c4_3, 4, &chain[off..off + 3]);
                        off += 3;
                    } else if rem == 2 {
                        push_zchain!(c2_2, 2, &chain[off..off + 2]);
                        off += 2;
                    } else {
                        break;
                    }
                }
            }
            if n_bridged_z > 0 && covered_ge6 * 2 >= n_bridged_z {
                let mut tail_buckets: [TailBucket; 8] = Default::default();
                let mut tail_other_z = Vec::new();
                let mut tail_other_pb = Vec::new();
                let mut tail_other_ptr = vec![0u32];
                let mut tail_other_pk = Vec::new();
                for u in 0..n_z_cols {
                    if z_sig[u].is_empty() || z_used[u] {
                        continue;
                    }
                    let pb = [1.0, 1.0 - 2.0 * p_base_z[u]];
                    let bidx = match z_sig[u].len() {
                        1 => Some(0),
                        2 => Some(1),
                        3 => Some(2),
                        4 => Some(3),
                        5 => Some(4),
                        6 => Some(5),
                        7 => Some(6),
                        15 => Some(7),
                        _ => None,
                    };
                    if let Some(bi) = bidx {
                        let b = &mut tail_buckets[bi];
                        b.zs.push(u as u32);
                        b.pbs.push(pb);
                        for &(f, c) in &z_sig[u] {
                            b.pks.push((f & 0xFFFF) | (u32::from(c) << 16));
                        }
                    } else {
                        tail_other_z.push(u as u32);
                        tail_other_pb.push(pb);
                        for &(f, c) in &z_sig[u] {
                            tail_other_pk.push((f & 0xFFFF) | (u32::from(c) << 16));
                        }
                        tail_other_ptr.push(tail_other_pk.len() as u32);
                    }
                }
                let lut_sc: Vec<SdScalar> =
                    bridge_lut.iter().map(|&c| SdScalar::from_sd(c)).collect();
                Some(ZChainExportPlan {
                    c18_18,
                    c18_17,
                    c16_16,
                    c16_15,
                    c12_12,
                    c12_11,
                    c10_10,
                    c10_9,
                    c8_8,
                    c8_7,
                    c6_6,
                    c6_5,
                    c4_4,
                    c4_3,
                    c2_2,
                    fp_base,
                    cids,
                    lut_sc,
                    tail_buckets,
                    tail_other_z,
                    tail_other_pb,
                    tail_other_ptr,
                    tail_other_pk,
                })
            } else {
                None
            }
        } else {
            None
        };
        let p_tmp = if zchain_plan.is_some() {
            vec![0.0; n_z_cols]
        } else {
            Vec::new()
        };
        let tail_dirty_idx = if zchain_plan.is_some() {
            vec![0u32; n_z_cols + 4]
        } else {
            Vec::new()
        };

        let p_base_sd: Vec<[f64; 2]> = p_base_z.iter().map(|&p| [1.0, 1.0 - 2.0 * p]).collect();
        let mut quiet = Vec::with_capacity(n_z_cols);
        let mut quiet_weights = Vec::with_capacity(n_z_cols);
        for u in 0..n_z_cols {
            let mut p = p_base_z[u];
            for &j_u32 in &bridge_by_z[bridge_ptr[u]..bridge_ptr[u + 1]] {
                let j = j_u32 as usize;
                let r = r_zero_orig[bridge_fp[j] as usize];
                let c = competing_p[j];
                let b = bridge_p[j];
                p = xor_prob(p, bridge_prob_from_ratio(r, c, 1.0 - c, b, 1.0 - b));
            }
            quiet.push(p);
            let pc = p.clamp(1e-15, 1.0 - 1e-15);
            quiet_weights.push(((1.0 - pc) / pc).ln());
        }

        let p_dyn_buf = quiet.clone();
        let log_w_buf = quiet_weights.clone();

        let use_sq_last_iter = use_ratio_domain && max_var_deg <= 9 && beta_cal >= 0.05;
        let raw_sq_min = if use_sq_last_iter {
            (-24.0 / beta_cal).exp()
        } else {
            0.0
        };
        let raw_sq_max = if use_sq_last_iter {
            (24.0 / beta_cal).exp()
        } else {
            f64::INFINITY
        };
        let raw_zero_lo_sq: Vec<f64> = if use_sq_last_iter && !beta_is_one {
            raw_zero_lo.iter().map(|&x| x * x).collect()
        } else {
            Vec::new()
        };
        let raw_zero_hi_sq: Vec<f64> = if use_sq_last_iter && !beta_is_one {
            raw_zero_hi.iter().map(|&x| x * x).collect()
        } else {
            Vec::new()
        };

        let scratch_len = if max_check_deg > MAX_STACK_DEG {
            max_check_deg * 16
        } else {
            0
        };

        Ok(Self {
            n_x,
            n_fp,
            n_z_cols,
            n_edges,
            check_ptr,
            edge_var,
            edge_var_int,
            edge_check,
            var_ptr,
            var_edge,
            var_orig_to_int,
            x_weights,
            z_w,
            z_w_inv,
            contig_g15,
            contig_g14,
            contig_g12,
            contig_g8,
            contig_g6,
            contig_m6x2,
            contig_base_vars,
            contig_blocks,
            contig_block_width,
            contig_block_g12_end,
            dense_groups12,
            dense_groups_small,
            dense_edge_var,
            dense_g_var_off,
            dense_z_c2v: vec![1.0; dense_slots],
            dense_zero_z_c2v0,
            dense_tail_masks,
            csr_to_dense,
            max_check_deg,
            dense_scratch_pt: vec![0.0; scratch_len * 2],
            dense_scratch_zold: vec![0.0; scratch_len],
            p_base_sd,
            bridge_lut,
            bridge_packed,
            bridge_ptr_u32,
            bridge_fp: bridge_fp_final,
            bridge_cid: bridge_cid_final,
            bridge_ptr,
            use_packed_bridges,
            use_pull_dirty,
            max_z_bridge_deg,
            fp_to_zw_ptr,
            fp_to_zw_word,
            fp_to_zw_mask,
            zchain_plan,
            p_tmp,
            tail_dirty_idx,
            simd_level,
            beta_cal,
            damping,
            iterations,
            dirty_tol,
            use_ratio_domain,
            use_sq_last_iter,
            beta_is_one,
            zero_z_total0_safe,
            raw_min: (-12.0 / beta_cal).exp(),
            raw_max: (12.0 / beta_cal).exp(),
            #[cfg(target_arch = "x86_64")]
            pow_table: if matches!(simd_level, Level::Avx2(_))
                && use_sq_last_iter
                && use_pull_dirty
                && !beta_is_one
            {
                crate::simd::PowTable::new(0.5 * beta_cal)
            } else {
                None
            },
            raw_sq_min,
            raw_sq_max,
            e_neg12,
            e_pos12,
            tanh_18,
            two_atanh_max,
            log_c_zero,
            r_zero_lo,
            r_zero_hi,
            raw_zero_lo,
            raw_zero_hi,
            raw_zero_lo_sq,
            raw_zero_hi_sq,
            quiet,
            quiet_weights,
            cached_iters,
            zero_c2v,
            zero_z_c2v,
            zero_z_c2v_inv0,
            zero_z_c2v_inv_sq0,
            zero_z_total,
            zero_tanh,
            zero_total_final: total_at_iters,
            zero_r_final,
            zero_always_dirty,
            v2c: vec![0.0; n_edges],
            c2v: vec![0.0; n_edges],
            total: vec![0.0; n_fp],
            w_plus_tot: vec![0.0; n_fp],
            z_c2v: vec![1.0; n_edges],
            z_total_prev: vec![1.0; n_fp + 16],
            z_total_cur: vec![1.0; n_fp + 16],
            prefix: vec![0.0; max_check_deg + 1],
            local_tanh: vec![0.0; max_check_deg],
            cav_r: vec![1.0; n_fp + 24],
            dirty_fp: vec![0; n_fp + 24],
            dirty_fp_list: vec![0; n_fp + 4],
            check_stamp: vec![0; n_x],
            next_check_stamp: vec![0; n_x],
            var_stamp: vec![0; n_fp],
            dirty_z_bits: vec![0; n_z_cols.div_ceil(64)],
            shot_gen: 0,
            iter_gen: 0,
            next_active_checks: Vec::with_capacity(n_x),
            active_vars: Vec::with_capacity(n_fp),
            dirty_z: Vec::with_capacity(n_z_cols + 4),
            dirty_p: Vec::with_capacity(n_z_cols + 4),
            last_dirty: Vec::with_capacity(n_z_cols),
            last_dirty_weights: false,
            pinned_external_ptr: 0,
            last_external_dirty: Vec::with_capacity(n_z_cols),
            p_dyn_buf,
            log_w_buf,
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

    /// Run damped sum-product for arbitrary `iterations`, filling `llr_out` and `raw_out`.
    pub fn damped_sp_into(
        &mut self,
        syndrome: &[u8],
        iterations: usize,
        llr_out: &mut [f64],
        raw_out: &mut [f64],
    ) {
        assert_eq!(syndrome.len(), self.n_x);
        assert_eq!(llr_out.len(), self.n_fp);
        assert_eq!(raw_out.len(), self.n_fp);

        if iterations == 0 || self.n_edges == 0 {
            for v in 0..self.n_fp {
                llr_out[v] = self.x_weights[v];
                raw_out[v] = 0.0;
            }
            return;
        }

        if iterations == self.iterations && self.use_ratio_domain {
            let (stayed_sparse, _is_raw) = self.run_sp_ratio(syndrome, false);
            if stayed_sparse {
                let gen = self.shot_gen;
                for v_orig in 0..self.n_fp {
                    let v_int = self.var_orig_to_int[v_orig] as usize;
                    if self.var_stamp[v_int] == gen {
                        let llr = -self.z_total_prev[v_int].ln();
                        llr_out[v_orig] = llr;
                        raw_out[v_orig] = self.x_weights[v_orig] - llr;
                    } else {
                        let tot = self.zero_total_final[v_orig];
                        llr_out[v_orig] = self.x_weights[v_orig] + tot;
                        raw_out[v_orig] = -tot;
                    }
                }
            } else {
                for v_orig in 0..self.n_fp {
                    let v_int = self.var_orig_to_int[v_orig] as usize;
                    let llr = -self.z_total_prev[v_int].ln();
                    llr_out[v_orig] = llr;
                    raw_out[v_orig] = self.x_weights[v_orig] - llr;
                }
            }
            return;
        }

        self.run_dense_llr(syndrome, iterations);
        for v in 0..self.n_fp {
            let tot = self.total[v];
            llr_out[v] = self.x_weights[v] + tot;
            raw_out[v] = -tot;
        }
    }

    /// Zero-transcendental exact ratio-domain SP (`damping == 0.5`) with SIMD check-group kernel.
    /// Returns `(stayed_sparse, z_total_is_raw)`. When `raw_last_iter` is true and a dense final
    /// iteration runs, `z_total_prev` holds `exp(-total)` directly (skipping `* z_w` and `* z_w_inv`).
    fn run_sp_ratio(&mut self, syndrome: &[u8], raw_last_iter: bool) -> (bool, bool) {
        let iterations = self.iterations;
        let n_edges = self.n_edges;
        let tanh_18 = self.tanh_18;

        let gen = self.next_generation();
        let fired = count_fired(syndrome);
        if fired > 1 && fired * 32 >= self.n_x {
            let n_fp = self.n_fp;
            if self.zero_z_total0_safe {
                self.z_total_prev[..n_fp].copy_from_slice(&self.zero_z_total[..n_fp]);
                self.z_total_prev[n_fp..n_fp + 16].fill(1.0);
                // Scan syndrome 8 bytes at a time, jumping directly to fired check bytes.
                let mut c = 0usize;
                let n_x = self.n_x;
                while c + 8 <= n_x {
                    let mut word = u64::from_le_bytes(unsafe {
                        *(syndrome.as_ptr().add(c) as *const [u8; 8])
                    });
                    while word != 0 {
                        let off = (word.trailing_zeros() >> 3) as usize;
                        word &= !(0xFFu64 << (off << 3));
                        let ci = c + off;
                        let a = unsafe { *self.check_ptr.get_unchecked(ci) };
                        let b = unsafe { *self.check_ptr.get_unchecked(ci + 1) };
                        for e in a..b {
                            unsafe {
                                let v = *self.edge_var_int.get_unchecked(e) as usize;
                                *self.z_total_prev.get_unchecked_mut(v) *=
                                    *self.zero_z_c2v_inv_sq0.get_unchecked(e);
                            }
                        }
                    }
                    c += 8;
                }
                while c < n_x {
                    if unsafe { *syndrome.get_unchecked(c) } != 0 {
                        let a = unsafe { *self.check_ptr.get_unchecked(c) };
                        let b = unsafe { *self.check_ptr.get_unchecked(c + 1) };
                        for e in a..b {
                            unsafe {
                                let v = *self.edge_var_int.get_unchecked(e) as usize;
                                *self.z_total_prev.get_unchecked_mut(v) *=
                                    *self.zero_z_c2v_inv_sq0.get_unchecked(e);
                            }
                        }
                    }
                    c += 1;
                }
            } else {
                self.z_total_prev.copy_from_slice(&self.z_w);
                for (c, &bit) in syndrome.iter().enumerate() {
                    let a = self.check_ptr[c];
                    let b = self.check_ptr[c + 1];
                    let cache = if bit == 0 {
                        &self.zero_z_c2v
                    } else {
                        &self.zero_z_c2v_inv0
                    };
                    for e in a..b {
                        let v = self.edge_var_int[e] as usize;
                        self.z_total_prev[v] *= cache[e];
                    }
                }
            }
            if iterations > 1 {
                let sq_last = raw_last_iter && self.use_sq_last_iter;
                self.dense_ratio_steps(syndrome, 1, true, sq_last);
                return (false, sq_last);
            }
            return (false, false);
        }
        self.active_vars.clear();

        // Iteration 0: exact reciprocal ONLY on fired checks.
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

        let mut switched_dense_at: Option<usize> = None;

        for it in 1..iterations {
            let prev_e_base = (it - 1) * n_edges;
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
                        self.zero_z_c2v[prev_e_base + e]
                    };
                    if self.next_check_stamp[c] != igen {
                        self.next_check_stamp[c] = igen;
                        self.next_active_checks.push(c as u32);
                    }
                }
                self.z_total_prev[v] = zt;
            }

            if it >= self.cached_iters || self.next_active_checks.len() * 4 >= self.n_x {
                for c in 0..self.n_x {
                    let a = self.check_ptr[c];
                    let b = self.check_ptr[c + 1];
                    if self.check_stamp[c] == gen {
                        for e in a..b {
                            self.dense_z_c2v[self.csr_to_dense[e]] = self.z_c2v[e];
                        }
                    } else {
                        for e in a..b {
                            self.dense_z_c2v[self.csr_to_dense[e]] =
                                self.zero_z_c2v[prev_e_base + e];
                        }
                    }
                }
                let prev_v_base = (it - 1) * self.n_fp;
                for v in 0..self.n_fp {
                    if self.var_stamp[v] != gen {
                        self.z_total_prev[v] = self.zero_z_total[prev_v_base + v];
                    }
                }
                self.z_total_prev[self.n_fp..self.n_fp + 16].fill(1.0);
                switched_dense_at = Some(it);
                break;
            }

            let cur_e_base = it * n_edges;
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
                    self.z_c2v[a..b]
                        .copy_from_slice(&self.zero_z_c2v[prev_e_base + a..prev_e_base + b]);
                }
                let z_c2v_c = &mut self.z_c2v[a..b];
                let evar_c = &self.edge_var_int[a..b];
                for k in 0..deg {
                    let v = evar_c[k] as usize;
                    let t = if self.var_stamp[v] == gen {
                        tanh_from_ab(self.z_total_prev[v], z_c2v_c[k], tanh_18)
                    } else {
                        self.zero_tanh[cur_e_base + a + k]
                    };
                    ltanh[k] = t;
                    pref[k + 1] = pref[k] * t;
                }
                let mut suffix = 1.0_f64;
                for k in (0..deg).rev() {
                    pref[k] *= suffix;
                    suffix *= ltanh[k];
                }
                for k in 0..deg {
                    let p = pref[k].clamp(-RATIO_LIMIT, RATIO_LIMIT);
                    let z_next = (1.0 - p) / (1.0 + p);
                    z_c2v_c[k] = (z_next * z_c2v_c[k]).sqrt();
                }
            }

            for &c_u32 in &self.next_active_checks {
                let c = c_u32 as usize;
                if self.check_stamp[c] != gen {
                    self.check_stamp[c] = gen;
                    let a = self.check_ptr[c];
                    let b = self.check_ptr[c + 1];
                    for e in a..b {
                        let v = self.edge_var_int[e] as usize;
                        if self.var_stamp[v] != gen {
                            self.var_stamp[v] = gen;
                            self.active_vars.push(v as u32);
                        }
                    }
                }
            }
        }

        if let Some(dense_start) = switched_dense_at {
            let sq_last = raw_last_iter && self.use_sq_last_iter;
            self.dense_ratio_steps(syndrome, dense_start, false, sq_last);
            (false, sq_last)
        } else {
            let last_e_base = (iterations - 1) * n_edges;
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
                        self.zero_z_c2v[last_e_base + e]
                    };
                }
                self.z_total_prev[v] = zt;
            }
            (true, false)
        }
    }

    fn run_dense_iter<const IS_INIT: bool, const IS_LAST: bool>(
        &mut self,
        syndrome: &[u8],
        init_one: bool,
    ) {
        if IS_LAST && init_one {
            self.z_total_cur.fill(1.0);
        } else {
            self.z_total_cur.copy_from_slice(&self.z_w);
        }
        let ctx = DenseIterCtx {
            #[cfg(not(target_arch = "x86_64"))]
            n_x: self.n_x,
            tanh_18: self.tanh_18,
            contig_g15: &self.contig_g15,
            contig_g14: &self.contig_g14,
            contig_g12: &self.contig_g12,
            contig_g8: &self.contig_g8,
            contig_g6: &self.contig_g6,
            contig_m6x2: &self.contig_m6x2,
            contig_blocks: &self.contig_blocks,
            contig_block_width: self.contig_block_width,
            contig_block_g12_end: self.contig_block_g12_end,
            dense_groups12: &self.dense_groups12,
            dense_groups_small: &self.dense_groups_small,
            bv_all: self.contig_base_vars.as_ptr(),
            vars_base: self.dense_edge_var.as_ptr(),
            var_off: self.dense_g_var_off,
            z_base: self.dense_z_c2v.as_mut_ptr(),
            zero_z0_base: self.dense_zero_z_c2v0.as_ptr(),
            z_prev_ptr: self.z_total_prev.as_ptr(),
            z_cur_ptr: self.z_total_cur.as_mut_ptr(),
            tail_base: self.dense_tail_masks.as_ptr(),
            syndrome,
        };
        unsafe {
            if self.max_check_deg <= MAX_STACK_DEG {
                dispatch_dense_iter_stack::<IS_INIT, IS_LAST>(self.simd_level, &ctx);
            } else {
                let s_pt = self.dense_scratch_pt.as_mut_ptr();
                let s_zold = self.dense_scratch_zold.as_mut_ptr();
                dispatch_dense_iter_heap::<IS_INIT, IS_LAST>(self.simd_level, &ctx, s_pt, s_zold);
            }
        }
        std::mem::swap(&mut self.z_total_prev, &mut self.z_total_cur);
    }

    fn dense_ratio_steps(
        &mut self,
        syndrome: &[u8],
        start: usize,
        from_init: bool,
        sq_last_iter: bool,
    ) {
        let end = self.iterations;
        if start >= end {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            let fired_mask = |checks: &[u32]| {
                let mut mask = 0;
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
            for g in &mut self.contig_m6x2 {
                g.fired_bits = fired_mask(g.checks.as_flattened());
            }
        }
        let mut it = start;
        if from_init {
            if it + 1 == end {
                if sq_last_iter {
                    self.run_dense_iter::<true, true>(syndrome, true);
                } else {
                    self.run_dense_iter::<true, false>(syndrome, false);
                }
                return;
            }
            self.run_dense_iter::<true, false>(syndrome, false);
            it += 1;
        }
        while it + 1 < end {
            self.run_dense_iter::<false, false>(syndrome, false);
            it += 1;
        }
        if it < end {
            if sq_last_iter {
                self.run_dense_iter::<false, true>(syndrome, true);
            } else {
                self.run_dense_iter::<false, false>(syndrome, false);
            }
        }
    }

    /// General dense LLR-domain SP runner (arbitrary damping / arbitrary iteration count).
    fn run_dense_llr(&mut self, syndrome: &[u8], iterations: usize) {
        let one_minus_damp = 1.0 - self.damping;
        let damping = self.damping;
        let tanh_18 = self.tanh_18;
        let two_atanh_max = self.two_atanh_max;

        if iterations == 0 {
            self.total.fill(0.0);
            return;
        }
        let start_it = if self.cached_iters >= 1 {
            self.total.fill(0.0);
            for (c, &bit) in syndrome.iter().enumerate() {
                let a = self.check_ptr[c];
                let b = self.check_ptr[c + 1];
                let sign = if bit != 0 { -1.0_f64 } else { 1.0_f64 };
                for e in a..b {
                    let val = sign * self.zero_c2v[e];
                    self.c2v[e] = val;
                    self.total[self.edge_var[e] as usize] += val;
                }
            }
            if iterations > 1 {
                for v in 0..self.n_fp {
                    self.w_plus_tot[v] = self.x_weights[v] + self.total[v];
                }
                for e in 0..self.n_edges {
                    self.v2c[e] = self.w_plus_tot[self.edge_var[e] as usize] - self.c2v[e];
                }
            }
            1
        } else {
            self.c2v.fill(0.0);
            for e in 0..self.n_edges {
                self.v2c[e] = self.x_weights[self.edge_var[e] as usize];
            }
            0
        };

        for it in start_it..iterations {
            self.total.fill(0.0);
            for (c, &bit) in syndrome.iter().enumerate() {
                let a = self.check_ptr[c];
                let b = self.check_ptr[c + 1];
                let deg = b - a;
                if deg == 0 {
                    continue;
                }
                let sign = if bit != 0 { -1.0_f64 } else { 1.0_f64 };
                let v2c_c = &self.v2c[a..b];
                let c2v_c = &mut self.c2v[a..b];
                let evar_c = &self.edge_var[a..b];
                let pref = &mut self.prefix[..=deg];
                let ltanh = &mut self.local_tanh[..deg];

                pref[0] = sign;
                for k in 0..deg {
                    let t = tanh_half_clamped(v2c_c[k], tanh_18);
                    ltanh[k] = t;
                    pref[k + 1] = pref[k] * t;
                }
                let mut suffix = 1.0_f64;
                if it == 0 {
                    for k in (0..deg).rev() {
                        let next = two_atanh_clamped(pref[k] * suffix, two_atanh_max);
                        c2v_c[k] = next;
                        self.total[evar_c[k] as usize] += next;
                        suffix *= ltanh[k];
                    }
                } else {
                    for k in (0..deg).rev() {
                        let next = two_atanh_clamped(pref[k] * suffix, two_atanh_max);
                        let updated = one_minus_damp * next + damping * c2v_c[k];
                        c2v_c[k] = updated;
                        self.total[evar_c[k] as usize] += updated;
                        suffix *= ltanh[k];
                    }
                }
            }
            if it + 1 < iterations {
                for v in 0..self.n_fp {
                    self.w_plus_tot[v] = self.x_weights[v] + self.total[v];
                }
                for e in 0..self.n_edges {
                    self.v2c[e] = self.w_plus_tot[self.edge_var[e] as usize] - self.c2v[e];
                }
            }
        }
    }

    #[inline(always)]
    fn cavity_ratio_and_dirty_int(&self, v: usize, z_tot: f64) -> (f64, bool) {
        if self.beta_is_one {
            let r = (z_tot * self.z_w_inv[v]).clamp(self.e_neg12, self.e_pos12);
            let dirty = r < self.r_zero_lo[v] || r > self.r_zero_hi[v];
            (r, dirty)
        } else {
            let raw_r = z_tot * self.z_w_inv[v];
            let dirty = raw_r < self.raw_zero_lo[v] || raw_r > self.raw_zero_hi[v];
            if raw_r <= self.raw_min {
                (self.e_neg12, dirty)
            } else if raw_r >= self.raw_max {
                (self.e_pos12, dirty)
            } else {
                ((self.beta_cal * raw_r.ln()).exp(), dirty)
            }
        }
    }

    /// Branchless vectorized dense cavity readout + dirty marking (pull mode for large graphs,
    /// compact SoA push mode for small L1D-resident graphs).
    fn readout_dense_and_mark(&mut self, z_total_is_sq: bool) {
        let use_pull = self.use_pull_dirty;
        let d_len = unsafe {
            if self.beta_is_one {
                let mut ctx = ReadoutBeta1Ctx {
                    n_fp: self.n_fp,
                    z_total_is_sq,
                    use_pull,
                    e_neg12: self.e_neg12,
                    e_pos12: self.e_pos12,
                    z_total_prev: &self.z_total_prev,
                    z_w_inv: &self.z_w_inv,
                    r_zero_lo: &self.r_zero_lo,
                    r_zero_hi: &self.r_zero_hi,
                    cav_r: &mut self.cav_r,
                    dirty_fp: &mut self.dirty_fp,
                    dirty_fp_list: &mut self.dirty_fp_list,
                };
                dispatch_readout_beta1(self.simd_level, &mut ctx)
            } else {
                let (beta, raw_min, raw_max, raw_zero_lo, raw_zero_hi) = if z_total_is_sq {
                    (
                        0.5 * self.beta_cal,
                        self.raw_sq_min,
                        self.raw_sq_max,
                        self.raw_zero_lo_sq.as_slice(),
                        self.raw_zero_hi_sq.as_slice(),
                    )
                } else {
                    (
                        self.beta_cal,
                        self.raw_min,
                        self.raw_max,
                        self.raw_zero_lo.as_slice(),
                        self.raw_zero_hi.as_slice(),
                    )
                };
                let mut ctx = ReadoutBetaGeneralCtx {
                    n_fp: self.n_fp,
                    z_total_is_raw: z_total_is_sq,
                    use_pull,
                    beta,
                    #[cfg(target_arch = "x86_64")]
                    pow_table: self.pow_table.as_ref(),
                    raw_min,
                    raw_max,
                    e_neg12: self.e_neg12,
                    e_pos12: self.e_pos12,
                    z_total_prev: &self.z_total_prev,
                    z_w_inv: &self.z_w_inv,
                    raw_zero_lo,
                    raw_zero_hi,
                    cav_r: &mut self.cav_r,
                    dirty_fp: &mut self.dirty_fp,
                    dirty_fp_list: &mut self.dirty_fp_list,
                };
                dispatch_readout_beta_general(self.simd_level, &mut ctx)
            }
        };

        if !use_pull {
            self.dirty_z_bits.fill(0);
            let ptr = self.fp_to_zw_ptr.as_ptr();
            let wp = self.fp_to_zw_word.as_ptr();
            let mp = self.fp_to_zw_mask.as_ptr();
            let dzb = self.dirty_z_bits.as_mut_ptr();
            let dp = self.dirty_fp_list.as_ptr();
            unsafe {
                for i in 0..d_len {
                    let fv = *dp.add(i) as usize;
                    let a = *ptr.add(fv) as usize;
                    let b = *ptr.add(fv + 1) as usize;
                    for k in a..b {
                        *dzb.add(*wp.add(k) as usize) |= *mp.add(k);
                    }
                }
            }
        }
    }

    /// Condition primary-sector Z priors from opposite-sector syndrome `s_x`.
    /// Returns borrowed slices `(dirty_z_indices, p_dyn_dirty)` with zero heap allocations.
    pub fn condition_shot(&mut self, s_x: &[u8]) -> (&[u32], &[f64]) {
        assert_eq!(s_x.len(), self.n_x);
        self.dirty_z.clear();
        self.dirty_p.clear();

        if syndrome_is_all_zero(s_x) || self.n_fp == 0 {
            return (&self.dirty_z, &self.dirty_p);
        }

        if self.use_ratio_domain && self.iterations > 0 && self.n_edges > 0 {
            let (stayed_sparse, z_total_is_raw) = self.run_sp_ratio(s_x, true);
            let gen = self.shot_gen;

            if stayed_sparse {
                self.dirty_z_bits.fill(0);
                for i in 0..self.active_vars.len() {
                    let v = self.active_vars[i] as usize;
                    let (r, dirty) = self.cavity_ratio_and_dirty_int(v, self.z_total_prev[v]);
                    self.cav_r[v] = r;
                    if dirty {
                        let a = self.fp_to_zw_ptr[v] as usize;
                        let b = self.fp_to_zw_ptr[v + 1] as usize;
                        mark_word_masks_soa(
                            &mut self.dirty_z_bits,
                            &self.fp_to_zw_word[a..b],
                            &self.fp_to_zw_mask[a..b],
                        );
                    }
                }
                for i in 0..self.zero_always_dirty.len() {
                    let v = self.zero_always_dirty[i] as usize;
                    if self.var_stamp[v] != gen {
                        let a = self.fp_to_zw_ptr[v] as usize;
                        let b = self.fp_to_zw_ptr[v + 1] as usize;
                        mark_word_masks_soa(
                            &mut self.dirty_z_bits,
                            &self.fp_to_zw_word[a..b],
                            &self.fp_to_zw_mask[a..b],
                        );
                    }
                }
                return self.finish_export(true, false);
            }

            self.readout_dense_and_mark(z_total_is_raw);
            return self.finish_export(false, self.use_pull_dirty);
        } else {
            self.dirty_z_bits.fill(0);
            self.next_generation();
            let beta = self.beta_cal;
            let tol = self.dirty_tol;
            self.run_dense_llr(s_x, self.iterations);
            for v_orig in 0..self.n_fp {
                let lc = (-beta * self.total[v_orig]).clamp(-12.0, 12.0);
                let v_int = self.var_orig_to_int[v_orig] as usize;
                self.cav_r[v_int] = lc.exp();
                if (lc - self.log_c_zero[v_orig]).abs() > tol {
                    let a = self.fp_to_zw_ptr[v_int] as usize;
                    let b = self.fp_to_zw_ptr[v_int + 1] as usize;
                    mark_word_masks_soa(
                        &mut self.dirty_z_bits,
                        &self.fp_to_zw_word[a..b],
                        &self.fp_to_zw_mask[a..b],
                    );
                }
            }
        }

        self.finish_export(false, false)
    }

    fn finish_export(&mut self, sparse: bool, from_pull: bool) -> (&[u32], &[f64]) {
        if from_pull {
            if let Some(ref plan) = self.zchain_plan {
                let mut ctx = ZChainExportCtx {
                    plan,
                    lut_sd: &self.bridge_lut,
                    dfp: &self.dirty_fp,
                    cav_r: &self.cav_r,
                    dzb: &mut self.dirty_z_bits,
                    p_tmp: &mut self.p_tmp,
                    tmp_di: &mut self.tail_dirty_idx,
                    dirty_z: &mut self.dirty_z,
                    dirty_p: &mut self.dirty_p,
                    n_z_cols: self.n_z_cols,
                };
                unsafe {
                    dispatch_zchain_export(self.simd_level, &mut ctx);
                }
                return (&self.dirty_z, &self.dirty_p);
            }
            unsafe {
                dispatch_pull_dirty_z_packed(
                    self.simd_level,
                    self.n_z_cols,
                    &self.bridge_ptr_u32,
                    &self.bridge_packed,
                    &self.dirty_fp,
                    &mut self.dirty_z,
                );
            }
        } else {
            collect_dirty_2way(&self.dirty_z_bits, &mut self.dirty_z, self.n_z_cols);
        }

        self.dirty_p.clear();
        if !sparse && self.use_packed_bridges {
            let mut ctx = BridgeExportCtx {
                dirty_z: &self.dirty_z,
                dirty_p: &mut self.dirty_p,
                p_base_sd: &self.p_base_sd,
                bridge_ptr_u32: &self.bridge_ptr_u32,
                bridge_packed: &self.bridge_packed,
                bridge_lut: &self.bridge_lut,
                cav_r: &self.cav_r,
                safe_no_norm: self.max_z_bridge_deg <= 32,
            };
            unsafe {
                dispatch_finish_bridges_sd_packed(self.simd_level, &mut ctx);
            }
        } else if !sparse {
            for &u_u32 in &self.dirty_z {
                let u = u_u32 as usize;
                let [mut s_acc, mut d_acc] = self.p_base_sd[u];
                let start = self.bridge_ptr[u];
                let end = self.bridge_ptr[u + 1];
                let mut j = start;
                while j < end {
                    let chunk_end = (j + 32).min(end);
                    while j < chunk_end {
                        let r = self.cav_r[self.bridge_fp[j] as usize];
                        let c = &self.bridge_lut[self.bridge_cid[j] as usize];
                        s_acc *= c.sd1[0] * r + c.sd0[0];
                        d_acc *= c.sd1[1] * r + c.sd0[1];
                        j += 1;
                    }
                    if chunk_end < end {
                        let inv = 1.0 / s_acc;
                        s_acc = 1.0;
                        d_acc *= inv;
                    }
                }
                self.dirty_p
                    .push((0.5 * (s_acc - d_acc) / s_acc).clamp(0.0, 1.0));
            }
        } else {
            let gen = self.shot_gen;
            for &u_u32 in &self.dirty_z {
                let u = u_u32 as usize;
                let [mut s_acc, mut d_acc] = self.p_base_sd[u];
                let start = self.bridge_ptr[u];
                let end = self.bridge_ptr[u + 1];
                let mut j = start;
                while j < end {
                    let chunk_end = (j + 32).min(end);
                    while j < chunk_end {
                        let (f, cid) = if self.use_packed_bridges {
                            let pk = self.bridge_packed[j];
                            ((pk & 0xFFFF) as usize, (pk >> 16) as usize)
                        } else {
                            (self.bridge_fp[j] as usize, self.bridge_cid[j] as usize)
                        };
                        let r = if self.var_stamp[f] != gen {
                            self.zero_r_final[f]
                        } else {
                            self.cav_r[f]
                        };
                        let c = &self.bridge_lut[cid];
                        s_acc *= c.sd1[0] * r + c.sd0[0];
                        d_acc *= c.sd1[1] * r + c.sd0[1];
                        j += 1;
                    }
                    if chunk_end < end {
                        let inv = 1.0 / s_acc;
                        s_acc = 1.0;
                        d_acc *= inv;
                    }
                }
                self.dirty_p
                    .push((0.5 * (s_acc - d_acc) / s_acc).clamp(0.0, 1.0));
            }
        }
        (&self.dirty_z, &self.dirty_p)
    }

    #[cfg(test)]
    pub(crate) fn set_simd_level(&mut self, level: Level) {
        self.simd_level = level;
    }

    #[cfg(test)]
    fn bridge_competing(&self, j: usize) -> f64 {
        let cid = if self.use_packed_bridges {
            (self.bridge_packed[j] >> 16) as usize
        } else {
            self.bridge_cid[j] as usize
        };
        self.bridge_lut[cid].competing()
    }

    /// Export conditioned dirty priors from an external opposite-sector posterior LLR vector.
    pub fn export_from_llr(&mut self, llr: &[f64]) -> (&[u32], &[f64]) {
        assert_eq!(llr.len(), self.n_fp);
        self.next_generation();
        self.dirty_z.clear();
        self.dirty_p.clear();
        self.dirty_z_bits.fill(0);
        let beta = self.beta_cal;
        let tol = self.dirty_tol;

        for (v_orig, &posterior) in llr.iter().enumerate() {
            let lc = (beta * (self.x_weights[v_orig] - posterior)).clamp(-12.0, 12.0);
            let v_int = self.var_orig_to_int[v_orig] as usize;
            self.cav_r[v_int] = lc.exp();
            if (lc - self.log_c_zero[v_orig]).abs() > tol {
                let a = self.fp_to_zw_ptr[v_int] as usize;
                let b = self.fp_to_zw_ptr[v_int + 1] as usize;
                mark_word_masks_soa(
                    &mut self.dirty_z_bits,
                    &self.fp_to_zw_word[a..b],
                    &self.fp_to_zw_mask[a..b],
                );
            }
        }
        self.finish_export(false, false)
    }

    /// Condition primary-sector Z priors given opposite-sector syndrome `s_x` and uniform-erasure
    /// footprints `erased_fps` (each promoted to marginal X-probability 0.5, LLR = 0.0).
    /// Avoids rebuilding the factor graph per shot while matching exact bridge folding.
    pub fn condition_shot_erased(
        &mut self,
        s_x: &[u8],
        erased_fps: &[u32],
    ) -> (&[u32], &[f64]) {
        assert_eq!(s_x.len(), self.n_x);
        if erased_fps.is_empty() {
            return self.condition_shot(s_x);
        }
        if self.n_fp == 0 {
            self.dirty_z.clear();
            self.dirty_p.clear();
            return (&self.dirty_z, &self.dirty_p);
        }

        let mut saved: Vec<(usize, f64)> = Vec::with_capacity(erased_fps.len());
        for &fi_u32 in erased_fps {
            let fi = fi_u32 as usize;
            if fi < self.n_fp {
                saved.push((fi, self.x_weights[fi]));
                self.x_weights[fi] = 0.0;
            }
        }
        let saved_cached = self.cached_iters;
        self.cached_iters = 0;
        self.run_dense_llr(s_x, self.iterations);
        self.cached_iters = saved_cached;
        for &(fi, w) in saved.iter().rev() {
            self.x_weights[fi] = w;
        }

        self.next_generation();
        self.dirty_z.clear();
        self.dirty_p.clear();
        self.dirty_z_bits.fill(0);
        let beta = self.beta_cal;
        let tol = self.dirty_tol;

        for v_orig in 0..self.n_fp {
            let lc = (-beta * self.total[v_orig]).clamp(-12.0, 12.0);
            let v_int = self.var_orig_to_int[v_orig] as usize;
            self.cav_r[v_int] = lc.exp();
            if (lc - self.log_c_zero[v_orig]).abs() > tol {
                let a = self.fp_to_zw_ptr[v_int] as usize;
                let b = self.fp_to_zw_ptr[v_int + 1] as usize;
                mark_word_masks_soa(
                    &mut self.dirty_z_bits,
                    &self.fp_to_zw_word[a..b],
                    &self.fp_to_zw_mask[a..b],
                );
            }
        }
        // Any footprint hit by a uniform erasure has competing prior c_j = 0.5, so every bridge on
        // that footprint folds to its bare prior b_j (identical to cav_r = 1.0).
        for &(fi, _) in &saved {
            let v_int = self.var_orig_to_int[fi] as usize;
            self.cav_r[v_int] = 1.0;
            let a = self.fp_to_zw_ptr[v_int] as usize;
            let b = self.fp_to_zw_ptr[v_int + 1] as usize;
            mark_word_masks_soa(
                &mut self.dirty_z_bits,
                &self.fp_to_zw_word[a..b],
                &self.fp_to_zw_mask[a..b],
            );
        }
        self.finish_export(false, false)
    }

    /// Return the witness cavity odds ratio `C(f) = exp(clamp(-beta * total[f], -12, 12))`
    /// from the most recent `condition_shot_erased` call for each footprint index in `fps`.
    pub fn last_erased_cavity_ratios(&self, fps: &[u32]) -> Vec<f64> {
        let beta = self.beta_cal;
        fps.iter()
            .map(|&fi_u32| {
                let fi = fi_u32 as usize;
                if fi < self.n_fp {
                    (-beta * self.total[fi]).clamp(-12.0, 12.0).exp()
                } else {
                    1.0
                }
            })
            .collect()
    }

    /// Update internal full `p_dyn_buf` (and optional `log_w_buf`) in O(|dirty|) time.
    pub fn condition_full(
        &mut self,
        s_x: &[u8],
        update_log_weights: bool,
    ) -> (&[f64], &[f64], &[u32]) {
        assert_eq!(s_x.len(), self.n_x);
        if self.last_dirty_weights {
            for &u_u32 in &self.last_dirty {
                let u = u_u32 as usize;
                self.p_dyn_buf[u] = self.quiet[u];
                self.log_w_buf[u] = self.quiet_weights[u];
            }
        } else {
            for &u_u32 in &self.last_dirty {
                let u = u_u32 as usize;
                self.p_dyn_buf[u] = self.quiet[u];
            }
        }
        self.last_dirty.clear();
        self.last_dirty_weights = update_log_weights;

        self.condition_shot(s_x);
        if update_log_weights {
            for (&u_u32, &p) in self.dirty_z.iter().zip(self.dirty_p.iter()) {
                let u = u_u32 as usize;
                self.p_dyn_buf[u] = p;
                let pc = p.clamp(1e-15, 1.0 - 1e-15);
                self.log_w_buf[u] = ((1.0 - pc) / pc).ln();
                self.last_dirty.push(u_u32);
            }
        } else {
            for (&u_u32, &p) in self.dirty_z.iter().zip(self.dirty_p.iter()) {
                self.p_dyn_buf[u_u32 as usize] = p;
                self.last_dirty.push(u_u32);
            }
        }
        (&self.p_dyn_buf, &self.log_w_buf, &self.dirty_z)
    }

    /// Update caller-supplied `out_p` buffer in place in O(|dirty|) time on the pinned persistent buffer,
    /// falling back to a full quiet reset whenever `reset_full` is true or a distinct buffer is supplied.
    pub fn condition_into(&mut self, s_x: &[u8], out_p: &mut [f64], reset_full: bool) -> usize {
        assert_eq!(s_x.len(), self.n_x);
        assert_eq!(out_p.len(), self.n_z_cols);
        let ptr = out_p.as_mut_ptr() as usize;
        if !reset_full && self.pinned_external_ptr == 0 {
            self.pinned_external_ptr = ptr;
            out_p.copy_from_slice(&self.quiet);
            self.last_external_dirty.clear();
        } else if reset_full || ptr != self.pinned_external_ptr {
            out_p.copy_from_slice(&self.quiet);
            if ptr == self.pinned_external_ptr {
                self.last_external_dirty.clear();
            }
        } else {
            for &u_u32 in &self.last_external_dirty {
                let u = u_u32 as usize;
                out_p[u] = self.quiet[u];
            }
            self.last_external_dirty.clear();
        }
        self.condition_shot(s_x);
        if ptr == self.pinned_external_ptr {
            for (&u_u32, &p) in self.dirty_z.iter().zip(self.dirty_p.iter()) {
                out_p[u_u32 as usize] = p;
                self.last_external_dirty.push(u_u32);
            }
        } else {
            for (&u_u32, &p) in self.dirty_z.iter().zip(self.dirty_p.iter()) {
                out_p[u_u32 as usize] = p;
            }
        }
        self.dirty_z.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_c_zero_exact_two_var_check() {
        let mut eng = CavityEngine::new(
            1,
            2,
            1,
            vec![0, 2],
            vec![0, 1],
            vec![9.0_f64.ln(), 4.0_f64.ln()],
            vec![0.1, 0.2],
            vec![0.05],
            vec![],
            vec![],
            vec![],
            vec![0, 0],
            vec![],
            1.0,
            0.5,
            10,
            15,
            0.05,
        )
        .unwrap();
        let mut llr = vec![0.0; 2];
        let mut raw = vec![0.0; 2];
        eng.damped_sp_into(&[0], 15, &mut llr, &mut raw);
        assert!((raw[0] - (0.25_f64).ln()).abs() < 1e-12);
        assert!((raw[1] - (1.0 / 9.0_f64).ln()).abs() < 1e-12);
    }

    #[test]
    fn test_ratio_domain_matches_llr_domain_exact() {
        let n_x = 8;
        let n_fp = 15;
        let mut check_ptr = vec![0usize; n_x + 1];
        let mut edge_var = Vec::new();
        for c in 0..n_x {
            edge_var.push(c as u32);
            if c > 0 {
                edge_var.push((n_x + c - 1) as u32);
            }
            if c + 1 < n_x {
                edge_var.push((n_x + c) as u32);
            }
            check_ptr[c + 1] = edge_var.len();
        }
        let p_marg: Vec<f64> = (0..n_fp).map(|i| 0.005 + 0.001 * (i as f64)).collect();
        let x_weights: Vec<f64> = p_marg.iter().map(|&p| (-p).ln_1p() - p.ln()).collect();
        let p_pure: Vec<f64> = p_marg.iter().map(|&p| 0.5 * p).collect();
        let n_z_cols = 6;
        let p_base_z = vec![0.01; n_z_cols];
        let mut bridge_fp = Vec::new();
        let mut bridge_z = Vec::new();
        let mut bridge_p = Vec::new();
        let mut by_z = vec![Vec::new(); n_z_cols];
        for f in 0..n_fp {
            for k in 0..2 {
                let u = (f + k) % n_z_cols;
                let j = bridge_p.len();
                bridge_fp.push(f as u32);
                bridge_z.push(u as u32);
                bridge_p.push(0.002 * ((k + 1) as f64));
                by_z[u].push(j as u32);
            }
        }
        let mut bridge_ptr = vec![0usize; n_z_cols + 1];
        let mut bridge_by_z = Vec::new();
        for u in 0..n_z_cols {
            bridge_by_z.extend_from_slice(&by_z[u]);
            bridge_ptr[u + 1] = bridge_by_z.len();
        }

        for &beta in &[1.0_f64, 0.8_f64] {
            let mut eng = CavityEngine::new(
                n_x,
                n_fp,
                n_z_cols,
                check_ptr.clone(),
                edge_var.clone(),
                x_weights.clone(),
                p_pure.clone(),
                p_base_z.clone(),
                bridge_fp.clone(),
                bridge_z.clone(),
                bridge_p.clone(),
                bridge_ptr.clone(),
                bridge_by_z.clone(),
                beta,
                0.5,
                10,
                15,
                0.05,
            )
            .unwrap();
            assert!(eng.use_ratio_domain);

            let mut llr_ratio = vec![0.0; n_fp];
            let mut raw_ratio = vec![0.0; n_fp];
            let mut llr_dense = vec![0.0; n_fp];

            for mask in 1usize..64 {
                let syn: Vec<u8> = (0..n_x).map(|i| ((mask >> i) & 1) as u8).collect();
                eng.damped_sp_into(&syn, 10, &mut llr_ratio, &mut raw_ratio);
                eng.run_dense_llr(&syn, 10);
                for v in 0..n_fp {
                    llr_dense[v] = eng.x_weights[v] + eng.total[v];
                    assert!(
                        (llr_ratio[v] - llr_dense[v]).abs() < 1e-12,
                        "beta={beta} mask={mask} v={v}: ratio={} dense={}",
                        llr_ratio[v],
                        llr_dense[v]
                    );
                    assert!((raw_ratio[v] + eng.total[v]).abs() < 1e-12);
                }
                let (d1, p1) = {
                    let (d, p) = eng.condition_shot(&syn);
                    (d.to_vec(), p.to_vec())
                };
                let (d2, p2) = {
                    let (d, p) = eng.export_from_llr(&llr_dense);
                    (d.to_vec(), p.to_vec())
                };
                assert_eq!(d1, d2);
                for (a, b) in p1.iter().zip(p2.iter()) {
                    assert!((a - b).abs() < 1e-13);
                }
            }
        }
    }

    #[test]
    fn generation_wrap_discards_old_membership() {
        let mut eng = CavityEngine::new(
            2,
            2,
            1,
            vec![0, 1, 2],
            vec![0, 1],
            vec![2.; 2],
            vec![0.1; 2],
            vec![0.],
            vec![0, 1],
            vec![0, 0],
            vec![0.1; 2],
            vec![0, 2],
            vec![0, 1],
            1.,
            0.5,
            3,
            15,
            0.,
        )
        .unwrap();
        let expected = eng.condition_shot(&[1, 0]).1.to_vec();
        eng.condition_shot(&[0, 1]);
        eng.shot_gen = u32::MAX;
        eng.iter_gen = u32::MAX;
        assert_eq!(eng.condition_shot(&[1, 0]).1, expected);
    }

    #[test]
    fn test_competing_bridge_xor_table_and_algebraic_prob() {
        let p_pure = 0.02_f64;
        let b0 = 0.05_f64;
        let b1 = 0.03_f64;
        let p_marg = xor_prob(xor_prob(p_pure, b0), b1);
        let w = (-p_marg).ln_1p() - p_marg.ln();
        let eng = CavityEngine::new(
            1,
            1,
            2,
            vec![0, 1],
            vec![0],
            vec![w],
            vec![p_pure],
            vec![0.01, 0.02],
            vec![0, 0],
            vec![0, 1],
            vec![b0, b1],
            vec![0, 1, 2],
            vec![0, 1],
            1.0,
            0.5,
            10,
            15,
            0.05,
        )
        .unwrap();
        let c0 = xor_prob(p_pure, b1);
        let c1 = xor_prob(p_pure, b0);
        assert!((eng.bridge_competing(0) - c0).abs() < 1e-15);
        assert!((eng.bridge_competing(1) - c1).abs() < 1e-15);

        // Verify algebraic bridge_prob_from_ratio matches logaddexp+expit formula to < 1e-15!
        for &lc in &[-12.0, -5.3, -0.7, 0.0, 0.7, 4.2, 12.0] {
            let cav_even = 0.0_f64.min(-lc);
            let cav_odd = 0.0_f64.min(lc);
            let c_lp = c0.ln();
            let c_lq = (-c0).ln_1p();
            let b_lo = b0.ln() - (-b0).ln_1p();
            let ref_p = expit(
                b_lo + logaddexp(c_lq + cav_odd, c_lp + cav_even)
                    - logaddexp(c_lq + cav_even, c_lp + cav_odd),
            );
            let alg_p = bridge_prob_from_ratio(lc.exp(), c0, 1.0 - c0, b0, 1.0 - b0);
            assert!(
                (ref_p - alg_p).abs() < 1e-15,
                "lc={lc}: ref={ref_p} alg={alg_p}"
            );
        }
    }

    fn available_test_levels() -> Vec<(&'static str, Level)> {
        crate::simd::supported_levels()
    }

    fn assert_engine_matches_llr_all_levels(eng: &mut CavityEngine, syndromes: &[Vec<u8>]) {
        let n_fp = eng.n_fp;
        let iters = eng.iterations;
        let mut llr_ref = vec![0.0; n_fp];
        let mut llr_got = vec![0.0; n_fp];
        let mut raw_got = vec![0.0; n_fp];
        let mut refs: Vec<(Vec<f64>, Vec<u32>, Vec<f64>)> = Vec::with_capacity(syndromes.len());
        for syn in syndromes {
            eng.run_dense_llr(syn, iters);
            for v in 0..n_fp {
                llr_ref[v] = eng.x_weights[v] + eng.total[v];
            }
            let (d, p) = eng.export_from_llr(&llr_ref);
            refs.push((llr_ref.clone(), d.to_vec(), p.to_vec()));
        }

        for (label, level) in available_test_levels() {
            eng.set_simd_level(level);
            for (si, syn) in syndromes.iter().enumerate() {
                let (ref_llr, ref_d, ref_p) = &refs[si];
                eng.damped_sp_into(syn, iters, &mut llr_got, &mut raw_got);
                for v in 0..n_fp {
                    assert!(
                        (llr_got[v] - ref_llr[v]).abs() < 1e-12,
                        "level={label} shot={si} v={v}: got={} ref={}",
                        llr_got[v],
                        ref_llr[v]
                    );
                }
                let (d_got, p_got) = {
                    let (d, p) = eng.condition_shot(syn);
                    (d.to_vec(), p.to_vec())
                };
                if !syn.iter().all(|&b| b == 0) {
                    assert_eq!(d_got, *ref_d, "level={label} shot={si} dirty set mismatch");
                    for (k, (&a, &b)) in p_got.iter().zip(ref_p.iter()).enumerate() {
                        assert!(
                            (a - b).abs() < 1e-12,
                            "level={label} shot={si} idx={k}: got={a} ref={b} diff={}",
                            (a - b).abs()
                        );
                    }
                }
            }
        }
    }

    /// Build a synthetic time-translation-symmetric factor graph with `s` stabilizers per round
    /// and `rounds` rounds, exercising `ContigGroup<15/14/12/8/6>`, `MultiContig6x2`,
    /// `ContigBlock`, `DenseGroup12`, `DenseGroupSmall`, and `ZChainExportPlan`.
    fn build_time_symmetric_engine(
        s: usize,
        rounds: usize,
        beta: f64,
        high_weight: bool,
    ) -> CavityEngine {
        let n_x = s * rounds;
        // Per (st, t): 6 variable types so every bulk check has degree >= 6 (triggers NO_CLAMP
        // and ContigGroup). Types 0..4 connect (st, t) and ((st + d) % s, t); type 5 connects
        // (st, t) and (st, t + 1) for time-like edges.
        let n_fp = s * rounds * 6;
        let var_id = |st: usize, t: usize, kind: usize| -> u32 { ((t * s + st) * 6 + kind) as u32 };

        let mut check_ptr = vec![0usize; n_x + 1];
        let mut edge_var = Vec::new();
        for t in 0..rounds {
            for st in 0..s {
                let c = t * s + st;
                // Distinct 2-check spatial signatures (kinds 0..3) + 1 local (kind 4) + 1 time-like (kind 5)
                // -> every variable has a unique check signature just like deduplicated QEC DEMs.
                edge_var.push(var_id(st, t, 0));
                edge_var.push(var_id((st + 1) % s, t, 0));
                edge_var.push(var_id(st, t, 1));
                edge_var.push(var_id((st + 2) % s, t, 1));
                edge_var.push(var_id(st, t, 2));
                edge_var.push(var_id((st + 3) % s, t, 2));
                edge_var.push(var_id(st, t, 3));
                edge_var.push(var_id((st + 5) % s, t, 3));
                edge_var.push(var_id(st, t, 4));
                if t + 1 < rounds {
                    edge_var.push(var_id(st, t, 5));
                }
                if t > 0 {
                    edge_var.push(var_id(st, t - 1, 5));
                }
                check_ptr[c + 1] = edge_var.len();
            }
        }

        let mut x_weights = Vec::with_capacity(n_fp);
        let mut p_pure = Vec::with_capacity(n_fp);
        for _t in 0..rounds {
            for st in 0..s {
                for kind in 0..6 {
                    let p = if high_weight && kind == 0 {
                        1e-18
                    } else {
                        0.004 + 0.0005 * ((st + kind) % 5) as f64
                    };
                    let w = if high_weight && kind == 0 {
                        44.0 // pushes z_total_prev near 1e35+ to stress Avx2::tanh_ab guard
                    } else {
                        (-p).ln_1p() - p.ln()
                    };
                    x_weights.push(w);
                    p_pure.push(0.4 * p);
                }
            }
        }

        // Time-symmetric Z-columns (2 per stabilizer per round) with bridges to trigger ZChainExportPlan
        let n_z_cols = s * rounds * 2;
        let p_base_z = vec![0.006; n_z_cols];
        let mut bridge_fp = Vec::new();
        let mut bridge_z = Vec::new();
        let mut bridge_p = Vec::new();
        let mut by_z = vec![Vec::new(); n_z_cols];
        for t in 0..rounds {
            for st in 0..s {
                for sub in 0..2 {
                    let u = (t * s + st) * 2 + sub;
                    let deg_z = if sub == 0 { 3 } else { 2 };
                    for k in 0..deg_z {
                        let f = var_id((st + k) % s, t, sub * 2 + (k % 2));
                        let j = bridge_p.len();
                        bridge_fp.push(f);
                        bridge_z.push(u as u32);
                        bridge_p.push(0.002 + 0.0007 * (k as f64));
                        by_z[u].push(j as u32);
                    }
                }
            }
        }
        let mut bridge_ptr = vec![0usize; n_z_cols + 1];
        let mut bridge_by_z = Vec::new();
        for u in 0..n_z_cols {
            bridge_by_z.extend_from_slice(&by_z[u]);
            bridge_ptr[u + 1] = bridge_by_z.len();
        }

        CavityEngine::new(
            n_x,
            n_fp,
            n_z_cols,
            check_ptr,
            edge_var,
            x_weights,
            p_pure,
            p_base_z,
            bridge_fp,
            bridge_z,
            bridge_p,
            bridge_ptr,
            bridge_by_z,
            beta,
            0.5,
            10,
            15,
            0.05,
        )
        .unwrap()
    }

    #[test]
    fn test_all_simd_backends_contig15_14_8_m6x2_and_zchain() {
        // 17 rounds x 12 stabilizers: exercises ContigGroup<15> (AVX2/AVX-512) or <14> (NEON/SSE),
        // ContigBlock interleaving, boundary DenseGroup12, ZChainExportPlan, beta=1.0 and beta=0.8.
        for &beta in &[1.0_f64, 0.8_f64] {
            let mut eng = build_time_symmetric_engine(12, 17, beta, false);
            assert!(eng.use_ratio_domain);
            assert!(
                !eng.contig_g15.is_empty() || !eng.contig_g14.is_empty(),
                "expected ContigGroup<15> or <14>"
            );
            assert!(!eng.contig_blocks.is_empty(), "expected ContigBlock");
            let n_x = eng.n_x;
            let syndromes = vec![
                // Sparse single-check syndrome
                {
                    let mut s = vec![0u8; n_x];
                    s[15] = 1;
                    s
                },
                // Dense multi-round syndrome (triggers dense SP + ZChain export)
                (0..n_x)
                    .map(|i| u8::from(i % 7 == 0 || i % 19 == 3))
                    .collect(),
                // Heavy syndrome (fires >= 25% of checks)
                (0..n_x).map(|i| u8::from(i % 4 == 1)).collect(),
            ];
            assert_engine_matches_llr_all_levels(&mut eng, &syndromes);
        }

        // 11 rounds x 12 stabilizers: exercises ContigGroup<8> (2x k-unrolled on AVX2!)
        {
            let mut eng = build_time_symmetric_engine(12, 11, 0.8, false);
            assert!(!eng.contig_g8.is_empty(), "expected ContigGroup<8>");
            let n_x = eng.n_x;
            let syndromes = vec![(0..n_x).map(|i| u8::from(i % 5 == 2)).collect()];
            assert_engine_matches_llr_all_levels(&mut eng, &syndromes);
        }

        // 5 rounds x 12 stabilizers: exercises MultiContig6x2 + ZChainExportPlan (pull mode)
        {
            let mut eng = build_time_symmetric_engine(12, 5, 1.0, false);
            assert!(!eng.contig_m6x2.is_empty(), "expected MultiContig6x2");
            let n_x = eng.n_x;
            let syndromes = vec![(0..n_x).map(|i| u8::from(i % 6 == 1)).collect()];
            assert_engine_matches_llr_all_levels(&mut eng, &syndromes);
        }
    }

    #[test]
    fn test_all_simd_backends_extreme_weights_and_small_groups() {
        // Exercises extreme weights (w = 44.0 -> z_total > 1e35), DenseGroupSmall (W=4 and W=8),
        // NO_CLAMP=false (deg < 5), and saturated pow_remez lanes across every SIMD backend.
        let mut eng = build_time_symmetric_engine(12, 17, 0.8, true);
        let n_x = eng.n_x;
        let syndromes = vec![(0..n_x).map(|i| u8::from(i % 3 == 0)).collect()];
        assert_engine_matches_llr_all_levels(&mut eng, &syndromes);

        // Mixed-degree non-symmetric graph (deg 2..7) -> DenseGroupSmall (W=8, W=4), NO_CLAMP=false
        let n_x = 11;
        let n_fp = 23;
        let mut check_ptr = vec![0usize; n_x + 1];
        let mut edge_var = Vec::new();
        for c in 0..n_x {
            let deg = 2 + (c % 6);
            for k in 0..deg {
                edge_var.push(((c * 2 + k) % n_fp) as u32);
            }
            check_ptr[c + 1] = edge_var.len();
        }
        let x_weights: Vec<f64> = (0..n_fp)
            .map(|i| {
                if i % 5 == 0 {
                    44.0
                } else {
                    3.5 + 0.3 * (i as f64)
                }
            })
            .collect();
        let p_pure = vec![0.005; n_fp];
        let n_z = 9;
        let p_base_z = vec![0.01; n_z];
        let mut bridge_fp = Vec::new();
        let mut bridge_z = Vec::new();
        let mut bridge_p = Vec::new();
        let mut by_z = vec![Vec::new(); n_z];
        for f in 0..n_fp {
            let u = f % n_z;
            let j = bridge_p.len();
            bridge_fp.push(f as u32);
            bridge_z.push(u as u32);
            bridge_p.push(0.004);
            by_z[u].push(j as u32);
        }
        let mut bridge_ptr = vec![0usize; n_z + 1];
        let mut bridge_by_z = Vec::new();
        for u in 0..n_z {
            bridge_by_z.extend_from_slice(&by_z[u]);
            bridge_ptr[u + 1] = bridge_by_z.len();
        }
        for &beta in &[1.0_f64, 0.75_f64] {
            let mut small_eng = CavityEngine::new(
                n_x,
                n_fp,
                n_z,
                check_ptr.clone(),
                edge_var.clone(),
                x_weights.clone(),
                p_pure.clone(),
                p_base_z.clone(),
                bridge_fp.clone(),
                bridge_z.clone(),
                bridge_p.clone(),
                bridge_ptr.clone(),
                bridge_by_z.clone(),
                beta,
                0.5,
                10,
                15,
                0.05,
            )
            .unwrap();
            assert!(!small_eng.dense_groups_small.is_empty());
            let syns = vec![
                vec![1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1],
                vec![0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0],
            ];
            assert_engine_matches_llr_all_levels(&mut small_eng, &syns);
        }
    }

    #[test]
    fn test_all_simd_backends_heap_scratch_high_degree() {
        // Check degree 45 > MAX_STACK_DEG (40) exercises dispatch_dense_iter_heap across all levels.
        let n_x = 12;
        let deg = MAX_STACK_DEG + 5;
        let n_fp = deg * 2;
        let mut check_ptr = vec![0usize; n_x + 1];
        let mut edge_var = Vec::new();
        for c in 0..n_x {
            for k in 0..deg {
                edge_var.push(((c * 3 + k) % n_fp) as u32);
            }
            check_ptr[c + 1] = edge_var.len();
        }
        let x_weights = vec![4.5; n_fp];
        let p_pure = vec![0.005; n_fp];
        let n_z = 4;
        let p_base_z = vec![0.01; n_z];
        let bridge_fp: Vec<u32> = (0..n_fp as u32).collect();
        let bridge_z: Vec<u32> = (0..n_fp).map(|f| (f % n_z) as u32).collect();
        let bridge_p = vec![0.003; n_fp];
        let mut by_z = vec![Vec::new(); n_z];
        for (j, &u) in bridge_z.iter().enumerate() {
            by_z[u as usize].push(j as u32);
        }
        let mut bridge_ptr = vec![0usize; n_z + 1];
        let mut bridge_by_z = Vec::new();
        for u in 0..n_z {
            bridge_by_z.extend_from_slice(&by_z[u]);
            bridge_ptr[u + 1] = bridge_by_z.len();
        }
        let mut eng = CavityEngine::new(
            n_x,
            n_fp,
            n_z,
            check_ptr,
            edge_var,
            x_weights,
            p_pure,
            p_base_z,
            bridge_fp,
            bridge_z,
            bridge_p,
            bridge_ptr,
            bridge_by_z,
            0.8,
            0.5,
            10,
            15,
            0.05,
        )
        .unwrap();
        assert!(eng.max_check_deg > MAX_STACK_DEG);
        let syns = vec![vec![1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1]];
        assert_engine_matches_llr_all_levels(&mut eng, &syns);
    }
}
