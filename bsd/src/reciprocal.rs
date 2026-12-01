//! Split-prior reciprocal cavity transport and elementary Bethe joint scoring.
#![forbid(unsafe_code)]

use crate::cavity_sp::xor_prob;
use std::collections::HashMap;
use std::ops::Range;

const EPS: f64 = 1e-12;

fn llr(p: f64) -> f64 {
    let p = p.clamp(EPS, 1.0 - EPS);
    (-p).ln_1p() - p.ln()
}

fn field(spin: f64) -> f64 {
    let t = spin.clamp(-1.0 + EPS, 1.0 - EPS);
    t.ln_1p() - (-t).ln_1p()
}

#[cfg(test)]
fn transport(z_field: f64, companion: f64) -> f64 {
    field((z_field * 0.5).tanh() * companion)
}

#[derive(Clone, Copy)]
struct LogSpin {
    magnitude: f64,
    negative: bool,
}

impl LogSpin {
    const ONE: Self = Self {
        magnitude: 0.0,
        negative: false,
    };

    fn new(spin: f64) -> Self {
        Self {
            magnitude: spin.abs().max(1e-100).ln(),
            negative: spin.is_sign_negative(),
        }
    }

    fn times(self, other: Self) -> Self {
        Self {
            magnitude: self.magnitude + other.magnitude,
            negative: self.negative ^ other.negative,
        }
    }

    fn without(self, other: Self) -> Self {
        Self {
            magnitude: self.magnitude - other.magnitude,
            negative: self.negative ^ other.negative,
        }
    }

    fn spin(self) -> f64 {
        self.magnitude.min(0.0).exp() * if self.negative { -1.0 } else { 1.0 }
    }
}

#[derive(Default)]
struct ZeroStart {
    first: Vec<f64>,
    second_messages: Vec<f64>,
    second_input: Vec<f64>,
    second_spin: Vec<f64>,
}

struct ParityBp {
    changed_rows: Vec<bool>,
    rows: Vec<Range<usize>>,
    vars: Vec<usize>,
    var_ptr: Vec<usize>,
    var_edges: Vec<usize>,
    row_of: Vec<usize>,
    incoming: Vec<f64>,
    messages: Vec<f64>,
    total: Vec<f64>,
    prefix: Vec<f64>,
    spins: Vec<f64>,
}

impl ParityBp {
    fn new(n_vars: usize, rows: &[Vec<usize>]) -> Result<Self, &'static str> {
        let mut by_var = vec![Vec::new(); n_vars];
        let mut vars = Vec::new();
        let mut row_of = Vec::new();
        let mut ranges = Vec::with_capacity(rows.len());
        for (r, row) in rows.iter().enumerate() {
            let start = vars.len();
            for &v in row {
                let edges = by_var
                    .get_mut(v)
                    .ok_or("check variable index out of range")?;
                if edges.last().is_some_and(|&e| row_of[e] == r) {
                    return Err("duplicate check variable index");
                }
                edges.push(vars.len());
                vars.push(v);
                row_of.push(r);
            }
            ranges.push(start..vars.len());
        }
        let n = vars.len();
        let width = rows.iter().map(Vec::len).max().unwrap_or(0);
        let mut var_ptr = Vec::with_capacity(n_vars + 1);
        var_ptr.push(0);
        for edges in &by_var {
            var_ptr.push(var_ptr.last().unwrap() + edges.len());
        }
        Ok(Self {
            changed_rows: vec![false; ranges.len()],
            rows: ranges,
            vars,
            var_ptr,
            var_edges: by_var.into_iter().flatten().collect(),
            row_of,
            incoming: vec![0.0; n],
            messages: vec![0.0; n],
            total: vec![0.0; n_vars],
            prefix: vec![0.0; width + 1],
            spins: vec![0.0; n],
        })
    }

    fn edges_of(&self, v: usize) -> &[usize] {
        &self.var_edges[self.var_ptr[v]..self.var_ptr[v + 1]]
    }

    fn update_row(&mut self, r: usize, bit: u8, first: bool) {
        let edges = self.rows[r].clone();
        self.prefix[0] = if bit == 0 { 1.0 } else { -1.0 };
        for (k, e) in edges.clone().enumerate() {
            self.prefix[k + 1] = self.prefix[k] * self.spins[e];
        }
        let mut suffix = 1.0;
        for (k, e) in edges.enumerate().rev() {
            let next = field(self.prefix[k] * suffix);
            let msg = if first {
                next
            } else {
                0.5 * (next + self.messages[e])
            };
            self.messages[e] = msg;
            self.total[self.vars[e]] += msg;
            suffix *= self.spins[e];
        }
    }

    fn step(&mut self, prior: &[f64], syndrome: &[u8], first: bool) {
        for (e, &v) in self.vars.iter().enumerate() {
            let voltage = prior[v] + self.total[v] - self.messages[e];
            self.incoming[e] = voltage;
            self.spins[e] = (voltage * 0.5).tanh();
        }
        self.total.fill(0.0);
        for (r, &bit) in syndrome.iter().enumerate() {
            self.update_row(r, bit, first);
        }
    }

    fn run(&mut self, prior: &[f64], syndrome: &[u8], iterations: usize) {
        self.messages.fill(0.0);
        self.total.fill(0.0);
        for i in 0..iterations {
            self.step(prior, syndrome, i == 0);
        }
    }

    // Negating a first-round check only flips its messages. In round two,
    // rows outside the changed input cone reuse the quiet messages as well.
    fn zero_start(&mut self, prior: &[f64], iters: usize) -> ZeroStart {
        let quiet = vec![0; self.rows.len()];
        self.run(prior, &quiet, 1);
        let first = self.messages.clone();
        if iters < 2 {
            return ZeroStart {
                first,
                ..Default::default()
            };
        }
        self.step(prior, &quiet, false);
        ZeroStart {
            first,
            second_messages: self.messages.clone(),
            second_input: self.incoming.clone(),
            second_spin: self.spins.clone(),
        }
    }

    fn copy_row(&mut self, r: usize, bit: u8, messages: &[f64]) {
        for e in self.rows[r].clone().rev() {
            let msg = if bit == 0 { messages[e] } else { -messages[e] };
            self.messages[e] = msg;
            self.total[self.vars[e]] += msg;
        }
    }

    fn run_fixed(&mut self, prior: &[f64], syndrome: &[u8], iters: usize, zero: &ZeroStart) {
        self.total.fill(0.);
        for (r, &bit) in syndrome.iter().enumerate() {
            self.copy_row(r, bit, &zero.first);
        }
        if iters == 1 {
            return;
        }
        self.changed_rows.fill(false);
        for (e, &v) in self.vars.iter().enumerate() {
            let voltage = prior[v] + self.total[v] - self.messages[e];
            if voltage.to_bits() == zero.second_input[e].to_bits() {
                self.spins[e] = zero.second_spin[e];
            } else {
                self.spins[e] = (voltage * 0.5).tanh();
                self.changed_rows[self.row_of[e]] = true;
            }
        }
        self.total.fill(0.);
        for (r, &bit) in syndrome.iter().enumerate() {
            if self.changed_rows[r] {
                self.update_row(r, bit, false);
            } else {
                self.copy_row(r, bit, &zero.second_messages);
            }
        }
        for _ in 2..iters {
            self.step(prior, syndrome, false);
        }
    }
}

fn probabilities_valid(p: &[f64]) -> bool {
    p.iter().all(|p| (0.0..=1.0).contains(p))
}

fn syndrome_valid(s: &[u8], len: usize) -> bool {
    s.len() == len && s.iter().all(|&x| x <= 1)
}

/// (opposite footprint, primary column, Bernoulli prior).
pub type Bridge = (usize, usize, f64);

struct Feedback {
    group: usize,
    bridge: usize,
    fz: usize,
}

struct Echo {
    x_edge: usize,
    fz: usize,
    xz: usize,
}

/// Opt-in reciprocal prior engine. No state is shared with the unary export.
pub struct ReciprocalEngine {
    x: ParityBp,
    z: ParityBp,
    bridges: Vec<Bridge>,
    feedback: Vec<Feedback>,
    footprint_by_fz: Vec<usize>,
    echo: Vec<Echo>,
    bare: Vec<f64>,
    companion: Vec<f64>,
    pure_x: Vec<LogSpin>,
    pure_z: Vec<f64>,
    split: Vec<f64>,
    unary_llr: Vec<f64>,
    zero_z: ZeroStart,
    fed: Vec<LogSpin>,
    deleted: Vec<LogSpin>,
    aggregate: Vec<LogSpin>,
    excluded: Vec<LogSpin>,
    delta: Vec<f64>,
    x_prior: Vec<f64>,
    x_row_prod: Vec<LogSpin>,
    x_spins: Vec<LogSpin>,
    xz_prod: Vec<LogSpin>,
    ratios: Vec<LogSpin>,
    bridge_field: Vec<f64>,
    bridge_fix: Vec<f64>,
    fed_groups: Vec<(usize, usize)>,
    group_of: Vec<usize>,
    deleted_groups: Vec<(usize, usize)>,
    fed_values: Vec<LogSpin>,
    z_spins: Vec<f64>,
    z_extrinsic: Vec<f64>,
    x_old: Vec<LogSpin>,
    old_field: Vec<f64>,
    bare_incoming: Vec<f64>,
    excluded_field: Vec<f64>,
    calibrated_x: Vec<f64>,
    calibrated_fz: Vec<f64>,
    output: Vec<f64>,
    beta: f64,
    z_iters: usize,
    x_iters: usize,
}

impl ReciprocalEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x_rows: &[Vec<usize>],
        z_rows: &[Vec<usize>],
        pure_x: &[f64],
        pure_z: &[f64],
        bridges: &[Bridge],
        beta: f64,
        z_iters: usize,
        x_iters: usize,
    ) -> Result<Self, &'static str> {
        let nx = pure_x.len();
        let nz = pure_z.len();
        let nb = bridges.len();
        if !(0.0 < beta && beta <= 1.0) || z_iters == 0 || x_iters == 0 {
            return Err("invalid reciprocal calibration or iteration count");
        }
        if !probabilities_valid(pure_x)
            || !probabilities_valid(pure_z)
            || bridges
                .iter()
                .any(|&(f, u, p)| f >= nx || u >= nz || !(0.0..=1.0).contains(&p))
        {
            return Err("invalid reciprocal bridge or prior");
        }
        let x = ParityBp::new(nx, x_rows)?;
        let mut z = ParityBp::new(nz, z_rows)?;
        let mut split = pure_z.to_vec();
        let mut z_products: Vec<_> = pure_z.iter().map(|p| LogSpin::new(1.0 - 2.0 * p)).collect();
        for &(_, u, p) in bridges {
            split[u] = xor_prob(split[u], p);
            z_products[u] = z_products[u].times(LogSpin::new(1.0 - 2.0 * p));
        }
        // Bridges with identical prior and companion at one primary column receive
        // the same field. The same equality holds for a deleted primary edge.
        let bare: Vec<_> = bridges.iter().map(|&(_, _, p)| llr(p)).collect();
        let companion: Vec<_> = bridges
            .iter()
            .map(|&(_, u, p)| z_products[u].without(LogSpin::new(1.0 - 2.0 * p)).spin())
            .collect();
        let mut fed_map = HashMap::new();
        let mut fed_groups = Vec::new();
        let mut group_of = Vec::with_capacity(nb);
        let mut deleted_map = HashMap::new();
        let mut deleted_groups = Vec::new();
        let split: Vec<_> = split.into_iter().map(llr).collect();
        let zero_z = z.zero_start(&split, z_iters);
        let mut fz_ids = HashMap::new();
        let mut xz_ids = HashMap::new();
        let mut footprint_by_fz = Vec::new();
        let mut feedback = Vec::new();
        let mut echo = Vec::new();
        for (j, &(f, u, _)) in bridges.iter().enumerate() {
            let kind = (bare[j].to_bits(), companion[j].to_bits());
            group_of.push(*fed_map.entry((u, kind)).or_insert_with(|| {
                fed_groups.push((j, u));
                fed_groups.len() - 1
            }));
            for &ze in z.edges_of(u) {
                let row = z.row_of[ze];
                let fz = *fz_ids.entry((f, row)).or_insert_with(|| {
                    let id = footprint_by_fz.len();
                    footprint_by_fz.push(f);
                    for &xe in x.edges_of(f) {
                        let next = xz_ids.len();
                        let xz = *xz_ids.entry((x.row_of[xe], row)).or_insert(next);
                        echo.push(Echo {
                            x_edge: xe,
                            fz: id,
                            xz,
                        });
                    }
                    id
                });
                feedback.push(Feedback {
                    group: *deleted_map.entry((ze, kind)).or_insert_with(|| {
                        deleted_groups.push((j, ze));
                        deleted_groups.len() - 1
                    }),
                    bridge: j,
                    fz,
                });
            }
        }
        let nfz = footprint_by_fz.len();
        let ne = echo.len();
        let nxe = x.vars.len();
        Ok(Self {
            x,
            z,
            bridges: bridges.to_vec(),
            footprint_by_fz,
            echo,
            bare,
            companion,
            fed_values: vec![LogSpin::ONE; fed_groups.len()],
            fed_groups,
            group_of,
            deleted: vec![LogSpin::ONE; deleted_groups.len()],
            deleted_groups,
            z_spins: vec![0.; nz],
            z_extrinsic: vec![0.; z_rows.iter().map(Vec::len).sum()],
            x_old: vec![LogSpin::ONE; nxe],
            old_field: vec![0.; nxe],
            bare_incoming: vec![0.; nxe],
            excluded_field: vec![0.; nfz],
            calibrated_x: vec![0.; nx],
            calibrated_fz: vec![0.; nfz],
            pure_x: pure_x.iter().map(|p| LogSpin::new(1.0 - 2.0 * p)).collect(),
            pure_z: pure_z.to_vec(),
            split,
            unary_llr: vec![0.0; nz],
            zero_z,
            fed: vec![LogSpin::ONE; nb],
            feedback,
            aggregate: vec![LogSpin::ONE; nx],
            excluded: vec![LogSpin::ONE; nfz],
            delta: vec![0.0; nfz],
            x_prior: vec![0.0; nx],
            x_row_prod: vec![LogSpin::ONE; x_rows.len()],
            x_spins: vec![LogSpin::ONE; nxe],
            xz_prod: vec![LogSpin::ONE; xz_ids.len()],
            ratios: vec![LogSpin::ONE; ne],
            bridge_field: vec![0.0; nb],
            bridge_fix: vec![0.0; nb],
            output: vec![0.0; nz],
            beta,
            z_iters,
            x_iters,
        })
    }

    pub fn propose(&mut self, sx: &[u8], sz: &[u8], unary: &[f64]) -> Result<&[f64], &'static str> {
        if !syndrome_valid(sx, self.x.rows.len())
            || !syndrome_valid(sz, self.z.rows.len())
            || unary.len() != self.output.len()
            || !probabilities_valid(unary)
        {
            return Err("invalid reciprocal syndrome or unary priors");
        }
        if !sx.contains(&1) || !sz.contains(&1) || self.bridges.is_empty() {
            self.output.copy_from_slice(unary);
            return Ok(&self.output);
        }
        self.z
            .run_fixed(&self.split, sz, self.z_iters, &self.zero_z);
        Ok(self.finish_after_z(sx))
    }

    /// Unary-seeded (`p_dyn`) reciprocal proposal (BSD-Turbo-EP): runs Z-BP seeded with the
    /// opposite-sector-conditioned unary priors rather than blind split priors, eliminating
    /// split-prior blindness on same-footprint double-spending conflicts while preserving
    /// exact 4-cycle X-Z echo cancellation.
    pub fn propose_turbo(
        &mut self,
        sx: &[u8],
        sz: &[u8],
        unary: &[f64],
    ) -> Result<&[f64], &'static str> {
        if !syndrome_valid(sx, self.x.rows.len())
            || !syndrome_valid(sz, self.z.rows.len())
            || unary.len() != self.output.len()
            || !probabilities_valid(unary)
        {
            return Err("invalid reciprocal syndrome or unary priors");
        }
        if !sx.contains(&1) || !sz.contains(&1) || self.bridges.is_empty() {
            self.output.copy_from_slice(unary);
            return Ok(&self.output);
        }
        for (dst, &p) in self.unary_llr.iter_mut().zip(unary) {
            *dst = llr(p);
        }
        self.z.run(&self.unary_llr, sz, self.z_iters);
        Ok(self.finish_after_z(sx))
    }

    fn finish_after_z(&mut self, sx: &[u8]) -> &[f64] {
        for (spin, &t) in self.z_spins.iter_mut().zip(&self.z.total) {
            *spin = (t * 0.5).tanh();
        }
        for (e, spin) in self.z_extrinsic.iter_mut().enumerate() {
            *spin = (0.5 * (self.z.total[self.z.vars[e]] - self.z.messages[e])).tanh();
        }
        for (&(j, u), value) in self.fed_groups.iter().zip(&mut self.fed_values) {
            *value = LogSpin::new(
                (0.5 * (self.bare[j] + field(self.z_spins[u] * self.companion[j]))).tanh(),
            );
        }
        for (&(j, e), value) in self.deleted_groups.iter().zip(&mut self.deleted) {
            *value = LogSpin::new(
                (0.5 * (self.bare[j] + field(self.z_extrinsic[e] * self.companion[j]))).tanh(),
            );
        }
        self.aggregate.copy_from_slice(&self.pure_x);
        for (j, &(f, _, _)) in self.bridges.iter().enumerate() {
            self.fed[j] = self.fed_values[self.group_of[j]];
            self.aggregate[f] = self.aggregate[f].times(self.fed[j]);
        }
        for (out, &f) in self.excluded.iter_mut().zip(&self.footprint_by_fz) {
            *out = self.aggregate[f];
        }
        for entry in &self.feedback {
            let j = entry.bridge;
            let deleted = self.deleted[entry.group];
            let p = &mut self.excluded[entry.fz];
            *p = p.times(deleted.without(self.fed[j]));
        }
        for (p, t) in self.x_prior.iter_mut().zip(&self.aggregate) {
            *p = field(t.spin());
        }
        self.x.run(&self.x_prior, sx, self.x_iters);

        // Recompute the last direct X message with one Z check deleted. Deeper
        // X messages stay frozen, and corrections from different Z checks add.
        for ((p, &s), edges) in self.x_row_prod.iter_mut().zip(sx).zip(&self.x.rows) {
            *p = LogSpin {
                magnitude: 0.0,
                negative: s != 0,
            };
            for e in edges.clone() {
                self.x_spins[e] = LogSpin::new(self.x.spins[e]);
                *p = p.times(self.x_spins[e]);
            }
        }
        for (e, old) in self.x_old.iter_mut().enumerate() {
            *old = self.x_row_prod[self.x.row_of[e]].without(self.x_spins[e]);
            self.old_field[e] = field(old.spin());
            self.bare_incoming[e] = self.x.incoming[e] - self.x_prior[self.x.vars[e]];
        }
        for (&excluded, out) in self.excluded.iter().zip(&mut self.excluded_field) {
            *out = field(excluded.spin());
        }
        self.xz_prod.fill(LogSpin::ONE);
        for (entry, ratio) in self.echo.iter().zip(&mut self.ratios) {
            let e = entry.x_edge;
            let v = self.bare_incoming[e] + self.excluded_field[entry.fz];
            *ratio = LogSpin::new((0.5 * v).tanh()).without(self.x_spins[e]);
            self.xz_prod[entry.xz] = self.xz_prod[entry.xz].times(*ratio);
        }
        self.delta.fill(0.0);
        for (entry, &ratio) in self.echo.iter().zip(&self.ratios) {
            let e = entry.x_edge;
            let old = self.x_old[e];
            let new = old.times(self.xz_prod[entry.xz].without(ratio));
            self.delta[entry.fz] += field(new.spin()) - self.old_field[e];
        }
        for (out, &v) in self.calibrated_x.iter_mut().zip(&self.x.total) {
            *out = (0.5 * (self.beta * v).clamp(-12., 12.)).tanh();
        }
        for ((out, &f), &delta) in self
            .calibrated_fz
            .iter_mut()
            .zip(&self.footprint_by_fz)
            .zip(&self.delta)
        {
            *out = (0.5 * (self.beta * (self.x.total[f] + delta)).clamp(-12., 12.)).tanh();
        }
        for (j, &(f, _, _)) in self.bridges.iter().enumerate() {
            self.bridge_field[j] =
                field(self.calibrated_x[f] * self.aggregate[f].without(self.fed[j]).spin());
        }
        self.bridge_fix.fill(0.);
        for entry in &self.feedback {
            let j = entry.bridge;
            let no_echo = field(
                self.calibrated_fz[entry.fz]
                    * self.excluded[entry.fz]
                        .without(self.deleted[entry.group])
                        .spin(),
            );
            self.bridge_fix[j] += no_echo - self.bridge_field[j];
        }
        self.output.copy_from_slice(&self.pure_z);
        for (j, &(_, u, _)) in self.bridges.iter().enumerate() {
            let voltage =
                self.bare[j] + (self.bridge_field[j] + self.bridge_fix[j]).clamp(-24.0, 24.0);
            self.output[u] = xor_prob(self.output[u], 1.0 / (1.0 + voltage.exp()));
        }
        &self.output
    }

    pub fn propose_if_eligible(
        &mut self,
        sx: &[u8],
        sz: &[u8],
        unary: &[f64],
        candidate: &[usize],
        gate: f64,
    ) -> Result<Option<&[f64]>, &'static str> {
        if !gate.is_finite() || gate < 0. || candidate.iter().any(|&u| u >= unary.len()) {
            return Err("invalid reciprocal gate inputs");
        }
        self.propose(sx, sz, unary)?;
        Ok(self
            .eligible_validated(sz, unary, candidate, gate)
            .then_some(self.output.as_slice()))
    }

    /// A selected column became less likely, or a fired check acquired a more likely column.
    pub fn eligible(
        &self,
        sz: &[u8],
        unary: &[f64],
        candidate: &[usize],
        gate: f64,
    ) -> Result<bool, &'static str> {
        if !syndrome_valid(sz, self.z.rows.len())
            || unary.len() != self.output.len()
            || candidate.iter().any(|&u| u >= unary.len())
            || !gate.is_finite()
            || gate < 0.0
            || !probabilities_valid(unary)
        {
            return Err("invalid reciprocal gate inputs");
        }
        Ok(self.eligible_validated(sz, unary, candidate, gate))
    }

    fn eligible_validated(&self, sz: &[u8], unary: &[f64], candidate: &[usize], gate: f64) -> bool {
        if gate == 0.0 {
            return unary != self.output;
        }
        candidate
            .iter()
            .any(|&u| self.output[u] < unary[u] && llr(self.output[u]) - llr(unary[u]) >= gate)
            || sz.iter().zip(&self.z.rows).any(|(&s, edges)| {
                s != 0
                    && edges.clone().any(|e| {
                        let u = self.z.vars[e];
                        unary[u] < self.output[u] && llr(unary[u]) - llr(self.output[u]) >= gate
                    })
            })
    }
}

fn logadd(a: f64, b: f64) -> f64 {
    let hi = a.max(b);
    if hi == f64::NEG_INFINITY {
        hi
    } else {
        hi + (a.min(b) - hi).exp().ln_1p()
    }
}

fn normalized_log_probs(voltage: f64) -> (f64, f64) {
    let z = (-voltage.abs()).exp().ln_1p();
    (-z + voltage.min(0.0), -z - voltage.max(0.0))
}

fn symmetric_diff(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn gf2_left_nullspace(rows: &[Vec<usize>], n_vars: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by_key(|&r| rows[r].len());
    let mut pivot_vars: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
    let mut pivot_comb: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
    let mut null_checks = Vec::new();
    for r in order {
        let mut vars = rows[r].clone();
        let mut comb = vec![r];
        while let Some(&p) = vars.first() {
            if pivot_vars[p].is_empty() {
                pivot_vars[p] = vars;
                pivot_comb[p] = comb;
                comb = Vec::new();
                break;
            }
            vars = symmetric_diff(&vars, &pivot_vars[p]);
            comb = symmetric_diff(&comb, &pivot_comb[p]);
        }
        if !comb.is_empty() {
            null_checks.push(comb);
        }
    }
    null_checks
}

/// Both candidates use the same graph, priors, and first unsigned check update.
struct ScoreGraph {
    offsets: Vec<usize>,
    vars: Vec<usize>,
    first: Vec<f64>,
    component: Vec<usize>,
    changed: Vec<bool>,
    messages: Vec<[f64; 2]>,
    total: Vec<[f64; 2]>,
    next: Vec<[f64; 2]>,
    prefix: Vec<[f64; 2]>,
    spins: Vec<[f64; 2]>,
}

fn parity_sign(bit: u8) -> f64 {
    if bit == 0 {
        1.0
    } else {
        -1.0
    }
}

fn score_components(rows: &[Vec<usize>], n_vars: usize) -> Vec<usize> {
    fn root(parent: &mut [usize], mut r: usize) -> usize {
        while r != parent[r] {
            parent[r] = parent[parent[r]];
            r = parent[r];
        }
        r
    }
    let mut parent: Vec<_> = (0..rows.len()).collect();
    let mut first = vec![usize::MAX; n_vars];
    for (r, row) in rows.iter().enumerate() {
        for &v in row {
            if first[v] == usize::MAX {
                first[v] = r;
            } else {
                let a = root(&mut parent, first[v]);
                let b = root(&mut parent, r);
                parent[b] = a;
            }
        }
    }
    (0..rows.len()).map(|r| root(&mut parent, r)).collect()
}

impl ScoreGraph {
    fn new(rows: &[Vec<usize>], prior: &[f64]) -> Self {
        let width = rows.iter().map(Vec::len).max().unwrap_or_default();
        let mut vars = Vec::new();
        let mut offsets = vec![0];
        let mut first = Vec::new();
        let mut prefix = vec![1.0; width + 1];
        let mut spins = vec![0.0; width];
        for row in rows {
            let start = vars.len();
            vars.extend(row);
            offsets.push(vars.len());
            first.resize(vars.len(), 0.0);
            for (i, &v) in row.iter().enumerate() {
                spins[i] = (prior[v] * 0.5).tanh();
                prefix[i + 1] = prefix[i] * spins[i];
            }
            let mut suffix = 1.0;
            for i in (0..row.len()).rev() {
                first[start + i] = field(prefix[i] * suffix);
                suffix *= spins[i];
            }
        }
        Self {
            messages: vec![[0.0; 2]; vars.len()],
            vars,
            offsets,
            first,
            component: score_components(rows, prior.len()),
            changed: vec![false; rows.len()],
            total: vec![[0.0; 2]; prior.len()],
            next: vec![[0.0; 2]; prior.len()],
            prefix: vec![[1.0; 2]; width + 1],
            spins: vec![[0.0; 2]; width],
        }
    }

    fn run(&mut self, prior: &[f64], syndrome: &[[u8; 2]]) {
        self.total.fill([0.0; 2]);
        self.changed.fill(false);
        for (r, (&s, span)) in syndrome.iter().zip(self.offsets.windows(2)).enumerate() {
            let signs = s.map(parity_sign);
            self.changed[self.component[r]] |= s[0] != s[1];
            for e in (span[0]..span[1]).rev() {
                let msg = signs.map(|sign| sign * self.first[e]);
                self.messages[e] = msg;
                let t = &mut self.total[self.vars[e]];
                t[0] += msg[0];
                t[1] += msg[1];
            }
        }
        for _ in 1..15 {
            self.next.fill([0.0; 2]);
            for (r, &s) in syndrome.iter().enumerate() {
                if self.changed[self.component[r]] {
                    self.update_row::<true>(r, s, prior);
                } else {
                    self.update_row::<false>(r, s, prior);
                }
            }
            std::mem::swap(&mut self.total, &mut self.next);
        }
    }

    fn update_row<const PAIRED: bool>(&mut self, r: usize, s: [u8; 2], prior: &[f64]) {
        let range = self.offsets[r]..self.offsets[r + 1];
        let vars = &self.vars[range.clone()];
        let messages = &mut self.messages[range];
        self.prefix[0] = s.map(parity_sign);
        for (k, (&v, m)) in vars.iter().zip(messages.iter()).enumerate() {
            let [ta, tb] = self.total[v];
            let a = prior[v] + ta - m[0];
            let p = (a * 0.5).tanh();
            self.spins[k][0] = p;
            self.prefix[k + 1][0] = self.prefix[k][0] * p;
            if PAIRED {
                let b = prior[v] + tb - m[1];
                let q = if a == b { p } else { (b * 0.5).tanh() };
                self.spins[k][1] = q;
                self.prefix[k + 1][1] = self.prefix[k][1] * q;
            }
        }
        let mut suffix = [1.0; 2];
        for (k, (&v, m)) in vars.iter().zip(messages).enumerate().rev() {
            let a = self.prefix[k][0] * suffix[0];
            let p = field(a);
            m[0] = 0.5 * (p + m[0]);
            self.next[v][0] += m[0];
            suffix[0] *= self.spins[k][0];
            if PAIRED {
                let b = self.prefix[k][1] * suffix[1];
                let q = if a == b { p } else { field(b) };
                m[1] = 0.5 * (q + m[1]);
                self.next[v][1] += m[1];
                suffix[1] *= self.spins[k][1];
            }
        }
    }

    fn evaluate(
        &self,
        syndrome: &[[u8; 2]],
        prior: &[f64],
        log_prior: &[(f64, f64)],
        local: &mut [[(f64, f64); 2]],
    ) -> [f64; 2] {
        for (l, &p) in local.iter_mut().zip(log_prior) {
            *l = [p; 2];
        }
        let mut check = [0.0; 2];
        let mut edge = [0.0; 2];
        for (r, (&s, span)) in syndrome.iter().zip(self.offsets.windows(2)).enumerate() {
            let mut parity = s.map(parity_sign);
            let shared = !self.changed[self.component[r]];
            let range = span[0]..span[1];
            for (&v, &msg) in self.vars[range.clone()].iter().zip(&self.messages[range]) {
                let t = self.total[v];
                let va = prior[v] + t[0] - msg[0];
                let vb = prior[v] + t[1] - msg[1];
                let a = edge_belief(va, msg[0]);
                let b = if shared || (va == vb && msg[0] == msg[1]) {
                    a
                } else {
                    edge_belief(vb, msg[1])
                };
                for (i, (spin, c, e)) in [a, b].into_iter().enumerate() {
                    parity[i] *= spin;
                    local[v][i].0 += c.0;
                    local[v][i].1 += c.1;
                    edge[i] += e;
                }
            }
            for i in 0..2 {
                check[i] += (0.5 * (1.0 + parity[i])).max(1e-300).ln();
            }
        }
        // Accumulate in the original global variable and edge order, including shared components.
        // Summing each disconnected component separately can change the final score difference.
        let mut sum = [0.0; 2];
        for &[a, b] in local.iter() {
            let first = logadd(a.0, a.1);
            sum[0] += first;
            sum[1] += if a == b { first } else { logadd(b.0, b.1) };
        }
        [check[0] + sum[0] - edge[0], check[1] + sum[1] - edge[1]]
    }
}

fn edge_belief(voltage: f64, msg: f64) -> (f64, (f64, f64), f64) {
    let c = normalized_log_probs(msg);
    let v = normalized_log_probs(voltage);
    ((voltage * 0.5).tanh(), c, logadd(v.0 + c.0, v.1 + c.1))
}

#[inline(always)]
fn fast_exp_neg(x: f64) -> f64 {
    if x >= 36.0 {
        return 0.0;
    }
    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    const LN2: f64 = core::f64::consts::LN_2;
    let k = (x * INV_LN2 + 0.5) as i32;
    let r = x - f64::from(k) * LN2;
    let p = 1.0
        + r * (-1.0
            + r * (0.5
                + r * (-0.166_666_666_666_666_66
                    + r * (0.041_666_666_666_666_664
                        + r * (-0.008_333_333_333_333_333
                            + r * 0.001_388_888_888_888_889)))));
    let scale = f64::from_bits(((1023 - k) as u64) << 52);
    p * scale
}

#[inline(always)]
fn fast_log_pos(y: f64) -> f64 {
    const LN2: f64 = core::f64::consts::LN_2;
    const SQRT2: f64 = core::f64::consts::SQRT_2;
    let bits = y.to_bits();
    let mut e = (((bits >> 52) & 0x7FF) as i32) - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > SQRT2 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let lm = 2.0
        * t
        * (1.0
            + t2 * (0.333_333_333_333_333_3
                + t2 * (0.2
                    + t2 * (0.142_857_142_857_142_85 + t2 * 0.111_111_111_111_111_1))));
    f64::from(e) * LN2 + lm
}

const FAST_MAX_SPIN: f64 = 1.0 - 1e-12;
const FAST_SAT_VOLT: f64 = 28.0;

#[inline(always)]
fn fast_tanh_half(v: f64) -> f64 {
    if v >= 0.0 {
        if v >= FAST_SAT_VOLT {
            return FAST_MAX_SPIN;
        }
        let e = fast_exp_neg(v);
        (1.0 - e) / (1.0 + e)
    } else {
        let av = -v;
        if av >= FAST_SAT_VOLT {
            return -FAST_MAX_SPIN;
        }
        let e = fast_exp_neg(av);
        -(1.0 - e) / (1.0 + e)
    }
}

#[inline(always)]
fn fast_field(spin: f64) -> f64 {
    if spin >= FAST_MAX_SPIN {
        28.324_505_5
    } else if spin <= -FAST_MAX_SPIN {
        -28.324_505_5
    } else {
        fast_log_pos((1.0 + spin) / (1.0 - spin))
    }
}

#[inline(always)]
fn fast_logadd(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi == f64::NEG_INFINITY {
        return hi;
    }
    let d = hi - lo;
    if d >= 36.0 {
        hi
    } else {
        hi + fast_log_pos(1.0 + fast_exp_neg(d))
    }
}

#[inline(always)]
fn fast_norm_log_probs(v: f64) -> (f64, f64) {
    let av = v.abs();
    let z = if av >= 36.0 {
        0.0
    } else {
        fast_log_pos(1.0 + fast_exp_neg(av))
    };
    if v >= 0.0 {
        (-z, -z - v)
    } else {
        (-z + v, -z)
    }
}

#[inline(always)]
fn fast_log1m_p_from_llr(w: f64) -> f64 {
    if w >= 36.0 {
        0.0
    } else if w >= 0.0 {
        -fast_log_pos(1.0 + fast_exp_neg(w))
    } else if w <= -36.0 {
        w
    } else {
        w - fast_log_pos(1.0 + fast_exp_neg(-w))
    }
}

#[inline(always)]
fn fast_log_p_from_llr(w: f64) -> f64 {
    if w >= 36.0 {
        -w
    } else if w >= 0.0 {
        -w - fast_log_pos(1.0 + fast_exp_neg(w))
    } else if w <= -36.0 {
        0.0
    } else {
        -fast_log_pos(1.0 + fast_exp_neg(-w))
    }
}

/// Pruned Active-Diff Paired Bethe workspace operating strictly on `|V_X| + |A_0 \cup A_1|`,
/// analytically eliminating every inactive primary column `u not in A_0 \cup A_1`.
struct PrunedBethe {
    n_x: usize,
    n_pure_x: usize,
    has_unit_prob: bool,
    fp_ptr: Vec<usize>,
    fp_rows: Vec<usize>,
    px_row_ptr: Vec<usize>,
    px_row_vars: Vec<usize>,
    px_llr: Vec<f64>,
    has_pz: Vec<bool>,
    pz_llr: Vec<f64>,
    br_ptr: Vec<usize>,
    br_fp: Vec<usize>,
    br_llr: Vec<f64>,

    cached_beta: f64,
    px_prior: Vec<f64>,
    px_lp0: Vec<f64>,
    px_lp1: Vec<f64>,
    px_first_msg: Vec<f64>,

    // Reusable per-call scratch buffers
    u_flag: Vec<u8>,
    union_u: Vec<usize>,
    x_extra_cnt: Vec<usize>,
    x_extra_pos: Vec<usize>,
    row_ptr: Vec<usize>,
    edge_var: Vec<usize>,
    edge_mask: Vec<u8>,
    row_mask: Vec<u8>,
    var_mask: Vec<u8>,
    row_touched: Vec<bool>,
    row_diff: Vec<bool>,
    var_diff: Vec<bool>,
    syn0: Vec<u8>,
    syn1: Vec<u8>,
    var_prior: Vec<f64>,
    var_lp0: Vec<f64>,
    var_lp1: Vec<f64>,
    msg0: Vec<f64>,
    msg1: Vec<f64>,
    tot0: Vec<f64>,
    tot1: Vec<f64>,
    nxt0: Vec<f64>,
    nxt1: Vec<f64>,
    pref0: Vec<f64>,
    pref1: Vec<f64>,
    spin0: Vec<f64>,
    spin1: Vec<f64>,
    loc0: Vec<(f64, f64)>,
    loc1: Vec<(f64, f64)>,
}

impl PrunedBethe {
    fn new(
        x_rows: &[Vec<usize>],
        by_footprint: &[Vec<usize>],
        pure_x: &[f64],
        pure_z: &[f64],
        bridges: &[Bridge],
    ) -> Self {
        let n_x = x_rows.len();
        let n_uz = pure_z.len();
        let has_unit_prob = pure_x.contains(&1.0)
            || pure_z.contains(&1.0)
            || bridges.iter().any(|&(_, _, p)| p == 1.0);

        let mut fp_ptr = Vec::with_capacity(by_footprint.len() + 1);
        let mut fp_rows = Vec::new();
        fp_ptr.push(0);
        for rows in by_footprint {
            fp_rows.extend_from_slice(rows);
            fp_ptr.push(fp_rows.len());
        }

        let mut px_rows = vec![Vec::new(); n_x];
        let mut px_llr = Vec::new();
        for (fi, &pf) in pure_x.iter().enumerate() {
            if 0.0 < pf && pf < 1.0 {
                let vid = px_llr.len();
                px_llr.push(llr(pf));
                for &r in &by_footprint[fi] {
                    px_rows[r].push(vid);
                }
            }
        }
        let n_pure_x = px_llr.len();

        let mut px_row_ptr = Vec::with_capacity(n_x + 1);
        let mut px_row_vars = Vec::new();
        px_row_ptr.push(0);
        for row in &px_rows {
            px_row_vars.extend_from_slice(row);
            px_row_ptr.push(px_row_vars.len());
        }

        let mut has_pz = vec![false; n_uz];
        let mut pz_llr = vec![0.0; n_uz];
        for (u, &pz) in pure_z.iter().enumerate() {
            if 0.0 < pz && pz < 1.0 {
                has_pz[u] = true;
                pz_llr[u] = llr(pz);
            }
        }

        let mut by_z = vec![Vec::new(); n_uz];
        for &(f, u, bp) in bridges {
            if 0.0 < bp && bp < 1.0 {
                by_z[u].push((f, llr(bp)));
            }
        }
        let mut br_ptr = Vec::with_capacity(n_uz + 1);
        let mut br_fp = Vec::new();
        let mut br_llr = Vec::new();
        br_ptr.push(0);
        for items in &by_z {
            for &(fi, w) in items {
                br_fp.push(fi);
                br_llr.push(w);
            }
            br_ptr.push(br_fp.len());
        }

        let n_px_edges = px_row_vars.len();
        let mut pb = Self {
            n_x,
            n_pure_x,
            has_unit_prob,
            fp_ptr,
            fp_rows,
            px_row_ptr,
            px_row_vars,
            px_llr,
            has_pz,
            pz_llr,
            br_ptr,
            br_fp,
            br_llr,
            cached_beta: f64::NAN,
            px_prior: vec![0.0; n_pure_x],
            px_lp0: vec![0.0; n_pure_x],
            px_lp1: vec![0.0; n_pure_x],
            px_first_msg: vec![0.0; n_px_edges],
            u_flag: vec![0; n_uz],
            union_u: Vec::new(),
            x_extra_cnt: vec![0; n_x],
            x_extra_pos: vec![0; n_x],
            row_ptr: Vec::new(),
            edge_var: Vec::new(),
            edge_mask: Vec::new(),
            row_mask: Vec::new(),
            var_mask: Vec::new(),
            row_touched: Vec::new(),
            row_diff: Vec::new(),
            var_diff: Vec::new(),
            syn0: Vec::new(),
            syn1: Vec::new(),
            var_prior: Vec::new(),
            var_lp0: Vec::new(),
            var_lp1: Vec::new(),
            msg0: Vec::new(),
            msg1: Vec::new(),
            tot0: Vec::new(),
            tot1: Vec::new(),
            nxt0: Vec::new(),
            nxt1: Vec::new(),
            pref0: Vec::new(),
            pref1: Vec::new(),
            spin0: Vec::new(),
            spin1: Vec::new(),
            loc0: Vec::new(),
            loc1: Vec::new(),
        };
        pb.ensure_beta(1.0);
        pb
    }

    fn ensure_beta(&mut self, beta: f64) {
        if self.cached_beta.to_bits() == beta.to_bits() {
            return;
        }
        self.cached_beta = beta;
        for vid in 0..self.n_pure_x {
            let bw = beta * self.px_llr[vid];
            self.px_prior[vid] = bw;
            self.px_lp0[vid] = fast_log1m_p_from_llr(bw);
            self.px_lp1[vid] = fast_log_p_from_llr(bw);
        }
        let max_w = (0..self.n_x)
            .map(|r| self.px_row_ptr[r + 1] - self.px_row_ptr[r])
            .max()
            .unwrap_or(0);
        if self.pref0.len() < max_w + 1 {
            self.pref0.resize(max_w + 1, 1.0);
            self.spin0.resize(max_w, 0.0);
        }
        for r in 0..self.n_x {
            let a = self.px_row_ptr[r];
            let b = self.px_row_ptr[r + 1];
            let k = b - a;
            self.pref0[0] = 1.0;
            for i in 0..k {
                let sp = fast_tanh_half(self.px_prior[self.px_row_vars[a + i]]);
                self.spin0[i] = sp;
                self.pref0[i + 1] = self.pref0[i] * sp;
            }
            let mut suff = 1.0;
            for i in (0..k).rev() {
                self.px_first_msg[a + i] = fast_field(self.pref0[i] * suff);
                suff *= self.spin0[i];
            }
        }
    }

    fn ensure_cap(&mut self, n_rows: usize, n_vars: usize, n_edges: usize, max_w: usize) {
        if self.row_ptr.len() < n_rows + 1 {
            self.row_ptr.resize(n_rows + 1, 0);
        }
        if self.row_mask.len() < n_rows {
            self.row_mask.resize(n_rows, 0);
            self.row_touched.resize(n_rows, false);
            self.row_diff.resize(n_rows, false);
            self.syn0.resize(n_rows, 0);
            self.syn1.resize(n_rows, 0);
        }
        if self.var_mask.len() < n_vars {
            self.var_mask.resize(n_vars, 0);
            self.var_diff.resize(n_vars, false);
            self.var_prior.resize(n_vars, 0.0);
            self.var_lp0.resize(n_vars, 0.0);
            self.var_lp1.resize(n_vars, 0.0);
            self.tot0.resize(n_vars, 0.0);
            self.tot1.resize(n_vars, 0.0);
            self.nxt0.resize(n_vars, 0.0);
            self.nxt1.resize(n_vars, 0.0);
            self.loc0.resize(n_vars, (0.0, 0.0));
            self.loc1.resize(n_vars, (0.0, 0.0));
        }
        if self.edge_var.len() < n_edges {
            self.edge_var.resize(n_edges, 0);
            self.edge_mask.resize(n_edges, 0);
            self.msg0.resize(n_edges, 0.0);
            self.msg1.resize(n_edges, 0.0);
        }
        if self.pref0.len() < max_w + 1 {
            self.pref0.resize(max_w + 1, 1.0);
        }
        if self.pref1.len() < max_w + 1 {
            self.pref1.resize(max_w + 1, 1.0);
        }
        if self.spin0.len() < max_w {
            self.spin0.resize(max_w, 0.0);
        }
        if self.spin1.len() < max_w {
            self.spin1.resize(max_w, 0.0);
        }
    }

    fn score_pair(
        &mut self,
        sx: &[u8],
        a_cols: &[usize],
        b_cols: &[usize],
        iters: usize,
        beta: f64,
    ) -> (f64, usize, usize) {
        self.ensure_beta(beta);
        let n_x = self.n_x;
        let n_px = self.n_pure_x;
        self.union_u.clear();
        for &u in a_cols {
            if self.u_flag[u] == 0 {
                self.union_u.push(u);
            }
            self.u_flag[u] |= 1;
        }
        for &u in b_cols {
            if self.u_flag[u] == 0 {
                self.union_u.push(u);
            }
            self.u_flag[u] |= 2;
        }

        self.x_extra_cnt.fill(0);
        let mut add_rows = 0usize;
        let mut add_vars = 0usize;
        let mut add_edges = 0usize;
        for &u in &self.union_u {
            let m_cnt = usize::from(self.has_pz[u]) + (self.br_ptr[u + 1] - self.br_ptr[u]);
            if m_cnt == 0 {
                for &uu in &self.union_u {
                    self.u_flag[uu] = 0;
                }
                return (0.0, usize::MAX, usize::MAX);
            }
            if m_cnt == 1 {
                continue;
            }
            add_rows += 1;
            add_vars += m_cnt;
            add_edges += m_cnt;
            for j in self.br_ptr[u]..self.br_ptr[u + 1] {
                let fi = self.br_fp[j];
                let d = self.fp_ptr[fi + 1] - self.fp_ptr[fi];
                add_edges += d;
                for &r in &self.fp_rows[self.fp_ptr[fi]..self.fp_ptr[fi + 1]] {
                    self.x_extra_cnt[r] += 1;
                }
            }
        }

        let n_rows = n_x + add_rows;
        let n_vars = n_px + add_vars;
        let n_edges = self.px_row_ptr[n_x] + add_edges;
        let mut max_w = 16usize;
        for r in 0..n_x {
            let w = (self.px_row_ptr[r + 1] - self.px_row_ptr[r]) + self.x_extra_cnt[r];
            if w > max_w {
                max_w = w;
            }
        }
        for &u in &self.union_u {
            let m_cnt = usize::from(self.has_pz[u]) + (self.br_ptr[u + 1] - self.br_ptr[u]);
            if m_cnt > max_w {
                max_w = m_cnt;
            }
        }
        self.ensure_cap(n_rows, n_vars, n_edges, max_w);

        self.var_prior[..n_px].copy_from_slice(&self.px_prior);
        self.var_lp0[..n_px].copy_from_slice(&self.px_lp0);
        self.var_lp1[..n_px].copy_from_slice(&self.px_lp1);
        self.var_mask[..n_px].fill(3);
        self.var_diff[..n_vars].fill(false);
        self.row_diff[..n_rows].fill(false);

        let mut cur_edge = 0usize;
        for r in 0..n_x {
            self.row_ptr[r] = cur_edge;
            self.row_mask[r] = 3;
            self.row_touched[r] = self.x_extra_cnt[r] > 0;
            self.syn0[r] = sx[r];
            self.syn1[r] = sx[r];
            let pa = self.px_row_ptr[r];
            let pb = self.px_row_ptr[r + 1];
            let w = pb - pa;
            if w > 0 {
                self.edge_var[cur_edge..cur_edge + w].copy_from_slice(&self.px_row_vars[pa..pb]);
                self.edge_mask[cur_edge..cur_edge + w].fill(3);
            }
            cur_edge += w;
            self.x_extra_pos[r] = cur_edge;
            cur_edge += self.x_extra_cnt[r];
        }

        let mut cshift0 = 0.0_f64;
        let mut cshift1 = 0.0_f64;
        let mut cur_row = n_x;
        let mut cur_var = n_px;
        for idx_u in 0..self.union_u.len() {
            let u = self.union_u[idx_u];
            let flg = self.u_flag[u];
            let m_cnt = usize::from(self.has_pz[u]) + (self.br_ptr[u + 1] - self.br_ptr[u]);
            if m_cnt == 1 {
                if self.has_pz[u] {
                    let bw = beta * self.pz_llr[u];
                    if (flg & 1) != 0 {
                        cshift0 -= bw;
                    }
                    if (flg & 2) != 0 {
                        cshift1 -= bw;
                    }
                } else {
                    let j = self.br_ptr[u];
                    let fi = self.br_fp[j];
                    let bw = beta * self.br_llr[j];
                    if (flg & 1) != 0 {
                        cshift0 -= bw;
                    }
                    if (flg & 2) != 0 {
                        cshift1 -= bw;
                    }
                    for k in self.fp_ptr[fi]..self.fp_ptr[fi + 1] {
                        let r = self.fp_rows[k];
                        if (flg & 1) != 0 {
                            self.syn0[r] ^= 1;
                        }
                        if (flg & 2) != 0 {
                            self.syn1[r] ^= 1;
                        }
                        if flg != 3 {
                            self.row_diff[r] = true;
                        }
                    }
                }
                continue;
            }
            self.row_ptr[cur_row] = cur_edge;
            self.row_mask[cur_row] = flg;
            self.row_touched[cur_row] = true;
            self.row_diff[cur_row] = flg != 3;
            self.syn0[cur_row] = 1;
            self.syn1[cur_row] = 1;
            if self.has_pz[u] {
                let vid = cur_var;
                cur_var += 1;
                let bw = beta * self.pz_llr[u];
                let l0 = fast_log1m_p_from_llr(bw);
                let l1 = fast_log_p_from_llr(bw);
                self.var_prior[vid] = bw;
                self.var_lp0[vid] = l0;
                self.var_lp1[vid] = l1;
                self.var_mask[vid] = flg;
                self.var_diff[vid] = flg != 3;
                if (flg & 1) != 0 {
                    cshift0 -= l0;
                }
                if (flg & 2) != 0 {
                    cshift1 -= l0;
                }
                self.edge_var[cur_edge] = vid;
                self.edge_mask[cur_edge] = flg;
                cur_edge += 1;
            }
            for j in self.br_ptr[u]..self.br_ptr[u + 1] {
                let vid = cur_var;
                cur_var += 1;
                let fi = self.br_fp[j];
                let bw = beta * self.br_llr[j];
                let l0 = fast_log1m_p_from_llr(bw);
                let l1 = fast_log_p_from_llr(bw);
                self.var_prior[vid] = bw;
                self.var_lp0[vid] = l0;
                self.var_lp1[vid] = l1;
                self.var_mask[vid] = flg;
                self.var_diff[vid] = flg != 3;
                if (flg & 1) != 0 {
                    cshift0 -= l0;
                }
                if (flg & 2) != 0 {
                    cshift1 -= l0;
                }
                self.edge_var[cur_edge] = vid;
                self.edge_mask[cur_edge] = flg;
                cur_edge += 1;
                for k in self.fp_ptr[fi]..self.fp_ptr[fi + 1] {
                    let r = self.fp_rows[k];
                    let e = self.x_extra_pos[r];
                    self.edge_var[e] = vid;
                    self.edge_mask[e] = flg;
                    self.x_extra_pos[r] = e + 1;
                    if flg != 3 {
                        self.row_diff[r] = true;
                    }
                }
            }
            cur_row += 1;
        }
        self.row_ptr[n_rows] = cur_edge;
        for &u in &self.union_u {
            self.u_flag[u] = 0;
        }

        // Iteration 0
        self.tot0[..n_vars].fill(0.0);
        self.tot1[..n_vars].fill(0.0);
        for r in 0..n_rows {
            let a = self.row_ptr[r];
            let b = self.row_ptr[r + 1];
            let k = b - a;
            if k == 0 {
                continue;
            }
            if r < n_x && !self.row_touched[r] {
                let j = self.px_row_ptr[r];
                let sign0 = parity_sign(self.syn0[r]);
                if self.syn0[r] == self.syn1[r] {
                    for i in 0..k {
                        let e = a + i;
                        let vid = self.edge_var[e];
                        let mu0 = sign0 * self.px_first_msg[j + i];
                        self.msg0[e] = mu0;
                        self.msg1[e] = mu0;
                        self.tot0[vid] += mu0;
                        self.tot1[vid] += mu0;
                    }
                } else {
                    let sign1 = -sign0;
                    for i in 0..k {
                        let e = a + i;
                        let vid = self.edge_var[e];
                        let mu0 = sign0 * self.px_first_msg[j + i];
                        let mu1 = sign1 * self.px_first_msg[j + i];
                        self.msg0[e] = mu0;
                        self.msg1[e] = mu1;
                        self.tot0[vid] += mu0;
                        self.tot1[vid] += mu1;
                        self.var_diff[vid] = true;
                    }
                }
                continue;
            }
            let rm = self.row_mask[r];
            if !self.row_diff[r] {
                self.pref0[0] = parity_sign(self.syn0[r]);
                for i in 0..k {
                    let sp0 = fast_tanh_half(self.var_prior[self.edge_var[a + i]]);
                    self.spin0[i] = sp0;
                    self.pref0[i + 1] = self.pref0[i] * sp0;
                }
                let mut suff0 = 1.0;
                for i in (0..k).rev() {
                    let e = a + i;
                    let vid = self.edge_var[e];
                    let mu0 = fast_field(self.pref0[i] * suff0);
                    self.msg0[e] = mu0;
                    self.msg1[e] = mu0;
                    self.tot0[vid] += mu0;
                    self.tot1[vid] += mu0;
                    suff0 *= self.spin0[i];
                }
            } else {
                if (rm & 1) != 0 {
                    self.pref0[0] = parity_sign(self.syn0[r]);
                    for i in 0..k {
                        let e = a + i;
                        let sp0 = if (self.edge_mask[e] & 1) != 0 {
                            fast_tanh_half(self.var_prior[self.edge_var[e]])
                        } else {
                            1.0
                        };
                        self.spin0[i] = sp0;
                        self.pref0[i + 1] = self.pref0[i] * sp0;
                    }
                    let mut suff0 = 1.0;
                    for i in (0..k).rev() {
                        let e = a + i;
                        if (self.edge_mask[e] & 1) != 0 {
                            let vid = self.edge_var[e];
                            let mu0 = fast_field(self.pref0[i] * suff0);
                            self.msg0[e] = mu0;
                            self.tot0[vid] += mu0;
                            self.var_diff[vid] = true;
                            suff0 *= self.spin0[i];
                        }
                    }
                }
                if (rm & 2) != 0 {
                    self.pref1[0] = parity_sign(self.syn1[r]);
                    for i in 0..k {
                        let e = a + i;
                        let sp1 = if (self.edge_mask[e] & 2) != 0 {
                            fast_tanh_half(self.var_prior[self.edge_var[e]])
                        } else {
                            1.0
                        };
                        self.spin1[i] = sp1;
                        self.pref1[i + 1] = self.pref1[i] * sp1;
                    }
                    let mut suff1 = 1.0;
                    for i in (0..k).rev() {
                        let e = a + i;
                        if (self.edge_mask[e] & 2) != 0 {
                            let vid = self.edge_var[e];
                            let mu1 = fast_field(self.pref1[i] * suff1);
                            self.msg1[e] = mu1;
                            self.tot1[vid] += mu1;
                            self.var_diff[vid] = true;
                            suff1 *= self.spin1[i];
                        }
                    }
                }
            }
        }

        // Iterations 1 .. iters
        for _ in 1..iters {
            self.nxt0[..n_vars].fill(0.0);
            self.nxt1[..n_vars].fill(0.0);
            for r in 0..n_rows {
                let a = self.row_ptr[r];
                let b = self.row_ptr[r + 1];
                let k = b - a;
                if k == 0 {
                    continue;
                }
                if !self.row_diff[r] {
                    for e in a..b {
                        if self.var_diff[self.edge_var[e]] {
                            self.row_diff[r] = true;
                            break;
                        }
                    }
                }
                let rm = self.row_mask[r];
                if !self.row_diff[r] {
                    self.pref0[0] = parity_sign(self.syn0[r]);
                    for i in 0..k {
                        let e = a + i;
                        let vid = self.edge_var[e];
                        let sp0 = fast_tanh_half(self.var_prior[vid] + self.tot0[vid] - self.msg0[e]);
                        self.spin0[i] = sp0;
                        self.pref0[i + 1] = self.pref0[i] * sp0;
                    }
                    let mut suff0 = 1.0;
                    for i in (0..k).rev() {
                        let e = a + i;
                        let vid = self.edge_var[e];
                        let mu0 = 0.5 * (fast_field(self.pref0[i] * suff0) + self.msg0[e]);
                        self.msg0[e] = mu0;
                        self.msg1[e] = mu0;
                        self.nxt0[vid] += mu0;
                        self.nxt1[vid] += mu0;
                        suff0 *= self.spin0[i];
                    }
                } else if rm == 3 {
                    self.pref0[0] = parity_sign(self.syn0[r]);
                    self.pref1[0] = parity_sign(self.syn1[r]);
                    for i in 0..k {
                        let e = a + i;
                        let em = self.edge_mask[e];
                        let vid = self.edge_var[e];
                        let (sp0, sp1) = if em == 3 {
                            let v0 = self.var_prior[vid] + self.tot0[vid] - self.msg0[e];
                            let v1 = self.var_prior[vid] + self.tot1[vid] - self.msg1[e];
                            let s0 = fast_tanh_half(v0);
                            let s1 = if (v0 - v1).abs() < 1e-12 {
                                s0
                            } else {
                                fast_tanh_half(v1)
                            };
                            (s0, s1)
                        } else if em == 1 {
                            (
                                fast_tanh_half(self.var_prior[vid] + self.tot0[vid] - self.msg0[e]),
                                1.0,
                            )
                        } else {
                            (
                                1.0,
                                fast_tanh_half(self.var_prior[vid] + self.tot1[vid] - self.msg1[e]),
                            )
                        };
                        self.spin0[i] = sp0;
                        self.spin1[i] = sp1;
                        self.pref0[i + 1] = self.pref0[i] * sp0;
                        self.pref1[i + 1] = self.pref1[i] * sp1;
                    }
                    let (mut suff0, mut suff1) = (1.0, 1.0);
                    for i in (0..k).rev() {
                        let e = a + i;
                        let em = self.edge_mask[e];
                        let vid = self.edge_var[e];
                        if em == 3 {
                            let a0 = self.pref0[i] * suff0;
                            let a1 = self.pref1[i] * suff1;
                            let mn0 = fast_field(a0);
                            let mn1 = if (a0 - a1).abs() < 1e-12 {
                                mn0
                            } else {
                                fast_field(a1)
                            };
                            let mu0 = 0.5 * (mn0 + self.msg0[e]);
                            let mu1 = 0.5 * (mn1 + self.msg1[e]);
                            self.msg0[e] = mu0;
                            self.msg1[e] = mu1;
                            self.nxt0[vid] += mu0;
                            self.nxt1[vid] += mu1;
                            if (mu0 - mu1).abs() > 1e-12 {
                                self.var_diff[vid] = true;
                            }
                            suff0 *= self.spin0[i];
                            suff1 *= self.spin1[i];
                        } else if em == 1 {
                            let mu0 = 0.5 * (fast_field(self.pref0[i] * suff0) + self.msg0[e]);
                            self.msg0[e] = mu0;
                            self.nxt0[vid] += mu0;
                            self.var_diff[vid] = true;
                            suff0 *= self.spin0[i];
                        } else {
                            let mu1 = 0.5 * (fast_field(self.pref1[i] * suff1) + self.msg1[e]);
                            self.msg1[e] = mu1;
                            self.nxt1[vid] += mu1;
                            self.var_diff[vid] = true;
                            suff1 *= self.spin1[i];
                        }
                    }
                } else if rm == 1 {
                    self.pref0[0] = parity_sign(self.syn0[r]);
                    for i in 0..k {
                        let e = a + i;
                        let vid = self.edge_var[e];
                        let sp0 = fast_tanh_half(self.var_prior[vid] + self.tot0[vid] - self.msg0[e]);
                        self.spin0[i] = sp0;
                        self.pref0[i + 1] = self.pref0[i] * sp0;
                    }
                    let mut suff0 = 1.0;
                    for i in (0..k).rev() {
                        let e = a + i;
                        let vid = self.edge_var[e];
                        let mu0 = 0.5 * (fast_field(self.pref0[i] * suff0) + self.msg0[e]);
                        self.msg0[e] = mu0;
                        self.nxt0[vid] += mu0;
                        self.var_diff[vid] = true;
                        suff0 *= self.spin0[i];
                    }
                } else {
                    self.pref1[0] = parity_sign(self.syn1[r]);
                    for i in 0..k {
                        let e = a + i;
                        let vid = self.edge_var[e];
                        let sp1 = fast_tanh_half(self.var_prior[vid] + self.tot1[vid] - self.msg1[e]);
                        self.spin1[i] = sp1;
                        self.pref1[i + 1] = self.pref1[i] * sp1;
                    }
                    let mut suff1 = 1.0;
                    for i in (0..k).rev() {
                        let e = a + i;
                        let vid = self.edge_var[e];
                        let mu1 = 0.5 * (fast_field(self.pref1[i] * suff1) + self.msg1[e]);
                        self.msg1[e] = mu1;
                        self.nxt1[vid] += mu1;
                        self.var_diff[vid] = true;
                        suff1 *= self.spin1[i];
                    }
                }
            }
            std::mem::swap(&mut self.tot0, &mut self.nxt0);
            std::mem::swap(&mut self.tot1, &mut self.nxt1);
        }

        // Active-diff Bethe free energy difference & per-candidate unsatisfied check count
        for r in 0..n_rows {
            if self.row_diff[r] {
                continue;
            }
            for e in self.row_ptr[r]..self.row_ptr[r + 1] {
                if self.var_diff[self.edge_var[e]] {
                    self.row_diff[r] = true;
                    break;
                }
            }
        }
        for vid in 0..n_vars {
            if self.var_diff[vid] {
                let lp = (self.var_lp0[vid], self.var_lp1[vid]);
                self.loc0[vid] = lp;
                self.loc1[vid] = lp;
            }
        }
        let mut diff_check = 0.0_f64;
        let mut diff_edge = 0.0_f64;
        let mut unsat0 = 0usize;
        let mut unsat1 = 0usize;
        for r in 0..n_rows {
            let a = self.row_ptr[r];
            let b = self.row_ptr[r + 1];
            if !self.row_diff[r] {
                let mut k0 = self.syn0[r];
                for e in a..b {
                    let vid = self.edge_var[e];
                    if self.var_prior[vid] + self.tot0[vid] < 0.0 {
                        k0 ^= 1;
                    }
                }
                if k0 != 0 {
                    unsat0 += 1;
                    unsat1 += 1;
                }
                continue;
            }
            let rm = self.row_mask[r];
            if (rm & 1) != 0 {
                let mut par0 = parity_sign(self.syn0[r]);
                let mut k0 = self.syn0[r];
                for e in a..b {
                    if (self.edge_mask[e] & 1) == 0 {
                        continue;
                    }
                    let vid = self.edge_var[e];
                    let mu0 = self.msg0[e];
                    let v0 = self.var_prior[vid] + self.tot0[vid] - mu0;
                    par0 *= fast_tanh_half(v0);
                    if self.var_prior[vid] + self.tot0[vid] < 0.0 {
                        k0 ^= 1;
                    }
                    let (c0a, c1a) = fast_norm_log_probs(mu0);
                    let (v0a, v1a) = fast_norm_log_probs(v0);
                    if self.var_diff[vid] {
                        self.loc0[vid].0 += c0a;
                        self.loc0[vid].1 += c1a;
                    }
                    diff_edge -= fast_logadd(v0a + c0a, v1a + c1a);
                }
                if k0 != 0 {
                    unsat0 += 1;
                }
                diff_check -= fast_log_pos((0.5 * (1.0 + par0)).max(1e-300));
            }
            if (rm & 2) != 0 {
                let mut par1 = parity_sign(self.syn1[r]);
                let mut k1 = self.syn1[r];
                for e in a..b {
                    if (self.edge_mask[e] & 2) == 0 {
                        continue;
                    }
                    let vid = self.edge_var[e];
                    let mu1 = self.msg1[e];
                    let v1 = self.var_prior[vid] + self.tot1[vid] - mu1;
                    par1 *= fast_tanh_half(v1);
                    if self.var_prior[vid] + self.tot1[vid] < 0.0 {
                        k1 ^= 1;
                    }
                    let (c0b, c1b) = fast_norm_log_probs(mu1);
                    let (v0b, v1b) = fast_norm_log_probs(v1);
                    if self.var_diff[vid] {
                        self.loc1[vid].0 += c0b;
                        self.loc1[vid].1 += c1b;
                    }
                    diff_edge += fast_logadd(v0b + c0b, v1b + c1b);
                }
                if k1 != 0 {
                    unsat1 += 1;
                }
                diff_check += fast_log_pos((0.5 * (1.0 + par1)).max(1e-300));
            }
        }
        let mut diff_var = 0.0_f64;
        for vid in 0..n_vars {
            if self.var_diff[vid] {
                let em = self.var_mask[vid];
                if (em & 1) != 0 {
                    diff_var -= fast_logadd(self.loc0[vid].0, self.loc0[vid].1);
                }
                if (em & 2) != 0 {
                    diff_var += fast_logadd(self.loc1[vid].0, self.loc1[vid].1);
                }
            }
        }
        let delta = (diff_check + diff_var - diff_edge + (cshift1 - cshift0)) / beta;
        (delta, unsat0, unsat1)
    }
}

/// Bethe log partition of the independent mechanism model with fixed primary parities.
pub struct BetheJointScorer {
    bp: ScoreGraph,
    pruned: PrunedBethe,
    n_x: usize,
    fixed: Vec<u8>,
    null_checks: Vec<Vec<usize>>,
    syndrome: Vec<[u8; 2]>,
    prior: Vec<f64>,
    log_prior: Vec<(f64, f64)>,
    local: Vec<[(f64, f64); 2]>,
}

impl BetheJointScorer {
    pub fn new(
        x_rows: &[Vec<usize>],
        pure_x: &[f64],
        pure_z: &[f64],
        bridges: &[Bridge],
    ) -> Result<Self, &'static str> {
        if !probabilities_valid(pure_x)
            || !probabilities_valid(pure_z)
            || bridges.iter().any(|&(f, u, p)| {
                f >= pure_x.len() || u >= pure_z.len() || !(0.0..=1.0).contains(&p)
            })
        {
            return Err("invalid Bethe bridge or prior");
        }
        let n_x = x_rows.len();
        let mut by_footprint = vec![Vec::new(); pure_x.len()];
        for (x, row) in x_rows.iter().enumerate() {
            for &f in row {
                let checks = by_footprint
                    .get_mut(f)
                    .ok_or("footprint index out of range")?;
                if checks.last() == Some(&x) {
                    return Err("duplicate check variable index");
                }
                checks.push(x);
            }
        }
        let n_rows = n_x + pure_z.len();
        let mut rows = vec![Vec::new(); n_rows];
        let mut fixed = vec![0; n_rows];
        let mut probs = Vec::new();
        let mut add = |p: f64, footprint: &[usize], primary: Option<usize>| {
            let checks = footprint.iter().copied().chain(primary.map(|u| n_x + u));
            if p == 1.0 {
                for c in checks {
                    fixed[c] ^= 1;
                }
            } else if p != 0.0 {
                for c in checks {
                    rows[c].push(probs.len());
                }
                probs.push(p);
            }
        };
        for (&p, xs) in pure_x.iter().zip(&by_footprint) {
            add(p, xs, None);
        }
        for &(f, u, p) in bridges {
            add(p, &by_footprint[f], Some(u));
        }
        for (u, &p) in pure_z.iter().enumerate() {
            add(p, &[], Some(u));
        }
        let null_checks = gf2_left_nullspace(&rows, probs.len());
        let prior = probs.iter().copied().map(llr).collect::<Vec<_>>();
        let pruned = PrunedBethe::new(x_rows, &by_footprint, pure_x, pure_z, bridges);
        Ok(Self {
            bp: ScoreGraph::new(&rows, &prior),
            pruned,
            n_x,
            fixed,
            null_checks,
            syndrome: vec![[0; 2]; n_rows],
            prior,
            log_prior: probs.iter().map(|&p| ((-p).ln_1p(), p.ln())).collect(),
            local: vec![[(0.0, 0.0); 2]; probs.len()],
        })
    }

    /// Pruned active-diff paired Bethe log-mass difference `F(b) - F(a)` plus unsatisfied-check
    /// counts `(unsat_a, unsat_b)` for frustration-guarded arbitration.
    ///
    /// Returns:
    /// - `(+inf, usize::MAX, 0)` if `a` is GF(2)-infeasible and `b` is feasible
    /// - `(-inf, 0, usize::MAX)` if `b` is GF(2)-infeasible and `a` is feasible
    /// - `(NaN, usize::MAX, usize::MAX)` if both are GF(2)-infeasible
    pub fn score_pair_fast(
        &mut self,
        sx: &[u8],
        a: &[usize],
        b: &[usize],
        iters: usize,
        beta: f64,
    ) -> Result<(f64, usize, usize), &'static str> {
        let valid = |cols: &[usize]| {
            cols.iter().all(|&u| u < self.syndrome.len() - self.n_x)
                && cols.windows(2).all(|w| w[0] < w[1])
        };
        if !syndrome_valid(sx, self.n_x)
            || !valid(a)
            || !valid(b)
            || iters == 0
            || !beta.is_finite()
            || beta <= 0.0
        {
            return Err("invalid syndrome, candidate, iterations, or beta");
        }
        if self.pruned.has_unit_prob {
            let (sa, sb) = self.score_candidates(sx, a, b)?;
            return Ok(match (sa.is_finite(), sb.is_finite()) {
                (true, true) => (sb - sa, 0, 0),
                (false, true) => (f64::INFINITY, usize::MAX, 0),
                (true, false) => (f64::NEG_INFINITY, 0, usize::MAX),
                (false, false) => (f64::NAN, usize::MAX, usize::MAX),
            });
        }
        for (s, &f) in self.syndrome.iter_mut().zip(&self.fixed) {
            *s = [f; 2];
        }
        for (s, &x) in self.syndrome.iter_mut().zip(sx) {
            s[0] ^= x;
            s[1] ^= x;
        }
        for &u in a {
            self.syndrome[self.n_x + u][0] ^= 1;
        }
        for &u in b {
            self.syndrome[self.n_x + u][1] ^= 1;
        }
        let feasible = [0, 1].map(|i| {
            !self
                .null_checks
                .iter()
                .any(|check| check.iter().fold(0, |p, &c| p ^ self.syndrome[c][i]) != 0)
        });
        match (feasible[0], feasible[1]) {
            (false, false) => return Ok((f64::NAN, usize::MAX, usize::MAX)),
            (false, true) => return Ok((f64::INFINITY, usize::MAX, 0)),
            (true, false) => return Ok((f64::NEG_INFINITY, 0, usize::MAX)),
            (true, true) => {}
        }
        if a == b {
            return Ok((0.0, 0, 0));
        }
        Ok(self.pruned.score_pair(sx, a, b, iters, beta))
    }

    pub fn score_candidates(
        &mut self,
        sx: &[u8],
        a: &[usize],
        b: &[usize],
    ) -> Result<(f64, f64), &'static str> {
        let valid = |cols: &[usize]| {
            cols.iter().all(|&u| u < self.syndrome.len() - self.n_x)
                && cols.windows(2).all(|w| w[0] < w[1])
        };
        if !syndrome_valid(sx, self.n_x) || !valid(a) || !valid(b) {
            return Err("invalid syndrome or unsorted canonical candidate");
        }
        for (s, &f) in self.syndrome.iter_mut().zip(&self.fixed) {
            *s = [f; 2];
        }
        for (s, &x) in self.syndrome.iter_mut().zip(sx) {
            s[0] ^= x;
            s[1] ^= x;
        }
        for &u in a {
            self.syndrome[self.n_x + u][0] ^= 1;
        }
        for &u in b {
            self.syndrome[self.n_x + u][1] ^= 1;
        }
        let feasible = [0, 1].map(|i| {
            !self
                .null_checks
                .iter()
                .any(|check| check.iter().fold(0, |p, &c| p ^ self.syndrome[c][i]) != 0)
        });
        if !feasible[0] && !feasible[1] {
            return Ok((f64::NEG_INFINITY, f64::NEG_INFINITY));
        }
        if feasible[0] != feasible[1] {
            let valid = usize::from(feasible[1]);
            for s in &mut self.syndrome {
                *s = [s[valid]; 2];
            }
        }
        self.bp.run(&self.prior, &self.syndrome);
        let v = self.bp.evaluate(
            &self.syndrome,
            &self.prior,
            &self.log_prior,
            &mut self.local,
        );
        Ok((
            if feasible[0] { v[0] } else { f64::NEG_INFINITY },
            if feasible[1] { v[1] } else { f64::NEG_INFINITY },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_prior_start_preserves_every_message() {
        let rows = vec![vec![2, 0], vec![1, 2], vec![3], vec![]];
        let prior = [0.0, -8.5, 1.2, -0.0];
        let mut dense = ParityBp::new(prior.len(), &rows).unwrap();
        let mut cached = ParityBp::new(prior.len(), &rows).unwrap();
        for iters in [1, 2, 3, 5] {
            let quiet = cached.zero_start(&prior, iters);
            for mask in 0..16 {
                let syndrome: Vec<_> = (0..4).map(|i| (mask >> i) & 1).collect();
                dense.run(&prior, &syndrome, iters);
                cached.run_fixed(&prior, &syndrome, iters, &quiet);
                for (a, b) in dense
                    .messages
                    .iter()
                    .chain(&dense.total)
                    .zip(cached.messages.iter().chain(&cached.total))
                {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    #[test]
    fn saturated_echo_preserves_reference_proposal() {
        // Singleton checks drive the outgoing spin near the field clamp.
        let xs = [vec![1, 2], vec![1], vec![2]];
        let zs = [vec![0, 1], vec![1, 2], vec![1]];
        let px = [0.94647, 0.40081, 0.69935];
        let pz = [0.66595, 0.81136, 0.53648];
        let bridges = [
            (2, 2, 0.45207),
            (1, 2, 0.91645),
            (0, 2, 0.46684),
            (2, 1, 0.75742),
            (2, 2, 0.52875),
        ];
        let mut engine = ReciprocalEngine::new(&xs, &zs, &px, &pz, &bridges, 0.8, 3, 5).unwrap();
        let q = engine.propose(&[1, 0, 0], &[1, 1, 1], &pz).unwrap();
        let reference = [0.66595, 0.34004497250695537, 0.500011612669702];
        for (&value, expected) in q.iter().zip(reference) {
            assert!((value - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn combine_z_messages_before_transport() {
        let m = -4.0_f64.ln();
        assert!(((-transport(m + m, 0.8)).exp() - 5.8).abs() < 1e-12);
        assert!(((-transport(m, 0.8)).exp() - 37.0 / 13.0).abs() < 1e-12);
    }

    #[test]
    fn tree_joint_odds_and_reciprocal_proposal() {
        let xs = vec![vec![0, 1], vec![1, 2]];
        let zs = vec![vec![0, 2], vec![1]];
        let px = [0.0, 0.0, 0.1];
        let pz = [0.0, 1.0 / 1999.0, 1.0 / 3.0];
        let bridges = [(0, 0, 0.1), (1, 1, 0.1)];
        let mut score = BetheJointScorer::new(&xs, &px, &pz, &bridges).unwrap();
        let (good, bad) = score.score_candidates(&[1, 0], &[1], &[0, 1, 2]).unwrap();
        assert!(((good - bad).exp() - 444.0).abs() < 0.1, "{good} {bad}");
        let mut engine = ReciprocalEngine::new(&xs, &zs, &px, &pz, &bridges, 1.0, 3, 5).unwrap();
        let unary = [0.9, 0.1, 1.0 / 3.0];
        let q = engine.propose(&[1, 0], &[0, 1], &unary).unwrap();
        assert!(q[0] < 0.05, "{q:?}");
        assert!(engine.eligible(&[0, 1], &unary, &[0, 1, 2], 0.75).unwrap());
        assert_eq!(engine.propose(&[0, 0], &[0, 1], &unary).unwrap(), unary);
        assert!(engine.propose(&[0], &[0, 1], &unary).is_err());
    }

    #[test]
    fn deterministic_and_empty_checks() {
        let mut scorer = BetheJointScorer::new(&[vec![0], vec![]], &[1.0], &[0.0], &[]).unwrap();
        assert_eq!(
            scorer.score_candidates(&[1, 0], &[], &[0]).unwrap(),
            (0.0, f64::NEG_INFINITY)
        );
        assert_eq!(
            scorer.score_candidates(&[1, 1], &[], &[]).unwrap(),
            (f64::NEG_INFINITY, f64::NEG_INFINITY)
        );
        assert!(scorer.score_candidates(&[1, 0], &[0, 0], &[]).is_err());
    }

    #[test]
    fn shared_score_components_retain_each_absolute_score() {
        let mut scorer = BetheJointScorer::new(
            &[vec![0], vec![1]],
            &[0.2, 0.31],
            &[0.14, 0.19, 0.4, 0.0],
            &[(1, 0, 0.35), (0, 1, 0.24), (1, 2, 0.62)],
        )
        .unwrap();
        // Absolute scores from the two separate 15-sweep reference passes.
        let (a, b) = scorer.score_candidates(&[1, 1], &[0], &[2]).unwrap();
        assert!((a + 4.21565285028556).abs() < 1e-12);
        assert!((b + 3.54647771559031).abs() < 1e-12);
        assert_eq!(scorer.score_candidates(&[1, 1], &[2], &[0]), Ok((b, a)));
        assert_eq!(scorer.score_candidates(&[1, 1], &[2], &[2]), Ok((b, b)));
        let (invalid, valid) = scorer.score_candidates(&[0, 1], &[1, 3], &[2]).unwrap();
        assert_eq!(invalid, f64::NEG_INFINITY);
        assert!((valid + 2.4013454112873047).abs() < 1e-12);
        assert_eq!(
            scorer.score_candidates(&[0, 1], &[2], &[1, 3]),
            Ok((valid, invalid))
        );
    }

    #[test]
    fn infeasible_clamped_candidate_is_rejected() {
        let xs = vec![vec![0]];
        let px = [0.0];
        let pz = [0.0, 0.001, 0.001, 0.001, 0.001, 0.001, 0.1];
        let bridges = [(0, 0, 0.01)];
        let mut scorer = BetheJointScorer::new(&xs, &px, &pz, &bridges).unwrap();
        let (feasible, impossible) = scorer
            .score_candidates(&[1], &[0, 1, 2, 3, 4, 5], &[6])
            .unwrap();
        assert!(feasible.is_finite(), "{feasible}");
        assert_eq!(impossible, f64::NEG_INFINITY);
        let (delta, ua, ub) = scorer
            .score_pair_fast(&[1], &[0, 1, 2, 3, 4, 5], &[6], 15, 1.0)
            .unwrap();
        assert_eq!(delta, f64::NEG_INFINITY);
        assert_eq!(ua, 0);
        assert_eq!(ub, usize::MAX);
    }

    #[test]
    fn double_spend_same_footprint_oracle_and_fast_pair_parity() {
        // The witness likelihood favors column 2 over columns 0 and 1 by about 6.64 to 1.
        let xs = vec![vec![0]];
        let zs = vec![vec![0, 2], vec![1, 2]];
        let px = [0.01];
        let pz = [0.0001, 0.0001, 0.002];
        let bridges = [(0, 0, 0.01), (0, 1, 0.01)];
        let mut scorer = BetheJointScorer::new(&xs, &px, &pz, &bridges).unwrap();
        let (s_bad, s_good) = scorer.score_candidates(&[1], &[0, 1], &[2]).unwrap();
        let (delta_fast, _, _) = scorer
            .score_pair_fast(&[1], &[0, 1], &[2], 15, 1.0)
            .unwrap();
        assert!(
            ((s_good - s_bad).exp() - 6.64).abs() < 0.05,
            "odds={}",
            (s_good - s_bad).exp()
        );
        assert!(
            (delta_fast - (s_good - s_bad)).abs() < 5e-4,
            "delta_fast={delta_fast} expected={}",
            s_good - s_bad
        );

        let mut engine = ReciprocalEngine::new(&xs, &zs, &px, &pz, &bridges, 1.0, 3, 5).unwrap();
        // Unary BSD boosts both bridge columns equally to p ~ 1/3, double-spending D_X0.
        let unary = [1.0 / 3.0, 1.0 / 3.0, 0.002];
        let q_turbo = engine.propose_turbo(&[1], &[1, 1], &unary).unwrap();
        // Turbo-EP sees the unary boost on the competing bridge and suppresses both bridges
        // below sqrt(p_2) so primary decoding selects column 2.
        assert!(q_turbo[0] * q_turbo[1] < q_turbo[2], "{q_turbo:?}");
    }

    #[test]
    fn fast_pair_matches_full_bethe_on_multi_component_graph() {
        // On physical QEC error rates (and exact when inactive columns have <= 1 mechanism),
        // pruned active-diff Bethe matches full BetheJointScorer closely.
        let mut scorer = BetheJointScorer::new(
            &[vec![0], vec![1]],
            &[0.02, 0.031],
            &[0.004, 0.005, 0.006, 0.0],
            &[(1, 0, 0.015), (0, 1, 0.012), (1, 2, 0.018)],
        )
        .unwrap();
        let (a, b) = scorer.score_candidates(&[1, 1], &[0], &[2]).unwrap();
        let (delta, _, _) = scorer.score_pair_fast(&[1, 1], &[0], &[2], 15, 1.0).unwrap();
        assert!(
            (delta - (b - a)).abs() < 1e-3,
            "delta={delta} expected={}",
            b - a
        );
    }

    #[test]
    fn fast_pair_resizes_pref1_when_pure_x_row_dominates_max_width() {
        // Regression test: ensure_beta grows pref0/spin0 for high-degree pure-X checks (>16);
        // ensure_cap must still allocate pref1/spin1 independently even when max_w <= px_max_w.
        let xs = vec![(0..20).collect::<Vec<usize>>(), vec![20]];
        let px = vec![0.005; 21];
        let pz = [0.004, 0.004];
        let bridges = [(20, 0, 0.01), (20, 1, 0.01)];
        let mut scorer = BetheJointScorer::new(&xs, &px, &pz, &bridges).unwrap();
        let (delta, ua, ub) = scorer
            .score_pair_fast(&[0, 1], &[0], &[1], 15, 1.5)
            .unwrap();
        assert!(delta.is_finite());
        assert_eq!((ua, ub), (0, 0));
    }
}
