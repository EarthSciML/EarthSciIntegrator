//! Pass 8, validation (spec/plan.md §8, D76), and the Gershgorin bound of
//! pass 5 (§5.4).
//!
//! Each check returns the quantity it measured, which goes to
//! `plan.report.json`, or the message of its refusal.

use crate::numeric::{Dofs, Program, Sample, Sparse};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

/// ε = 2⁻⁵², the spacing of binary64 at 1.
pub const EPS: f64 = f64::EPSILON;

/// The Gershgorin bound (§5.4): the largest absolute row sum of the band
/// Jacobian `jb` over the rows `rows` marks (the operator's `writes` DOFs).
/// `jb` already sums every band's contribution to an entry.
pub fn gershgorin(jb: &Sparse, rows: &[bool]) -> f64 {
    let mut sums: BTreeMap<usize, f64> = BTreeMap::new();
    for ((r, _), v) in jb {
        if rows[*r] {
            *sums.entry(*r).or_insert(0.0) += v.abs();
        }
    }
    sums.values().fold(0.0, |a, b| a.max(*b))
}

/// What `band_model` measured at one sampled state.
#[derive(Debug, Clone, Default)]
pub struct BandModelReport {
    /// The largest acceptance ratio over the pattern entries. A fallback
    /// contributes the ratio for the check that accepted the entry (§8.2).
    pub worst_entry: f64,
    /// The largest off-pattern difference over its floor.
    pub worst_off_pattern: f64,
    /// The number of colours (right-hand-side pairs).
    pub colours: usize,
    /// The number of entries the central difference failed and a fallback
    /// accepted.
    pub accepted_at_smaller_step: usize,
    /// How many each point estimate accepted, in the order they are
    /// tried: central at the step over 10, one-sided at the step over 10,
    /// central at the step over 100, one-sided at the step over 100, then
    /// central at the row-scaled step (D141).
    pub accepted_by: [usize; 5],
    /// How many entries the bounded one-sided spread accepted.
    pub accepted_by_spread: usize,
    /// How many entries agreed at two intermediate steps.
    pub accepted_by_intermediate_steps: usize,
    /// How many residual entries were checked using larger nominal stencils.
    pub accepted_by_residual_steps: usize,
    /// How many residual entries agreed at two isolated row-scaled steps.
    pub accepted_by_residual_row_steps: usize,
    /// The largest acceptance ratio over the entries a fallback accepted
    /// (0 when there are none).
    pub worst_accepted_at_smaller_step: f64,
}

impl BandModelReport {
    fn record_fallback(&mut self, ratio: f64) {
        self.worst_entry = self.worst_entry.max(ratio);
        self.worst_accepted_at_smaller_step = self.worst_accepted_at_smaller_step.max(ratio);
        self.accepted_at_smaller_step += 1;
    }

    pub fn to_json(&self) -> Value {
        let [c10, o10, c100, o100, rs] = self.accepted_by;
        json!({
            "worst_entry_over_tolerance": self.worst_entry,
            "worst_off_pattern_over_floor": self.worst_off_pattern,
            "colours": self.colours,
            "entries_accepted_at_smaller_step": self.accepted_at_smaller_step,
            "entries_accepted_by": {
                "central_at_step_over_10": c10,
                "one_sided_at_step_over_10": o10,
                "central_at_step_over_100": c100,
                "one_sided_at_step_over_100": o100,
                "central_at_row_scaled_step": rs,
                "one_sided_spread": self.accepted_by_spread,
                "central_at_intermediate_steps": self.accepted_by_intermediate_steps,
                "central_at_residual_steps": self.accepted_by_residual_steps,
                "residual_row_steps": self.accepted_by_residual_row_steps,
            },
            "worst_accepted_at_smaller_step_over_tolerance": self.worst_accepted_at_smaller_step,
        })
    }
}

/// The greedy column colouring of §8.2: columns in canonical order, each
/// taking the lowest colour that no earlier column sharing a pattern row
/// with it has taken (Curtis, Powell and Reid); a column in no pattern
/// entry takes colour 0. The Julia planner's `colour_columns` is the same.
pub fn colour_columns(n: usize, pattern: &Sparse) -> Vec<usize> {
    let mut rows_of: Vec<Vec<usize>> = vec![vec![]; n];
    for (r, c) in pattern.keys() {
        rows_of[*c].push(*r);
    }
    // The colours each row's columns have taken so far.
    let mut taken: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut colour = vec![0usize; n];
    let mut forbidden = HashSet::new();
    for (c, rows) in rows_of.iter().enumerate() {
        forbidden.clear();
        for r in rows {
            if let Some(t) = taken.get(r) {
                forbidden.extend(t.iter().copied());
            }
        }
        let k = (0..)
            .find(|k| !forbidden.contains(k))
            .expect("a free colour");
        for r in rows {
            taken.entry(*r).or_default().insert(k);
        }
        colour[c] = k;
    }
    colour
}

/// Where `band_model` evaluates: a sampled state in the canonical DOF
/// order, with the sampling base `b_n` of §5.5.1 and the DOFs' element
/// names (for messages).
pub struct At<'a> {
    pub dofs: &'a Dofs,
    pub sample: &'a Sample,
    pub base: &'a [f64],
    pub names: &'a [String],
    /// `S_r`, each row's summand magnitude at the sampled state, the sum of
    /// the absolute values of its terms (§8.2, D106): the scale of the
    /// rounding floor. For algebraic residuals, `None` takes the larger
    /// magnitude of the two values differenced.
    pub scale: Option<&'a [f64]>,
}

/// `band_model` at one sampled state (§8.1, §8.2, Rust): the band
/// Jacobian `jb` against central finite differences of the operator's
/// right-hand side `f`, rows of `rows` (its `writes` DOFs) only, and the
/// band pattern `pattern` checked to cover the true dependence.
pub fn band_model(
    f: &Program,
    at: &At,
    jb: &Sparse,
    pattern: &Sparse,
    rows: &[bool],
    extra: &[(usize, &[f64])],
) -> Result<BandModelReport, String> {
    band_model_over(f, at, jb, pattern, rows, extra, None)
}

/// Check the Jacobian of the restricted function with external inputs held at
/// the sample. Every active column, including off-pattern ones, is perturbed.
pub(crate) fn band_model_over(
    f: &Program,
    at: &At,
    jb: &Sparse,
    pattern: &Sparse,
    rows: &[bool],
    extra: &[(usize, &[f64])],
    columns: Option<&[bool]>,
) -> Result<BandModelReport, String> {
    let At {
        dofs,
        sample: s,
        base,
        names,
        scale,
    } = *at;
    let eval = |v: &[f64]| {
        let restricted;
        let state = if let Some(active) = columns {
            restricted = v
                .iter()
                .zip(&s.u)
                .zip(active)
                .map(|((&trial, &base), &vary)| if vary { trial } else { base })
                .collect::<Vec<_>>();
            &restricted
        } else {
            v
        };
        f.eval_extra(dofs, state, s.t, &s.forcing, extra)
    };
    band_model_with(&eval, &s.u, base, names, jb, pattern, rows, scale)
}

/// The divisors of the step at which §8.2's kink fallback takes central,
/// forward and backward differences, in the order they are tried.
const SMALLER_STEPS: [f64; 2] = [10.0, 100.0];

/// Both perturbations need to be finite and distinct from the sample.
fn usable_step(u: f64, h: f64) -> bool {
    let plus = u + h;
    let minus = u - h;
    h > 0.0 && plus.is_finite() && minus.is_finite() && plus != u && minus != u
}

/// The one-sided spread can support a near miss at the full step. Bound
/// its effect so a wide spread near a kink or from rounding cannot hide a
/// large disagreement with the full-step central difference.
const SPREAD_TOLERANCE_FACTOR: f64 = 10.0;

/// Multiples of the full step for the larger-step fallbacks. Limit the
/// search to perturbations within about 0.62% of the column's sampling scale.
const INTERMEDIATE_STEP_FACTORS: [f64; 5] = [4.0, 16.0, 64.0, 256.0, 1024.0];

/// Steps below the row scale for an algebraic coefficient lost to rounding.
const RESIDUAL_ROW_STEP_DIVISORS: [f64; 8] = [10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8];

/// An algebraic residual's offset can dwarf the change the nominal step
/// measures. A rounding allowance above 1% of the row signal is too large
/// to verify an entry. Probe larger steps to resolve it instead.
const RESIDUAL_RESOLUTION_LIMIT: f64 = 0.01;

/// A right-hand side as a function of the state alone, in canonical order.
type Rhs<'a> = dyn Fn(&[f64]) -> Result<Vec<f64>, String> + 'a;
type RhsPair = (Vec<f64>, Vec<f64>);
// Each cached probe can be untried, unusable, or a pair of evaluations.
type ResidualPairs = [Option<Option<RhsPair>>; INTERMEDIATE_STEP_FACTORS.len()];

/// A pattern entry `(row, column)` with its tolerance τ.
type Entry = ((usize, usize), f64);

/// Evidence from adjacent, resolved estimates of the same kind. When
/// probes run toward the sample, a resolved disagreement discards wider
/// evidence, while an unusable probe only breaks the adjacent pair.
#[derive(Default)]
struct ResidualAgreement {
    previous: Option<(f64, f64, f64)>,
    accepted: Option<f64>,
}

impl ResidualAgreement {
    fn observe(&mut self, value: f64, tolerance: f64, error: f64, resolved: bool) {
        let previous = self.previous.take();
        if !resolved || !error.is_finite() || !tolerance.is_finite() {
            return;
        }
        if error > tolerance {
            self.accepted = None;
            return;
        }
        self.previous = Some((value, tolerance, error));
        if let Some((old_value, old_tolerance, old_error)) = previous {
            if (value - old_value).abs() <= tolerance.max(old_tolerance) {
                let ratio = (error / tolerance).max(old_error / old_tolerance);
                self.accepted = Some(self.accepted.map_or(ratio, |old| old.min(ratio)));
            }
        }
    }
}

/// [`band_model`] with the right-hand side as a function of the state
/// alone (`f(v)` in canonical order), at the sampled state `u`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn band_model_with(
    f: &Rhs,
    u: &[f64],
    base: &[f64],
    names: &[String],
    jb: &Sparse,
    pattern: &Sparse,
    rows: &[bool],
    scale: Option<&[f64]>,
) -> Result<BandModelReport, String> {
    // The scale of row r's rounding floor (§8.2, D106): S_r when given,
    // else the larger magnitude of the two values differenced.
    let floor_scale = |r: usize, a: f64, b: f64| match scale {
        Some(s) => s[r],
        None => a.abs().max(b.abs()),
    };
    let under_resolved =
        |floor: f64, signal: f64| scale.is_none() && floor > RESIDUAL_RESOLUTION_LIMIT * signal;
    let n = u.len();
    // A non-finite band value fails the check whatever the independent
    // Jacobian says: every comparison with NaN is false.
    for (&(r, c), &v) in jb.iter() {
        if rows[r] && !v.is_finite() {
            return Err(format!(
                "band Jacobian entry ({}, {}) is non-finite ({v})",
                names[r], names[c]
            ));
        }
    }
    // Steps: h_n = ε^(1/3) max(|u_n|, |b_n|) / d; the step taken is the
    // exact distance (u_n + h_n) − u_n. `d` is 1 for the check and 10, 100
    // for the kink fallback.
    let cbrt_eps = EPS.cbrt();
    let steps = |d: f64| -> Vec<f64> {
        (0..n)
            .map(|k| {
                let h = cbrt_eps * u[k].abs().max(base[k].abs()) / d;
                (u[k] + h) - u[k]
            })
            .collect()
    };
    let step = steps(1.0);
    if let Some(c) = (0..n).find(|&c| !usable_step(u[c], step[c])) {
        return Err(format!(
            "cannot take a finite, nonzero difference step for {} at {:e} (step {:e})",
            names[c], u[c], step[c]
        ));
    }
    let colour = colour_columns(n, pattern);
    let colours = colour.iter().copied().max().map_or(0, |m| m + 1);
    // The pattern columns of each row.
    let mut cols_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (r, c) in pattern.keys() {
        cols_of.entry(*r).or_default().push(*c);
    }
    // f_r^+ and f_r^- per pattern entry.
    let mut fpm: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
    let mut report = BandModelReport {
        colours,
        ..Default::default()
    };
    let mut members_of: Vec<Vec<usize>> = vec![Vec::new(); colours];
    for (c, k) in colour.iter().enumerate() {
        members_of[*k].push(c);
    }
    // f at u moved by ±step_c in every column c of colour k.
    let pair = |k: usize, step: &[f64], exclude: Option<usize>| -> Result<RhsPair, String> {
        let mut up = u.to_vec();
        let mut um = u.to_vec();
        for &c in &members_of[k] {
            if Some(c) != exclude {
                up[c] = u[c] + step[c];
                um[c] = u[c] - step[c];
            }
        }
        Ok((f(&up)?, f(&um)?))
    };
    let residual_steps = scale
        .is_none()
        .then(|| INTERMEDIATE_STEP_FACTORS.map(|k| steps(1.0 / k)));
    let residual_pair = |k: usize, st: &[f64], exclude: Option<usize>| {
        if members_of[k]
            .iter()
            .any(|&c| Some(c) != exclude && !usable_step(u[c], st[c]))
        {
            return None;
        }
        pair(k, st, exclude).ok()
    };
    // An off-pattern colour has no particular column to normalize by.
    // Compare the residual's rounding floor with the row's expected
    // response to a nominal perturbation of a known column.
    let mut row_signal = vec![0.0f64; n];
    if residual_steps.is_some() {
        for (&(r, c), &v) in jb {
            row_signal[r] = row_signal[r].max(v.abs() * step[c]);
        }
    }
    let off_pattern = |r: usize, k: usize, p: f64, m: f64| -> Result<f64, String> {
        let d = ((p - m) / 2.0).abs();
        let floor = 1e3 * EPS * floor_scale(r, p, m);
        if !d.is_finite() || !floor.is_finite() {
            return Err(format!(
                "row {} has a non-finite difference ({d:e}) or rounding floor ({floor:e}) for colour {k}",
                names[r]
            ));
        }
        if d > floor {
            return Err(format!(
                "row {} depends on a column of colour {k} the bands omit: a central difference of {d:e} over a floor of {floor:e}",
                names[r]
            ));
        }
        Ok(if d > 0.0 { d / floor } else { 0.0 })
    };
    let check_pattern = |r: usize,
                         k: usize,
                         p: f64,
                         m: f64,
                         exclude: Option<usize>,
                         larger: &mut ResidualPairs|
     -> Result<f64, String> {
        let ratio = off_pattern(r, k, p, m)?;
        if let Some(st) = residual_steps
            .as_ref()
            .filter(|_| under_resolved(1e3 * EPS * floor_scale(r, p, m), row_signal[r]))
        {
            let (p, m) = st
                .iter()
                .zip(larger)
                .rev()
                .find_map(|(st, pair)| {
                    let (p, m) = pair
                        .get_or_insert_with(|| residual_pair(k, st, exclude))
                        .as_ref()?;
                    (p[r].is_finite() && m[r].is_finite()).then_some((p[r], m[r]))
                })
                .ok_or_else(|| {
                    format!(
                    "row {} cannot check the off-pattern residual for colour {k} at a larger step",
                    names[r]
                )
                })?;
            return Ok(ratio.max(off_pattern(r, k, p, m)?));
        }
        Ok(ratio)
    };
    for k in 0..colours {
        let (fp, fm) = pair(k, &step, None)?;
        let mut larger = std::array::from_fn(|_| None);
        for r in (0..n).filter(|r| rows[*r]) {
            let col = cols_of
                .get(&r)
                .and_then(|cs| cs.iter().find(|c| colour[**c] == k));
            match col {
                Some(&c) => {
                    fpm.insert((r, c), (fp[r], fm[r]));
                }
                None => {
                    let ratio = check_pattern(r, k, fp[r], fm[r], None, &mut larger)?;
                    report.worst_off_pattern = report.worst_off_pattern.max(ratio);
                }
            }
        }
    }
    // J^I, the central difference, of a pattern entry.
    let ji = |r: usize, c: usize| -> f64 {
        let (p, m) = fpm[&(r, c)];
        (p - m) / (2.0 * step[c])
    };
    // M_r: the largest finite magnitude in row r of either Jacobian.
    let mut m: BTreeMap<usize, f64> = BTreeMap::new();
    let central = fpm.keys().map(|&(r, c)| (r, ji(r, c)));
    for (r, v) in jb.iter().map(|((r, _), v)| (*r, *v)).chain(central) {
        let e = m.entry(r).or_insert(0.0);
        if v.is_finite() {
            *e = e.max(v.abs());
        }
    }
    // The entries the central difference fails, with their τ, by colour.
    let mut failing: BTreeMap<usize, Vec<Entry>> = BTreeMap::new();
    for (&(r, c), &(p, mm)) in &fpm {
        let vi = ji(r, c);
        let big_f = floor_scale(r, p, mm);
        let vb = jb.get(&(r, c)).copied().unwrap_or(0.0);
        let floor = 1e3 * EPS * big_f / step[c];
        let tau = 1e-6 * m[&r] + floor;
        let d = (vb - vi).abs();
        if !d.is_finite() || !tau.is_finite() || d > tau || under_resolved(floor, m[&r]) {
            failing.entry(colour[c]).or_default().push(((r, c), tau));
        } else if d > 0.0 {
            report.worst_entry = report.worst_entry.max(d / tau);
        }
    }
    if failing.is_empty() {
        return Ok(report);
    }
    // The kink fallback (§8.2): an entry the central difference fails is
    // accepted when its band value is within τ of the central, forward or
    // backward difference at the step divided by 10, then by 100, τ taken
    // again at that step (its rounding term grows as the step shrinks).
    // Two evaluations per smaller step, for the colours that still have
    // failing entries, plus f(u) once, shared by every one-sided
    // difference, and only if some entry fails.
    let smaller: Vec<Vec<f64>> = SMALLER_STEPS.iter().map(|d| steps(*d)).collect();
    let f0 = f(u)?;
    let mut isolated_u = u.to_vec();
    for (k, entries) in failing {
        let mut larger_residual_pairs: ResidualPairs = std::array::from_fn(|_| None);
        // What each entry's smaller steps gave (central, forward, backward
        // per step), for the refusal message.
        let mut tried = vec![[[f64::NAN; 3]; SMALLER_STEPS.len()]; entries.len()];
        let mut flat_at_smaller_steps = vec![[false; SMALLER_STEPS.len()]; entries.len()];
        let mut open: Vec<usize> = (0..entries.len()).collect();
        for (j, st) in smaller.iter().enumerate() {
            if open.is_empty() {
                break;
            }
            if members_of[k].iter().any(|&c| !usable_step(u[c], st[c])) {
                continue;
            }
            let (fp, fm) = pair(k, st, None)?;
            open.retain(|&i| {
                let (r, c) = entries[i].0;
                let h = st[c];
                let vb = jb.get(&(r, c)).copied().unwrap_or(0.0);
                let floor = |a: f64, b: f64| 1e3 * EPS * floor_scale(r, a, b) / h;
                // The value and rounding floor of the central, forward and backward
                // differences, tried in that order.
                let diffs = [
                    ((fp[r] - fm[r]) / (2.0 * h), floor(fp[r], fm[r])),
                    ((fp[r] - f0[r]) / h, floor(fp[r], f0[r])),
                    ((f0[r] - fm[r]) / h, floor(f0[r], fm[r])),
                ];
                tried[i][j] = diffs.map(|(v, _)| v);
                flat_at_smaller_steps[i][j] = fp[r] == f0[r] && fm[r] == f0[r];
                let relative = 1e-6 * m[&r];
                match diffs.iter().position(|(v, floor)| {
                    let d = (vb - v).abs();
                    let t = relative + floor;
                    d.is_finite() && t.is_finite() && d <= t && !under_resolved(*floor, m[&r])
                }) {
                    Some(a) => {
                        let (v, floor) = diffs[a];
                        let ratio = (vb - v).abs() / (relative + floor);
                        report.record_fallback(ratio);
                        report.accepted_by[2 * j + usize::from(a > 0)] += 1;
                        false
                    }
                    None => true,
                }
            });
        }
        // The rounding fallback (D141): an entry whose difference is lost in
        // its row's rounding, its column many orders of magnitude below the
        // others the row reads (a velocity near a sign change), so that its
        // step is too. The central difference in column c alone at the
        // row-scaled step h = ε^(1/3) max(|u_c|, |b_c|, U_rc), U_rc the
        // largest |J^B_rc' u_c'| / |J^B_rc| over the row's pattern columns
        // (M_r in place of a zero |J^B_rc|):
        // the size u_c would need to weigh as much as the row's largest
        // contribution, where rounding is ε^(2/3) relative to the entry. τ
        // is taken at that step; a step that leaves the right-hand side's
        // domain accepts nothing. Two evaluations per entry still open.
        'entry: for i in open {
            let ((r, c), tau) = entries[i];
            let vb = jb.get(&(r, c)).copied().unwrap_or(0.0);
            let row_max = m[&r];
            let relative = 1e-6 * row_max;
            let (p, mm) = fpm[&(r, c)];
            let full_resolved =
                !under_resolved(1e3 * EPS * floor_scale(r, p, mm) / step[c], row_max);
            let has_other_columns = members_of[k].len() > 1;
            // Hold c fixed when checking omitted columns of the same colour.
            let check_other_columns = |report: &mut BandModelReport| -> Result<(), String> {
                if has_other_columns {
                    let (p, m) = pair(k, &step, Some(c))?;
                    let mut larger = std::array::from_fn(|_| None);
                    let ratio = check_pattern(r, k, p[r], m[r], Some(c), &mut larger)?;
                    report.worst_off_pattern = report.worst_off_pattern.max(ratio);
                }
                Ok(())
            };
            let mut single_column_pair = |h: f64| {
                if !usable_step(u[c], h) {
                    return None;
                }
                isolated_u[c] = u[c] + h;
                let plus = f(&isolated_u).map(|v| v[r]);
                isolated_u[c] = u[c] - h;
                let pair = plus.and_then(|p| f(&isolated_u).map(|v| (p, v[r])));
                isolated_u[c] = u[c];
                pair.ok()
            };
            // Smaller probes establish that an inactive branch is flat
            // near the sample. Wider probes check that rounding has not
            // erased its slope. Confirm flatness with c alone because
            // dependencies of the same colour can cancel.
            let mut flat_residual = !full_resolved
                && vb == 0.0
                && p.is_finite()
                && p == f0[r]
                && mm == f0[r]
                && flat_at_smaller_steps[i].into_iter().all(|flat| flat);
            if flat_residual && has_other_columns {
                flat_residual = std::iter::once(step[c])
                    .chain(smaller.iter().map(|st| st[c]))
                    .all(|h| single_column_pair(h) == Some((f0[r], f0[r])));
            }
            let observe = |evidence: &mut ResidualAgreement, value: f64, floor: f64| {
                evidence.observe(
                    value,
                    relative + floor,
                    (value - vb).abs(),
                    !under_resolved(floor, row_max),
                );
            };
            let mut flat_sides = [flat_residual; 2];
            if let Some(steps) = residual_steps.as_ref().filter(|_| !full_resolved) {
                // An entirely zero row has no derivative scale. Use the
                // widest probes to confirm at least one side stays flat.
                let mut evidence = ResidualAgreement::default();
                for (j, (st, pair)) in steps.iter().zip(&mut larger_residual_pairs).enumerate() {
                    let Some((p, m)) = pair
                        .get_or_insert_with(|| residual_pair(k, st, None))
                        .as_ref()
                    else {
                        evidence.previous = None;
                        flat_sides = [false; 2];
                        continue;
                    };
                    let h = st[c];
                    let value = (p[r] - m[r]) / (2.0 * h);
                    // Compare against the local rounding grain of the
                    // residual with room for both endpoints.
                    let floor = 4.0 * EPS * floor_scale(r, p[r], m[r]) / h;
                    if flat_sides.contains(&true) {
                        let isolated = if has_other_columns {
                            single_column_pair(h)
                        } else {
                            Some((p[r], m[r]))
                        };
                        if let Some((ip, im)) =
                            isolated.filter(|(ip, im)| ip.is_finite() && im.is_finite())
                        {
                            let forward_flat = ip == f0[r] && p[r] == f0[r];
                            let backward_flat = im == f0[r] && m[r] == f0[r];
                            let both_flat = forward_flat && backward_flat;
                            let magnitude = floor_scale(r, ip, im);
                            let isolated_floor = 4.0 * EPS * magnitude / h;
                            let flat_resolved = if row_max == 0.0 {
                                let branch_jump = (ip - im).abs() > 1e3 * EPS * magnitude;
                                flat_sides[0] &= forward_flat && (backward_flat || branch_jump);
                                flat_sides[1] &= backward_flat && (forward_flat || branch_jump);
                                j + 1 == steps.len() && (flat_sides[0] || flat_sides[1])
                            } else {
                                flat_sides = [both_flat; 2];
                                both_flat && !under_resolved(isolated_floor, row_max)
                            };
                            if isolated_floor.is_finite() && flat_resolved {
                                check_other_columns(&mut report)?;
                                report.record_fallback(0.0);
                                report.accepted_by_residual_steps += 1;
                                continue 'entry;
                            }
                        } else {
                            flat_sides = [false; 2];
                        }
                    }
                    if row_max != 0.0 {
                        observe(&mut evidence, value, floor);
                        if let Some(ratio) = evidence.accepted {
                            report.record_fallback(ratio);
                            report.accepted_by_residual_steps += 1;
                            continue 'entry;
                        }
                    }
                }
            }

            // A zero band value (a coefficient that vanishes here) takes
            // the row's largest band magnitude M_r in its place.
            let scale_j = if vb != 0.0 { vb.abs() } else { m[&r] };
            let h = if scale_j == 0.0 {
                step[c]
            } else {
                let big_u = cols_of[&r]
                    .iter()
                    .map(|&c2| (jb.get(&(r, c2)).copied().unwrap_or(0.0) * u[c2]).abs() / scale_j)
                    .fold(0.0f64, f64::max);
                let h = cbrt_eps * u[c].abs().max(base[c].abs()).max(big_u);
                (u[c] + h) - u[c]
            };
            let central = |(p, m): (f64, f64), h: f64| {
                let v = (p - m) / (2.0 * h);
                let floor = 1e3 * EPS * floor_scale(r, p, m) / h;
                (v, floor)
            };
            let scaled = if h > step[c] {
                single_column_pair(h).map(|pair| central(pair, h))
            } else {
                None
            };
            if let Some((v, floor)) = scaled {
                let t = relative + floor;
                let d = (vb - v).abs();
                if d.is_finite() && t.is_finite() && d <= t && !under_resolved(floor, row_max) {
                    check_other_columns(&mut report)?;
                    report.record_fallback(d / t);
                    report.accepted_by[4] += 1;
                    continue;
                }
            }

            // In a residual, the row-scaled stencil can reach far beyond
            // a clamp in a trace constituent. Try closer isolated probes
            // where the response still rises above the rounding grain.
            if flat_sides == [true; 2] {
                for divisor in RESIDUAL_ROW_STEP_DIVISORS.into_iter().rev() {
                    let probe = (u[c] + h / divisor) - u[c];
                    if probe <= step[c] {
                        continue;
                    }
                    let Some((p, m)) = single_column_pair(probe) else {
                        break;
                    };
                    if p != f0[r] || m != f0[r] {
                        break;
                    }
                    let floor = 4.0 * EPS * floor_scale(r, p, m) / probe;
                    if floor.is_finite() && !under_resolved(floor, row_max) {
                        check_other_columns(&mut report)?;
                        report.record_fallback(0.0);
                        report.accepted_by_residual_row_steps += 1;
                        continue 'entry;
                    }
                }
            }

            if !full_resolved && vb != 0.0 {
                let mut direct: [_; 3] = std::array::from_fn(|_| ResidualAgreement::default());
                let mut previous_side: [Option<(f64, f64, f64)>; 2] = [None; 2];
                let mut extrapolated: [_; 2] =
                    std::array::from_fn(|_| ResidualAgreement::default());
                for divisor in RESIDUAL_ROW_STEP_DIVISORS {
                    let probe = (u[c] + h / divisor) - u[c];
                    if probe <= step[c] {
                        break;
                    }
                    let Some((p, m)) = single_column_pair(probe) else {
                        for evidence in direct.iter_mut().chain(&mut extrapolated) {
                            evidence.previous = None;
                        }
                        previous_side = [None; 2];
                        continue;
                    };
                    let diffs = [
                        ((p - m) / (2.0 * probe), p, m),
                        ((p - f0[r]) / probe, p, f0[r]),
                        ((f0[r] - m) / probe, f0[r], m),
                    ];
                    for (side, ((value, a, b), evidence)) in
                        diffs.into_iter().zip(&mut direct).enumerate()
                    {
                        let floor = 4.0 * EPS * floor_scale(r, a, b) / probe;
                        observe(evidence, value, floor);
                        if side > 0 {
                            // Cancel the leading one-sided truncation error
                            // using two estimates in the same direction.
                            let old = previous_side[side - 1].replace((probe, value, floor));
                            if let Some((old_step, old_value, old_floor)) = old {
                                let fraction = probe / old_step;
                                let slope = (value - fraction * old_value) / (1.0 - fraction);
                                let error = (floor + fraction * old_floor) / (1.0 - fraction);
                                observe(&mut extrapolated[side - 1], slope, error);
                            }
                        }
                    }
                }
                if let Some(ratio) = direct
                    .into_iter()
                    .chain(extrapolated)
                    .filter_map(|evidence| evidence.accepted)
                    .reduce(f64::min)
                {
                    check_other_columns(&mut report)?;
                    report.record_fallback(ratio);
                    report.accepted_by_residual_row_steps += 1;
                    continue 'entry;
                }
            }

            let t = &tried[i];
            let v = ji(r, c);
            let ratio = ((vb - v).abs() / tau) / SPREAD_TOLERANCE_FACTOR;
            let (min_central, max_central) = t
                .iter()
                .map(|estimates| estimates[0])
                .filter(|v| v.is_finite())
                .fold((v, v), |(lo, hi), v| (lo.min(v), hi.max(v)));
            let central_spread = max_central - min_central;
            // Each interval comes from a single perturbation size. Pooling
            // endpoints from different steps can hide differing local slopes.
            // A wide interval alone is also possible on a smooth row whose
            // central stencils agree and resolve the local derivative.
            if full_resolved
                && tau.is_finite()
                && ratio <= 1.0
                && central_spread > tau
                && !under_resolved((vb - v).abs(), row_max)
                && t.iter().any(|&[_, forward, backward]| {
                    forward.is_finite()
                        && backward.is_finite()
                        && (forward.min(backward)..=forward.max(backward)).contains(&vb)
                })
            {
                report.record_fallback(ratio);
                report.accepted_by_spread += 1;
                continue;
            }

            // Intermediate steps can resolve cancellation while staying
            // closer to the sample. Require two consecutive estimates to
            // match the band and each other at the original tolerance. Go
            // past the row-scaled step only for a near miss at the nominal
            // step when refinement reverses and amplifies the local change,
            // as it can when rounding dominates the smaller differences.
            let middle = t[0][0];
            let closest = t[1][0];
            let reverses = (v < middle && closest < middle) || (v > middle && closest > middle);
            let can_go_wider = central_spread.is_finite()
                && central_spread > tau
                && ratio <= 1.0
                && reverses
                && (closest - middle).abs() > (middle - v).abs();
            let mut previous: Option<f64> = None;
            for factor in INTERMEDIATE_STEP_FACTORS
                .into_iter()
                .filter(|_| full_resolved)
            {
                let mid = (u[c] + factor * step[c]) - u[c];
                if mid >= h && !can_go_wider {
                    break;
                }
                let current = single_column_pair(mid)
                    .map(|pair| central(pair, mid))
                    .map(|(v, _)| v)
                    .filter(|v| v.is_finite() && tau.is_finite() && (vb - v).abs() <= tau);
                if let (Some(v), Some(p)) = (current, previous) {
                    if (v - p).abs() <= tau {
                        check_other_columns(&mut report)?;
                        report.record_fallback((vb - v).abs().max((vb - p).abs()) / tau);
                        report.accepted_by_intermediate_steps += 1;
                        continue 'entry;
                    }
                }
                previous = current;
            }
            let comparison = if full_resolved && v.is_finite() && tau.is_finite() {
                "beyond"
            } else {
                "cannot be checked against"
            };
            return Err(format!(
                "J[{}, {}]: bands give {vb:e}, central differences {v:e}, {comparison} the tolerance {tau:e}; the central, forward and backward differences gave no usable agreement at the step over 10 ({:e}, {:e}, {:e}), over 100 ({:e}, {:e}, {:e}) or at the row-scaled step ({:e}); the larger residual steps, isolated residual steps, intermediate steps and bounded one-sided spread also reject the band value",
                names[r],
                names[c],
                t[0][0],
                t[0][1],
                t[0][2],
                t[1][0],
                t[1][1],
                t[1][2],
                scaled.map_or(f64::NAN, |(v, _)| v),
            ));
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sparse(entries: &[((usize, usize), f64)]) -> Sparse {
        entries.iter().copied().collect()
    }

    #[test]
    fn gershgorin_sums_written_rows() {
        let jb = sparse(&[((0, 0), -2.0), ((0, 1), 1.0), ((1, 1), -5.0), ((2, 2), 9.0)]);
        assert_eq!(gershgorin(&jb, &[true, true, false]), 5.0);
        assert_eq!(gershgorin(&jb, &[true, false, false]), 3.0);
        assert_eq!(gershgorin(&Sparse::new(), &[true]), 0.0);
    }

    /// `band_model_with` on `f` at `u` (its own sampling base), every row
    /// written, with the band Jacobian `jb` (its keys the pattern).
    fn check(
        f: impl Fn(&[f64]) -> Vec<f64>,
        u: &[f64],
        jb: &Sparse,
    ) -> Result<BandModelReport, String> {
        let names: Vec<String> = (0..u.len()).map(|i| format!("x[{}]", i + 1)).collect();
        let f = |v: &[f64]| Ok(f(v));
        band_model_with(&f, u, u, &names, jb, jb, &vec![true; u.len()], None)
    }

    #[test]
    fn rejects_unusable_differences() {
        let wrong_band = sparse(&[((0, 0), 123.0)]);
        let linear = |u: &[f64]| vec![-u[0]];
        for u in [f64::from_bits(1), f64::MAX] {
            let e = check(linear, &[u], &wrong_band).unwrap_err();
            assert!(
                e.contains("finite, nonzero difference step for x[1]"),
                "{e}"
            );
        }

        let divergent = |_: &[f64]| vec![f64::NAN];
        let e = check(divergent, &[1.0], &wrong_band).unwrap_err();
        assert!(e.contains("cannot be checked"), "{e}");
        let large_constant = |_: &[f64]| vec![1e100];
        let e = check(large_constant, &[1e-300], &wrong_band).unwrap_err();
        assert!(e.contains("cannot be checked"), "{e}");
    }

    /// The step `band_model` takes at a component of magnitude 1.
    fn h1() -> f64 {
        (1.0 + EPS.cbrt()) - 1.0
    }

    #[test]
    fn kink_within_one_step_is_accepted_at_a_smaller_step() {
        // An upwind-style |·| limiter whose kink lies half a step above the
        // sample: the slope is 1 below the kink, -1 above it. The central
        // difference straddles the kink; the one at a tenth of the step
        // does not.
        let kink = 1.0 + 0.5 * h1();
        let f = |v: &[f64]| vec![-(v[0] - kink).abs(), 3.0 * v[1]];
        let jb = sparse(&[((0, 0), 1.0), ((1, 1), 3.0)]);
        let r = check(f, &[1.0, 2.0], &jb).expect("a tenth of the step matches");
        assert_eq!(r.accepted_at_smaller_step, 1);
        assert!(r.worst_entry <= 1.0);
        // The same kink half a step below.
        let kink = 1.0 - 0.5 * h1();
        let f = |v: &[f64]| vec![(v[0] - kink).abs(), 3.0 * v[1]];
        let r = check(f, &[1.0, 2.0], &jb).expect("a tenth of the step matches");
        assert_eq!(r.accepted_at_smaller_step, 1);
        // A min/max limiter clamping within a fifth of a step on both sides.
        let w = 0.2 * h1();
        let f = |v: &[f64]| vec![v[0].clamp(1.0 - w, 1.0 + w), 3.0 * v[1]];
        let r = check(f, &[1.0, 2.0], &jb).expect("a smaller step matches");
        assert_eq!(r.accepted_at_smaller_step, 1);
        // A clamp within a twentieth of a step needs the step over 100.
        let w = 0.05 * h1();
        let f = |v: &[f64]| vec![v[0].clamp(1.0 - w, 1.0 + w), 3.0 * v[1]];
        let r = check(f, &[1.0, 2.0], &jb).expect("the smallest step matches");
        assert_eq!(r.accepted_at_smaller_step, 1);
        // With no kink near the sample nothing needs a smaller step.
        let f = |v: &[f64]| vec![-(v[0] - 5.0).abs(), 3.0 * v[1]];
        let r = check(f, &[1.0, 2.0], &jb).unwrap();
        assert_eq!(r.accepted_at_smaller_step, 0);
    }

    #[test]
    fn kink_nearer_than_a_hundredth_of_a_step_is_accepted_one_sided() {
        // A kink 0.003 of a step above the sample, the case found on
        // reseact: every central difference straddles it, but the backward
        // difference at a tenth of the step stays on the sample's side.
        let kink = 1.0 + 0.003 * h1();
        let f = |v: &[f64]| vec![-(v[0] - kink).abs(), 3.0 * v[1]];
        let jb = sparse(&[((0, 0), 1.0), ((1, 1), 3.0)]);
        let r = check(f, &[1.0, 2.0], &jb).expect("the backward difference matches");
        assert_eq!(r.accepted_at_smaller_step, 1);
        assert_eq!(r.accepted_by, [0, 1, 0, 0, 0]);
        assert!(r.worst_accepted_at_smaller_step <= 1.0);
        // The same kink below the sample: the forward difference.
        let kink = 1.0 - 0.003 * h1();
        let f = |v: &[f64]| vec![(v[0] - kink).abs(), 3.0 * v[1]];
        let r = check(f, &[1.0, 2.0], &jb).expect("the forward difference matches");
        assert_eq!(r.accepted_by, [0, 1, 0, 0, 0]);
        // A kink 0.003 of a step above and a clamp 0.05 of a step below:
        // at a tenth of the step every difference crosses one of them; at a
        // hundredth the backward difference crosses neither.
        let (lo, kink) = (1.0 - 0.05 * h1(), 1.0 + 0.003 * h1());
        let f = |v: &[f64]| vec![-(v[0].max(lo) - kink).abs(), 3.0 * v[1]];
        let r = check(f, &[1.0, 2.0], &jb).expect("the backward difference matches");
        assert_eq!(r.accepted_by, [0, 0, 0, 1, 0]);
        // The other side's slope, or a slope 0.1% off, still fails.
        let f = |v: &[f64]| vec![-(v[0] - kink).abs(), 3.0 * v[1]];
        for wrong in [-1.0, 1.001, 0.999, 0.0] {
            let jb = sparse(&[((0, 0), wrong), ((1, 1), 3.0)]);
            let e = check(f, &[1.0, 2.0], &jb).unwrap_err();
            assert!(e.starts_with("J[x[1], x[1]]"), "{wrong}: {e}");
            assert!(e.contains("forward and backward"), "{e}");
        }
    }

    #[test]
    fn bounded_spread_accepts_a_bracketed_near_miss() {
        // The three stencils model a rough row: the band is close to the
        // full-step difference and bracketed at h/100, but disagrees with
        // every individual difference at the two smaller steps.
        let f = |v: &[f64]| {
            let x = v[0] - 1.0;
            let slope = if x.abs() > h1() / 2.0 {
                1.000004
            } else if x.abs() > h1() / 20.0 {
                1.002 + 0.001 * x.signum()
            } else {
                1.0001 + 0.001 * x.signum()
            };
            vec![slope * x]
        };
        let r = check(f, &[1.0], &sparse(&[((0, 0), 1.0)])).expect("bounded spread");
        assert_eq!(r.accepted_by, [0; 5]);
        assert_eq!(r.accepted_by_spread, 1);
        assert_eq!(r.accepted_at_smaller_step, 1);
        assert!((r.worst_entry - 0.4).abs() < 1e-4, "{r:?}");
        // A coefficient far from the full-step estimate fails even if
        // the smallest step's one-sided differences bracket it.
        assert!(check(f, &[1.0], &sparse(&[((0, 0), 1.0005)])).is_err());
    }

    #[test]
    fn spread_uses_both_sides_at_the_same_step() {
        let f = |v: &[f64]| {
            let x = v[0] - 1.0;
            let slope = if x.abs() > h1() / 2.0 {
                1.000004
            } else if x.abs() > h1() / 20.0 {
                1.002 + 0.01 * x.signum()
            } else {
                1.002
            };
            vec![slope * x]
        };
        let jb = sparse(&[((0, 0), 1.0)]);
        let r = check(f, &[1.0], &jb).expect("bounded spread at a tenth of the step");
        assert_eq!(r.accepted_by_spread, 1);

        let f = |v: &[f64]| {
            let x = v[0] - 1.0;
            let slope = if x.abs() > h1() / 2.0 {
                1.000004
            } else if x.abs() > h1() / 20.0 {
                1.002
            } else {
                0.998
            };
            vec![slope * x]
        };
        assert!(check(f, &[1.0], &jb).is_err());
    }

    #[test]
    fn spread_does_not_override_agreeing_central_differences() {
        let f = |v: &[f64]| {
            let x = v[0] - 1.0;
            vec![x + 20_000.0 * x * x]
        };
        let jb = sparse(&[((0, 0), 1.000005)]);
        assert!(check(f, &[1.0], &jb).is_err());
    }

    /// The fallback evaluates nothing beyond what it did with central
    /// differences alone, but for f(u) once: two evaluations per colour,
    /// then for a colour with a failing entry two per smaller step tried.
    #[test]
    fn evaluations_counted() {
        use std::cell::Cell;
        let count = |kink_at: f64| {
            let n = Cell::new(0usize);
            let kink = 1.0 + kink_at * h1();
            let f = |v: &[f64]| {
                n.set(n.get() + 1);
                Ok(vec![-(v[0] - kink).abs(), 3.0 * v[1]])
            };
            let names = vec!["x[1]".to_string(), "x[2]".to_string()];
            let jb = sparse(&[((0, 0), 1.0), ((1, 1), 3.0)]);
            let u = [1.0, 2.0];
            band_model_with(&f, &u, &u, &names, &jb, &jb, &[true, true], None).unwrap();
            n.get()
        };
        // One colour: the check's own pair.
        assert_eq!(count(5e5), 2);
        // A failing entry accepted at a tenth of the step: + f(u) + a pair.
        assert_eq!(count(0.5), 5);
        assert_eq!(count(0.003), 5);
    }

    #[test]
    fn rounding_bound_entry_is_accepted_at_the_row_scaled_step() {
        // D141: a row whose columns' contributions cancel (1e8·x2 − 1e8·x3,
        // x2 ≈ x3 ≈ 1e-17, a centred stencil where the velocity changes
        // sign), at a column x1 near 1e-23 whose step is near 6e-29: the
        // rounding of the 1e-9 contributions swamps the difference at the
        // step (error about 650 over τ about 52) and more so at smaller
        // steps; at the row-scaled step, ε^(1/3)·2e-17 (the size x1 would
        // need to weigh as much as 1e8·x2), it is within τ.
        let f = |v: &[f64]| vec![(5e7 * v[0] + 1e8 * v[1]) - 1e8 * v[2], v[1], v[2]];
        let u = [1e-23, 1e-17, 1e-17 * (1.0 + 3e-16)];
        let jb = |a: f64| {
            sparse(&[
                ((0, 0), a),
                ((0, 1), 1e8),
                ((0, 2), -1e8),
                ((1, 1), 1.0),
                ((2, 2), 1.0),
            ])
        };
        let r = check(f, &u, &jb(5e7)).expect("the row-scaled step matches");
        assert_eq!(r.accepted_at_smaller_step, 1);
        assert_eq!(r.accepted_by, [0, 0, 0, 0, 1]);
        // A band value wrong by 1e-5 relative still fails.
        let e = check(f, &u, &jb(5e7 * (1.0 + 1e-5))).unwrap_err();
        assert!(e.contains("row-scaled step"), "{e}");
    }

    #[test]
    fn rounding_bound_zero_entry_is_accepted_at_the_row_scaled_step() {
        // D141: a zero band value in a row whose terms (about 5e-6) cancel
        // (β·x2 against a constant, and x1 entering and leaving through
        // 1e7·x1), at a column x1 near 5e-22 (step about 3e-27; a difference near 7e4): the change
        // in f is only the row's rounding grain, so the difference is that
        // grain over the step. At the row-scaled step (from M_r = 1.8e9)
        // it is within τ; a true dependence of 1e4 (above 1e-6 M_r) fails.
        let f = |v: &[f64]| vec![((1.8e9 * v[1] + 1e7 * v[0]) - 5.4e-6) - 1e7 * v[0], v[1]];
        let u = [5e-22, 3e-15];
        let jb = sparse(&[((0, 0), 0.0), ((0, 1), 1.8e9), ((1, 1), 1.0)]);
        let r = check(f, &u, &jb).expect("zero entry within the rounding grain");
        assert_eq!(r.accepted_by, [0, 0, 0, 0, 1]);
        let g = |v: &[f64]| {
            vec![
                ((1.8e9 * v[1] + 1e7 * v[0]) - 5.4e-6) - 1e7 * v[0] + 1e4 * v[0],
                v[1],
            ]
        };
        assert!(check(g, &u, &jb).is_err());
    }

    #[test]
    fn two_intermediate_steps_resolve_a_rounding_bound_entry() {
        // The cancellation swamps the full step. The cubic changes the
        // slope at the row-scaled step, but has negligible effect at the
        // intermediate steps.
        let u = [1e-23, 4e-17, 4e-17 * (1.0 + 3e-16)];
        let f = |v: &[f64]| {
            let dx = v[0] - u[0];
            let linear = (5e7 * v[0] + 1e8 * v[1]) - 1e8 * v[2];
            vec![linear + 5e7 * dx * (dx / 1e-22).powi(2), v[1], v[2]]
        };
        let jb = |a| {
            sparse(&[
                ((0, 0), a),
                ((0, 1), 1e8),
                ((0, 2), -1e8),
                ((1, 1), 1.0),
                ((2, 2), 1.0),
            ])
        };
        let r = check(f, &u, &jb(5e7)).expect("two intermediate steps agree");
        assert_eq!(r.accepted_by_intermediate_steps, 1, "{r:?}");
        assert_eq!(r.accepted_by, [0; 5]);
        assert!(check(f, &u, &jb(5e7 + 500.0)).is_err());
    }

    #[test]
    fn two_intermediate_steps_resolve_cancellation_without_a_larger_row_step() {
        // The hidden offset quantizes the flux without contributing to the
        // row scale. The row's only column already sets the row-scaled step.
        let slope = 0.047826917;
        let f = |v: &[f64]| vec![(10_000.0 + slope * (v[0] - 1.0)) - 10_000.0];
        let jb = sparse(&[((0, 0), slope)]);
        let r = check(f, &[1.0], &jb).expect("larger steps resolve the cancelled flux");
        assert_eq!(r.accepted_by_intermediate_steps, 1, "{r:?}");

        let wrong = sparse(&[((0, 0), slope * (1.0 + 5e-6))]);
        assert!(check(f, &[1.0], &wrong).is_err());
    }

    #[test]
    fn intermediate_steps_do_not_override_agreeing_local_differences() {
        let f = |v: &[f64]| {
            let x = v[0] - 1.0;
            vec![x + 100.0 * x.powi(3)]
        };
        // The 4x and 16x stencils are both close enough to the wrong
        // coefficient. The nominal and smaller stencils agree on the slope.
        let jb = sparse(&[((0, 0), 1.00000105)]);
        assert!(check(f, &[1.0], &jb).is_err());
    }

    #[test]
    fn wider_intermediate_steps_do_not_override_smooth_curvature() {
        let jb = sparse(&[((0, 0), 1.0)]);
        // The local slope is 1.1, but far enough from the sample the
        // narrow contribution averages away. For the narrower case the
        // nominal estimate is also within 10 tolerances of the wrong band.
        for width in [1e-6, 3e-8] {
            let f = |v: &[f64]| {
                let x = v[0] - 1.0;
                vec![x + 0.1 * x / (1.0 + (x / width).powi(2))]
            };
            assert!(check(f, &[1.0], &jb).is_err(), "{width:e}");
        }
    }

    #[test]
    fn isolated_estimates_check_the_rest_of_the_colour() {
        let u = [1.0, 1.0, 100.0];
        let jb = sparse(&[((0, 0), 1.0), ((0, 2), 1.0)]);
        assert_eq!(colour_columns(3, &jb), [0, 0, 1]);
        // With the cubic, only the intermediate steps recover the x slope.
        // With a linear row, the row-scaled step does. Both stencils need
        // to check that moving y does not affect the row.
        for cubic in [100.0, 0.0] {
            let f = |v: &[f64]| {
                let x = v[0] - u[0];
                vec![
                    x + (v[1] - u[1]) + (v[2] - u[2]) + cubic * x.powi(3),
                    0.0,
                    0.0,
                ]
            };
            let e = check(f, &u, &jb).unwrap_err();
            assert!(e.contains("colour 0 the bands omit"), "{e}");
        }
    }

    #[test]
    fn large_residual_rounding_floor_requires_resolved_coefficients() {
        let f = |v: &[f64]| vec![1e10 + v[0]];
        let correct = sparse(&[((0, 0), 1.0)]);
        let r = check(f, &[1.0], &correct).expect("larger steps resolve the unit slope");
        assert_eq!(r.accepted_by_residual_steps, 1);
        let wrong = sparse(&[((0, 0), 100.0)]);
        assert!(check(f, &[1.0], &wrong).is_err());
    }

    #[test]
    fn zero_residual_coefficient_agrees_before_a_branch_switch() {
        let u = [1e-10, 1e-3];
        let h = (u[0] + EPS.cbrt() * u[0]) - u[0];
        let f = |v: &[f64]| {
            let dx = v[0] - u[0];
            let jump = if dx > 500.0 * h { 1e-10 } else { 0.0 };
            vec![1.0 + (v[1] - u[1]) + jump, v[1]]
        };
        let jb = sparse(&[((0, 0), 0.0), ((0, 1), 1.0), ((1, 1), 1.0)]);
        let r = check(f, &u, &jb).expect("the residual is flat near the sample");
        assert_eq!(r.accepted_by_residual_steps, 1, "{r:?}");

        // The same nominal and smaller stencils round to zero even for
        // a nonzero derivative. A larger stencil must distinguish it.
        let sloped = |v: &[f64]| {
            let mut fv = f(v);
            fv[0] += 0.05 * (v[0] - u[0]);
            fv
        };
        assert!(check(sloped, &u, &jb).is_err());
    }

    #[test]
    fn zero_residual_row_requires_a_flat_branch_at_the_largest_step() {
        let u = [1e-10];
        let jb = sparse(&[((0, 0), 0.0)]);
        let r = check(|_| vec![-1.0], &u, &jb).expect("every stencil sees a constant row");
        assert_eq!(r.accepted_by_residual_steps, 1, "{r:?}");

        // The widest step can cross a branch on one side of the sample.
        // A rounding-sized change gives no such evidence.
        let h = (u[0] + EPS.cbrt() * u[0]) - u[0];
        let jump = |size, threshold| {
            move |v: &[f64]| {
                let delta = if v[0] < u[0] - threshold * h {
                    size
                } else {
                    0.0
                };
                vec![-1.0 + delta]
            }
        };
        for threshold in [32.0, 500.0] {
            let r =
                check(jump(1.0, threshold), &u, &jb).expect("one side stays on the flat branch");
            assert_eq!(r.accepted_by_residual_steps, 1, "{r:?}");
            assert!(check(jump(EPS, threshold), &u, &jb).is_err());
        }

        // Equal shifts on both sides would still give a zero central
        // difference. Neither endpoint remains on the sample's plateau.
        for size in [1e-8, 1.0] {
            let f = |v: &[f64]| {
                let jump = if (v[0] - u[0]).abs() > 32.0 * h {
                    size
                } else {
                    0.0
                };
                vec![-1.0 + jump]
            };
            assert!(check(f, &u, &jb).is_err());
        }
    }

    #[test]
    fn zero_residual_probe_requires_flatness_in_the_pattern_column_alone() {
        let u = [1.0, 1.0];
        let jb = sparse(&[((0, 0), 0.0), ((1, 1), 1.0)]);
        assert_eq!(colour_columns(2, &jb), [0, 0]);
        let f = |v: &[f64]| {
            let x = v[0] - u[0];
            let y = v[1] - u[1];
            // The common perturbation cancels the nonzero local slopes.
            // Only the negative side changes when x reaches the clamp.
            vec![1.0 + (y - x.max(-32.0 * h1())), v[1]]
        };
        assert!(check(f, &u, &jb).is_err());
    }

    #[test]
    fn flat_zero_residual_probe_checks_other_columns_of_its_colour() {
        let u = [1.0, 1.0];
        let jb = sparse(&[((0, 0), 0.0), ((1, 1), 1.0)]);
        let f = |v: &[f64]| {
            let x = v[0] - u[0];
            let y = v[1] - u[1];
            let jump = if x.min(y) < -32.0 * h1() { 1e-6 } else { 0.0 };
            vec![1.0 + jump, v[1]]
        };
        let err = check(f, &u, &jb).unwrap_err();
        assert!(err.contains("the bands omit"), "{err}");
    }

    #[test]
    fn isolated_residual_probe_confirms_a_zero_trace_coefficient() {
        let u = [8e-19, 1.0];
        let jb = sparse(&[((0, 0), 0.0), ((0, 1), 1.0), ((1, 1), 1.0)]);
        let f = |v: &[f64]| {
            let jump = if v[0] > 1e-10 { 1e-6 } else { 0.0 };
            vec![v[1] - 1.25 + jump, v[1]]
        };
        let r = check(f, &u, &jb).expect("an isolated step resolves the flat branch");
        assert_eq!(r.accepted_by_residual_row_steps, 1, "{r:?}");

        let sloped = |v: &[f64]| vec![f(v)[0] + 0.05 * (v[0] - u[0]), v[1]];
        assert!(check(sloped, &u, &jb).is_err());
    }

    #[test]
    fn row_scaled_residual_probes_resolve_a_clamped_trace_constituent() {
        let u = [1e-19, 1.0, 1.0];
        let f = |v: &[f64]| vec![v[1] + 2.0 * v[0].max(0.0), v[1], 0.0];
        let band = |slope| sparse(&[((0, 0), slope), ((0, 1), 1.0), ((1, 1), 1.0)]);
        let jb = band(2.0);
        let r = check(f, &u, &jb).expect("the positive probes resolve the local slope");
        assert_eq!(r.accepted_by_residual_row_steps, 1, "{r:?}");
        assert!(check(f, &u, &band(2.001)).is_err());

        let missing = |v: &[f64]| vec![f(v)[0] + 1e-7 * (v[2] - 1.0), v[1], 0.0];
        let err = check(missing, &u, &jb).unwrap_err();
        assert!(err.contains("the bands omit"), "{err}");
    }

    #[test]
    fn closer_residual_estimates_reject_a_slope_beyond_a_clamp() {
        let u = [1e-19, 1.0];
        let f = |v: &[f64]| {
            let x = v[0] - u[0];
            let width = 1e-9;
            let branch = 2.0 * (x - width).max(0.0) - (x - 2.0 * width).max(0.0);
            vec![v[1] + (x + branch), v[1]]
        };
        let band = |slope| sparse(&[((0, 0), slope), ((0, 1), 1.0), ((1, 1), 1.0)]);
        // The positive probes give a slope of 2 beyond both kinks.
        // The closest resolved probes see the slope of 1 at the sample.
        assert!(check(f, &u, &band(2.0)).is_err());
        assert!(check(f, &u, &band(1.0)).is_ok());
    }

    #[test]
    fn one_sided_residual_extrapolation_removes_curvature_error() {
        let u = [1e-19, 1.0];
        let f = |v: &[f64]| {
            let x = v[0].max(0.0);
            vec![v[1] + 2.0 * x + 1e8 * x * x, v[1]]
        };
        let jb = sparse(&[((0, 0), 2.0), ((0, 1), 1.0), ((1, 1), 1.0)]);
        let r = check(f, &u, &jb).expect("extrapolation resolves the local slope");
        assert_eq!(r.accepted_by_residual_row_steps, 1, "{r:?}");
        assert!(r.worst_entry < 0.1, "{r:?}");
    }

    #[test]
    fn large_residual_rounding_floor_cannot_hide_an_off_pattern_colour() {
        let jb = sparse(&[((0, 0), 1.0), ((1, 0), 1.0), ((1, 1), 1.0)]);
        let correct = |v: &[f64]| vec![1e10 + v[0], v[0] + v[1]];
        check(correct, &[1.0, 1.0], &jb).expect("the offset residual is independent of y");

        let missing = |v: &[f64]| vec![1e10 + v[0] + v[1], v[0] + v[1]];
        let e = check(missing, &[1.0, 1.0], &jb).unwrap_err();
        assert!(e.contains("colour 1 the bands omit"), "{e}");
    }

    #[test]
    fn wrong_band_value_still_fails() {
        // A smooth row with a band value off by 1e-3 relative.
        let f = |v: &[f64]| vec![2.0 * v[0] * v[0], 3.0 * v[1]];
        let jb = sparse(&[((0, 0), 4.004), ((1, 1), 3.0)]);
        let e = check(f, &[1.0, 2.0], &jb).unwrap_err();
        assert!(e.starts_with("J[x[1], x[1]]: bands give"), "{e}");
        assert!(e.contains("over 100"), "{e}");
        // A smooth, curved row whose band value is the forward or backward
        // difference at the full step: off by half the step times the
        // curvature (about 3e-6 relative), beyond τ's 1e-6. A one-sided
        // difference at the full step would accept it; the differences at
        // smaller steps, one-sided ones included, do not (at a tenth of the
        // step their truncation error is about 3e-7 relative).
        let f = |v: &[f64]| vec![v[0] * v[0], 3.0 * v[1]];
        let forward = ((1.0 + h1()) * (1.0 + h1()) - 1.0) / h1();
        let backward = (1.0 - (1.0 - h1()) * (1.0 - h1())) / h1();
        assert!((forward - 2.0) / 2.0 > 2e-6);
        assert!((2.0 - backward) / 2.0 > 2e-6);
        for wrong in [forward, backward] {
            let jb = sparse(&[((0, 0), wrong), ((1, 1), 3.0)]);
            let e = check(f, &[1.0, 2.0], &jb).unwrap_err();
            assert!(e.starts_with("J[x[1], x[1]]"), "{wrong}: {e}");
        }
        // The same on a row of a component near 1e-20, where the rounding
        // term is negligible: 3e-6 relative off fails.
        let f = |v: &[f64]| vec![1e20 * v[0] * v[0], 3.0 * v[1]];
        for wrong in [2.0 * (1.0 + 3e-6), 2.0 * (1.0 - 3e-6)] {
            let jb = sparse(&[((0, 0), wrong), ((1, 1), 3.0)]);
            let e = check(f, &[1e-20, 2.0], &jb).unwrap_err();
            assert!(e.starts_with("J[x[1], x[1]]"), "{wrong}: {e}");
        }
        // A kinked row whose band value is no side's slope: below the kink
        // the slope is 1, above it -1 (0.5, the central difference across
        // the kink, passes the check itself).
        let kink = 1.0 + 0.5 * h1();
        let f = |v: &[f64]| vec![-(v[0] - kink).abs(), 3.0 * v[1]];
        for wrong in [0.0, 0.9, 1.001, -1.0, 2.0] {
            let jb = sparse(&[((0, 0), wrong), ((1, 1), 3.0)]);
            let e = check(f, &[1.0, 2.0], &jb).unwrap_err();
            assert!(e.starts_with("J[x[1], x[1]]"), "{wrong}: {e}");
        }
        // Within a clamp narrower than a hundredth of a step no difference
        // sees the slope, so the check refuses: the fallback's limit.
        let w = 1e-3 * h1();
        let f = |v: &[f64]| vec![v[0].clamp(1.0 - w, 1.0 + w), 3.0 * v[1]];
        let jb = sparse(&[((0, 0), 1.0), ((1, 1), 3.0)]);
        assert!(check(f, &[1.0, 2.0], &jb).is_err());
    }

    /// The tolerance at a smaller step has its own rounding term, which
    /// grows as the step shrinks. A row near 1e8 with a kink half a step
    /// above the sample and a jump of 1e-5 at the sample (standing in for
    /// rounding error) gives, at a tenth of the step, a central difference
    /// 8.3 from the right slope: beyond the full step's τ (about 3.7), within
    /// the tenth's (about 37).
    #[test]
    fn smaller_steps_widen_the_rounding_term() {
        let kink = 1.0 + 0.5 * h1();
        let f = |v: &[f64]| {
            let jump = if v[0] > 1.0 { 1e-5 } else { 0.0 };
            Ok(vec![1e8 - 100.0 * (v[0] - kink).abs() + jump, 3.0 * v[1]])
        };
        let jb = sparse(&[((0, 0), 100.0), ((1, 1), 3.0)]);
        let u = [1.0, 2.0];
        let r = band_model_with(
            &f,
            &u,
            &u,
            &["x[1]".into(), "x[2]".into()],
            &jb,
            &jb,
            &[true, true],
            Some(&[1e8, 6.0]),
        )
        .expect("the right slope passes with the ODE summand scale");
        assert_eq!(r.accepted_at_smaller_step, 1);
        assert!(r.worst_entry > 0.1 && r.worst_entry <= 1.0, "{r:?}");
    }

    #[test]
    fn greedy_colouring() {
        // A tridiagonal pattern on 5 columns needs three colours.
        let mut p = Sparse::new();
        for r in 0..5usize {
            for c in r.saturating_sub(1)..=(r + 1).min(4) {
                p.insert((r, c), 0.0);
            }
        }
        assert_eq!(colour_columns(5, &p), [0, 1, 2, 0, 1]);
        // A block-diagonal pattern of two 2 × 2 blocks needs two.
        let p = sparse(&[
            ((0, 0), 0.0),
            ((0, 1), 0.0),
            ((1, 0), 0.0),
            ((1, 1), 0.0),
            ((2, 2), 0.0),
            ((2, 3), 0.0),
            ((3, 2), 0.0),
            ((3, 3), 0.0),
        ]);
        assert_eq!(colour_columns(4, &p), [0, 1, 0, 1]);
        // A column no row reads takes colour 0.
        assert_eq!(colour_columns(2, &sparse(&[((0, 0), 0.0)])), [0, 0]);
    }
}
