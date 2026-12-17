//! The EarthSciASTDiff seam (spec/plan.md §5.2.2, §5.4): a derived
//! document loaded and flattened by EarthSciAST and viewed with
//! EarthSciASTDiff's `sysview_flat`, its band list from
//! `jacobian_bands_view`, and the [`BandSource`] that gives every term its
//! bands from one probe document per batch of terms, searching halves of a
//! batch for the failing term when its probe fails.

use crate::derived;
use crate::locality::{BandEntry, BandFailure, BandSource, BandSourceError, RowIdx};
use crate::model::ModelInfo;
use crate::terms::Term;
use earthsci_ast::{Expr, ExpressionNode, FlattenedSystem};
use earthsci_astdiff::{Band, BandError, JacEntry, RIdx, StructureEntry, SysView, Wrt};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::sync::Arc;

/// EarthSciASTDiff's view for shape inference, bands, and derivative documents.
/// Spell `broadcast` as its equivalent scalar operator (esm-spec §4.3.4) in
/// this view, since EarthSciASTDiff treats the explicit spelling as opaque.
pub(crate) fn sysview(flat: &FlattenedSystem) -> Result<SysView<'_>, BandError> {
    let mut view = earthsci_astdiff::sysview_flat(flat)?;
    let mut memo = HashMap::new();
    let changes: Vec<_> = view
        .equations
        .iter()
        .enumerate()
        .filter_map(|(i, eq)| {
            let lhs = lower_broadcast(&eq.lhs, &mut memo);
            let rhs = lower_broadcast(&eq.rhs, &mut memo);
            (lhs.is_some() || rhs.is_some()).then_some((i, lhs, rhs))
        })
        .collect();
    if !changes.is_empty() {
        let equations = view.equations.to_mut();
        for (i, lhs, rhs) in changes {
            if let Some(lhs) = lhs {
                equations[i].lhs = lhs;
            }
            if let Some(rhs) = rhs {
                equations[i].rhs = rhs;
            }
        }
    }
    Ok(view)
}

/// Return a rewritten expression only when it changes, retaining shared subtrees.
fn lower_broadcast(
    expr: &Expr,
    memo: &mut HashMap<*const ExpressionNode, Option<Expr>>,
) -> Option<Expr> {
    let Expr::Operator(node) = expr else {
        return None;
    };
    let key = Arc::as_ptr(node);
    if let Some(result) = memo.get(&key) {
        return result.clone();
    }
    let operator = node
        .broadcast_fn
        .as_ref()
        .filter(|_| node.op == "broadcast");
    let result =
        if operator.is_some() || node.any_child(&mut |e| lower_broadcast(e, memo).is_some()) {
            let mut lowered =
                node.map_children(&mut |e| lower_broadcast(e, memo).unwrap_or_else(|| e.clone()));
            if let Some(operator) = operator {
                lowered.op.clone_from(operator);
                lowered.broadcast_fn = None;
            }
            Some(Expr::operator(lowered))
        } else {
            None
        };
    memo.insert(key, result.clone());
    result
}

/// A derived document, loaded and flattened by EarthSciAST.
#[derive(Debug, Clone)]
pub struct FlatView {
    /// The flattened document.
    pub flat: FlattenedSystem,
    /// The loaded document's `data_sources` (a flattened system carries
    /// none), which EarthSciASTDiff's evaluation document keeps for the
    /// data-fed parameters (spec/plan.md §6.2 item 5).
    pub data_sources: Option<indexmap::IndexMap<String, earthsci_ast::DataSource>>,
}

impl FlatView {
    /// Loads the document whose bytes are `text` and flattens it.
    pub fn new(text: &str) -> Result<FlatView, String> {
        let loaded =
            earthsci_ast::load_string(text).map_err(|e| format!("EarthSciAST load: {e}"))?;
        FlatView::of_loaded(loaded)
    }

    /// The document `doc`, loaded from its wire form in memory
    /// ([`derived::wire_form`]) and flattened. EarthSciAST's
    /// `load_document` runs the pipeline `load_string` runs on the
    /// document's bytes, without writing and parsing them. It takes the
    /// document, whose keys it sorts in place; EarthSciAST 0.10's
    /// `load_document` still copies it, having no public load that takes
    /// the document by value.
    pub fn of_document(doc: Value) -> Result<FlatView, String> {
        let loaded = earthsci_ast::load_document(&derived::wire_form(doc))
            .map_err(|e| format!("EarthSciAST load: {e}"))?;
        FlatView::of_loaded(loaded)
    }

    fn of_loaded(loaded: earthsci_ast::EsmFile) -> Result<FlatView, String> {
        let flat =
            earthsci_ast::flatten(&loaded).map_err(|e| format!("EarthSciAST flatten: {e}"))?;
        Ok(FlatView {
            flat,
            data_sources: loaded.data_sources,
        })
    }

    /// EarthSciASTDiff's view of the flattened system (`sysview_flat`),
    /// which checks each lifted state's shape. It is not free: build it
    /// once and pass it to [`bands`] and the passes that read it.
    pub fn sysview(&self) -> Result<SysView<'_>, BandError> {
        Ok(sysview(&self.flat)?.with_data_sources(self.data_sources.as_ref()))
    }
}

/// The state Jacobian's band list of the view `sv` (`jacobian_bands_view`,
/// `wrt = states`), in EarthSciASTDiff's order.
pub fn bands(sv: &SysView) -> Result<Vec<JacEntry>, BandError> {
    earthsci_astdiff::jacobian_bands_view(sv, Wrt::States, None)
}

/// The time-derivative band list of the view `sv` (`wrt = time`,
/// esm-jacobian-spec §4.2), in EarthSciASTDiff's order (spec/plan.md §6.7).
pub fn time_bands(sv: &SysView) -> Result<Vec<JacEntry>, BandError> {
    earthsci_astdiff::jacobian_bands_view(sv, Wrt::Time, None)
}

/// The state Jacobian's structure-only entries of the view `sv`
/// (`jacobian_structure_view`, `wrt = states`; esm-jacobian-spec §2.1).
pub fn structure(sv: &SysView) -> Result<Vec<StructureEntry>, BandError> {
    earthsci_astdiff::jacobian_structure_view(sv, Wrt::States, None)
}

/// A structure-only entry for the classifiers that take a `JacEntry`.
pub(crate) fn pattern_entry(en: StructureEntry) -> JacEntry {
    JacEntry {
        u: en.u,
        v: en.v,
        band: Band {
            rows: en.band.rows,
            ridx: en.band.ridx,
            cidx: en.band.cidx,
            contracted: en.band.contracted,
            guard: en.band.guard,
            join: en.band.join,
            coef: Expr::Integer(0),
        },
    }
}

/// Linearity from local derivatives, before composing recurrence transfers.
/// A path through a recurrence can depend on the state if any coefficient
/// on it (including the recurrence's own lag coefficient) does. This is
/// conservative across regions and cancellations.
pub(crate) fn pattern_linearity(
    sv: &SysView,
    held: &BTreeSet<String>,
    state_dependent: &BTreeSet<String>,
) -> Result<bool, BandError> {
    let ext = earthsci_astdiff::extended_bands(sv, Wrt::States, None, None)?;
    let mut recurrence_rows: HashMap<&str, Vec<&JacEntry>> = ext
        .recurrences
        .iter()
        .map(|r| (r.name.as_str(), Vec::new()))
        .collect();
    for en in &ext.rec_rows {
        recurrence_rows
            .get_mut(en.u.as_str())
            .expect("recurrence row")
            .push(en);
    }
    let linear = |en: &JacEntry| {
        // Composition can substitute index expressions into a coefficient
        // or fold a guard into it.
        let band = &en.band;
        std::iter::once(&band.coef)
            .chain(&band.cidx)
            .chain(&band.guard)
            .all(|expr| crate::structure::state_independent(expr, sv, state_dependent))
    };
    let value = recurrence_linearity(
        &recurrence_rows,
        held,
        &linear,
        #[cfg(test)]
        &mut LinearityWork::default(),
    );
    Ok(ext.rows.iter().all(|en| {
        let inner = match value.get(en.v.as_str()) {
            Some(&linearity) => linearity,
            None => (!held.contains(&en.v)).then_some(true),
        };
        inner.is_none_or(|inner| inner && linear(en))
    }))
}

#[cfg(test)]
#[derive(Default)]
struct LinearityWork {
    worklist_pops: usize,
    dependency_visits: usize,
}

/// Every recurrence column's linearity. `None` means the column has no path
/// to an unheld state. A recurrence's own bands on itself, and on the other
/// members of its recurrence group (esm-spec §4.3.1.2), describe the
/// transfer and matter only when a path reaches a state; the members of a
/// group read one another, so the value is the least fixpoint of the path
/// rule over the order `None < Some(true) < Some(false)`, in which the rule
/// is monotone: each column moves at most twice.
fn recurrence_linearity<'a>(
    recurrence_rows: &HashMap<&'a str, Vec<&'a JacEntry>>,
    held: &BTreeSet<String>,
    linear: &impl Fn(&JacEntry) -> bool,
    #[cfg(test)] work: &mut LinearityWork,
) -> HashMap<&'a str, Option<bool>> {
    let mut value: HashMap<&'a str, Option<bool>> =
        recurrence_rows.keys().map(|c| (*c, None)).collect();
    let mut readers: HashMap<&str, Vec<(&str, bool)>> = HashMap::new();
    let mut pending = Vec::new();
    let enqueue = |value: &mut HashMap<_, _>, pending: &mut Vec<_>, column, path_linear| {
        let current = value.get_mut(column).expect("recurrence column");
        if matches!((*current, path_linear), (None, _) | (Some(true), false)) {
            *current = Some(path_linear);
            pending.push((column, path_linear));
        }
    };
    for (&column, rows) in recurrence_rows {
        // A self band contributes to every path from this recurrence.
        let self_linear = rows.iter().filter(|en| en.v == column).all(|en| linear(en));
        for en in rows.iter().filter(|en| en.v != column) {
            let path_linear = self_linear && linear(en);
            if recurrence_rows.contains_key(en.v.as_str()) {
                readers
                    .entry(&en.v)
                    .or_default()
                    .push((column, path_linear));
            } else if !held.contains(&en.v) {
                enqueue(&mut value, &mut pending, column, path_linear);
            }
        }
    }

    // Propagate only increases, so each reverse edge is visited at most twice.
    while let Some((column, path_linear)) = pending.pop() {
        #[cfg(test)]
        {
            work.worklist_pops += 1;
        }
        // A nonlinear update supersedes any queued linear update for the same column.
        if value[column] != Some(path_linear) {
            continue;
        }
        if let Some(edges) = readers.get(column) {
            for &(reader, band_linear) in edges {
                #[cfg(test)]
                {
                    work.dependency_visits += 1;
                }
                enqueue(&mut value, &mut pending, reader, path_linear && band_linear);
            }
        }
    }
    value
}

fn row_idx(ridx: impl IntoIterator<Item = RIdx>) -> Vec<RowIdx> {
    ridx.into_iter()
        .map(|r| match r {
            RIdx::Name(n) => RowIdx::Name(n),
            RIdx::Fixed(i) => RowIdx::Fixed(i),
        })
        .collect()
}

/// The [`BandEntry`] of the band with row `u` and column `v` whose fields
/// are the rest: the one conversion that [`band_entry`] and
/// [`structure_entry`] share, so the two cannot drift apart.
fn entry(
    u: &str,
    v: &str,
    rows: &[(i64, i64)],
    ridx: &[RIdx],
    cidx: &[Expr],
    contracted: &[(String, i64, i64)],
) -> BandEntry {
    BandEntry {
        row: u.to_string(),
        col: v.to_string(),
        rows: rows.to_vec(),
        row_idx: row_idx(ridx.iter().cloned()),
        col_idx: cidx.to_vec(),
        contracted: contracted.to_vec(),
        argument: false,
    }
}

/// A band entry as the locality rules read it (§5.2.3).
pub fn band_entry(en: &JacEntry) -> BandEntry {
    let b = &en.band;
    entry(&en.u, &en.v, &b.rows, &b.ridx, &b.cidx, &b.contracted)
}

/// A structure-only entry as the locality rules read it (§5.2.3).
pub fn structure_entry(en: &StructureEntry) -> BandEntry {
    let b = &en.band;
    entry(&en.u, &en.v, &b.rows, &b.ridx, &b.cidx, &b.contracted)
}

/// Move a probe entry's buffers into the locality representation.
fn into_structure_entry(en: StructureEntry) -> BandEntry {
    let b = en.band;
    BandEntry {
        row: en.u,
        col: en.v,
        rows: b.rows,
        row_idx: row_idx(b.ridx),
        col_idx: b.cidx,
        contracted: b.contracted,
        argument: false,
    }
}

/// `read` of the view of the document `doc`, loaded and flattened. A
/// failure anywhere is a message for `band_model_failed`.
fn document_view<T>(
    doc: Value,
    read: impl FnOnce(&SysView) -> Result<T, BandError>,
) -> Result<T, String> {
    let view = FlatView::of_document(doc)?;
    let sv = view.sysview().map_err(astdiff_message)?;
    read(&sv).map_err(astdiff_message)
}

/// The band list of the document `doc` (§5.2.2, §5.4): loaded, flattened,
/// viewed and differentiated. A failure anywhere is a message for
/// `band_model_failed`.
pub fn document_bands(doc: Value) -> Result<Vec<JacEntry>, String> {
    document_view(doc, bands)
}

/// The structure-only entries of the document `doc` (§5.2.2): loaded,
/// flattened, viewed and read for its pattern. A failure anywhere is a
/// message for `band_model_failed`.
pub fn document_structure(doc: Value) -> Result<Vec<StructureEntry>, String> {
    document_view(doc, structure)
}

/// Which of EarthSciASTDiff's state Jacobians a search reads: the
/// structure-only entries pass 2 reads (§5.2.2), or the full band list
/// pass 4 reads (§5.4), which can fail where the structure-only entries
/// do not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// `jacobian_structure_view`: no derivative, no coefficient.
    Structure,
    /// `jacobian_bands_view`: every derivative, with its coefficient.
    Full,
}

/// The entries of the document `doc` in `mode`, as the locality rules
/// read them; a full band list's coefficients are dropped here. Keep
/// EarthSciASTDiff's column expressions since locality and group checks
/// inspect their form, and integer rewrites can change evaluated indices.
fn document_entries(doc: Value, mode: Mode) -> Result<Vec<BandEntry>, String> {
    match mode {
        Mode::Structure => Ok(document_structure(doc)?
            .into_iter()
            .map(into_structure_entry)
            .collect()),
        Mode::Full => Ok(document_bands(doc)?.iter().map(band_entry).collect()),
    }
}

/// An EarthSciASTDiff failure as a `band_model_failed` message.
pub fn astdiff_message(e: BandError) -> String {
    format!("EarthSciASTDiff: {}", e.0)
}

/// The most operator nodes, every occurrence counted, that a probe batch's
/// terms hold in all, unless the batch is a single term (§5.2.2). A term
/// with more (a large term) is therefore a batch by itself.
pub const LARGE_TERM_NODES: u64 = 10_000;

/// The number of operator nodes of `e`, every occurrence counted, in every
/// expression-bearing child, or `limit + 1` when it exceeds `limit`. A node
/// reached through several parents is counted once per path but walked
/// once, and the walk stops as soon as the count passes `limit`.
pub fn operator_nodes(e: &Expr, limit: u64) -> u64 {
    capped_nodes(e, &mut HashMap::new(), limit.saturating_add(1))
}

/// `min(operator nodes of e, cap)`, memoized by node in `memo`. Every value
/// in `memo` is capped at the same `cap`, so one memo can be shared across
/// many calls with that cap. A node's walk stops once its count reaches
/// `cap`; its memoized value is then `cap`, which is still exact.
fn capped_nodes(e: &Expr, memo: &mut HashMap<*const ExpressionNode, u64>, cap: u64) -> u64 {
    let Expr::Operator(node) = e else {
        return 0;
    };
    let key = std::sync::Arc::as_ptr(node);
    if let Some(&n) = memo.get(&key) {
        return n;
    }
    let mut c = 1u64.min(cap);
    if c < cap {
        node.any_child(&mut |x| {
            c = (c + capped_nodes(x, memo, cap)).min(cap);
            c >= cap
        });
    }
    memo.insert(key, c);
    c
}

/// §5.2.2's batches: consecutive runs of `terms`, in term order, whose
/// terms hold at most `large` operator nodes in all, unless the run is a
/// single term. A batch ends just before a term that would take its total
/// over `large`, so a large term (more than `large` operator nodes) is a
/// batch by itself.
pub fn probe_batches(terms: &[Term], large: u64) -> Vec<Range<usize>> {
    // One memo for every term: the interner shares subtrees between terms.
    let (cap, mut memo) = (large.saturating_add(1), HashMap::new());
    let mut out = Vec::new();
    // Each count is capped at `large + 1`, which decides `total + n > large`
    // as the uncapped count would.
    let (mut start, mut total) = (0, 0u64);
    for (k, t) in terms.iter().enumerate() {
        let n = capped_nodes(&t.expr, &mut memo, cap);
        if k > start && total.saturating_add(n) > large {
            out.push(start..k);
            (start, total) = (k, 0);
        }
        total = total.saturating_add(n);
    }
    if !terms.is_empty() {
        out.push(start..terms.len());
    }
    out
}

/// Term bands from EarthSciASTDiff (§5.2.2): each term's band list is that
/// of the right-hand-side document of a hypothetical operator holding only
/// that term. They are computed in batches ([`probe_batches`]), one probe
/// document per batch ([`derived::probe_document`]): one EarthSciAST load
/// and flatten and one call for EarthSciASTDiff's structure-only entries
/// (`jacobian_structure_view`, which take no derivative and carry no
/// coefficient), whose entries with row `probe_state(k)` are the batch's
/// term `k`'s, row renamed to its variable. Each batch's bands are kept as
/// [`BandEntry`] values, and its probe is dropped before the next batch is
/// built, so only one batch's probe is held at a time: of one large term,
/// or of terms with at most [`LARGE_TERM_NODES`] operator nodes in all. A
/// probe that succeeds gives the batch's bands. A failure on it names no
/// term, so the batch is then split in halves and each half probed in
/// turn, first half first, down to single terms, whose own documents'
/// structure is read: the first term whose own document fails, in term
/// order, is `band_model_failed`, with that document's message. The
/// batches are consecutive and taken in order, so that is the first such
/// term of the whole list. Within a failing batch of `n` terms, finding it
/// takes about `2 log₂ n` probe documents rather than one document per
/// term, on top of one probe per batch.
///
/// This search reads structure only. EarthSciASTDiff's structure-only mode
/// refuses what the full mode refuses (an operator with no derivative rule,
/// such as `erf`; esm-jacobian-spec §2.1), so such a term is found here. A
/// failure that only the full mode meets fails its operator's document in
/// pass 4, where `plan` finds it with [`first_failing_term`]: the same
/// search in [`Mode::Full`].
pub struct AstDiffBands;

/// A probe's band lists, or EarthSciAST's or EarthSciASTDiff's message.
type Probe = std::result::Result<Vec<Vec<BandEntry>>, String>;

impl AstDiffBands {
    /// The probe document's band lists in `mode`, or EarthSciAST's or
    /// EarthSciASTDiff's message when it fails on it. A band whose row is
    /// not a probe state is the planner's own error.
    fn probe(info: &ModelInfo, terms: &[Term], mode: Mode) -> Result<Probe, BandSourceError> {
        let entries = match document_entries(derived::probe_document(info, terms), mode) {
            Ok(e) => e,
            Err(message) => return Ok(Err(message)),
        };
        let index: HashMap<String, usize> = (0..terms.len())
            .map(|k| (derived::probe_state(k), k))
            .collect();
        let mut out = vec![Vec::new(); terms.len()];
        for mut b in entries {
            // Only the probe states have nonzero right-hand sides.
            let k = *index.get(&b.row).ok_or_else(|| {
                BandSourceError::Internal(format!(
                    "the probe document (spec/plan.md §5.2.2) gives a band with row {}, which is not a probe state",
                    b.row
                ))
            })?;
            b.row = terms[k].variable.clone();
            out[k].push(b);
        }
        Ok(Ok(out))
    }

    /// Term `t`'s band list in `mode` from its own right-hand-side
    /// document; a failure is `band_model_failed` for the term at position
    /// `i`. In [`Mode::Full`] only EarthSciASTDiff's failures are: an
    /// EarthSciAST load or flatten failure is not the term's derivative
    /// failing, and is [`BandSourceError::Internal`], which ends pass 4's
    /// search so that the operator is refused instead (§5.2.2).
    fn own(
        info: &ModelInfo,
        t: &Term,
        i: usize,
        mode: Mode,
    ) -> Result<Vec<BandEntry>, BandSourceError> {
        let doc = derived::rhs_document(info, "term", &[t]);
        let failed = |message| BandSourceError::Failed(BandFailure { term: i, message });
        match mode {
            Mode::Structure => document_entries(doc, mode).map_err(failed),
            Mode::Full => {
                let view = FlatView::of_document(doc).map_err(BandSourceError::Internal)?;
                let sv = view.sysview().map_err(|e| failed(astdiff_message(e)))?;
                let list = bands(&sv).map_err(|e| failed(astdiff_message(e)))?;
                Ok(list.iter().map(band_entry).collect())
            }
        }
    }

    /// The band lists of `terms` in `mode`, the terms from position
    /// `first` on, into `out`: one probe, or when it fails each half in
    /// turn, down to single terms' own documents.
    fn search(
        info: &ModelInfo,
        terms: &[Term],
        first: usize,
        mode: Mode,
        out: &mut Vec<Vec<BandEntry>>,
    ) -> Result<(), BandSourceError> {
        match terms {
            [] => return Ok(()),
            [t] => {
                out.push(Self::own(info, t, first, mode)?);
                return Ok(());
            }
            _ => {}
        }
        if let Ok(bands) = Self::probe(info, terms, mode)? {
            out.extend(bands);
            return Ok(());
        }
        let (a, b) = terms.split_at(terms.len() / 2);
        Self::search(info, a, first, mode, out)?;
        Self::search(info, b, first + a.len(), mode, out)
    }

    /// Every term's band list in `mode`, one batch after another
    /// ([`probe_batches`] with bound `large`).
    fn batched(
        info: &ModelInfo,
        terms: &[Term],
        large: u64,
        mode: Mode,
    ) -> Result<Vec<Vec<BandEntry>>, BandSourceError> {
        Self::in_ranges(info, terms, probe_batches(terms, large), mode)
    }

    /// Every term's band list in `mode`, one batch after another, the
    /// batches being `batches`: consecutive ranges covering `terms` in order.
    fn in_ranges(
        info: &ModelInfo,
        terms: &[Term],
        batches: Vec<Range<usize>>,
        mode: Mode,
    ) -> Result<Vec<Vec<BandEntry>>, BandSourceError> {
        let mut out = Vec::with_capacity(terms.len());
        for r in batches {
            let first = r.start;
            Self::search(info, &terms[r], first, mode, &mut out)?;
        }
        Ok(out)
    }
}

/// The first of `terms`, in their order, whose own right-hand-side
/// document fails in EarthSciASTDiff's full mode, with that document's
/// message, or `None` when none does or when the search meets a failure
/// that is not EarthSciASTDiff's, such as an EarthSciAST load or flatten
/// failure on a term's own document (§5.2.2, §4 "Order of refusals" item
/// 4). `plan` calls this on an operator's terms when the operator's own
/// document fails in pass 4, and on `None` refuses against the operator
/// with the operator's own message. It is [`AstDiffBands`]' halving search in
/// [`Mode::Full`], in the same batches, so it takes about `2 log₂ n` probe
/// documents rather than one full differentiation per term; each batch's
/// coefficients are dropped before the next batch is probed.
pub fn first_failing_term(info: &ModelInfo, terms: &[Term]) -> Option<BandFailure> {
    match AstDiffBands::batched(info, terms, LARGE_TERM_NODES, Mode::Full) {
        Err(BandSourceError::Failed(f)) => Some(f),
        Ok(_) | Err(BandSourceError::Internal(_)) => None,
    }
}

/// Test access to the parts of [`AstDiffBands`], not part of the planner's
/// interface.
#[doc(hidden)]
pub mod testing {
    use super::*;

    /// The probe document's structure-only band lists, or its failure's
    /// message.
    pub fn probe(info: &ModelInfo, terms: &[Term]) -> Result<Probe, BandSourceError> {
        AstDiffBands::probe(info, terms, Mode::Structure)
    }

    /// Every term's band list in `mode`, in batches whose terms hold at
    /// most `large` operator nodes in all, unless a batch is a single term;
    /// the first failure is the failing term's.
    pub fn in_batches(
        info: &ModelInfo,
        terms: &[Term],
        large: u64,
        mode: Mode,
    ) -> Result<Vec<Vec<BandEntry>>, BandSourceError> {
        AstDiffBands::batched(info, terms, large, mode)
    }

    /// Every term's band list in `mode`, in the given batches: consecutive
    /// ranges covering `terms` in order. The first failure is the failing
    /// term's.
    pub fn in_given_batches(
        info: &ModelInfo,
        terms: &[Term],
        batches: Vec<Range<usize>>,
        mode: Mode,
    ) -> Result<Vec<Vec<BandEntry>>, BandSourceError> {
        AstDiffBands::in_ranges(info, terms, batches, mode)
    }

    /// Each term's band list in `mode` from its own right-hand-side
    /// document, in term order; the first failure is the failing term's.
    pub fn each_term(
        info: &ModelInfo,
        terms: &[Term],
        mode: Mode,
    ) -> Result<Vec<Vec<BandEntry>>, BandSourceError> {
        terms
            .iter()
            .enumerate()
            .map(|(i, t)| AstDiffBands::own(info, t, i, mode))
            .collect()
    }
}

impl BandSource for AstDiffBands {
    fn term_bands(
        &self,
        info: &ModelInfo,
        terms: &[Term],
    ) -> Result<Option<Vec<Vec<BandEntry>>>, BandSourceError> {
        Self::batched(info, terms, LARGE_TERM_NODES, Mode::Structure).map(Some)
    }

    /// Every term's argument bands (§5.2.2, D105), structure-only, in term
    /// order: the bands of the term with respect to the variables it reads
    /// as operator-reference arguments ([`derived::argument_variables`]),
    /// from argument probe documents ([`derived::argument_probe_document`])
    /// over the terms that have such variables, batched as the probes are.
    /// A batch whose argument probe fails is split in halves, down to single
    /// terms. A failing single-term argument probe is retried with the model's
    /// states, and a failure there is `band_model_failed` for that term. Then
    /// the bands with respect to the parameters behind its observed
    /// arguments ([`derived::behind_variables`], D227), from behind probes:
    /// the same argument probe documents with those parameters as the
    /// states, so the observed arguments keep their definitions. Behind
    /// probes use the same batches, search and retry. If the retry fails,
    /// each behind parameter is treated as read over its entire shape.
    /// A successful retry also treats reads in joined filters conservatively.
    fn argument_bands(
        &self,
        info: &ModelInfo,
        axes: &crate::axes::Axes,
        terms: &[Term],
    ) -> Result<Vec<Vec<BandEntry>>, BandSourceError> {
        let args: Vec<BTreeSet<String>> = terms
            .iter()
            .map(|t| derived::argument_variables(info, axes, t))
            .collect();
        let idx: Vec<usize> = (0..terms.len()).filter(|&k| !args[k].is_empty()).collect();
        let sub: Vec<Term> = idx.iter().map(|&k| terms[k].clone()).collect();
        let mut out = vec![Vec::new(); terms.len()];
        for r in probe_batches(&sub, LARGE_TERM_NODES) {
            argument_search(info, terms, &args, &idx[r], &mut out, false)?;
        }
        // The behind probes (D227): the observed arguments keep their
        // definitions, and the parameters behind them are states, so what
        // those definitions read at other cells is counted.
        let behind: Vec<BTreeSet<String>> = args
            .iter()
            .map(|a| derived::behind_variables(info, axes, a))
            .collect();
        let idx: Vec<usize> = (0..terms.len())
            .filter(|&k| !behind[k].is_empty())
            .collect();
        let sub: Vec<Term> = idx.iter().map(|&k| terms[k].clone()).collect();
        for r in probe_batches(&sub, LARGE_TERM_NODES) {
            argument_search(info, terms, &behind, &idx[r], &mut out, true)?;
        }
        Ok(out)
    }
}

/// The argument bands of the terms at positions `ks` into `out`: one
/// argument probe, or when it fails each half in turn, down to single
/// terms. A failing single-term probe is retried with the model's states.
/// If a behind probe still fails, it gets a conservative reach.
fn argument_search(
    info: &ModelInfo,
    terms: &[Term],
    args: &[BTreeSet<String>],
    ks: &[usize],
    out: &mut [Vec<BandEntry>],
    behind_probe: bool,
) -> Result<(), BandSourceError> {
    if ks.is_empty() {
        return Ok(());
    }
    let all: BTreeSet<String> = ks.iter().flat_map(|&k| args[k].iter().cloned()).collect();
    let ts: Vec<&Term> = ks.iter().map(|&k| &terms[k]).collect();
    let doc = derived::argument_probe_document(info, &ts, &all);
    let mut entries = document_entries(doc, Mode::Structure);
    if entries.is_err() && ks.len() == 1 {
        // EarthSciASTDiff can infer an undeclared observed extent only
        // while that observed depends on a differentiation target.
        let doc = derived::argument_probe_document_with_states(info, &ts, &all);
        entries = document_entries(doc, Mode::Structure);
        if behind_probe && entries.is_ok() {
            // Joined faq bands count read sites in the body, so even a
            // successful retry can miss reads in the filter.
            let (k, t) = (ks[0], ts[0]);
            let live = derived::live_observeds(info, &t.names);
            let mut reads = BTreeSet::new();
            for expr in std::iter::once(&t.expr)
                .chain(live.iter().filter_map(|n| info.observed_defs.get(n)))
            {
                joined_filter_reads(info, expr, &mut reads);
            }
            out[k].extend(
                all.intersection(&reads)
                    .map(|col| full_argument_band(info, &t.variable, col)),
            );
        }
    }
    match entries {
        Ok(entries) => {
            let index: HashMap<String, usize> = ks
                .iter()
                .enumerate()
                .map(|(j, &k)| (derived::probe_state(j), k))
                .collect();
            for mut b in entries {
                let k = *index.get(&b.row).ok_or_else(|| {
                    BandSourceError::Internal(format!(
                        "an argument probe document (spec/plan.md §5.2.2) gives a band with row {}, which is not a probe state",
                        b.row
                    ))
                })?;
                if !args[k].contains(&b.col) {
                    continue;
                }
                b.row = terms[k].variable.clone();
                b.argument = true;
                out[k].push(b);
            }
            Ok(())
        }
        Err(_) if ks.len() == 1 && behind_probe => {
            let k = ks[0];
            let row = &terms[k].variable;
            out[k].extend(args[k].iter().map(|col| full_argument_band(info, row, col)));
            Ok(())
        }
        Err(message) if ks.len() == 1 => Err(BandSourceError::Failed(BandFailure {
            term: ks[0],
            message: format!("the argument bands: {message}"),
        })),
        Err(_) => {
            let (a, b) = ks.split_at(ks.len() / 2);
            argument_search(info, terms, args, a, out, behind_probe)?;
            argument_search(info, terms, args, b, out, behind_probe)
        }
    }
}

fn joined_filter_reads(info: &ModelInfo, expr: &Expr, reads: &mut BTreeSet<String>) {
    if let Expr::Operator(node) = expr {
        if let (Some(_), Some(filter)) = (&node.join, &node.filter) {
            reads.extend(info.close_over_observeds(&info.names_in(filter)));
        }
        node.for_each_child(&mut |child| joined_filter_reads(info, child, reads));
    }
}

/// The locality fallback for a read-only parameter whose reads may be
/// missing from the behind probe: every row may read every element. Argument
/// bands ignore dimensions on other axes and do not enter the Jacobian.
fn full_argument_band(info: &ModelInfo, row: &str, col: &str) -> BandEntry {
    let row_shape = &info.shapes[row];
    let contracted: Vec<_> = info.array_shapes[col]
        .iter()
        .enumerate()
        .map(|(d, axis)| (format!("_c{}", d + 1), 1, info.index_sets[axis]))
        .collect();
    BandEntry {
        row: row.into(),
        col: col.into(),
        rows: row_shape
            .iter()
            .map(|axis| (1, info.index_sets[axis]))
            .collect(),
        row_idx: (1..=row_shape.len())
            .map(|d| RowIdx::Name(format!("_r{d}")))
            .collect(),
        col_idx: contracted
            .iter()
            .map(|(name, _, _)| Expr::Variable(name.clone()))
            .collect(),
        contracted,
        argument: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A band of row `u` on column `v` whose coefficient is the variable
    /// `coef` (the tests read linearity off that name).
    fn entry(u: &str, v: &str, coef: &str) -> JacEntry {
        JacEntry {
            u: u.into(),
            v: v.into(),
            band: Band {
                rows: vec![(1, 4)],
                ridx: vec![RIdx::Name("k".into())],
                cidx: vec![Expr::Variable("k".into())],
                contracted: Vec::new(),
                guard: None,
                join: None,
                coef: Expr::Variable(coef.into()),
            },
        }
    }

    fn values(rows: &[JacEntry], held: &[&str]) -> Vec<(String, Option<bool>)> {
        let mut recurrence_rows: HashMap<&str, Vec<&JacEntry>> = HashMap::new();
        for en in rows {
            recurrence_rows.entry(en.u.as_str()).or_default().push(en);
        }
        let held: BTreeSet<String> = held.iter().map(|s| s.to_string()).collect();
        let linear = |en: &JacEntry| !matches!(&en.band.coef, Expr::Variable(c) if c == "nl");
        let mut out: Vec<(String, Option<bool>)> = recurrence_linearity(
            &recurrence_rows,
            &held,
            &linear,
            &mut LinearityWork::default(),
        )
        .into_iter()
        .map(|(c, v)| (c.to_string(), v))
        .collect();
        out.sort();
        out
    }

    /// The members of an esm-spec §4.3.1.2 recurrence group read one
    /// another: the path rule is a fixpoint, not a recursion (which never
    /// returned on such a cycle), and every member carries every path and
    /// every transfer band of the group.
    #[test]
    fn a_recurrence_group_is_a_fixpoint() {
        let group = |a_on_b: &str, b_self: &str| {
            vec![
                entry("A", "B", a_on_b),
                entry("A", "x", "c"),
                entry("B", "A", "c"),
                entry("B", "B", b_self),
            ]
        };
        let both = |v| vec![("A".to_string(), v), ("B".to_string(), v)];
        assert_eq!(values(&group("c", "c"), &[]), both(Some(true)));
        // B's own transfer band depends on the state: so does every path
        // through the group, A's included
        assert_eq!(values(&group("c", "nl"), &[]), both(Some(false)));
        // A's band on B alone makes both members nonlinear.
        assert_eq!(values(&group("nl", "c"), &[]), both(Some(false)));
        // no path reaches an unheld state: the transfer bands do not matter
        assert_eq!(values(&group("c", "nl"), &["x"]), both(None));
        assert_eq!(values(&group("nl", "c"), &["x"]), both(None));
        // a single recurrence keeps its old value
        let single = vec![entry("V", "x", "c"), entry("V", "V", "nl")];
        assert_eq!(values(&single, &[]), vec![("V".to_string(), Some(false))]);
    }

    #[test]
    fn parallel_bands_enqueue_only_on_a_linearity_increase() {
        let bands = |reader, source| -> Vec<_> {
            (1..=128)
                .map(|index| {
                    let mut en = entry(reader, source, "c");
                    en.band.cidx = vec![Expr::Integer(index)];
                    en
                })
                .collect()
        };
        let direct = bands("A", "x");
        let reverse = bands("B", "A");
        let recurrence_rows = HashMap::from([
            ("A", direct.iter().collect()),
            ("B", reverse.iter().collect()),
        ]);

        let mut work = LinearityWork::default();
        let value = recurrence_linearity(&recurrence_rows, &BTreeSet::new(), &|_| true, &mut work);
        assert_eq!(value, HashMap::from([("A", Some(true)), ("B", Some(true))]));
        assert_eq!(work.worklist_pops, recurrence_rows.len());
    }

    #[test]
    fn nonlinear_update_supersedes_queued_linear_update() {
        // Both of A's direct state bands are processed before propagation starts.
        let direct = [entry("A", "x", "c"), entry("A", "x", "nl")];
        let reverse = entry("B", "A", "c");
        let recurrence_rows =
            HashMap::from([("A", direct.iter().collect()), ("B", vec![&reverse])]);
        let linear = |en: &JacEntry| !matches!(&en.band.coef, Expr::Variable(c) if c == "nl");

        let mut work = LinearityWork::default();
        let value = recurrence_linearity(&recurrence_rows, &BTreeSet::new(), &linear, &mut work);
        assert_eq!(
            value,
            HashMap::from([("A", Some(false)), ("B", Some(false))])
        );
        assert_eq!(work.dependency_visits, 1);
    }

    #[test]
    fn linearity_propagates_through_a_long_recurrence_chain() {
        let columns: Vec<_> = (0..4096).map(|i| format!("R{i}")).collect();
        let mut recurrence_rows: HashMap<_, Vec<_>> = columns
            .iter()
            .map(|column| (column.as_str(), Vec::new()))
            .collect();
        // Put every reader before its dependency in the map's iteration order.
        let order: Vec<_> = recurrence_rows.keys().copied().collect();
        let rows: Vec<_> = order
            .iter()
            .copied()
            .zip(order.iter().copied().skip(1).chain(["x"]))
            .map(|(reader, source)| entry(reader, source, "c"))
            .collect();
        for (column, row) in order.into_iter().zip(&rows) {
            recurrence_rows.get_mut(column).unwrap().push(row);
        }

        let mut work = LinearityWork::default();
        let value = recurrence_linearity(&recurrence_rows, &BTreeSet::new(), &|_| true, &mut work);
        assert_eq!(value.len(), columns.len());
        assert!(value.values().all(|&linearity| linearity == Some(true)));
        let edges = rows.len() - 1;
        let visits = work.dependency_visits;
        assert!(
            (edges..=2 * edges).contains(&visits),
            "visited {visits} dependencies across {edges} recurrence bands"
        );
    }
}
