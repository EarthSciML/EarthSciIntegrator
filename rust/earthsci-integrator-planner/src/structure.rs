//! Pass 4, structure (spec/plan.md §5.4): an operator's band list from
//! EarthSciASTDiff and what the plan records about it.

use crate::axes::{Axes, Role};
use crate::error::{PlanError, Result};
use crate::locality::{band_reach, BandEntry, Class};
use crate::model::ModelInfo;
use crate::numeric::{band_has_references, cells, walk_band_points};
use crate::operators::Operator;
use crate::terms::Term;
use earthsci_ast::operator_refs::OperatorRegistry;
use earthsci_ast::Expr;
use earthsci_astdiff::{Ctx, JacEntry, SysView};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// `structure.block` (§5.4): EarthSciASTDiff's factorization plan
/// (`plan_factorization`), as `serialize_plan` writes it without its `type`
/// key and with `block_vars` written as `vars`.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    /// The block variables, in Markowitz order (`block_vars`).
    pub vars: Vec<String>,
    /// The block as the plan writes it: `vars`, `ordering`, `pattern` and
    /// `lu_pattern` (1-based pairs, sorted).
    pub json: Value,
}

/// `structure.block` from a `serialize_plan` object: `type` dropped,
/// `block_vars` renamed `vars`. `None` when it is not a block LU.
fn block_of(mut plan: Value) -> Option<Block> {
    let m = plan.as_object_mut()?;
    let ty = m.remove("type")?;
    if ty != "block_diagonal_lu" && ty != "cell_block_lu" {
        return None;
    }
    let vars = m.remove("block_vars")?;
    let names = vars
        .as_array()?
        .iter()
        .map(|v| v.as_str().map(str::to_string))
        .collect::<Option<Vec<_>>>()?;
    m.insert("vars".into(), vars);
    Some(Block {
        vars: names,
        json: plan,
    })
}

/// A column operator's `structure.column` (§5.4): its axis, `kl`, `ku`,
/// the vertical axis's face sets (D153) and the other axes (D191).
pub type ColumnEntry = (String, i64, i64, Vec<String>, Vec<String>);

/// An operator's `structure` (§5.4).
#[derive(Debug, Clone)]
pub struct Structure {
    /// EarthSciASTDiff's `detect_structure`.
    pub class: String,
    pub linear_in_u: bool,
    pub depends_on_t: bool,
    /// The band list, in EarthSciASTDiff's order. Full Jacobians map band
    /// `k` (1-based) to field `J_k`. Operators without a Jacobian document
    /// carry placeholder coefficients for structural use.
    pub bands: Vec<JacEntry>,
    /// Executable subset for a split solve, in the full list's order.
    pub split_bands: Option<Vec<JacEntry>>,
    /// Operators whose coupling is pointwise (D224) and whose class is
    /// `block_diagonal` or `cell_block`.
    pub block: Option<Block>,
    /// Column operators: the vertical axis, `kl`, `ku`, and the face sets
    /// of the vertical axis (`axes.faces`, in code-point order; D153).
    pub column: Option<ColumnEntry>,
    /// Stencil operators: the footprint, sorted.
    pub footprint: Option<Vec<Vec<i64>>>,
    /// The time band list (spec/plan.md §6.7), for an operator with a
    /// time-derivative document; band `k` is that document's `J_k`.
    pub time_bands: Option<Vec<JacEntry>>,
    /// The operator registry of the document the bands came from (the
    /// right-hand-side or residual document, flattened): an operator
    /// reference in a band's column index resolves against it. Not written.
    pub operators: OperatorRegistry,
}

/// One band as `serialize_band` writes it, without `coef` (§5.4).
pub fn band_json(en: &JacEntry) -> Value {
    earthsci_astdiff::serialize_structure_band(&en.clone().into())
}

/// Whether any of `names` is `t`.
fn reads_t(names: impl IntoIterator<Item = String>) -> bool {
    names.into_iter().any(|n| n == "t")
}

/// Pass 4 for one operator: `sv` is EarthSciASTDiff's view of its
/// flattened right-hand-side document and `bands` its band list.
/// `term_bands` is every term's structure-only band list from pass 2
/// (§5.2.2), indexed as `terms`: the column bandwidth and the stencil
/// footprint read the operator's terms' lists, the pattern its locality and
/// radius read, so they agree with the radius even when a coupling cancels
/// in the full mode (§5.4). `state_dependent` is
/// [`ModelInfo::state_dependent`], computed once per model. For a
/// `frozen_only` operator (D151), the planner reads `class` without the
/// cell axes. A pointwise `block_diagonal` operator still has a `block`
/// (§5.4, D195).
#[allow(clippy::too_many_arguments)]
pub fn structure(
    info: &ModelInfo,
    axes: &Axes,
    op: &Operator,
    terms: &[Term],
    term_bands: &[Vec<BandEntry>],
    sv: &SysView,
    bands: Vec<JacEntry>,
    operators: OperatorRegistry,
    state_dependent: &BTreeSet<String>,
    frozen_only: bool,
) -> Result<Structure> {
    let mut names = BTreeSet::new();
    let mut in_terms = false;
    for &i in &op.terms {
        names.extend(terms[i].names.iter().cloned());
        in_terms |= reads_t(earthsci_ast::free_variables(&terms[i].expr));
    }
    // The operator's terms' structure-only bands, not `bands` (§5.4).
    let pattern: Vec<&BandEntry> = op.terms.iter().flat_map(|&i| &term_bands[i]).collect();
    structure_from(
        info,
        axes,
        op.locality.class,
        coupling(&pattern, info, axes),
        &names,
        in_terms,
        &pattern,
        sv,
        bands,
        operators,
        state_dependent,
        &op.writes,
        frozen_only,
        false,
    )
}

/// An algebraic operator's structure (§6.4): from its residual document's
/// bands, which are also its pattern; it depends on `t` when a residual or
/// an observed it keeps reads `t`.
#[allow(clippy::too_many_arguments)]
pub fn algebraic_structure(
    info: &ModelInfo,
    axes: &Axes,
    op: &Operator,
    sv: &SysView,
    bands: Vec<JacEntry>,
    operators: OperatorRegistry,
    state_dependent: &BTreeSet<String>,
) -> Result<Structure> {
    algebraic_structure_with_refinement(info, axes, op, sv, bands, operators, state_dependent, true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn algebraic_structure_with_refinement(
    info: &ModelInfo,
    axes: &Axes,
    op: &Operator,
    sv: &SysView,
    bands: Vec<JacEntry>,
    operators: OperatorRegistry,
    state_dependent: &BTreeSet<String>,
    refine_blocks: bool,
) -> Result<Structure> {
    let mut names = BTreeSet::new();
    let mut reads = false;
    for r in &op.residuals {
        names.extend(r.refs.iter().cloned());
        let mut found = false;
        crate::model::collect_strings(&r.lhs, &mut |s| found |= s == "t");
        crate::model::collect_strings(&r.rhs, &mut |s| found |= s == "t");
        reads |= found;
    }
    let pattern: Vec<BandEntry> = bands.iter().map(crate::astdiff::band_entry).collect();
    let pattern: Vec<&BandEntry> = pattern.iter().collect();
    // A residual document has no argument bands: its coupling is its
    // locality.
    structure_from(
        info,
        axes,
        op.locality.class,
        op.locality.class,
        &names,
        reads,
        &pattern,
        sv,
        bands,
        operators,
        state_dependent,
        &op.writes,
        false,
        refine_blocks,
    )
}

/// An operator's **coupling** (§5.4, D224): the class §5.2.4 gives its
/// terms' structure-only band lists without their argument bands, so only
/// the states its right-hand side reads, and at which cells, count. What
/// an operator reference reads in a parameter or observed array, a stencil
/// on values that are fixed during the solve, couples no two cells of its
/// Jacobian, so it widens the operator's locality but not its coupling,
/// which is never wider. `structure.block` reads the coupling.
pub fn coupling(pattern: &[&BandEntry], info: &ModelInfo, axes: &Axes) -> Class {
    let states: Vec<BandEntry> = pattern
        .iter()
        .filter(|b| !b.argument)
        .map(|b| (*b).clone())
        .collect();
    crate::locality::classify(&states, &info.array_shapes, &info.index_sets, axes).class
}

/// The observed a named intermediate of EarthSciASTDiff stands for
/// (`<scope>._du_<observed>_<k>`, likewise `_dp_` and `_df_`;
/// esm-jacobian-spec §4.6), else `n` itself.
pub(crate) fn intermediate_observed(n: &str) -> String {
    let (scope, base) = match n.rfind('.') {
        None => ("", n),
        Some(i) => (&n[..=i], &n[i + 1..]),
    };
    let Some(rest) = ["_du_", "_dp_", "_df_"]
        .iter()
        .find_map(|p| base.strip_prefix(p))
    else {
        return n.to_string();
    };
    let rest = rest.trim_end_matches('_');
    match rest.rsplit_once('_') {
        Some((mid, k))
            if !mid.is_empty() && !k.is_empty() && k.bytes().all(|c| c.is_ascii_digit()) =>
        {
            format!("{scope}{mid}")
        }
        _ => n.to_string(),
    }
}

/// Whether an expression reads no state or state-dependent observed.
/// A named intermediate counts as its observed, but a variable declared in
/// the differentiated system keeps its own name.
pub(crate) fn state_independent(
    expr: &Expr,
    sv: &SysView,
    state_dependent: &BTreeSet<String>,
) -> bool {
    earthsci_ast::free_variables(expr).iter().all(|n| {
        if sv.variables.contains_key(n) {
            !state_dependent.contains(n)
        } else {
            !state_dependent.contains(&intermediate_observed(n))
        }
    })
}

struct CellVariable {
    extents: Vec<i64>,
    cell_dims: Vec<usize>,
    inner_dims: Vec<usize>,
    offset: usize,
}

impl CellVariable {
    fn local_element(&self, point: &[i64]) -> usize {
        let mut index = self.offset;
        let mut stride = 1;
        for &dim in &self.inner_dims {
            index += (point[dim] - 1) as usize * stride;
            stride *= self.extents[dim] as usize;
        }
        index
    }
}

type CellPattern = BTreeSet<(usize, usize)>;

struct CellBlocks {
    axes: Vec<String>,
    vars: BTreeMap<String, CellVariable>,
    size: usize,
    pattern: CellPattern,
}

/// Check the guarded band points against the cell axes. A crossing can
/// reject the layout without allocating a dense matrix. For pointwise
/// operators, keep the distinct in-cell couplings for the factorization.
fn cell_blocks(
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    axes: Vec<String>,
    operators: &OperatorRegistry,
    collect_pattern: bool,
) -> Result<Option<CellBlocks>> {
    let names: BTreeSet<_> = entries.iter().flat_map(|en| [&en.u, &en.v]).collect();
    let mut vars = BTreeMap::new();
    let mut size = 0;
    for name in names {
        let Some(shape) = sv.variables.get(name).and_then(|v| v.shape.as_ref()) else {
            return Ok(None);
        };
        let mut cell_dims = Vec::with_capacity(axes.len());
        for axis in &axes {
            let mut dims = shape.iter().enumerate().filter(|(_, d)| *d == axis);
            match (dims.next(), dims.next()) {
                (Some((dim, _)), None) => cell_dims.push(dim),
                _ => return Ok(None),
            }
        }
        let inner_dims: Vec<_> = (0..shape.len())
            .filter(|d| !cell_dims.contains(d))
            .collect();
        let extents: Vec<_> = shape
            .iter()
            .map(|d| {
                ctx.index_sets.get(d).copied().ok_or_else(|| {
                    PlanError::Internal(format!("cell_blocks: unknown index set `{d}`"))
                })
            })
            .collect::<Result<_>>()?;
        let count = inner_dims
            .iter()
            .map(|&d| extents[d] as usize)
            .product::<usize>();
        vars.insert(
            name.clone(),
            CellVariable {
                extents,
                cell_dims,
                inner_dims,
                offset: size,
            },
        );
        size += count;
    }
    let mut pattern = CellPattern::new();
    for en in entries {
        let (row, col) = (&vars[&en.u], &vars[&en.v]);
        let mut visit = |r: &[i64], c: &[i64]| {
            if c.len() != col.extents.len() {
                return false;
            }
            if c.iter().zip(&col.extents).any(|(&i, &n)| i < 1 || i > n) {
                return true;
            }
            if row
                .cell_dims
                .iter()
                .zip(&col.cell_dims)
                .any(|(&i, &j)| r[i] != c[j])
            {
                return false;
            }
            if collect_pattern {
                let (i, j) = (row.local_element(r), col.local_element(c));
                if i != j {
                    pattern.insert((i, j));
                }
            }
            true
        };
        let same_cell = if band_has_references(en) {
            walk_band_points(en, operators, true, |r, _, c| visit(r, c))
                .map_err(|e| PlanError::Internal(format!("cell_blocks: {e}")))?
        } else {
            earthsci_astdiff::points::all_points(&en.band, &mut |r, _, _, c| Ok(visit(r, c)))
                .map_err(|e| PlanError::Internal(format!("cell_blocks: {}", e.0)))?
        };
        if !same_cell {
            return Ok(None);
        }
    }
    Ok(Some(CellBlocks {
        axes,
        vars,
        size,
        pattern,
    }))
}

/// The blocks of a solved operator as small as its coupling (§5.4, D256):
/// the cell axes of `blocks` extended, in code-point order, by each further
/// index set that every variable of the band list carries at one dimension
/// and along which no band couples two elements, so that each block holds
/// the elements of one index along it. The Jacobian pattern within a cell
/// is then the same for every cell and falls into one connected part per
/// index of the set, which a solve's linear solves and its convergence
/// test take as blocks of their own.
fn block_axes(
    mut blocks: CellBlocks,
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    operators: &OperatorRegistry,
) -> Result<CellBlocks> {
    let mut candidates: Option<BTreeSet<&String>> = None;
    for name in entries.iter().flat_map(|en| [&en.u, &en.v]) {
        let Some(shape) = sv.variables.get(name).and_then(|v| v.shape.as_ref()) else {
            return Ok(blocks);
        };
        let once: BTreeSet<&String> = shape
            .iter()
            .filter(|d| shape.iter().filter(|x| x == d).count() == 1)
            .collect();
        candidates = Some(match candidates {
            None => once,
            Some(c) => c.intersection(&once).copied().collect(),
        });
    }
    for set in candidates.into_iter().flatten() {
        if blocks.axes.contains(set) {
            continue;
        }
        let mut axes = blocks.axes.clone();
        axes.push(set.clone());
        if let Some(b) = cell_blocks(entries, sv, ctx, axes, operators, true)? {
            blocks = b;
        }
    }
    Ok(blocks)
}

/// Match EarthSciASTDiff's Markowitz order, breaking ties by natural index.
/// Only the remaining neighbors of the pivot can change degree or add fill.
fn sparse_markowitz(size: usize, pattern: &CellPattern) -> (Vec<usize>, CellPattern) {
    let mut rows = vec![BTreeSet::new(); size];
    let mut columns = vec![BTreeSet::new(); size];
    for &(i, j) in pattern {
        rows[i].insert(j);
        columns[j].insert(i);
    }
    let cost = |r: &BTreeSet<usize>, c: &BTreeSet<usize>| r.len() as u128 * c.len() as u128;
    let mut candidates: BTreeSet<_> = (0..size)
        .map(|i| (cost(&rows[i], &columns[i]), i))
        .collect();
    let mut ordering = Vec::with_capacity(size);
    let mut fill = CellPattern::new();
    while let Some((_, pivot)) = candidates.pop_first() {
        ordering.push(pivot);
        let right = std::mem::take(&mut rows[pivot]);
        let below = std::mem::take(&mut columns[pivot]);
        for &i in right.union(&below) {
            candidates.remove(&(cost(&rows[i], &columns[i]), i));
        }
        for &j in &right {
            columns[j].remove(&pivot);
        }
        for &i in &below {
            rows[i].remove(&pivot);
            for &j in &right {
                if i != j && rows[i].insert(j) {
                    columns[j].insert(i);
                    fill.insert((i, j));
                }
            }
        }
        for &i in right.union(&below) {
            candidates.insert((cost(&rows[i], &columns[i]), i));
        }
    }
    (ordering, fill)
}

impl CellBlocks {
    fn into_block(self) -> Block {
        let (ordering, fill) = sparse_markowitz(self.size, &self.pattern);
        let mut position = vec![0; self.size];
        for (i, &natural) in ordering.iter().enumerate() {
            position[natural] = i + 1;
        }
        let mut pattern: Vec<_> = self
            .pattern
            .iter()
            .map(|&(i, j)| [position[i], position[j]])
            .collect();
        // W = I − γJ always has the diagonal.
        pattern.extend((1..=self.size).map(|i| [i, i]));
        pattern.sort_unstable();
        let mut lu_pattern = pattern.clone();
        lu_pattern.extend(fill.into_iter().map(|(i, j)| [position[i], position[j]]));
        lu_pattern.sort_unstable();
        let vars: Vec<_> = self.vars.keys().cloned().collect();
        let mut elements = Vec::with_capacity(self.size);
        for (name, variable) in self.vars {
            let ranges: Vec<_> = variable
                .inner_dims
                .iter()
                .map(|&d| (1, variable.extents[d]))
                .collect();
            elements.extend(
                cells(&ranges)
                    .into_iter()
                    .map(|indices| json!([name, indices])),
            );
        }
        let json = json!({
            "vars": vars,
            "cell_axes": self.axes,
            "elements": ordering.iter().map(|&i| &elements[i]).collect::<Vec<_>>(),
            "ordering": ordering.iter().map(|&i| i + 1).collect::<Vec<_>>(),
            "pattern": pattern,
            "lu_pattern": lu_pattern,
        });
        Block { vars, json }
    }
}

#[allow(clippy::too_many_arguments)]
fn structure_from(
    info: &ModelInfo,
    axes: &Axes,
    locality: Class,
    coupling: Class,
    names: &BTreeSet<String>,
    in_terms: bool,
    pattern: &[&BandEntry],
    sv: &SysView,
    bands: Vec<JacEntry>,
    operators: OperatorRegistry,
    state_dependent: &BTreeSet<String>,
    writes: &[String],
    frozen_only: bool,
    refine_blocks: bool,
) -> Result<Structure> {
    let ctx = earthsci_astdiff::ctx_of(sv)
        .map_err(|e| PlanError::Internal(format!("ctx_of: {}", e.0)))?;
    // The class and factorization use the same cell layout (§5.4).
    let base = earthsci_astdiff::detect_structure(&bands, &ctx);
    // D195: an operator run only frozen has no Jacobian to factor.
    let custom_blocks = if !frozen_only && !matches!(base, "empty" | "block_diagonal") {
        // The horizontal axes define the cell. A vertical axis that no band
        // endpoint uses (including through a face set) adds no cell dimension.
        let mut cell_axes = axes.horizontal.clone();
        if let Some(vertical) = &axes.vertical {
            let uses_vertical = |name: &str| {
                sv.variables
                    .get(name)
                    .and_then(|v| v.shape.as_ref())
                    .is_some_and(|shape| {
                        shape.iter().any(|d| axes.cell_axis(d) == vertical.as_str())
                    })
            };
            if bands
                .iter()
                .any(|en| uses_vertical(&en.u) || uses_vertical(&en.v))
            {
                cell_axes.push(vertical.clone());
            }
        }
        if cell_axes.is_empty() {
            None
        } else {
            let pointwise = coupling == Class::Pointwise;
            let blocks = cell_blocks(&bands, sv, &ctx, cell_axes, &operators, pointwise)?;
            match blocks {
                Some(b) if refine_blocks && pointwise => {
                    Some(block_axes(b, &bands, sv, &ctx, &operators)?)
                }
                b => b,
            }
        }
    } else {
        None
    };
    // `detect_structure_with` with no column axis: the base class, or
    // `cell_block` when the cells hold every coupling.
    let class = if custom_blocks.is_some() {
        "cell_block"
    } else {
        base
    };
    let class = class.to_string();
    let linear_in_u = bands
        .iter()
        .all(|en| state_independent(&en.band.coef, sv, state_dependent));

    // depends_on_t: `t` in a state equation of the document (the operator's
    // terms) or in the definition of an observed it keeps.
    let live = crate::derived::live_observeds(info, names);
    let depends_on_t = in_terms
        || live.iter().any(|o| {
            info.observed_defs
                .get(o)
                .is_some_and(|d| reads_t(earthsci_ast::free_variables(d)))
        });

    // A block wherever the coupling is pointwise, whatever the locality: a
    // parameter stencil leaves the Jacobian cell-diagonal (D224).
    let block = match (coupling, custom_blocks) {
        (Class::Pointwise, Some(blocks)) => Some(blocks.into_block()),
        (Class::Pointwise, None) if class == "block_diagonal" => {
            let plan = earthsci_astdiff::plan_factorization(&bands, sv, &ctx, Some(&class))
                .map_err(|e| PlanError::Internal(format!("plan_factorization: {}", e.0)))?
                .ok_or_else(|| {
                    PlanError::Internal("plan_factorization gave no block_diagonal plan".into())
                })?;
            let plan = earthsci_astdiff::serialize_plan(&plan);
            Some(block_of(plan.clone()).ok_or_else(|| {
                PlanError::Internal(format!("serialize_plan gave no block LU: {plan}"))
            })?)
        }
        _ => None,
    };

    let reaches: Vec<_> = pattern
        .iter()
        .map(|b| band_reach(b, &info.array_shapes, &info.index_sets, axes))
        .collect();

    let column = match (&locality, &axes.vertical) {
        (Class::Column, Some(v)) => {
            let nv = info.index_sets[v];
            let (mut kl, mut ku) = (0i64, 0i64);
            // Only bands into the operator's own states set the bandwidth:
            // a state it only reads is held during its step (D143).
            for (r, _) in reaches
                .iter()
                .zip(pattern)
                .filter(|(_, b)| writes.contains(&b.col))
            {
                if r.covers.contains(v) {
                    kl = kl.max(nv - 1);
                    ku = ku.max(nv - 1);
                }
                for o in r.offsets.get(v).into_iter().flatten() {
                    kl = kl.max(-o);
                    ku = ku.max(*o);
                }
            }
            let faces = axes
                .faces
                .iter()
                .filter(|(_, c)| *c == v)
                .map(|(f, _)| f.clone())
                .collect();
            // The other axes of the model's states (D191): a banded leaf's
            // columns keep their elements inside a level, or in a border.
            let mut other: Vec<String> = info
                .index_sets
                .keys()
                .filter(|set| axes.role(set) == Role::Other && !axes.faces.contains_key(*set))
                .filter(|set| info.shapes.values().any(|s| s.contains(set)))
                .cloned()
                .collect();
            other.sort();
            Some((v.clone(), kl, ku, faces, other))
        }
        _ => None,
    };

    let footprint = (locality == Class::Stencil).then(|| {
        let mut out: BTreeSet<Vec<i64>> = BTreeSet::new();
        for r in &reaches {
            // One integer per horizontal axis; a band with several offsets on
            // an axis contributes every combination.
            let mut vecs: Vec<Vec<i64>> = vec![vec![]];
            for h in &axes.horizontal {
                let os: Vec<i64> = match r.offsets.get(h) {
                    Some(s) if !s.is_empty() => s.iter().copied().collect(),
                    _ => vec![0],
                };
                vecs = vecs
                    .into_iter()
                    .flat_map(|v| {
                        os.iter().map(move |o| {
                            let mut v = v.clone();
                            v.push(*o);
                            v
                        })
                    })
                    .collect();
            }
            out.extend(vecs);
        }
        out.into_iter().collect()
    });

    Ok(Structure {
        class,
        linear_in_u,
        depends_on_t,
        bands,
        block,
        column,
        footprint,
        split_bands: None,
        time_bands: None,
        operators,
    })
}

impl Structure {
    pub fn jacobian_bands(&self) -> &[JacEntry] {
        self.split_bands.as_deref().unwrap_or(&self.bands)
    }

    /// `structure` as the plan writes it (§5.4).
    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        out.insert("class".into(), json!(self.class));
        out.insert("linear_in_u".into(), json!(self.linear_in_u));
        out.insert("depends_on_t".into(), json!(self.depends_on_t));
        out.insert(
            "bands".into(),
            Value::Array(self.bands.iter().map(band_json).collect()),
        );
        if let Some(b) = &self.block {
            out.insert("block".into(), b.json.clone());
        }
        if let Some((axis, kl, ku, faces, other)) = &self.column {
            let mut c = json!({"axis": axis, "kl": kl, "ku": ku});
            if !faces.is_empty() {
                c["faces"] = json!(faces);
            }
            if !other.is_empty() {
                c["other"] = json!(other);
            }
            out.insert("column".into(), c);
        }
        if let Some(f) = &self.footprint {
            out.insert("stencil".into(), json!({"footprint": f}));
        }
        if let Some(tb) = &self.time_bands {
            out.insert(
                "time_bands".into(),
                Value::Array(tb.iter().map(band_json).collect()),
            );
        }
        Value::Object(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediate_observed_takes_non_ascii_names() {
        for (name, observed) in [
            ("M._du_flux_1", "M.flux"),
            ("_dp_flux_12_", "flux"),
            ("M._df_η_ω_3", "M.η_ω"),
            ("M.η_ω", "M.η_ω"),
            ("aηωx", "aηωx"),
            ("M._du_η", "M._du_η"),
            ("M._du_", "M._du_"),
            ("M._du__1", "M._du__1"),
        ] {
            assert_eq!(intermediate_observed(name), observed, "{name}");
        }
    }

    #[test]
    fn block_from_serialize_plan() {
        let plan = json!({"type": "block_diagonal_lu", "block_vars": ["M.a", "M.b"],
                          "ordering": [2, 1], "pattern": [[1, 1], [2, 2]],
                          "lu_pattern": [[1, 1], [2, 2]]});
        let b = block_of(plan).unwrap();
        assert_eq!(b.vars, ["M.a", "M.b"]);
        assert_eq!(
            b.json,
            json!({"vars": ["M.a", "M.b"], "ordering": [2, 1], "pattern": [[1, 1], [2, 2]],
                   "lu_pattern": [[1, 1], [2, 2]]})
        );
        assert_eq!(block_of(json!({"type": "column_block"})), None);
    }

    #[test]
    fn sparse_cell_order_and_fill_match_dense_reference() {
        let n = 4;
        let off_diagonal: Vec<_> = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| i != j).map(move |j| (i, j)))
            .collect();
        for mask in 0..(1 << off_diagonal.len()) {
            let pattern: CellPattern = off_diagonal
                .iter()
                .enumerate()
                .filter_map(|(bit, &pair)| (mask & (1 << bit) != 0).then_some(pair))
                .collect();
            let matrix: Vec<Vec<_>> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| i == j || pattern.contains(&(i, j)))
                        .collect()
                })
                .collect();
            let (order, fill) = sparse_markowitz(n, &pattern);
            let expected = earthsci_astdiff::markowitz_ordering(&matrix);
            assert_eq!(order.iter().map(|&i| i + 1).collect::<Vec<_>>(), expected);
            let permuted: Vec<Vec<_>> = order
                .iter()
                .map(|&i| order.iter().map(|&j| matrix[i][j]).collect())
                .collect();
            let actual: Vec<Vec<_>> = order
                .iter()
                .map(|&i| {
                    order
                        .iter()
                        .map(|&j| matrix[i][j] || fill.contains(&(i, j)))
                        .collect()
                })
                .collect();
            assert_eq!(actual, earthsci_astdiff::lu_fill(&permuted));
        }
    }

    #[test]
    fn json_form() {
        let s = Structure {
            class: "banded".into(),
            linear_in_u: true,
            depends_on_t: false,
            bands: vec![],
            block: None,
            column: Some(("lev".into(), 1, 2, vec![], vec![])),
            footprint: Some(vec![vec![-1, 0], vec![0, 0]]),
            split_bands: None,
            time_bands: None,
            operators: OperatorRegistry::default(),
        };
        assert_eq!(
            s.to_json(),
            json!({"class": "banded", "linear_in_u": true, "depends_on_t": false, "bands": [],
                   "column": {"axis": "lev", "kl": 1, "ku": 2},
                   "stencil": {"footprint": [[-1, 0], [0, 0]]}})
        );
    }
}
