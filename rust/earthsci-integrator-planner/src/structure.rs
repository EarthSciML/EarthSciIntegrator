//! Pass 4, structure (spec/plan.md §5.4): an operator's band list from
//! EarthSciASTDiff and what the plan records about it.

use crate::axes::{Axes, Role};
use crate::error::{PlanError, Result};
use crate::locality::{band_reach, BandEntry, Class};
use crate::model::ModelInfo;
use crate::numeric::{band_has_references, walk_band_points};
use crate::operators::Operator;
use crate::terms::Term;
use earthsci_ast::operator_refs::OperatorRegistry;
use earthsci_ast::Expr;
use earthsci_astdiff::{CellBlocks, Ctx, FactorizationPlan, JacEntry, SysView};
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap};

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
    /// Pointwise operators whose class is `block_diagonal`.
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
        &names,
        in_terms,
        &pattern,
        sv,
        bands,
        operators,
        state_dependent,
        &op.writes,
        frozen_only,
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
    structure_from(
        info,
        axes,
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
    )
}

/// The observed a named intermediate of EarthSciASTDiff stands for
/// (`<scope>._du_<observed>_<k>`, likewise `_dp_` and `_df_`;
/// esm-jacobian-spec §4.6), else `n` itself.
pub(crate) fn intermediate_observed(n: &str) -> String {
    let (scope, base) = match n.rfind('.') {
        None => ("", n),
        Some(i) => (&n[..=i], &n[i + 1..]),
    };
    if base.len() <= 4 || !matches!(&base[..4], "_du_" | "_dp_" | "_df_") {
        return n.to_string();
    }
    let rest = base[4..].trim_end_matches('_');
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
/// A named intermediate counts as its observed.
pub(crate) fn state_independent(expr: &Expr, state_dependent: &BTreeSet<String>) -> bool {
    earthsci_ast::free_variables(expr)
        .iter()
        .all(|n| !state_dependent.contains(&intermediate_observed(n)))
}

/// Let EarthSciASTDiff lay out the cells and walk the ordinary bands. A
/// false guard defers each reference-based band to the registry-aware walk.
fn cell_blocks_with_operators(
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    axes: &[String],
    operators: &OperatorRegistry,
) -> Result<Option<CellBlocks>> {
    let mut plain = entries.to_vec();
    for en in plain.iter_mut().filter(|en| band_has_references(en)) {
        en.band.rows.clear();
        en.band.ridx.clear();
        en.band.contracted.clear();
        en.band.guard = Some(Expr::Integer(0));
    }
    let Some(mut blocks) = earthsci_astdiff::cell_blocks(&plain, sv, ctx, axes)
        .map_err(|e| PlanError::Internal(format!("cell_blocks: {}", e.0)))?
    else {
        return Ok(None);
    };

    let elements: HashMap<_, _> = blocks
        .elements
        .iter()
        .enumerate()
        .map(|(i, (v, cell))| ((v.as_str(), cell.clone()), i))
        .collect();
    for en in entries.iter().filter(|en| band_has_references(en)) {
        let row = sv.variables[&en.u]
            .shape
            .as_ref()
            .expect("cell block shape");
        let col = sv.variables[&en.v]
            .shape
            .as_ref()
            .expect("cell block shape");
        let cell_dims: Vec<_> = axes
            .iter()
            .map(|axis| {
                let r = row.iter().position(|d| d == axis).expect("cell block axis");
                let c = col.iter().position(|d| d == axis).expect("cell block axis");
                (r, c)
            })
            .collect();
        let col_extents: Vec<_> = col.iter().map(|d| ctx.index_sets[d]).collect();
        let local_cell = |shape: &[String], cell: &[i64]| {
            shape
                .iter()
                .zip(cell)
                .filter_map(|(d, &i)| (!axes.contains(d)).then_some(i))
                .collect::<Vec<_>>()
        };
        let same_cell = walk_band_points(en, operators, true, |r, _, c| {
            if c.len() != col.len() {
                return false;
            }
            if c.iter().zip(&col_extents).any(|(&i, &n)| i < 1 || i > n) {
                return true;
            }
            if cell_dims.iter().any(|&(ri, ci)| r[ri] != c[ci]) {
                return false;
            }
            let i = elements[&(en.u.as_str(), local_cell(row, r))];
            let j = elements[&(en.v.as_str(), local_cell(col, c))];
            blocks.pattern[i][j] = true;
            true
        })
        .map_err(|e| PlanError::Internal(format!("cell_blocks: {e}")))?;
        if !same_cell {
            return Ok(None);
        }
    }
    Ok(Some(blocks))
}

#[allow(clippy::too_many_arguments)]
fn structure_from(
    info: &ModelInfo,
    axes: &Axes,
    locality: Class,
    names: &BTreeSet<String>,
    in_terms: bool,
    pattern: &[&BandEntry],
    sv: &SysView,
    bands: Vec<JacEntry>,
    operators: OperatorRegistry,
    state_dependent: &BTreeSet<String>,
    writes: &[String],
    frozen_only: bool,
) -> Result<Structure> {
    let ctx = earthsci_astdiff::ctx_of(sv)
        .map_err(|e| PlanError::Internal(format!("ctx_of: {}", e.0)))?;
    // EarthSciASTDiff's `detect_structure_with` and `plan_factorization_with`
    // each lay out the cells (`cell_blocks`), which evaluates every band
    // point. They are laid out once here and both the class and the
    // factorization plan read them (§5.4).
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
        } else if bands.iter().any(band_has_references) {
            cell_blocks_with_operators(&bands, sv, &ctx, &cell_axes, &operators)?
        } else {
            earthsci_astdiff::cell_blocks(&bands, sv, &ctx, &cell_axes)
                .map_err(|e| PlanError::Internal(format!("detect_structure: {}", e.0)))?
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
        .all(|en| state_independent(&en.band.coef, state_dependent));

    // depends_on_t: `t` in a state equation of the document (the operator's
    // terms) or in the definition of an observed it keeps.
    let live = crate::derived::live_observeds(info, names);
    let depends_on_t = in_terms
        || live.iter().any(|o| {
            info.observed_defs
                .get(o)
                .is_some_and(|d| reads_t(earthsci_ast::free_variables(d)))
        });

    let block =
        if locality == Class::Pointwise && (class == "block_diagonal" || class == "cell_block") {
            let plan = if let Some(blocks) = custom_blocks {
                FactorizationPlan::CellBlock(earthsci_astdiff::cell_block_lu(&blocks))
            } else {
                earthsci_astdiff::plan_factorization(&bands, sv, &ctx, Some(&class))
                    .map_err(|e| PlanError::Internal(format!("plan_factorization: {}", e.0)))?
                    .ok_or_else(|| {
                        PlanError::Internal("plan_factorization gave no block_diagonal plan".into())
                    })?
            };
            let plan = earthsci_astdiff::serialize_plan(&plan);
            Some(block_of(plan.clone()).ok_or_else(|| {
                PlanError::Internal(format!("serialize_plan gave no block LU: {plan}"))
            })?)
        } else {
            None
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
