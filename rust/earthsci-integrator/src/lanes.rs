//! A plan's operators evaluated over lists of cells (spec/partitioning.md §3).
//!
//! Under `dt_scope: cell` or `shard` (§2.3, §2.4) a pointwise leaf's
//! operators are evaluated at a few cells at a time, never over the whole
//! model state. EarthSciAST's lane programs (`RhsProgram::lanes`, U3) do this
//! with each lane equal, bit for bit, to the whole-domain program at its
//! cell (§3.1 rule 4). A [`LaneOps`] holds an operator's lane programs (its
//! right-hand side and its Jacobian document) and the maps between their lane
//! layouts and a unit's state: a unit is the list of cells one integration
//! advances, its state species-major over those cells.
//!
//! Under `dt_scope: cell` a lane pool (spec/partitioning.md §3.2) integrates
//! each cell on a lane of its own, and [`Batcher`] serves the cells'
//! evaluations together: one lane-program call per document, forcing set and
//! parameter vector, each lane at its own time (U19, EarthSciAST#781). Under
//! `shard` a unit's cells step together and are evaluated `capacity` at a
//! time; a remainder is padded by the program (rule 2).

use crate::forcing::ForcingTimeline;
use crate::operator::{MatrixStorage, MuPair};
use crate::planned::{Document, PlannedOperator};
use crate::Scalar;
use earthsci_ast::{LaneInputs, LaneKind, LaneProgram, RhsWorkspace};
use earthsci_integrator_planner::numeric::Program;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Where a lane program's input block takes its value at a cell.
#[derive(Debug, Clone, Copy)]
enum Source {
    /// The unit's state: species `i` of the leaf.
    Leaf(usize),
    /// A constant of the leaf: the model state at `start + cell`.
    Model(usize),
    /// A reverse product's stage pair `k`: its first or second vector at
    /// species `i` of the leaf.
    Mu(usize, usize),
    W(usize, usize),
    /// A time pair's weight: the first element of pair `k`'s second vector.
    Weight(usize),
    /// A cotangent of a state the leaf does not advance.
    Zero,
}

/// How a reverse product's document reads the model (spec/plan.md §6.6): the
/// inputs by the product's own canonical DOFs, the outputs by its program's
/// offsets.
pub(crate) struct ProductMap<'a> {
    pub doc: &'a Document,
    /// The product's states by their first DOF.
    pub names: &'a std::collections::BTreeMap<usize, String>,
    /// Each model DOF's DOF in the product.
    pub src: &'a [usize],
    /// Per stage pair, each model DOF's input DOFs.
    pub mu: Vec<&'a [Option<usize>]>,
    pub w: Vec<&'a [Option<usize>]>,
    /// The pairs' second inputs are weights of `t`.
    pub time: bool,
    /// `(model DOF or parameter index, output offset)`.
    pub out: &'a [(usize, usize)],
}

/// A reverse product over lanes: a unit's rows of a product over the states,
/// or its cells' shares of the total of each parameter.
struct LaneProduct {
    doc: LaneDoc,
    pairs: usize,
    /// `(du lane offset, leaf species or parameter index)`.
    out: Vec<(usize, usize)>,
}

/// The reverse products by kind, and whether each is over the states.
pub(crate) const PRODUCTS: [(&str, bool); 5] = [
    ("vjp", false),
    ("hess_u", true),
    ("hess_p", false),
    ("ft_vjp_u", true),
    ("ft_vjp_p", false),
];

impl LaneProduct {
    /// The product `map` at the cells of a leaf whose species start at the
    /// model DOFs `species`; `starts` lists every model state's first DOF and
    /// whether it is over the leaf's cells. An error says why it has no form
    /// per cell: an output for a gridded parameter, whose elements are not
    /// totals over the cells, or a document EarthSciAST has no lanes for.
    fn new(
        map: &ProductMap<'_>,
        over_states: bool,
        kind: &LaneKind,
        species: &[usize],
        starts: &[(usize, bool)],
        capacity: usize,
    ) -> Result<LaneProduct, String> {
        let leaf = |start: usize| species.iter().position(|&s| s == start);
        let mut sources: HashMap<&str, Option<Source>> = HashMap::new();
        let mut set = |dof: usize, s: Option<Source>| -> Result<(), String> {
            let name = map
                .names
                .get(&dof)
                .ok_or("an input is not one whole variable of the product")?;
            sources.insert(name.as_str(), s);
            Ok(())
        };
        for &(start, over_cells) in starts {
            let value = match leaf(start) {
                Some(i) => Some(Source::Leaf(i)),
                None => over_cells.then_some(Source::Model(start)),
            };
            set(map.src[start], value)?;
            let cotangent = |i: Option<usize>, of: fn(usize, usize) -> Source, k| {
                Some(i.map_or(Source::Zero, |i| of(k, i)))
            };
            for (k, m) in map.mu.iter().enumerate() {
                if let Some(j) = m[start] {
                    set(j, cotangent(leaf(start), Source::Mu, k))?;
                }
            }
            for (k, w) in map.w.iter().enumerate().filter(|_| !map.time) {
                if let Some(j) = w[start] {
                    set(j, cotangent(leaf(start), Source::W, k))?;
                }
            }
        }
        if map.time {
            for (k, w) in map.w.iter().enumerate() {
                if let Some(Some(j)) = w.first() {
                    set(*j, Some(Source::Weight(k)))?;
                }
            }
        }
        let refused = std::cell::RefCell::new(None);
        let source = |name: &str| -> Option<Source> {
            let s = sources.get(name)?;
            if s.is_none() {
                *refused.borrow_mut() = Some(format!(
                    "it reads state {name}, which is not over the leaf's cells"
                ));
            }
            *s
        };
        let lanes = LaneDoc::with_shares(map.doc, kind, capacity, &source, "reverse product")?;
        if let Some(e) = refused.take() {
            return Err(e);
        }
        let layout = lanes.lanes.layout().clone();
        let mut out = Vec::new();
        for b in map.doc.prog.program().state_layout() {
            let len = b.shape.iter().product::<usize>().max(1);
            let here: Vec<usize> = map
                .out
                .iter()
                .filter(|&&(_, s)| s >= b.flat_offset && s < b.flat_offset + len)
                .map(|&(k, _)| k)
                .collect();
            let Some(&first) = here.first() else { continue };
            let to = if over_states {
                // A state outside the leaf has no row in the unit.
                let Some(i) = leaf(first) else { continue };
                i
            } else if len == 1 {
                first
            } else {
                return Err(format!("its output {} is an array over the grid", b.name));
            };
            match layout.block(&b.name) {
                Some(l) if l.share != over_states => out.push((l.offset, to)),
                // A total that is zero everywhere has no block.
                None if !over_states => {}
                _ => return Err(format!("its output {} has no lanes of its kind", b.name)),
            }
        }
        out.sort_by_key(|&(_, to)| to);
        Ok(LaneProduct {
            doc: lanes,
            pairs: map.mu.len(),
            out,
        })
    }
}

/// One derived document's lane program and its inputs.
struct LaneDoc {
    label: String,
    lanes: LaneProgram,
    prog: Arc<Program>,
    /// Each parameter of the program, from the problem's `p` (§8.2).
    p_of: Vec<crate::planned::ParamSource>,
    array_inputs: Arc<crate::planned::ArrayInputs>,
    /// `(u-block lane offset, source)` for every block of `u`, and of `aux`.
    u_fill: Vec<(usize, Source)>,
    aux_fill: Vec<(usize, Source)>,
    u_len: usize,
    aux_len: usize,
    pool: Mutex<Vec<Scratch>>,
    own: Mutex<BufferPool>,
    /// Lane-program calls made, over the program's life (tests read it
    /// through [`LaneOps::calls`]).
    calls: std::sync::atomic::AtomicUsize,
}

struct Scratch {
    ws: RhsWorkspace,
    states: LaneStates,
    du: Vec<f64>,
    p: Vec<f64>,
    cells: Vec<i32>,
    /// The times of a call's lanes.
    ts: Vec<f64>,
}

/// The lanes' `u` and `aux`, and per lane whose unchanged elements they hold
/// ([`Unchanged::id`]; 0: none that is known).
struct LaneStates {
    u: Vec<f64>,
    aux: Vec<f64>,
    held: Vec<u64>,
}

impl LaneStates {
    /// Gives lane `l` of `cap` the elements of `r` that it does not hold:
    /// all, or those that change where it holds the others since an earlier
    /// call. Returns whether it held them.
    fn fill(&mut self, doc: &LaneDoc, cap: usize, l: usize, r: &Request) -> bool {
        let at = |of: &[(usize, Source)], k: usize| of[k].0 * cap + l;
        if let Some(of) = &r.unchanged {
            if self.held[l] == of.id {
                for &k in of.but.iter() {
                    self.u[at(&doc.u_fill, k)] = r.u[k];
                }
                debug_assert!((r.u.iter().enumerate())
                    .all(|(k, v)| self.u[at(&doc.u_fill, k)].to_bits() == v.to_bits()));
                return true;
            }
        }
        self.held[l] = r.unchanged.as_ref().map_or(0, |of| of.id);
        for (k, v) in r.u.iter().enumerate() {
            self.u[at(&doc.u_fill, k)] = *v;
        }
        for (k, v) in r.aux.iter().enumerate() {
            self.aux[at(&doc.aux_fill, k)] = *v;
        }
        false
    }
}

/// What the lanes of a call keep for a later one: their states, and the inputs
/// they have of their own, where the program holds some per lane.
struct OwnBuffers {
    states: LaneStates,
    own: Option<OwnInputs>,
}

/// The inputs that the lanes of a call have of their own, and per lane which
/// gathered ones it holds ([`OwnLane::id`]; 0: none).
struct OwnInputs {
    values: LaneInputs,
    held: Vec<u64>,
}

impl LaneDoc {
    fn new(
        doc: &Document,
        kind: &LaneKind,
        capacity: usize,
        state_source: &dyn Fn(&str) -> Option<Source>,
        what: &str,
    ) -> Result<LaneDoc, String> {
        Self::build(doc, kind, capacity, state_source, what, false)
    }

    /// As [`new`](Self::new), for a document that also has scalar states: the
    /// totals it writes, as each lane's share, and the scalars it reads.
    fn with_shares(
        doc: &Document,
        kind: &LaneKind,
        capacity: usize,
        state_source: &dyn Fn(&str) -> Option<Source>,
        what: &str,
    ) -> Result<LaneDoc, String> {
        Self::build(doc, kind, capacity, state_source, what, true)
    }

    fn build(
        doc: &Document,
        kind: &LaneKind,
        capacity: usize,
        state_source: &dyn Fn(&str) -> Option<Source>,
        what: &str,
        shares: bool,
    ) -> Result<LaneDoc, String> {
        doc.whole_field()?;
        let prog = doc.prog.clone();
        let program = prog.program();
        let lanes = if shares {
            program.lanes_with_shares(kind.clone(), capacity)
        } else {
            program.lanes(kind.clone(), capacity)
        }
            .map_err(|e| {
                let e = e.to_string();
                if e.contains("range_box_invalid") {
                    // EarthSciAST's cell lanes span every index set of every
                    // state the document writes, and a derived document
                    // writes every model state (spec/plan.md §6.1.2).
                    format!(
                        "its {what} document over lanes: {e}. A dt_scope cell or shard leaf needs every \
                         state of the model over the leaf's cells; give the leaf dt_scope \"global\""
                    )
                } else {
                    format!("its {what} document over lanes: {e}")
                }
            })?;
        let layout = lanes.layout().clone();
        let fill = |blocks: &[earthsci_ast::LaneBlock]| -> Result<Vec<(usize, Source)>, String> {
            let mut out = Vec::new();
            for b in blocks {
                if !b.sets.is_empty() {
                    return Err(format!(
                        "its {what} document's lane block {} has index sets {:?} beside the cell's; \
                         only per-cell blocks are supported (spec/partitioning.md §2.3)",
                        b.name, b.sets
                    ));
                }
                // A block the program writes and does not read (a band field
                // of the Jacobian document) has no input.
                if let Some(src) = state_source(&b.name) {
                    out.push((b.offset, src));
                }
            }
            Ok(out)
        };
        let u_fill = fill(&layout.u)?;
        let aux_fill = fill(&layout.aux)?;
        Ok(LaneDoc {
            label: doc.label.clone(),
            u_len: layout.u_len,
            aux_len: layout.aux_len,
            lanes,
            prog,
            p_of: doc.p_index.clone(),
            array_inputs: doc.array_inputs.clone(),
            u_fill,
            aux_fill,
            pool: Mutex::new(Vec::new()),
            own: Mutex::default(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// A call's buffers, for cells of `d` sets: one of the pool's or new.
    fn scratch(&self, d: usize) -> Scratch {
        let popped = self.pool.lock().expect("lane pool").pop();
        popped.unwrap_or_else(|| Scratch {
            ws: self.lanes.new_workspace(),
            states: self.states(),
            du: vec![0.0; self.u_len],
            p: vec![0.0; self.p_of.len()],
            cells: vec![1; d.max(1) * self.lanes.capacity()],
            ts: Vec::new(),
        })
    }

    /// States of lanes that hold nothing yet.
    fn states(&self) -> LaneStates {
        LaneStates {
            u: vec![0.0; self.u_len],
            aux: vec![0.0; self.aux_len],
            held: vec![0; self.lanes.capacity()],
        }
    }

    fn block_offset(&self, name: &str) -> Option<usize> {
        self.lanes.layout().block(name).map(|b| b.offset)
    }

    /// Evaluates the program at the unit's cells `cells[at..at+nb]`, with
    /// `x` the unit's state (`m` cells, species-major), `bg` the model state
    /// and `coord(c, a)` cell `c`'s 1-based index on lane set `a`; hands the
    /// lane-layout output and the lane count to `g`.
    #[allow(clippy::too_many_arguments)]
    fn eval<T: Scalar>(
        &self,
        cells: &[usize],
        at: usize,
        nb: usize,
        m: usize,
        x: &[T],
        bg: &[T],
        pairs: &[MuPair<'_, T>],
        p: &[f64],
        t: f64,
        timeline: &ForcingTimeline,
        coords: &[Vec<i32>],
        g: &mut dyn FnMut(&[f64], usize),
    ) -> Result<(), String> {
        let cap = self.lanes.capacity();
        let d = coords.first().map_or(0, Vec::len);
        let mut s = self.scratch(d);
        let put = |buf: &mut [f64], fills: &[(usize, Source)]| {
            for &(off, src) in fills {
                for l in 0..nb {
                    let k = at + l;
                    buf[off * cap + l] = match src {
                        Source::Leaf(i) => x[i * m + k].to_f64(),
                        Source::Model(start) => bg[start + cells[k]].to_f64(),
                        Source::Mu(j, i) => pairs.get(j).map_or(0.0, |v| v.0[i * m + k].to_f64()),
                        Source::W(j, i) => pairs.get(j).map_or(0.0, |v| v.1[i * m + k].to_f64()),
                        Source::Weight(j) => pairs.get(j).map_or(0.0, |v| v.1[0].to_f64()),
                        Source::Zero => 0.0,
                    };
                }
            }
        };
        s.states.held.fill(0);
        put(&mut s.states.u, &self.u_fill);
        put(&mut s.states.aux, &self.aux_fill);
        for l in 0..nb {
            s.cells[l * d..(l + 1) * d].copy_from_slice(&coords[cells[at + l]]);
        }
        for (i, slot) in s.p.iter_mut().enumerate() {
            *slot = match self.p_of[i] {
                crate::planned::ParamSource::P(k) => p[k],
                crate::planned::ParamSource::Fixed(v) => v,
            };
        }
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let res = self
            .array_inputs
            .forcing_set(&self.prog, timeline.at(t), p)
            .and_then(|fs| {
                crate::profile::lane_document(&self.label, nb, || {
                    self.lanes.eval_into(
                        &s.states.u,
                        &s.states.aux,
                        &s.p,
                        t,
                        &fs,
                        &s.cells[..d * nb],
                        nb,
                        &mut s.du,
                        &mut s.ws,
                    )
                })
                .map_err(|e| format!("EarthSciAST lane evaluation: {e}"))
            });
        if res.is_ok() {
            g(&s.du, cap);
        }
        self.pool.lock().expect("lane pool").push(s);
        res
    }
}

/// A plan's pointwise operator over lists of cells of one leaf.
pub struct LaneOps {
    name: String,
    /// Each cell's 1-based index on each lane set (the leaf's states'
    /// index sets, in order), by canonical cell.
    coords: Arc<Vec<Vec<i32>>>,
    timeline: Arc<ForcingTimeline>,
    rhs: LaneDoc,
    jac: LaneDoc,
    /// `(du lane offset, leaf species)` of every leaf species the operator
    /// writes.
    rhs_out: Vec<(usize, usize)>,
    /// Per canonical cell, the Jacobian entries in the whole-domain
    /// operator's point order: `(du lane offset of the band field, row leaf
    /// species, column leaf species)`. Points outside the leaf are dropped,
    /// as `jac_over` drops them.
    jac_out: Vec<Vec<(usize, usize, usize)>>,
    /// The time-derivative document (spec/plan.md §6.7) and, per band
    /// field, `(du lane offset, row leaf species)`.
    ft: Option<(LaneDoc, Vec<(usize, usize)>)>,
    /// The reverse products (spec/plan.md §6.6) that have a form per cell, by
    /// kind; the unit evaluates the others over the whole model state.
    products: HashMap<&'static str, LaneProduct>,
    /// Why each of the others has none.
    pub(crate) refused: Vec<String>,
}

impl LaneOps {
    /// The lane programs of `op` for a leaf whose state variables start at
    /// the canonical DOFs `species` (in leaf order), each of `ncells` cells
    /// over the index sets `sets` with extents `extents`.
    pub fn new(
        op: &PlannedOperator,
        species: &[usize],
        capacity: usize,
        adjoint: bool,
    ) -> Result<LaneOps, String> {
        // The cells: the shape of the leaf's first species, whose index
        // sets are the lane sets.
        let first = species
            .first()
            .ok_or_else(|| format!("operator {}: a leaf with no species", op.name))?;
        let extents: Vec<usize> = op
            .states
            .iter()
            .find(|(s, _)| s == first)
            .map(|(_, e)| e.clone())
            .ok_or_else(|| format!("operator {}: no state starts at DOF {first}", op.name))?;
        let ncells: usize = extents.iter().product();
        // Every model state, by name, with its first canonical DOF.
        let names = op.rhs.prog.program().state_layout().to_vec();
        let mut starts: HashMap<String, usize> = HashMap::new();
        let mut other_cells: std::collections::HashSet<String> = std::collections::HashSet::new();
        {
            let mut by_start: Vec<(usize, Vec<usize>)> = op.states.clone();
            by_start.sort_by_key(|s| s.0);
            // Canonical order is by code point of the state name; the
            // program's layout lists the same states.
            let mut sorted: Vec<&str> = names.iter().map(|b| b.name.as_str()).collect();
            sorted.sort_unstable();
            for (nm, (start, ext)) in sorted.iter().zip(&by_start) {
                // A state over other cells (a 3-D state beside 2-D leaf
                // cells) is refused only when a lane program reads it, below.
                if ext.iter().product::<usize>() != ncells {
                    other_cells.insert((*nm).to_string());
                }
                starts.insert((*nm).to_string(), *start);
            }
        }
        let first_name = starts
            .iter()
            .find(|(_, &st)| st == *first)
            .map(|(n, _)| n.clone())
            .expect("the first species is a state");
        let sets: Vec<String> = op
            .rhs
            .prog
            .program()
            .flattened()
            .state_variables
            .get(&first_name)
            .and_then(|v| v.shape.clone())
            .unwrap_or_default();
        if sets.len() != extents.len() {
            return Err(format!(
                "operator {}: the state {first_name} has index sets {sets:?} for extents {extents:?}",
                op.name
            ));
        }
        let kind = LaneKind::Cells { sets: sets.clone() };
        let refused = std::cell::RefCell::new(None::<String>);
        let source = |name: &str| -> Option<Source> {
            if other_cells.contains(name) {
                refused.borrow_mut().get_or_insert_with(|| {
                    format!(
                        "operator {}: it reads state {name}, which is not over the leaf's cells",
                        op.name
                    )
                });
                return None;
            }
            let start = *starts.get(name)?;
            Some(match species.iter().position(|&s| s == start) {
                Some(i) => Source::Leaf(i),
                None => Source::Model(start),
            })
        };
        let rhs = LaneDoc::new(&op.rhs, &kind, capacity, &source, "right-hand-side")?;
        let jdoc = op.jacobian.as_ref().ok_or_else(|| {
            format!(
                "operator {}: it has no Jacobian document (it runs only frozen, D151)",
                op.name
            )
        })?;
        let jac = LaneDoc::new(jdoc, &kind, capacity, &source, "Jacobian")?;
        if let Some(e) = refused.borrow_mut().take() {
            return Err(e);
        }

        let mut rhs_out = Vec::new();
        for (name, &start) in &starts {
            if let Some(i) = species.iter().position(|&s| s == start) {
                if op.writes.binary_search(&start).is_ok() {
                    let off = rhs
                        .block_offset(name)
                        .ok_or_else(|| format!("operator {}: no lane block for {name}", op.name))?;
                    rhs_out.push((off, i));
                }
            }
        }
        rhs_out.sort_by_key(|&(_, i)| i);

        // The Jacobian document's band fields, by their program offset.
        let mut fields: Vec<(usize, usize, usize)> = Vec::new(); // (prog base, len, lane offset)
        for b in jdoc.prog.program().state_layout() {
            if let Some(lo) = jac.block_offset(&b.name) {
                let len = b.shape.iter().product::<usize>().max(1);
                fields.push((b.flat_offset, len, lo));
            }
        }
        let species_of = |dof: usize| -> Option<(usize, usize)> {
            species
                .iter()
                .position(|&s| dof >= s && dof < s + ncells)
                .map(|i| (i, dof - species[i]))
        };
        let mut jac_out = vec![Vec::new(); ncells];
        for &(off, r, c) in &op.points {
            let (Some((i, cr)), Some((j, cc))) = (species_of(r), species_of(c)) else {
                continue;
            };
            if cr != cc {
                return Err(format!(
                    "operator {}: its band entry ({r}, {c}) joins two cells",
                    op.name
                ));
            }
            let Some(&(base, _, lo)) = fields.iter().find(|(b, len, _)| off >= *b && off < b + len)
            else {
                return Err(format!(
                    "operator {}: a band point has no field in the Jacobian document",
                    op.name
                ));
            };
            if off - base != cr {
                return Err(format!(
                    "operator {}: a band field is not over the leaf's cells",
                    op.name
                ));
            }
            jac_out[cr].push((lo, i, j));
        }

        let ft = match &op.time {
            None => None,
            Some((doc, places)) => {
                let lane = LaneDoc::new(doc, &kind, capacity, &source, "time-derivative")?;
                if let Some(e) = refused.borrow_mut().take() {
                    return Err(e);
                }
                let mut out = Vec::new();
                for (k, &(_, start, _)) in places.iter().enumerate() {
                    let field = earthsci_integrator_planner::numeric::band_field(k + 1);
                    let lo = lane.block_offset(&field).ok_or_else(|| {
                        format!("operator {}: no lane block for {field}", op.name)
                    })?;
                    // A time band of a state outside the leaf adds nothing
                    // to the leaf's f_t.
                    if let Some(i) = species.iter().position(|&s| s == start) {
                        out.push((lo, i));
                    }
                }
                Some((lane, out))
            }
        };

        let mut products = HashMap::new();
        let mut refused = Vec::new();
        if adjoint {
            let states: Vec<(usize, bool)> = op
                .states
                .iter()
                .map(|(s, e)| (*s, e.iter().product::<usize>() == ncells))
                .collect();
            for (name, over_states) in PRODUCTS {
                let Some(map) = op.product_map(name) else {
                    continue;
                };
                // A scoped leaf locates no switching surface
                // (spec/methods.md §16.3), so its steps have no shifts and
                // its products are the plan's own.
                match LaneProduct::new(&map, over_states, &kind, species, &states, capacity) {
                    Ok(x) => {
                        products.insert(name, x);
                    }
                    Err(e) => refused.push(format!("operator {}: {name}: {e}", op.name)),
                }
            }
        }

        let mut coords = Vec::with_capacity(ncells);
        for c in 0..ncells {
            let mut rem = c;
            let mut v = Vec::with_capacity(extents.len());
            for &e in &extents {
                v.push((rem % e) as i32 + 1);
                rem /= e;
            }
            coords.push(v);
        }
        Ok(LaneOps {
            name: op.name.clone(),
            coords: Arc::new(coords),
            timeline: op.rhs.timeline.clone(),
            rhs,
            jac,
            rhs_out,
            jac_out,
            ft,
            products,
            refused,
        })
    }

    /// Whether the reverse product `kind` has a form per cell.
    pub(crate) fn has_product(&self, kind: &str) -> bool {
        self.products.contains_key(kind)
    }

    /// Adds the reverse product `kind` at the unit's cells, with the stage
    /// pairs `pairs` over the unit's state: `add(to, k, v)` gets, in the order
    /// of the unit's cells `k`, each output's value there (`to` a leaf species
    /// of a product over the states, else the parameter that `v` is a share of).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn product<T: Scalar>(
        &self,
        kind: &str,
        cells: &[usize],
        x: &[T],
        bg: &[T],
        pairs: &[MuPair<'_, T>],
        p: &[f64],
        t: f64,
        add: &mut dyn FnMut(usize, usize, f64),
    ) -> Result<(), String> {
        let d = self
            .products
            .get(kind)
            .ok_or_else(|| format!("no lanes for {kind}"))?;
        if pairs.len() > d.pairs {
            return Err(format!(
                "{} stage pairs for a product of {}",
                pairs.len(),
                d.pairs
            ));
        }
        let m = cells.len();
        let cap = d.doc.lanes.capacity();
        let mut at = 0;
        while at < m {
            let nb = cap.min(m - at);
            let mut g = |du: &[f64], cap: usize| {
                for &(off, to) in &d.out {
                    for l in 0..nb {
                        add(to, at + l, du[off * cap + l]);
                    }
                }
            };
            d.doc.eval(
                cells,
                at,
                nb,
                m,
                x,
                bg,
                pairs,
                p,
                t,
                &self.timeline,
                &self.coords,
                &mut g,
            )?;
            at += nb;
        }
        Ok(())
    }

    /// The operator's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// How many lane-program calls the operator's documents have made.
    #[doc(hidden)]
    pub fn calls(&self) -> usize {
        let n = |d: &LaneDoc| d.calls.load(std::sync::atomic::Ordering::Relaxed);
        n(&self.rhs) + n(&self.jac) + self.ft.as_ref().map_or(0, |(d, _)| n(d))
    }

    /// `out += f` at the unit's cells: `x` the unit's state (species-major
    /// over `cells`), `bg` the model state.
    #[allow(clippy::too_many_arguments)]
    pub fn rhs<T: Scalar>(
        &self,
        out: &mut [T],
        cells: &[usize],
        x: &[T],
        bg: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let m = cells.len();
        let cap = self.rhs.lanes.capacity();
        let mut at = 0;
        while at < m {
            let nb = cap.min(m - at);
            self.rhs.eval(
                cells,
                at,
                nb,
                m,
                x,
                bg,
                &[],
                p,
                t,
                &self.timeline,
                &self.coords,
                &mut |du, cap| {
                    for &(off, i) in &self.rhs_out {
                        for l in 0..nb {
                            out[i * m + at + l] += T::from_f64(du[off * cap + l]);
                        }
                    }
                },
            )?;
            at += nb;
        }
        Ok(())
    }

    /// Whether the operator has a time-derivative document.
    pub fn has_ft(&self) -> bool {
        self.ft.is_some()
    }

    /// `out += f_t` at the unit's cells (spec/plan.md §6.7).
    #[allow(clippy::too_many_arguments)]
    pub fn ft<T: Scalar>(
        &self,
        out: &mut [T],
        cells: &[usize],
        x: &[T],
        bg: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let Some((doc, outs)) = &self.ft else {
            return Ok(());
        };
        let m = cells.len();
        let cap = doc.lanes.capacity();
        let mut at = 0;
        while at < m {
            let nb = cap.min(m - at);
            doc.eval(
                cells,
                at,
                nb,
                m,
                x,
                bg,
                &[],
                p,
                t,
                &self.timeline,
                &self.coords,
                &mut |du, cap| {
                    for &(lo, i) in outs {
                        for l in 0..nb {
                            out[i * m + at + l] += T::from_f64(du[lo * cap + l]);
                        }
                    }
                },
            )?;
            at += nb;
        }
        Ok(())
    }

    /// The operator's Jacobian blocks at the unit's cells, added into `out`
    /// (`block_diagonal` over the unit, or dense).
    #[allow(clippy::too_many_arguments)]
    pub fn jac<T: Scalar>(
        &self,
        out: &mut MatrixStorage<T>,
        cells: &[usize],
        x: &[T],
        bg: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let m = cells.len();
        let cap = self.jac.lanes.capacity();
        let mut at = 0;
        while at < m {
            let nb = cap.min(m - at);
            self.jac.eval(
                cells,
                at,
                nb,
                m,
                x,
                bg,
                &[],
                p,
                t,
                &self.timeline,
                &self.coords,
                &mut |du, cap| {
                    for l in 0..nb {
                        let k = at + l;
                        for &(lo, i, j) in &self.jac_out[cells[k]] {
                            out.add(i * m + k, j * m + k, T::from_f64(du[lo * cap + l]));
                        }
                    }
                },
            )?;
            at += nb;
        }
        Ok(())
    }
}

/// Which derived document of an operator a lane request evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Doc {
    Rhs,
    Jac,
    Ft,
}

/// The memory of `v`, emptied, for elements of the same size and alignment,
/// as references with another lifetime are: a vector collected from a
/// vector's own elements takes its memory.
pub(crate) fn emptied<A, B>(mut v: Vec<A>) -> Vec<B> {
    v.clear();
    v.into_iter().map(|_| unreachable!("cleared")).collect()
}

/// One cell's evaluation, made by the cell's own integration and served
/// together with the other lanes of its pool ([`Batcher`]).
pub(crate) struct Request {
    target: Target,
    /// The lane's `u` and `aux` columns, in the program's fill order.
    u: Vec<f64>,
    aux: Vec<f64>,
    t: f64,
    inputs: Arc<Inputs>,
    /// What the lane has of its own in the programs with that id
    /// ([`ColumnPrograms::gather`]), found once for its inputs.
    own: std::cell::RefCell<Option<(u64, OwnLane)>>,
    /// Which elements of its column stay as they are ([`Request::keep_but`]).
    unchanged: Option<Unchanged>,
}

/// The elements of a request's column that no evaluation of it changes.
struct Unchanged {
    /// Unlike that of any other request of the process.
    id: u64,
    /// The places of those that may change.
    but: Vec<usize>,
}

/// What the evaluations of a document in one column at one time of the
/// forcing have in common, shared by their requests.
pub(crate) struct Inputs {
    /// Unlike that of any others of the process.
    id: u64,
    /// The places of the program's parameters the document may read, when they
    /// are known, and the values of these (of all otherwise). Every document of
    /// a plan declares the parameters of the whole model, and reads few of them.
    reads: Option<Arc<[usize]>>,
    p: Vec<f64>,
    fs: earthsci_ast::ForcingSet,
}

/// Whether a program that reads the ranges `reads` (offset, length; ascending)
/// of its state may read the element `slot`: any, where they are not known.
fn may_read(reads: Option<&[(usize, usize)]>, slot: usize) -> bool {
    reads.is_none_or(|reads| {
        let after = reads.partition_point(|&(off, _)| off <= slot);
        (reads[..after].last()).is_some_and(|&(off, n)| slot < off + n)
    })
}

/// An id unlike any other this has given.
fn unique_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl Inputs {
    /// The inputs of a document of `n` parameters, `p` of each place, that may
    /// read those at `reads` (`None`: any).
    pub(crate) fn new(
        n: usize,
        p: impl Fn(usize) -> f64,
        reads: Option<&Arc<[usize]>>,
        fs: &earthsci_ast::ForcingSet,
    ) -> Inputs {
        Inputs {
            id: unique_id(),
            reads: reads.cloned(),
            p: match reads {
                Some(reads) => reads.iter().map(|&k| p(k)).collect(),
                None => (0..n).map(p).collect(),
            },
            fs: fs.clone(),
        }
    }

    /// Whether two inputs of one document are the same forcing set and, bit
    /// for bit, the same parameters.
    pub(crate) fn same(&self, other: &Inputs) -> bool {
        self.id == other.id
            || self.fs.epoch() == other.fs.epoch()
                && self.p.len() == other.p.len()
                && (self.p.iter().zip(&other.p)).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// Whether these are, in the sense of [`Self::same`], the [`Inputs::new`]
    /// of the same arguments.
    pub(crate) fn are(
        &self,
        n: usize,
        p: impl Fn(usize) -> f64,
        reads: Option<&Arc<[usize]>>,
        fs: &earthsci_ast::ForcingSet,
    ) -> bool {
        let same = |(k, x): (usize, &f64)| p(k).to_bits() == x.to_bits();
        self.fs.epoch() == fs.epoch()
            && self.p.len() == reads.map_or(n, |r| r.len())
            && match reads {
                Some(reads) => reads.iter().copied().zip(&self.p).all(same),
                None => self.p.iter().enumerate().all(same),
            }
    }

    /// Writes the values into a program's parameters `to`, whose other places
    /// the document does not read and which stay as they are.
    fn write(&self, to: &mut [f64]) {
        match &self.reads {
            Some(reads) => reads.iter().zip(&self.p).for_each(|(&k, &v)| to[k] = v),
            None => to.copy_from_slice(&self.p),
        }
    }
}

impl Request {
    /// Whether two requests of one document can be lanes of one call: the
    /// same forcing set and the same values, bit for bit, of the parameters
    /// the document reads.
    pub(crate) fn shares_call(&self, r: &Request) -> bool {
        self.inputs.same(&r.inputs)
    }

    /// The forcing set and the values of the parameters the document reads.
    fn inputs_key(&self) -> InputKey {
        let bits = self.inputs.p.iter().map(|x| x.to_bits()).collect();
        (self.inputs.fs.epoch(), bits)
    }

    /// Sets where the request evaluates: its inputs and the time.
    pub(crate) fn set_at(&mut self, inputs: &Arc<Inputs>, t: f64) {
        self.t = t;
        if self.inputs.id != inputs.id {
            self.inputs = Arc::clone(inputs);
            self.own.take();
        }
    }

    /// Gives the lane its own values of the parameters its programs hold
    /// ([`CellLanes::holding`]), in their order. The inputs have NaN in
    /// their places, so neither the lanes' keys nor a gather depends on the
    /// values.
    pub(crate) fn hold(&mut self, own: &[f64]) {
        self.aux.clear();
        self.aux.extend_from_slice(own);
    }

    /// Whether the request is one of `lanes` at `cell`.
    pub(crate) fn serves(&self, lanes: &Arc<CellLanes>, cell: &[i32]) -> bool {
        matches!(&self.target, Target::Cells { lanes: of, cell: at }
            if Arc::ptr_eq(of, lanes) && at[..] == *cell)
    }

    /// States that from here on only the elements at the places `but` of the
    /// lane's column change, so that a lane which has served the request holds
    /// the others for its next evaluation.
    pub(crate) fn keep_but(&mut self, but: Vec<usize>) {
        let id = unique_id();
        self.unchanged = Some(Unchanged { id, but });
    }

    /// Sets the element `at` of the lane's column.
    pub(crate) fn set(&mut self, at: usize, value: f64) {
        self.u[at] = value;
    }
}

/// What a request evaluates: a document of a `dt_scope` leaf's operator at
/// one of its unit's cells, or a document at one cell of a grouped
/// subcycle's group (D231).
enum Target {
    Leaf {
        ops: Arc<LaneOps>,
        doc: Doc,
        cell: usize,
    },
    Cells {
        lanes: Arc<CellLanes>,
        /// The cell's 1-based index on each of the lane sets.
        cell: Vec<i32>,
    },
}

impl Drop for Request {
    fn drop(&mut self) {
        if let Target::Cells { lanes, cell } = &mut self.target {
            let col = (std::mem::take(&mut self.u), std::mem::take(cell));
            if let Ok(mut spare) = lanes.spare.lock() {
                spare.push(col);
            }
        }
    }
}

impl Target {
    /// Whether two requests evaluate the same document (and may share a
    /// call when their forcing sets and parameters agree too).
    fn same_document(&self, other: &Target) -> bool {
        match (self, other) {
            (
                Target::Leaf {
                    ops: a, doc: da, ..
                },
                Target::Leaf {
                    ops: b, doc: db, ..
                },
            ) => Arc::ptr_eq(a, b) && da == db,
            (Target::Cells { lanes: a, .. }, Target::Cells { lanes: b, .. }) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// The cell's coordinates on the lane sets.
    fn coords(&self) -> &[i32] {
        match self {
            Target::Leaf { ops, cell, .. } => &ops.coords[*cell],
            Target::Cells { cell, .. } => cell,
        }
    }
}

impl LaneOps {
    fn doc(&self, d: Doc) -> &LaneDoc {
        match d {
            Doc::Rhs => &self.rhs,
            Doc::Jac => &self.jac,
            Doc::Ft => &self.ft.as_ref().expect("a time-derivative document").0,
        }
    }

    /// The request for cell `cell` with state `x` (one cell, species in leaf
    /// order), model state `bg`, parameters `p`, time `t`.
    fn request<T: Scalar>(
        self: &Arc<Self>,
        doc: Doc,
        cell: usize,
        x: &[T],
        bg: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<Request, String> {
        let d = self.doc(doc);
        let col = |fills: &[(usize, Source)]| -> Vec<f64> {
            fills
                .iter()
                .map(|&(_, src)| match src {
                    Source::Leaf(i) => x[i].to_f64(),
                    Source::Model(start) => bg[start + cell].to_f64(),
                    _ => unreachable!("a pool serves no reverse product"),
                })
                .collect()
        };
        let pv = |i: usize| match d.p_of[i] {
            crate::planned::ParamSource::P(k) => p[k],
            crate::planned::ParamSource::Fixed(v) => v,
        };
        let fs = d
            .array_inputs
            .forcing_set(&d.prog, self.timeline.at(t), p)?;
        Ok(Request {
            target: Target::Leaf {
                ops: Arc::clone(self),
                doc,
                cell,
            },
            u: col(&d.u_fill),
            aux: col(&d.aux_fill),
            t,
            inputs: Arc::new(Inputs::new(d.p_of.len(), pv, None, &fs)),
            own: Default::default(),
            unchanged: None,
        })
    }

    /// `out += f` at one cell through the pool's batcher (U19: the cells of
    /// one call are at their own times).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rhs_pooled<T: Scalar>(
        self: &Arc<Self>,
        b: &Batcher,
        lane: usize,
        out: &mut [T],
        cell: usize,
        x: &[T],
        bg: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let du = b.submit(lane, self.request(Doc::Rhs, cell, x, bg, p, t)?)?;
        for &(off, i) in &self.rhs_out {
            out[i] += T::from_f64(du[off]);
        }
        Ok(())
    }

    /// `out += f_t` at one cell through the pool's batcher.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ft_pooled<T: Scalar>(
        self: &Arc<Self>,
        b: &Batcher,
        lane: usize,
        out: &mut [T],
        cell: usize,
        x: &[T],
        bg: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let Some((_, outs)) = &self.ft else {
            return Ok(());
        };
        let du = b.submit(lane, self.request(Doc::Ft, cell, x, bg, p, t)?)?;
        for &(lo, i) in outs {
            out[i] += T::from_f64(du[lo]);
        }
        Ok(())
    }

    /// The Jacobian block at one cell through the pool's batcher, added into
    /// `out` (one cell's storage), in the whole-domain operator's point
    /// order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn jac_pooled<T: Scalar>(
        self: &Arc<Self>,
        b: &Batcher,
        lane: usize,
        out: &mut MatrixStorage<T>,
        cell: usize,
        x: &[T],
        bg: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let du = b.submit(lane, self.request(Doc::Jac, cell, x, bg, p, t)?)?;
        for &(lo, i, j) in &self.jac_out[cell] {
            out.add(i, j, T::from_f64(du[lo]));
        }
        Ok(())
    }
}

impl LaneDoc {
    /// Evaluates `reqs` (one document, one forcing set, equal parameters),
    /// `capacity` at a time, each lane at its own time (U19); returns each
    /// request's output column, the value of every block at its lane, or
    /// why its evaluation failed.
    ///
    /// When a batched call fails, each of its lanes is evaluated again
    /// alone, and a lane fails only if its own call fails
    /// (spec/partitioning.md §3.2): which cells share a call depends on
    /// scheduling, so a failure must not reach the other lanes of the call.
    /// (A lane program refuses lanes at different times where an observed
    /// of `t` has no per-lane form, `RhsError::MixedTimes`; alone, a lane
    /// is never at mixed times.)
    fn eval_requests(&self, reqs: &[&Request]) -> Vec<Result<Vec<f64>, String>> {
        let cap = self.lanes.capacity();
        let d = reqs.first().map_or(0, |r| r.target.coords().len());
        let nblocks = self.u_len / cap.max(1);
        let mut s = self.scratch(d);
        let mut out = Vec::with_capacity(reqs.len());
        let column = |s: &Scratch, l: usize| (0..nblocks).map(|o| s.du[o * cap + l]).collect();
        for chunk in reqs.chunks(cap.max(1)) {
            match self.eval_chunk(&mut s, chunk, d) {
                Ok(()) => out.extend((0..chunk.len()).map(|l| Ok(column(&s, l)))),
                Err(e) if chunk.len() == 1 => out.push(Err(e)),
                Err(_) => {
                    // Again by groups of lanes at one time (a lane program
                    // may refuse lanes at different times, spec/
                    // partitioning.md §3.3), and a group that still fails
                    // lane by lane (§3.1 rule 5).
                    let mut res: Vec<Option<Result<Vec<f64>, String>>> =
                        (0..chunk.len()).map(|_| None).collect();
                    let mut by_time: Vec<Vec<usize>> = Vec::new();
                    for (l, r) in chunk.iter().enumerate() {
                        match by_time
                            .iter_mut()
                            .find(|g| chunk[g[0]].t.to_bits() == r.t.to_bits())
                        {
                            Some(g) => g.push(l),
                            None => by_time.push(vec![l]),
                        }
                    }
                    for g in by_time {
                        let part: Vec<&Request> = g.iter().map(|&l| chunk[l]).collect();
                        if g.len() > 1
                            && g.len() < chunk.len()
                            && self.eval_chunk(&mut s, &part, d).is_ok()
                        {
                            LANES_REGROUPED_BY_TIME
                                .fetch_add(g.len(), std::sync::atomic::Ordering::Relaxed);
                            for (k, &l) in g.iter().enumerate() {
                                res[l] = Some(Ok(column(&s, k)));
                            }
                            continue;
                        }
                        LANES_EVALUATED_ALONE
                            .fetch_add(g.len(), std::sync::atomic::Ordering::Relaxed);
                        for (&l, r) in g.iter().zip(&part) {
                            res[l] = Some(
                                self.eval_chunk(&mut s, std::slice::from_ref(r), d)
                                    .map(|()| column(&s, 0)),
                            );
                        }
                    }
                    out.extend(res.into_iter().map(|r| r.expect("every lane served")));
                }
            }
        }
        self.pool.lock().expect("lane pool").push(s);
        out
    }

    /// One lane-program call over `chunk` (at most `capacity` requests),
    /// lane `l` the request `chunk[l]`, its output in `s.du`.
    fn eval_chunk(&self, s: &mut Scratch, chunk: &[&Request], d: usize) -> Result<(), String> {
        self.call_chunk(s, chunk, None, chunk.len(), d)
            .map_err(|e| e.text)
    }

    /// Buffers for lanes that hold nothing yet, with inputs of their own or
    /// (`own`) not.
    fn own_buffers(&self, own: bool) -> OwnBuffers {
        OwnBuffers {
            states: self.states(),
            own: own.then(|| self.own_inputs()),
        }
    }

    fn own_inputs(&self) -> OwnInputs {
        OwnInputs {
            values: self.lanes.lane_inputs(),
            held: vec![0; self.lanes.capacity()],
        }
    }

    /// Gives each lane of `own` the gathered inputs `from`, one per lane. A
    /// lane that holds its own already is left.
    fn copy_own(
        &self,
        own: &mut OwnInputs,
        from: &[&OwnLane],
    ) -> Result<(), earthsci_ast::RhsError> {
        // The arrays all lanes read are those of the last call's macro step
        // until they change; then every lane is copied again.
        for fresh in [false, true] {
            if fresh {
                *own = self.own_inputs();
            }
            let copied = from.iter().enumerate().try_for_each(|(l, f)| {
                if own.held[l] != f.id {
                    (self.lanes).copy_lane_inputs(&mut own.values, l, &f.of, f.lane)?;
                    own.held[l] = f.id;
                }
                Ok(())
            });
            if copied.is_ok() || fresh {
                return copied;
            }
        }
        unreachable!("the second pass returns")
    }

    /// [`Self::eval_chunk`] with the kind of a failure.
    /// With `kept`, the lanes hold there what an earlier call gave them, and
    /// where it has their gathered inputs they may differ in the inputs the
    /// program holds per lane. `read` of the results are read.
    fn call_chunk(
        &self,
        s: &mut Scratch,
        chunk: &[&Request],
        kept: Option<&mut OwnBuffers>,
        read: usize,
        d: usize,
    ) -> Result<(), ChunkFault> {
        let refuse = TEST_REFUSE_CELL.load(std::sync::atomic::Ordering::Relaxed);
        if refuse > 0
            && chunk.len() > 1
            && chunk.iter().any(
                |r| matches!(&r.target, Target::Cells { cell, .. } if i64::from(cell[0]) == refuse),
            )
        {
            return Err(ChunkFault {
                text: format!("test: a batched call with cell {refuse} refused"),
                mixed_times: false,
            });
        }
        let cap = self.lanes.capacity();
        let nb = chunk.len();
        let Scratch {
            ws,
            states,
            du,
            p,
            cells,
            ts,
        } = s;
        ts.clear();
        let (states, own) = match kept {
            Some(OwnBuffers { states, own }) => (states, own.as_ref().map(|own| &own.values)),
            None => (states, None),
        };
        let mut held = 0;
        for (l, r) in chunk.iter().enumerate() {
            held += usize::from(states.fill(self, cap, l, r));
            cells[l * d..(l + 1) * d].copy_from_slice(r.target.coords());
            ts.push(r.t);
        }
        // Padding lanes hold a copy of the first lane's inputs (spec/
        // partitioning.md §3.1 rule 2); the program repeats its cell and
        // time there.
        if let Some(first) = chunk.first() {
            for l in nb..cap {
                states.fill(self, cap, l, first);
            }
        }
        if held != 0 {
            LANES_KEPT.fetch_add(held, std::sync::atomic::Ordering::Relaxed);
        }
        chunk[0].inputs.write(p);
        let (u, aux, cells) = (&states.u, &states.aux, &cells[..d * nb]);
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::profile::lane_document(&self.label, read, || match own {
            None => {
                let fs = &chunk[0].inputs.fs;
                (self.lanes).eval_times_into(u, aux, p, ts, fs, cells, nb, du, ws)
            }
            Some(own) => {
                (self.lanes).eval_gathered_times_into(u, aux, own, p, ts, cells, nb, du, ws)
            }
        })
        .map_err(|e| ChunkFault {
            text: format!("EarthSciAST lane evaluation: {e}"),
            mixed_times: matches!(e, earthsci_ast::RhsError::MixedTimes { .. }),
        })
    }
}

/// How many lanes of failed batched calls were evaluated again alone, over
/// the process: how the tests see that the path was taken.
pub static LANES_EVALUATED_ALONE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// How many lanes of failed batched calls were served again in a call of
/// lanes at one time, over the process.
pub static LANES_REGROUPED_BY_TIME: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// How many lanes of calls held what their request had in an earlier call and
/// were given its changed elements alone, over the process: how the tests see
/// that the path was taken.
pub static LANES_KEPT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The largest number of lanes a lane-program call at a grouped subcycle's
/// cells has served, over the process: how the tests see that groups share
/// calls (D231).
pub static MAX_GROUP_LANES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tests only: when positive, a lane-program call at a grouped subcycle's
/// cells over more than one lane fails if a lane's cell has this first
/// index, as a lane program refuses some batches (spec/partitioning.md
/// §3.1 rule 5); the same lanes in smaller calls, or alone, succeed.
#[doc(hidden)]
pub static TEST_REFUSE_CELL: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

thread_local! {
    static MAX_CELLS_TOGETHER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOLDING_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Largest whole-column call on this thread since the previous check.
#[doc(hidden)]
pub fn take_max_cells_together() -> usize {
    MAX_CELLS_TOGETHER.with(|n| n.take())
}

pub(crate) fn count_cells_together(width: usize) {
    MAX_CELLS_TOGETHER.with(|n| n.set(n.get().max(width)));
}

/// How many calls on this thread have evaluated whole columns whose inputs
/// the program's lanes hold: how the tests see that they do.
#[doc(hidden)]
pub fn holding_calls() -> usize {
    HOLDING_CALLS.with(|n| n.get())
}

pub(crate) fn count_holding_call() {
    HOLDING_CALLS.with(|n| n.set(n.get() + 1));
}

/// How many lane-program calls at a grouped subcycle's cells were served,
/// and over how many lanes in all, over the process.
pub static GROUP_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static GROUP_LANES_SERVED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The largest number of distinct times any one lane-program call of a pool
/// has served, over the process: how the tests see that cells at different
/// times share a call (U19).
pub static MIXED_TIME_LANES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The rendezvous of one lane pool (spec/partitioning.md §3.2): each lane
/// integrates its own cell on its own thread, and every evaluation it needs
/// is posted here; when every active lane has posted one, the evaluations
/// are served together, one lane-program call per document, forcing set and
/// parameter vector, each lane at its own time (U19). A lane's result
/// depends only on its own request (the lane programs' contract), so how
/// lanes are grouped changes no value; if a batched call fails, each of its
/// lanes is evaluated again alone, and a lane fails only if its own call
/// fails, so how lanes are grouped changes no failure either.
pub struct Batcher {
    state: std::sync::Mutex<BatchState>,
    cv: std::sync::Condvar,
    /// Tests only: panic while serving an evaluation of this cell.
    test_panic_cell: Option<usize>,
    /// When set, a lane runs its own code only while it holds one of these
    /// permits, so that a batch of many lanes keeps to the run's thread
    /// count: it gives its permit back while it waits for an evaluation.
    permits: Option<Arc<Permits>>,
}

/// A counting semaphore: how many lanes may run their own code at once.
pub(crate) struct Permits {
    free: std::sync::Mutex<usize>,
    cv: std::sync::Condvar,
}

impl Permits {
    pub(crate) fn new(n: usize) -> Permits {
        Permits {
            free: std::sync::Mutex::new(n.max(1)),
            cv: std::sync::Condvar::new(),
        }
    }

    pub(crate) fn acquire(&self) {
        let mut f = self
            .free
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while *f == 0 {
            f = self
                .cv
                .wait(f)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *f -= 1;
    }

    pub(crate) fn release(&self) {
        *self
            .free
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
        self.cv.notify_one();
    }
}

struct BatchState {
    active: usize,
    pending: Vec<(usize, Request)>,
    done: Vec<Option<Result<Vec<f64>, String>>>,
    /// Set when a lane of the pool panicked: every evaluation posted after
    /// it fails, so no lane waits for one that will never post again.
    failed: Option<String>,
}

impl Batcher {
    /// A pool of `lanes` lanes, all active.
    pub(crate) fn new(lanes: usize, test_panic_cell: Option<usize>) -> Batcher {
        Batcher {
            state: std::sync::Mutex::new(BatchState {
                active: lanes,
                pending: Vec::new(),
                done: (0..lanes).map(|_| None).collect(),
                failed: None,
            }),
            cv: std::sync::Condvar::new(),
            test_panic_cell,
            permits: None,
        }
    }

    /// A batch of `lanes` lanes whose own code runs only under one of
    /// `permits` (a grouped subcycle's batch of groups, D231).
    pub(crate) fn with_permits(lanes: usize, permits: Arc<Permits>) -> Batcher {
        Batcher {
            permits: Some(permits),
            ..Batcher::new(lanes, None)
        }
    }

    /// Takes a permit to run, when the batch has permits.
    pub(crate) fn start(&self) {
        if let Some(p) = &self.permits {
            p.acquire();
        }
    }

    /// The pool's state. A lane that panicked while holding the lock leaves
    /// it poisoned; the state stays consistent (a panic in `serve` is caught
    /// and recorded in `failed` before it unwinds further), so the other
    /// lanes go on reading it.
    fn lock(&self) -> std::sync::MutexGuard<'_, BatchState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn has_pending(&self) -> bool {
        !self.lock().pending.is_empty()
    }

    fn submit(&self, lane: usize, r: Request) -> Result<Vec<f64>, String> {
        // A waiting lane runs nothing: its permit goes to another lane, and
        // it takes one again before it goes on.
        if let Some(p) = &self.permits {
            p.release();
        }
        let res = self.submit_inner(lane, r);
        if let Some(p) = &self.permits {
            p.acquire();
        }
        res
    }

    fn submit_inner(&self, lane: usize, r: Request) -> Result<Vec<f64>, String> {
        let mut st = self.lock();
        if let Some(e) = &st.failed {
            return Err(e.clone());
        }
        st.pending.push((lane, r));
        loop {
            if let Some(res) = st.done[lane].take() {
                return res;
            }
            if let Some(e) = &st.failed {
                let e = e.clone();
                st.pending.retain(|(l, _)| *l != lane);
                return Err(e);
            }
            if !st.pending.is_empty() && st.pending.len() == st.active {
                self.serve_guarded(&mut st);
                continue;
            }
            st = self
                .cv
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// The lane has no more cells, or it panicked: the pool waits for one
    /// lane fewer. Runs on every exit of a lane ([`LaneGuard`]).
    pub(crate) fn leave(&self, panicked: bool) {
        {
            let mut st = self.lock();
            st.active -= 1;
            if panicked && st.failed.is_none() {
                st.failed = Some("a lane of the pool panicked".to_string());
            }
            if st.failed.is_none() && st.active > 0 && st.pending.len() == st.active {
                self.serve_guarded(&mut st);
            }
            self.cv.notify_all();
        }
        if let Some(p) = &self.permits {
            p.release();
        }
    }

    /// Serves the pending evaluations and wakes the lanes. A panic while
    /// serving fails every pending evaluation and the pool, wakes the other
    /// lanes, and then goes on unwinding in the serving lane.
    fn serve_guarded(&self, st: &mut BatchState) {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(c) = self.test_panic_cell {
                if st
                    .pending
                    .iter()
                    .any(|(_, r)| matches!(r.target, Target::Leaf { cell, .. } if cell == c))
                {
                    panic!("test: a panic serving cell {c}");
                }
            }
            Self::serve(st)
        }));
        if let Err(p) = r {
            let e = "a lane pool's evaluation panicked".to_string();
            st.failed = Some(e.clone());
            for (lane, _) in std::mem::take(&mut st.pending) {
                st.done[lane] = Some(Err(e.clone()));
            }
            self.cv.notify_all();
            std::panic::resume_unwind(p);
        }
        self.cv.notify_all();
    }

    fn serve(st: &mut BatchState) {
        let pending = std::mem::take(&mut st.pending);
        for (&(lane, _), col) in pending.iter().zip(served_requests(&pending)) {
            st.done[lane] = Some(col);
        }
    }
}

/// Serves the evaluations `pending` (each a lane's request), one
/// lane-program call per document, forcing set and parameter vector, each
/// lane at its own time (U19); leaves each request's output column, or why
/// its evaluation failed, in `lists.results` in `pending`'s order. Groups are in order of their
/// first request and requests in lane order, so which lanes share a call is
/// the same whoever serves them; a lane's value depends only on its own
/// request either way (spec/partitioning.md §3.1 rules 4 and 5).
fn serve_requests(pending: &[(usize, Request)], lists: &mut ServeLists) {
    let order = &mut lists.order;
    order.clear();
    order.extend(0..pending.len());
    // The places themselves last, which keeps the order of a lane's requests.
    order.sort_unstable_by_key(|&k| (pending[k].0, k));
    lists.groups.fill(pending, order.iter().copied(), |q, r| {
        q.target.same_document(&r.target) && q.shares_call(r)
    });
    let out = &mut lists.results;
    out.clear();
    out.resize_with(pending.len(), || None);
    let mut times = std::mem::take(&mut lists.times);
    for g in lists.groups.iter() {
        let first = &pending[g[0]].1;
        times.clear();
        times.extend(g.iter().map(|&k| pending[k].1.t.to_bits()));
        times.sort_unstable();
        times.dedup();
        MIXED_TIME_LANES.fetch_max(times.len(), std::sync::atomic::Ordering::Relaxed);
        let mut reqs: Vec<&Request> = emptied(std::mem::take(&mut lists.calls));
        reqs.extend(g.iter().map(|&k| &pending[k].1));
        let res = match &first.target {
            Target::Leaf { ops, doc, .. } => ops.doc(*doc).eval_requests(&reqs),
            Target::Cells { lanes, .. } => lanes.eval_requests(&reqs),
        };
        lists.calls = emptied(reqs);
        for (&k, col) in g.iter().zip(res) {
            out[k] = Some(col);
        }
    }
    lists.times = times;
}

/// The results of [`serve_requests`] where no round keeps its lists.
fn served_requests(pending: &[(usize, Request)]) -> Vec<Result<Vec<f64>, String>> {
    let mut lists = ServeLists::default();
    serve_requests(pending, &mut lists);
    let results = lists.results.into_iter();
    results.map(|r| r.expect("every request served")).collect()
}

/// Requests in groups that each share a call.
#[derive(Default)]
struct RequestGroups {
    /// The requests' places, one group after the other.
    places: Vec<usize>,
    /// Where each group ends in `places`.
    ends: Vec<usize>,
}

impl RequestGroups {
    /// Groups the requests `pending`, taken by their places in `order`: a
    /// request joins the first group whose first request is the `same`.
    fn fill(
        &mut self,
        pending: &[(usize, Request)],
        order: impl Iterator<Item = usize>,
        same: impl Fn(&Request, &Request) -> bool,
    ) {
        self.places.clear();
        self.ends.clear();
        for k in order {
            let with = |g: &[usize]| same(&pending[g[0]].1, &pending[k].1);
            let of = self.iter().position(with);
            match of {
                Some(g) => {
                    self.places.insert(self.ends[g], k);
                    self.ends[g..].iter_mut().for_each(|end| *end += 1);
                }
                None => {
                    self.places.push(k);
                    self.ends.push(self.places.len());
                }
            }
        }
    }

    fn iter(&self) -> impl Iterator<Item = &[usize]> {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        starts
            .zip(&self.ends)
            .map(|(from, &to)| &self.places[from..to])
    }
}

/// The most lanes with parameters of their own that a direct driver's call
/// has had, over the process, in debug builds: how the tests see that they
/// share calls.
pub static OWN_PARAMETER_LANES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// How often lanes differed in inputs that no program at hand holds per lane
/// ([`CellLanes::share`]), over the process: how the tests see that what a
/// lane holds of its own ([`CellLanes::holding`]) is no such difference.
#[doc(hidden)]
pub static LANES_DIFFERED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// [`serve_requests`] for the lanes of a direct driver, whose parameters may
/// differ in what a program can hold per lane ([`CellLanes::share`]), such as
/// the length of the lane's own step. A shared call that fails where no lane
/// fails alone is at fault itself (spec/partitioning.md §3.5): the first is
/// left for [`crate::planned::wide::take_broken`], which ends the run.
fn serve_lanes(pending: &[(usize, Request)], batch: Option<usize>, lists: &mut ServeLists) {
    let same = |q: &Request, r: &Request| match &q.target {
        Target::Cells { lanes, .. } => q.target.same_document(&r.target) && lanes.share(q, r),
        Target::Leaf { .. } => false,
    };
    lists.groups.fill(pending, 0..pending.len(), same);
    let (out, columns) = (&mut lists.results, &mut lists.columns);
    out.clear();
    out.resize_with(pending.len(), || None);
    for g in lists.groups.iter() {
        let mut calls: Vec<&Request> = emptied(std::mem::take(&mut lists.calls));
        calls.extend(g.iter().map(|&k| &pending[k].1));
        let first = calls[0];
        let Target::Cells { lanes, .. } = &first.target else {
            unreachable!("a direct driver's evaluations are at groups' cells")
        };
        if cfg!(debug_assertions) {
            crate::debug_checks::run(|| {
                let held = |r: &Request| r.aux.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                let mut own: Vec<_> = calls.iter().map(|r| (r.inputs_key(), held(r))).collect();
                own.sort_unstable();
                own.dedup();
                OWN_PARAMETER_LANES.fetch_max(own.len(), std::sync::atomic::Ordering::Relaxed);
            });
        }
        // The masked lanes repeat one that asks, and their results are not
        // read.
        calls.resize(batch.unwrap_or(0).max(g.len()), first);
        lanes.eval_strict(&calls, g.len(), &mut |l, column| {
            out[g[l]] = Some(match column {
                Ok((du, stride, lane)) => {
                    let mut of = columns.pop().unwrap_or_default();
                    of.clear();
                    of.extend(du.iter().skip(lane).step_by(stride));
                    Ok(of)
                }
                Err(fault) => {
                    if !fault.alone {
                        let cells = calls[l].target.coords();
                        crate::planned::wide::broken(&lanes.source.label, cells, &fault.text);
                    }
                    Err(fault.text)
                }
            });
        });
        lists.calls = emptied(calls);
    }
}

/// Leaves a lane's pool when the lane's thread ends, however it ends: on a
/// panic the pool fails, so that the other lanes stop waiting for this one
/// and the panic reaches the executor's scope.
pub(crate) struct LaneGuard(pub Option<Arc<Batcher>>);

impl Drop for LaneGuard {
    fn drop(&mut self) {
        if let Some(b) = &self.0 {
            b.leave(std::thread::panicking());
        }
    }
}

/// The default sizes of the lane-program calls a grouped subcycle's
/// evaluations are served in ([`CallSizes`]).
pub const DEFAULT_CALL_SIZES: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

/// What a call costs besides its lanes, in lanes ([`CallSizes::cover`]).
const CALL_LANES: usize = 16;

/// The sizes, in lanes, of the calls that serve the evaluations of a
/// grouped subcycle's groups together (D231, D232, D252): one setting for
/// every document of a plan ([`crate::forcing::DataOptions::call_sizes`]). A call is
/// computed whole, its spare lanes repeating a real lane's inputs (spec/
/// partitioning.md §3.1 rule 2), so the sizes change no result. A document's
/// program of a size is built the first time a call of that size is made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallSizes {
    sizes: Arc<[usize]>,
    /// Index of the first call for each remainder below the largest size.
    first: Arc<[usize]>,
}

impl Default for CallSizes {
    fn default() -> CallSizes {
        static DEFAULT: std::sync::LazyLock<CallSizes> =
            std::sync::LazyLock::new(|| CallSizes::new(&DEFAULT_CALL_SIZES).unwrap());
        DEFAULT.clone()
    }
}

impl CallSizes {
    /// The sizes `sizes`, in any order; refuses none at all and a size of 0.
    pub fn new(sizes: &[usize]) -> Result<CallSizes, String> {
        if sizes.is_empty() || sizes.contains(&0) {
            return Err(format!(
                "the call sizes {sizes:?}: give at least one, each of 1 lane or more"
            ));
        }
        let mut v = sizes.to_vec();
        v.sort_unstable();
        v.dedup();
        let max = v[v.len() - 1];
        let mut first = Vec::new();
        if v.len() > 1 {
            first.resize(max, 0);
            let mut cost = vec![0; max];
            for n in 1..max {
                let up = v.partition_point(|&size| size < n);
                first[n] = up;
                cost[n] = CALL_LANES + v[up];
                // Prefer one padded call on ties, then the largest full call.
                for k in (0..up).rev() {
                    let split = CALL_LANES + v[k] + cost[n - v[k]];
                    if split < cost[n] {
                        first[n] = k;
                        cost[n] = split;
                    }
                }
            }
        }
        Ok(CallSizes {
            sizes: v.into(),
            first: first.into(),
        })
    }

    /// The sizes, ascending.
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// The calls that serve `n` lanes, as positions in [`Self::sizes`]:
    /// calls of the largest size while they are full, then either one call
    /// that holds the rest, its spare lanes padded, or a full smaller call
    /// and the calls for what is left, whichever costs less. A call is taken
    /// to cost [`CALL_LANES`] lanes besides its own: a document's calls grow
    /// far more slowly than their lanes (MOSAIC's equilibrium residual takes
    /// 241, 270, 401 and 701 µs at 8, 16, 32 and 64 lanes).
    fn cover(&self, mut n: usize) -> impl Iterator<Item = usize> + '_ {
        let last = self.sizes.len() - 1;
        std::iter::from_fn(move || {
            if n == 0 {
                return None;
            }
            let k = if last == 0 || n >= self.sizes[last] {
                last
            } else {
                self.first[n]
            };
            n = n.saturating_sub(self.sizes[k]);
            Some(k)
        })
    }
}

/// A document evaluated at one cell per lane over a grouped subcycle's
/// group sets (D231): the `Columns` lane programs of the cell program the
/// group would call alone (EarthSciAST's `cell_program` is the same lane
/// program with a gather from one whole-domain state), at the sizes of
/// [`CallSizes`], and where each lane's column lies in a whole-domain
/// buffer. Each lane is gathered from its own group's state, so groups at
/// different times and states share a call.
pub(crate) struct CellLanes {
    sizes: CallSizes,
    /// The program of each size, every one with the same lane layout, built
    /// on first use from `source`; `None` inside when its layout is another.
    docs: Vec<std::sync::OnceLock<Option<LaneDoc>>>,
    source: LaneSource,
    /// The places of the scalar parameters the document may read, when they are
    /// known.
    parameter_reads: Option<Arc<[usize]>>,
    /// Per input element the document may read (all of a cell's where that is
    /// not known), in fill order: its slot at the cell origin and
    /// its block (an index into `axes`).
    gather: Vec<(usize, usize)>,
    /// Per element of a written block that the document's reader takes: its
    /// lane element, its slot at the cell origin and its block.
    scatter: Vec<(usize, usize, usize)>,
    /// Per lane block, the whole-domain stride and storage origin of each
    /// lane set's axis.
    axes: Vec<Vec<(usize, i64)>>,
    /// The columns and cells of the requests that have ended, which later ones
    /// fill again.
    spare: Mutex<Vec<(Vec<f64>, Vec<i32>)>>,
    /// The cell's index range on each lane set.
    extents: Vec<(i64, i64)>,
    /// Set once a program has refused lanes at different times.
    one_time: std::sync::atomic::AtomicBool,
    /// The programs whose lanes may differ in parameters and forcing.
    columns: Mutex<Columns>,
    /// The lanes that hold some of the document's parameters
    /// ([`CellLanes::holding`]), by their places.
    holding: Mutex<Vec<HoldingLanes>>,
}

/// The places of the parameters some lanes hold, and those lanes, when a
/// program holds them.
type HoldingLanes = (Vec<usize>, Option<Arc<CellLanes>>);

/// The lane programs of a document whose lanes may belong to columns that
/// differ in some of its parameters and run-time arrays (spec/partitioning.md
/// §3.3).
#[derive(Default)]
struct Columns {
    /// The parameters and arrays found to differ between the lanes of a call,
    /// which the programs hold per lane. Nothing else is, since what all
    /// lanes share costs a call less.
    names: Vec<String>,
    programs: Option<Arc<ColumnPrograms>>,
    /// Names no program could be built with: such lanes share no call.
    refused: Vec<Vec<String>>,
    /// The pairs of parameter vectors and forcing sets found to differ in
    /// nothing but `names`.
    alike: std::collections::HashSet<(InputKey, InputKey)>,
    /// Those met, by [`Inputs::id`], and whether their lanes share calls.
    met: HashMap<(u64, u64), bool>,
}

/// A parameter vector's bits and a forcing set's epoch, which is the only
/// one of the process.
type InputKey = (u64, Vec<u64>);

struct ColumnPrograms {
    /// [`unique_id`].
    id: u64,
    source: LaneSource,
    docs: Vec<std::sync::OnceLock<Option<LaneDoc>>>,
    gathered: Mutex<Gathered>,
}

/// What the lanes read of their own at each cell, by parameter vector and
/// forcing set, the oldest first.
#[derive(Default)]
struct Gathered {
    /// Scratch in program order. Only the parameters read are overwritten.
    p: Vec<f64>,
    of: Vec<(InputKey, HashMap<Vec<i32>, OwnLane>)>,
    /// The most columns one call has gathered for.
    most: usize,
    next: u64,
}

impl Gathered {
    fn prepare_parameters(&mut self, inputs: &Inputs, len: usize) {
        self.p.resize(len, 0.0);
        inputs.write(&mut self.p);
    }
}

/// One lane's gathered inputs: lane `lane` of `of`. `id` is unlike that of
/// any other in the document.
#[derive(Clone)]
struct OwnLane {
    of: Arc<LaneInputs>,
    lane: usize,
    id: u64,
}

/// A document's lane program takes lanes at one time only.
struct MixedTimes;

/// A lane's column of a call's result: element `o` is `du[o * stride + lane]`
/// of `(du, stride, lane)`.
pub(crate) type LaneColumn<'a> = (&'a [f64], usize, usize);

/// Why a lane has no result of a shared call ([`CellLanes::eval_strict`]).
pub(crate) struct LaneFault {
    pub(crate) text: String,
    /// It fails in a call of its own too. Otherwise the shared call is at
    /// fault.
    pub(crate) alone: bool,
}

/// What a shared call that failed where no lane of it fails alone is
/// reported with.
pub(crate) fn shared_call_fault(what: &str, text: &str) -> String {
    format!(
        "{what} failed in a call shared with other groups ({text}) and succeeded alone: the shared call does not have the bits of the group alone"
    )
}

/// [`shared_call_fault`] of the document `label` at one of several columns.
pub(crate) fn shared_columns_fault(label: &str, text: &str) -> String {
    format!(
        "the document {label} failed in a call shared with other columns ({text}) and succeeded alone: the two ways of evaluating it disagree"
    )
}

thread_local! {
    static FAIL_TOGETHER: std::cell::Cell<Option<(&'static str, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Tests only: makes the shared calls of whole columns on this thread, of the
/// documents whose names start so, report a failure for the column at this
/// place in the call.
#[doc(hidden)]
pub fn test_fail_together(at: Option<(&'static str, usize)>) {
    FAIL_TOGETHER.with(|c| c.set(at));
}

pub(crate) fn fails_together(label: &str, place: usize) -> bool {
    let at = FAIL_TOGETHER.with(|c| c.get());
    at.is_some_and(|(name, k)| k == place && label.starts_with(name))
}

/// Why a lane-program call gave no values.
struct ChunkFault {
    text: String,
    /// It refused lanes at different times, whatever their inputs.
    mixed_times: bool,
}

/// What a document's lane program of a further size is built from.
struct LaneSource {
    label: String,
    prog: Arc<Program>,
    p_of: Vec<crate::planned::ParamSource>,
    array_inputs: Arc<crate::planned::ArrayInputs>,
    kind: LaneKind,
    fill: Vec<(usize, Source)>,
    /// The first size's lane layout.
    layout: earthsci_ast::LaneLayout,
    /// What each lane has of its own ([`Columns`]).
    names: Vec<String>,
    /// The scalar parameters each lane holds beside its state
    /// ([`CellLanes::holding`]).
    held: Vec<String>,
}

/// How many pairs of inputs [`Columns::alike`] remembers.
const KEPT_PAIRS: usize = 4096;

impl ColumnPrograms {
    /// Finds each request's own inputs ([`Request::own`]), gathered the first
    /// time its parameters, forcing set and cell are met.
    fn gather(&self, reqs: &[&Request], sizes: &CallSizes) -> Result<(), String> {
        let found = |r: &&&Request| matches!(&*r.own.borrow(), Some((id, _)) if *id == self.id);
        let reqs: Vec<&Request> = reqs.iter().filter(|r| !found(r)).copied().collect();
        if reqs.is_empty() {
            return Ok(());
        }
        let mut kept = self.gathered.lock().expect("gathered lane inputs");
        let kept = &mut *kept;
        let mut place: Vec<usize> = Vec::with_capacity(reqs.len());
        let mut last: Option<(&Request, usize)> = None;
        let mut met = 0;
        for r in &reqs {
            let at = match last {
                Some((q, at)) if q.shares_call(r) => at,
                _ => {
                    met += 1;
                    let key = r.inputs_key();
                    (kept.of.iter().position(|(k, _)| *k == key)).unwrap_or_else(|| {
                        kept.of.push((key, HashMap::new()));
                        kept.of.len() - 1
                    })
                }
            };
            last = Some((r, at));
            place.push(at);
        }
        for at in 0..kept.of.len() {
            let mut pending = std::collections::HashSet::new();
            let mut new: Vec<&Request> = Vec::new();
            for (r, _) in reqs.iter().zip(&place).filter(|(_, &p)| p == at) {
                let cell = r.target.coords();
                if !kept.of[at].1.contains_key(cell) && pending.insert(cell) {
                    new.push(r);
                }
            }
            let Some(first) = new.first() else {
                continue;
            };
            kept.prepare_parameters(&first.inputs, self.source.p_of.len());
            let mut done = 0;
            for k in sizes.cover(new.len()) {
                let doc = (self.docs[k].get_or_init(|| self.source.build(sizes.sizes()[k])))
                    .as_ref()
                    .ok_or("a lane program has another layout at another size")?;
                let part = &new[done..(done + doc.lanes.capacity()).min(new.len())];
                done += part.len();
                let cells: Vec<i32> = (part.iter())
                    .flat_map(|r| r.target.coords().iter().copied())
                    .collect();
                let mut own = doc.lanes.lane_inputs();
                let (inputs, t) = (&*part[0].inputs, part[0].t);
                (doc.lanes)
                    .gather_lane_inputs(&mut own, &kept.p, t, &inputs.fs, &cells, part.len())
                    .map_err(|e| format!("EarthSciAST lane inputs: {e}"))?;
                let own = Arc::new(own);
                for (lane, r) in part.iter().enumerate() {
                    kept.next += 1;
                    let lane = OwnLane {
                        of: Arc::clone(&own),
                        lane,
                        id: kept.next,
                    };
                    kept.of[at].1.insert(r.target.coords().to_vec(), lane);
                }
            }
        }
        for (r, &at) in reqs.iter().zip(&place) {
            let own = kept.of[at].1[r.target.coords()].clone();
            r.own.replace(Some((self.id, own)));
        }
        // Those of the last macro step and of this one.
        kept.most = kept.most.max(met);
        let keep = 2 * kept.most.max(4);
        if kept.of.len() > 2 * keep {
            kept.of.drain(..kept.of.len() - keep);
        }
        Ok(())
    }
}

/// Which lane of which call each request of an evaluation takes, when the
/// lanes keep something between calls: the one that holds the request's
/// unchanged elements or its gathered inputs since an earlier call, where there
/// is one, so that they are not copied again. A lane's result does not depend
/// on its place (spec/partitioning.md §3.1 rule 4).
struct Placing<'r> {
    reqs: &'r [&'r Request],
    /// Per request, its gathered inputs, where the lanes have their own.
    own: Vec<OwnLane>,
    /// The request by the id of its unchanged elements and by that of its
    /// gathered inputs.
    by_unchanged: HashMap<u64, usize>,
    by_own: HashMap<u64, usize>,
    placed: Vec<bool>,
    /// The buffers of one size's calls, those with the most of the requests
    /// first, the calls made with them, and the requests in the order in
    /// which they fill lanes that hold none: first those that are in no
    /// buffers, then those of the last buffers.
    pool: BufferPool,
    calls: usize,
    fill: std::ops::Range<usize>,
}

#[derive(Default)]
struct BufferPool {
    buffers: Vec<OwnBuffers>,
    sort: SortScratch,
    home: Vec<usize>,
    order: Vec<usize>,
}

#[derive(Default)]
struct SortScratch {
    dest: Vec<usize>,
    next: Vec<usize>,
}

/// Stable counting sort, largest key first. Both placement keys are bounded
/// by the number of lanes or buffers, so each pass takes linear work.
fn descending_by_key<T>(
    scratch: &mut SortScratch,
    items: &mut [T],
    max: usize,
    key: impl FnMut(&T) -> usize,
) {
    if items.len() < 2 {
        return;
    }
    let SortScratch { dest, next } = scratch;
    dest.clear();
    dest.extend(items.iter().map(key));
    if dest.windows(2).all(|w| w[0] >= w[1]) {
        return;
    }
    next.clear();
    next.resize(max + 1, 0);
    for &k in dest.iter() {
        next[k] += 1;
    }
    let mut start = 0;
    for count in next.iter_mut().rev() {
        start += std::mem::replace(count, start);
    }
    // Assign destinations in input order so ties keep their order.
    for k in dest.iter_mut() {
        let slot = &mut next[*k];
        *k = *slot;
        *slot += 1;
    }
    for i in 0..items.len() {
        while dest[i] != i {
            let j = dest[i];
            items.swap(i, j);
            dest.swap(i, j);
        }
    }
}

impl<'r> Placing<'r> {
    /// With `gathered`, each request's gathered inputs are found
    /// ([`ColumnPrograms::gather`]).
    fn new(reqs: &'r [&'r Request], gathered: bool) -> Self {
        let own: Vec<OwnLane> = (reqs.iter().filter(|_| gathered))
            .map(|r| r.own.borrow().as_ref().expect("gathered").1.clone())
            .collect();
        // A masked lane repeats a request, whose first lane has the place.
        let by_own = (own.iter().enumerate().rev())
            .map(|(e, o)| (o.id, e))
            .collect();
        let by_unchanged = (reqs.iter().enumerate().rev())
            .filter_map(|(e, r)| Some((r.unchanged.as_ref()?.id, e)))
            .collect();
        Placing {
            reqs,
            own,
            by_unchanged,
            by_own,
            placed: vec![false; reqs.len()],
            pool: BufferPool::default(),
            calls: 0,
            fill: 0..0,
        }
    }

    /// The request whose unchanged elements lane `l` of `b` holds.
    fn unchanged_at(&self, b: &OwnBuffers, l: usize) -> Option<usize> {
        self.by_unchanged.get(&b.states.held[l]).copied()
    }

    /// The request whose gathered inputs lane `l` of `b` holds.
    fn own_at(&self, b: &OwnBuffers, l: usize) -> Option<usize> {
        self.by_own.get(&b.own.as_ref()?.held[l]).copied()
    }

    /// The request lane `l` of `b` holds something of, the unchanged elements
    /// before the gathered inputs.
    fn held_at(&self, b: &OwnBuffers, l: usize) -> Option<usize> {
        self.unchanged_at(b, l).or_else(|| self.own_at(b, l))
    }

    fn held<'a>(&'a self, b: &'a OwnBuffers) -> impl Iterator<Item = usize> + 'a {
        (0..b.states.held.len()).filter_map(move |l| self.held_at(b, l))
    }

    /// Takes the buffers of `doc`, for the calls that follow.
    fn take(&mut self, doc: &LaneDoc) {
        self.calls = 0;
        let mut pool = std::mem::take(&mut *doc.own.lock().expect("lane buffers"));
        let BufferPool {
            buffers,
            sort,
            home,
            order,
        } = &mut pool;
        descending_by_key(sort, buffers, doc.lanes.capacity(), |b| {
            self.held(b).filter(|&e| !self.placed[e]).count()
        });
        home.clear();
        home.resize(self.reqs.len(), buffers.len());
        for (k, b) in buffers.iter().enumerate() {
            for e in self.held(b) {
                home[e] = home[e].min(k);
            }
        }
        order.clear();
        order.extend((0..self.reqs.len()).filter(|&e| !self.placed[e]));
        descending_by_key(sort, order, buffers.len(), |&e| home[e]);
        self.fill = 0..order.len();
        self.pool = pool;
    }

    /// Returns the buffers to `doc`.
    fn give_back(&mut self, doc: &LaneDoc) {
        let mut pool = doc.own.lock().expect("lane buffers");
        if pool.buffers.is_empty() {
            std::mem::swap(&mut *pool, &mut self.pool);
        } else {
            pool.buffers.append(&mut self.pool.buffers);
        }
    }

    /// Places the next `n` requests in a call of `doc`: per lane the request,
    /// `None` for a spare lane.
    fn call(&mut self, doc: &LaneDoc, n: usize) -> Vec<Option<usize>> {
        if self.calls == self.pool.buffers.len() {
            self.pool
                .buffers
                .push(doc.own_buffers(!self.own.is_empty()));
        }
        let b = &self.pool.buffers[self.calls];
        self.calls += 1;
        let mut left = n;
        let mut lanes = vec![None; b.states.held.len()];
        for at in [Self::unchanged_at, Self::own_at] {
            for (l, lane) in lanes.iter_mut().enumerate() {
                if left == 0 {
                    break;
                }
                if lane.is_some() {
                    continue;
                }
                if let Some(e) = at(self, b, l).filter(|&e| !self.placed[e]) {
                    (*lane, self.placed[e]) = (Some(e), true);
                    left -= 1;
                }
            }
        }
        for lane in lanes.iter_mut().filter(|l| l.is_none()).take(left) {
            let e = (self
                .fill
                .by_ref()
                .map(|i| self.pool.order[i])
                .find(|&e| !self.placed[e]))
            .expect("one request is left");
            (*lane, self.placed[e]) = (Some(e), true);
        }
        lanes
    }

    /// Makes the call of `doc` with `lanes` as [`Self::call`] placed them. A
    /// spare lane repeats a request of the evaluation of which it holds
    /// something, else one of the call.
    fn run(
        &mut self,
        doc: &LaneDoc,
        s: &mut Scratch,
        lanes: &[Option<usize>],
        d: usize,
    ) -> Result<(), ChunkFault> {
        let b = &self.pool.buffers[self.calls - 1];
        let one = *lanes.iter().flatten().next().expect("a call has a lane");
        let all: Vec<usize> = (lanes.iter().enumerate())
            .map(|(l, lane)| lane.or_else(|| self.held_at(b, l)).unwrap_or(one))
            .collect();
        let b = &mut self.pool.buffers[self.calls - 1];
        if let Some(own) = &mut b.own {
            let from: Vec<&OwnLane> = all.iter().map(|&e| &self.own[e]).collect();
            doc.copy_own(own, &from).map_err(|e| ChunkFault {
                text: format!("EarthSciAST lane inputs: {e}"),
                mixed_times: false,
            })?;
        }
        let chunk: Vec<&Request> = all.iter().map(|&e| self.reqs[e]).collect();
        let read = lanes.iter().flatten().count();
        doc.call_chunk(s, &chunk, Some(b), read, d)
    }
}

impl LaneSource {
    /// The source of the programs that hold `names` per lane.
    fn with_names(&self, names: &[String]) -> LaneSource {
        LaneSource {
            label: self.label.clone(),
            prog: self.prog.clone(),
            p_of: self.p_of.clone(),
            array_inputs: self.array_inputs.clone(),
            kind: self.kind.clone(),
            fill: self.fill.clone(),
            layout: self.layout.clone(),
            names: names.to_vec(),
            held: self.held.clone(),
        }
    }

    fn wrap(&self, lanes: LaneProgram) -> LaneDoc {
        let (u_len, aux_len) = (lanes.layout().u_len, lanes.layout().aux_len);
        let held = lanes.layout().aux.iter();
        let aux_fill = held.map(|b| (b.offset, Source::Leaf(0))).collect();
        LaneDoc {
            label: self.label.clone(),
            u_len,
            aux_len,
            lanes,
            prog: self.prog.clone(),
            p_of: self.p_of.clone(),
            array_inputs: self.array_inputs.clone(),
            u_fill: self.fill.clone(),
            aux_fill,
            pool: Mutex::new(Vec::new()),
            own: Mutex::default(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// The program of `cap` lanes, when its layout is the first size's.
    fn build(&self, cap: usize) -> Option<LaneDoc> {
        let build = || {
            let prog = self.prog.program();
            (prog.lanes_with_scalars(self.kind.clone(), cap, &self.names, &self.held)).ok()
        };
        let at = crate::profile::At::LaneBuild;
        let lanes = crate::profile::document(&self.label, at, 0, build)?;
        let (l, first) = (lanes.layout(), &self.layout);
        let same = l.aux.iter().map(|b| &b.name).eq(&self.held)
            && l.u.len() == first.u.len()
            && l.u
                .iter()
                .zip(&first.u)
                .all(|(a, b)| a.name == b.name && a.offset == b.offset)
            && l.u_len / l.capacity == first.u_len / first.capacity;
        same.then(|| self.wrap(lanes))
    }
}

impl CellLanes {
    /// The lane programs of `doc` over `sets`, one of each of the plan's
    /// call sizes, or `None` where the document has none (a rule reads
    /// another cell along a set, a block without a set, a block with an
    /// auxiliary input).
    pub(crate) fn new(doc: &Document, sets: &[String]) -> Option<Arc<CellLanes>> {
        doc.whole_field().ok()?;
        let prog = doc.prog.program();
        let kind = LaneKind::Columns {
            sets: sets.to_vec(),
        };
        let sizes = doc.timeline.call_sizes();
        let lanes = prog.lanes(kind.clone(), sizes.sizes()[0]).ok()?;
        let layout = lanes.layout().clone();
        if !layout.aux.is_empty() {
            return None;
        }
        let whole = prog.layout();
        let writes: std::collections::HashSet<&str> =
            prog.writes().iter().map(String::as_str).collect();
        // A lane's result does not depend on the elements the whole program
        // does not read, since it is that program's result at the cell: they
        // are neither gathered nor compared, and stay as they are in a call's
        // buffers.
        let reads = prog.state_reads();
        let mut gather = Vec::new();
        let mut fill: Vec<(usize, Source)> = Vec::new();
        let mut scatter = Vec::new();
        let mut axes = Vec::new();
        let mut extents = vec![(1i64, 0i64); sets.len()];
        for b in &layout.u {
            let wb = whole.block(&b.name)?;
            let mut cell_axes = vec![(0usize, 0i64); sets.len()];
            let mut inner: Vec<(usize, i64, i64)> = Vec::new();
            for (d, set) in wb.sets.iter().enumerate() {
                let (lo, hi) = wb.storage[d];
                match sets.iter().position(|s| s == set) {
                    Some(k) => {
                        cell_axes[k] = (wb.strides[d], lo);
                        extents[k] = (lo, hi);
                    }
                    None => inner.push((wb.strides[d], lo, hi)),
                }
            }
            if sets.iter().any(|s| !wb.sets.contains(s)) {
                return None;
            }
            // The column, first inner axis fastest (the lane layout's order).
            let mut column = vec![wb.base];
            for &(stride, lo, hi) in &inner {
                let n = (hi - lo + 1).max(0) as usize;
                let mut next = Vec::with_capacity(column.len() * n);
                for j in 0..n {
                    next.extend(column.iter().map(|&c| c + j * stride));
                }
                column = next;
            }
            if column.len() != b.extents.iter().product::<usize>().max(1) {
                return None;
            }
            let k = axes.len();
            axes.push(cell_axes);
            let written = writes.contains(b.name.as_str());
            for (e, &slot) in column.iter().enumerate() {
                if may_read(reads.as_deref(), slot) {
                    gather.push((slot, k));
                    fill.push((b.offset + e, Source::Leaf(0)));
                }
                if written && doc.hands_back(slot) {
                    scatter.push((b.offset + e, slot, k));
                }
            }
        }
        let source = LaneSource {
            label: doc.label.clone(),
            prog: doc.prog.clone(),
            p_of: doc.p_index.clone(),
            array_inputs: doc.array_inputs.clone(),
            kind,
            fill,
            layout,
            names: Vec::new(),
            held: Vec::new(),
        };
        let docs: Vec<_> = sizes
            .sizes()
            .iter()
            .map(|_| std::sync::OnceLock::new())
            .collect();
        let _ = docs[0].set(Some(source.wrap(lanes)));
        Some(Arc::new(CellLanes {
            sizes,
            docs,
            parameter_reads: source.prog.program().parameter_reads().map(Arc::from),
            source,
            gather,
            scatter,
            axes,
            spare: Mutex::default(),
            extents,
            one_time: std::sync::atomic::AtomicBool::new(false),
            columns: Mutex::default(),
            holding: Mutex::default(),
        }))
    }

    /// These lanes with each its own value of the document's parameters at
    /// the places `held` (ascending), as a step length bound for each of them:
    /// a request gives its values ([`Request::hold`]), and lanes that differ
    /// in nothing else share a call. `None` when no program holds them.
    pub(crate) fn holding(&self, held: &[usize]) -> Option<Arc<CellLanes>> {
        let mut kept = self.holding.lock().expect("lanes with their own scalars");
        if let Some((_, lanes)) = kept.iter().find(|(k, _)| k == held) {
            return lanes.clone();
        }
        let parameters = self.source.prog.program().parameters();
        let mut source = self.source.with_names(&[]);
        source.held = (held.iter().map(|&k| parameters[k].name.clone())).collect();
        let lanes = source.build(self.sizes.sizes()[0]).map(|first| {
            let docs: Vec<_> = (self.sizes.sizes().iter())
                .map(|_| std::sync::OnceLock::new())
                .collect();
            let _ = docs[0].set(Some(first));
            Arc::new(CellLanes {
                sizes: self.sizes.clone(),
                docs,
                source,
                parameter_reads: self.parameter_reads.clone(),
                gather: self.gather.clone(),
                scatter: self.scatter.clone(),
                axes: self.axes.clone(),
                spare: Mutex::default(),
                extents: self.extents.clone(),
                one_time: std::sync::atomic::AtomicBool::new(false),
                columns: Mutex::default(),
                holding: Mutex::default(),
            })
        });
        kept.push((held.to_vec(), lanes.clone()));
        lanes
    }

    /// Whether two requests of the document can be lanes of one call: they
    /// have the same parameters and forcing set, or differ in what a program
    /// can hold per lane.
    pub(crate) fn share(&self, a: &Request, b: &Request) -> bool {
        if a.shares_call(b) {
            return true;
        }
        let ids = (a.inputs.id, b.inputs.id);
        let mut columns = self.columns.lock().expect("column programs");
        if let Some(&shared) = columns.met.get(&ids) {
            return shared;
        }
        let shared = self.share_programs(&mut columns, a, b);
        if columns.met.len() >= KEPT_PAIRS {
            columns.met.clear();
        }
        columns.met.insert(ids, shared);
        shared
    }

    /// Whether the columns' programs hold per lane everything `a` and `b`
    /// differ in, after making them do so where they can.
    fn share_programs(&self, columns: &mut Columns, a: &Request, b: &Request) -> bool {
        let pair = (a.inputs_key(), b.inputs_key());
        if columns.alike.contains(&pair) {
            return columns.programs.is_some();
        }
        let prog = self.source.prog.program();
        let mut names = columns.names.clone();
        for (at, (x, y)) in a.inputs.p.iter().zip(&b.inputs.p).enumerate() {
            if x.to_bits() != y.to_bits() {
                let k = self.parameter_reads.as_ref().map_or(at, |reads| reads[at]);
                names.push(prog.parameters()[k].name.clone());
            }
        }
        for (k, slot) in prog.forcing_slots().iter().enumerate() {
            let (x, y) = (a.inputs.fs.buffer(k), b.inputs.fs.buffer(k));
            // copy_lane_inputs requires shared arrays to have the same backing buffer.
            let shared = std::ptr::eq(x, y);
            COLUMN_BUFFER_OBSERVER.with(|observer| {
                if let Some(record) = observer.get() {
                    record(&slot.name, shared);
                }
            });
            if !shared {
                names.push(slot.name.clone());
            }
        }
        names.sort_unstable();
        names.dedup();
        if columns.refused.contains(&names) {
            return false;
        }
        if names != columns.names || columns.programs.is_none() {
            LANES_DIFFERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let source = self.source.with_names(&names);
            let Some(first) = source.build(self.sizes.sizes()[0]) else {
                columns.refused.push(names);
                return false;
            };
            let docs: Vec<_> = (self.sizes.sizes().iter())
                .map(|_| std::sync::OnceLock::new())
                .collect();
            let _ = docs[0].set(Some(first));
            columns.names = names;
            columns.programs = Some(Arc::new(ColumnPrograms {
                id: unique_id(),
                source,
                docs,
                gathered: Mutex::default(),
            }));
        }
        // Every macro step has new pairs; the old ones are met no more.
        if columns.alike.len() >= KEPT_PAIRS {
            columns.alike.clear();
        }
        columns.alike.insert(pair);
        true
    }

    /// The whole-domain offset of `cell` in lane block `k`.
    fn offset(&self, k: usize, cell: &[i32]) -> usize {
        self.axes[k]
            .iter()
            .zip(cell)
            .map(|(&(stride, lo), &c)| (i64::from(c) - lo) as usize * stride)
            .sum()
    }

    /// The whole-domain element of `cell` for a slot at the cell origin and its
    /// lane block. A block's elements follow each other, so its offset is found
    /// once.
    fn slots<'a>(&'a self, cell: &'a [i32]) -> impl FnMut(usize, usize) -> usize + 'a {
        let mut last = (usize::MAX, 0);
        move |slot, k| {
            if last.0 != k {
                last = (k, self.offset(k, cell));
            }
            slot + last.1
        }
    }

    /// An empty column and a copy of `cell`, for a request.
    fn column(&self, cell: &[i32]) -> (Vec<f64>, Vec<i32>) {
        let spare = self.spare.lock().expect("spare columns").pop();
        let (mut col, mut at) = spare.unwrap_or_default();
        col.clear();
        at.clear();
        at.extend_from_slice(cell);
        (col, at)
    }

    /// Whether `cell` lies inside every lane set's range.
    pub(crate) fn holds(&self, cell: &[i32]) -> bool {
        cell.len() == self.extents.len()
            && cell
                .iter()
                .zip(&self.extents)
                .all(|(&c, &(lo, hi))| i64::from(c) >= lo && i64::from(c) <= hi)
    }

    /// The places of the parameters the document may read, when they are known.
    pub(crate) fn parameter_reads(&self) -> Option<&Arc<[usize]>> {
        self.parameter_reads.as_ref()
    }

    /// The inputs of an evaluation with the program's parameters `p` and the
    /// forcing set `fs`.
    pub(crate) fn inputs(&self, p: &[f64], fs: &earthsci_ast::ForcingSet) -> Arc<Inputs> {
        let reads = self.parameter_reads.as_ref();
        Arc::new(Inputs::new(p.len(), |k| p[k], reads, fs))
    }

    /// The request of an evaluation of the document at `cell` with the
    /// whole-domain state `u` and `inputs` at time `t`: the cell's column of
    /// `u`.
    pub(crate) fn request(
        self: &Arc<Self>,
        u: &[f64],
        inputs: &Arc<Inputs>,
        t: f64,
        cell: &[i32],
    ) -> Request {
        let mut at = self.slots(cell);
        let (mut col, cell) = self.column(cell);
        col.extend(self.gather.iter().map(|&(slot, k)| u[at(slot, k)]));
        Request {
            target: Target::Cells {
                lanes: Arc::clone(self),
                cell,
            },
            u: col,
            aux: Vec::new(),
            t,
            inputs: Arc::clone(inputs),
            own: Default::default(),
            unchanged: None,
        }
    }

    /// Writes a served column `out` of the evaluation at `cell` into `du`
    /// (whole-domain layout): the cell's rows of every written state;
    /// every other element of `du` is left as it was.
    fn scatter(&self, out: &[f64], cell: &[i32], du: &mut [f64]) {
        let mut at = self.slots(cell);
        for &(o, slot, k) in &self.scatter {
            du[at(slot, k)] = out[o];
        }
    }

    /// Evaluates the document at `cell` with the whole-domain state `u`,
    /// parameters `p` (the program's), time `t` and forcing set `fs`
    /// through the lane batch `b` (lane `lane`), and writes the cell's
    /// rows of every written state into `du` (whole-domain layout); every
    /// other element of `du` is left as it was.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_into(
        self: &Arc<Self>,
        b: &Batcher,
        lane: usize,
        u: &[f64],
        p: &[f64],
        t: f64,
        fs: &earthsci_ast::ForcingSet,
        cell: &[i32],
        du: &mut [f64],
    ) -> Result<(), String> {
        let r = self.request(u, &self.inputs(p, fs), t, cell);
        let out = b.submit(lane, r)?;
        self.scatter(&out, cell, du);
        Ok(())
    }

    /// A request at `cell` whose column is zero.
    pub(crate) fn empty_request(self: &Arc<Self>, inputs: &Arc<Inputs>, cell: &[i32]) -> Request {
        let (mut col, cell) = self.column(cell);
        col.resize(self.gather.len(), 0.0);
        Request {
            target: Target::Cells {
                lanes: Arc::clone(self),
                cell,
            },
            u: col,
            aux: Vec::new(),
            t: 0.0,
            inputs: Arc::clone(inputs),
            own: Default::default(),
            unchanged: None,
        }
    }

    /// The number of elements a lane writes.
    pub(crate) fn n_scattered(&self) -> usize {
        self.scatter.len()
    }

    /// The elements a lane writes, from its result (element `o` at
    /// `du[o * stride + lane]`), into `to`.
    pub(crate) fn scattered(&self, du: &[f64], stride: usize, lane: usize, to: &mut [f64]) {
        for (v, &(o, _, _)) in to.iter_mut().zip(&self.scatter) {
            *v = du[o * stride + lane];
        }
    }

    /// Writes `values` ([`Self::scattered`]) of the evaluation at `cell` into
    /// `du` (whole-domain layout).
    pub(crate) fn scatter_values(&self, values: &[f64], cell: &[i32], du: &mut [f64]) {
        let mut at = self.slots(cell);
        for (&v, &(_, slot, k)) in values.iter().zip(&self.scatter) {
            du[at(slot, k)] = v;
        }
    }

    /// The place among a lane's values ([`Self::scattered`]) of each
    /// whole-domain element it writes at `cell`.
    pub(crate) fn written(&self, cell: &[i32]) -> HashMap<usize, usize> {
        let offs: Vec<usize> = (0..self.axes.len()).map(|k| self.offset(k, cell)).collect();
        let outputs = self.scatter.iter().enumerate();
        outputs
            .map(|(at, &(_, slot, k))| (slot + offs[k], at))
            .collect()
    }

    /// The position in `cell`'s column of each whole-domain element it holds,
    /// and the element of a result's column of each it writes.
    pub(crate) fn positions(&self, cell: &[i32]) -> (HashMap<usize, usize>, HashMap<usize, usize>) {
        let offs: Vec<usize> = (0..self.axes.len()).map(|k| self.offset(k, cell)).collect();
        let inputs = self.gather.iter().enumerate();
        let outputs = self.scatter.iter();
        (
            inputs
                .map(|(at, &(slot, k))| (slot + offs[k], at))
                .collect(),
            outputs.map(|&(o, slot, k)| (slot + offs[k], o)).collect(),
        )
    }

    /// Serves `reqs` (one document, one forcing set, equal parameters) in
    /// shared calls and hands the first `read` results to `sink`, each with
    /// its place in `reqs`: element `o` of its column is
    /// `du[o * stride + lane]` of `(du, stride, lane)`. The others are masked:
    /// copies of one of the first that keep a batch's width.
    ///
    /// A failed call is never served again as it was. Its lanes that fail in
    /// a call of their own are at fault, and the others share a call again
    /// without them. Where none fails alone, the shared call is: its lanes
    /// get a [`LaneFault`] that says so, which the caller must report.
    pub(crate) fn eval_strict(
        &self,
        reqs: &[&Request],
        read: usize,
        sink: &mut dyn FnMut(usize, Result<LaneColumn<'_>, LaneFault>),
    ) {
        let mut parts: Vec<Vec<usize>> = Vec::new();
        let mut first = true;
        loop {
            let part = if first { None } else { parts.pop() };
            if part.is_none() && !first {
                return;
            }
            first = false;
            let some: Vec<&Request> = part.iter().flatten().map(|&l| reqs[l]).collect();
            let calls = if part.is_some() { &some[..] } else { reqs };
            let place = |k: usize| part.as_ref().map_or(k, |v| v[k]);
            let mut faults: Vec<(usize, String)> = Vec::new();
            let shared = self.eval_shared(calls, &mut |k, column| {
                let l = place(k);
                match column {
                    _ if l >= read => {}
                    Ok(column) => sink(l, Ok(column)),
                    Err(e) => faults.push((l, e.to_string())),
                }
            });
            // A program that takes one time a call: the lanes at each time.
            if shared.is_err() {
                let mut by_time: Vec<Vec<usize>> = Vec::new();
                for l in (0..calls.len()).map(place).filter(|&l| l < read) {
                    let time = |l: usize| reqs[l].t.to_bits();
                    match by_time.iter_mut().find(|h| time(h[0]) == time(l)) {
                        Some(h) => h.push(l),
                        None => by_time.push(vec![l]),
                    }
                }
                parts.extend(by_time);
                continue;
            }
            let (bad, good): (Vec<_>, Vec<_>) = faults
                .into_iter()
                .partition(|(l, _)| self.eval_alone(reqs[*l]).is_err());
            let alone = !bad.is_empty();
            let (report, again) = if alone { (bad, good) } else { (good, bad) };
            for (l, text) in report {
                sink(l, Err(LaneFault { text, alone }));
            }
            if !again.is_empty() {
                parts.push(again.into_iter().map(|(l, _)| l).collect());
            }
        }
    }

    /// [`Self::eval_strict`]'s calls: a failed one's lanes get its error.
    /// `Err` when the document's program refuses lanes at different times
    /// (spec/partitioning.md §3.3) and `reqs` has some.
    fn eval_shared(
        &self,
        reqs: &[&Request],
        sink: &mut dyn FnMut(usize, Result<LaneColumn<'_>, &str>),
    ) -> Result<(), MixedTimes> {
        let mixed = |part: &[&Request]| part.iter().any(|r| r.t.to_bits() != part[0].t.to_bits());
        if self.one_time.load(std::sync::atomic::Ordering::Relaxed) && mixed(reqs) {
            return Err(MixedTimes);
        }
        MAX_GROUP_LANES.fetch_max(reqs.len(), std::sync::atomic::Ordering::Relaxed);
        // Lanes of several columns run the programs that hold what differs.
        let columns = (reqs.iter().any(|r| !r.shares_call(reqs[0]))).then(|| {
            let columns = self.columns.lock().expect("column programs");
            Arc::clone(columns.programs.as_ref().expect("the lanes share a call"))
        });
        let mut placing = match &columns {
            Some(c) => {
                if let Err(e) = c.gather(reqs, &self.sizes) {
                    (0..reqs.len()).for_each(|l| sink(l, Err(&e)));
                    return Ok(());
                }
                Some(Placing::new(reqs, true))
            }
            // Lanes that keep what no evaluation of a solve changes.
            None if reqs.iter().any(|r| r.unchanged.is_some()) => Some(Placing::new(reqs, false)),
            None => None,
        };
        let docs = columns.as_ref().map(|c| (&c.docs[..], &c.source));
        let d = self.extents.len();
        let mut at = 0;
        // The document whose buffers are taken.
        let mut taken: Option<&LaneDoc> = None;
        let mut mixed_times = false;
        'calls: for k in self.sizes.cover(reqs.len()) {
            let (doc, take) = self.program(docs, k, reqs.len(), reqs.len() - at);
            if let Some(placing) = &mut placing {
                if taken.is_none_or(|of| !std::ptr::eq(of, doc)) {
                    if let Some(of) = taken.replace(doc) {
                        placing.give_back(of);
                    }
                    placing.take(doc);
                }
            }
            let end = at + take;
            while at < end {
                let n = doc.lanes.capacity().min(end - at);
                let mut s = doc.scratch(d);
                let first = at;
                // Per lane of the call its request, where it is not the next.
                let (done, lanes) = match &mut placing {
                    Some(placing) => {
                        let lanes = placing.call(doc, n);
                        (placing.run(doc, &mut s, &lanes, d), Some(lanes))
                    }
                    None => {
                        let done = doc.call_chunk(&mut s, &reqs[at..at + n], None, n, d);
                        (done, None)
                    }
                };
                at += n;
                let served = (0..lanes.as_ref().map_or(n, Vec::len)).filter_map(|l| {
                    let e = lanes.as_ref().map_or(Some(first + l), |lanes| lanes[l]);
                    Some((l, e?))
                });
                if d == 0 {
                    count_cells_together(n);
                }
                match &done {
                    Ok(()) => {
                        served.for_each(|(l, e)| sink(e, Ok((&s.du, doc.lanes.capacity(), l))))
                    }
                    Err(f) if f.mixed_times => {
                        self.one_time
                            .store(true, std::sync::atomic::Ordering::Relaxed);
                        mixed_times = true;
                    }
                    Err(f) => served.for_each(|(_, e)| sink(e, Err(&f.text))),
                }
                doc.pool.lock().expect("lane pool").push(s);
                if mixed_times {
                    break 'calls;
                }
            }
        }
        if let (Some(placing), Some(of)) = (&mut placing, taken) {
            placing.give_back(of);
        }
        match mixed_times {
            true => Err(MixedTimes),
            false => Ok(()),
        }
    }

    /// The request's column evaluated in a call of its own.
    fn eval_alone(&self, r: &Request) -> Result<Vec<f64>, String> {
        self.first().eval_requests(&[r]).remove(0)
    }

    /// The program of size `k` of the sizes, and how many of the `rest` lanes
    /// left of `n` a call of that size takes.
    /// `of` has the programs for lanes of several columns, when they are.
    fn program<'a>(
        &'a self,
        of: Option<(&'a [std::sync::OnceLock<Option<LaneDoc>>], &LaneSource)>,
        k: usize,
        n: usize,
        rest: usize,
    ) -> (&'a LaneDoc, usize) {
        let (docs, source) = of.unwrap_or((&self.docs, &self.source));
        let cap = self.sizes.sizes()[k];
        let take = cap.min(rest);
        let doc = docs[k]
            .get_or_init(|| source.build(cap))
            .as_ref()
            .or_else(|| docs[0].get()?.as_ref())
            .expect("the first size is built with the programs");
        GROUP_CALL_OBSERVER.with(|observer| {
            if let Some(record) = observer.get() {
                record(n, take, doc.lanes.capacity());
            }
        });
        GROUP_CALLS.fetch_add(
            take.div_ceil(doc.lanes.capacity()),
            std::sync::atomic::Ordering::Relaxed,
        );
        GROUP_LANES_SERVED.fetch_add(take, std::sync::atomic::Ordering::Relaxed);
        (doc, take)
    }

    /// The program of the smallest size, which is always built.
    fn first(&self) -> &LaneDoc {
        self.docs[0]
            .get()
            .and_then(Option::as_ref)
            .expect("the first size is built with the programs")
    }

    /// Serves `reqs` (one document, one forcing set, equal parameters) in
    /// the calls [`CallSizes::cover`] gives, the last one's spare lanes
    /// padded.
    fn eval_requests(&self, reqs: &[&Request]) -> Vec<Result<Vec<f64>, String>> {
        MAX_GROUP_LANES.fetch_max(reqs.len(), std::sync::atomic::Ordering::Relaxed);
        let mut out = Vec::with_capacity(reqs.len());
        for k in self.sizes.cover(reqs.len()) {
            let (doc, take) = self.program(None, k, reqs.len(), reqs.len() - out.len());
            let part = &reqs[out.len()..out.len() + take];
            out.extend(doc.eval_requests(part));
        }
        out
    }
}

type ColumnBufferObserver = fn(&str, bool);
type GroupCallObserver = fn(usize, usize, usize);

thread_local! {
    /// Test hook for array buffer identity across column requests.
    #[doc(hidden)]
    pub static COLUMN_BUFFER_OBSERVER: std::cell::Cell<Option<ColumnBufferObserver>> =
        const { std::cell::Cell::new(None) };

    /// Test hook for the request count, served lanes and actual program capacity.
    #[doc(hidden)]
    pub static GROUP_CALL_OBSERVER: std::cell::Cell<Option<GroupCallObserver>> =
        const { std::cell::Cell::new(None) };

    /// The lane batch the calling thread is a lane of, and its lane (a
    /// grouped subcycle's group run as a lane, D231).
    static CELL_BATCH: std::cell::RefCell<Option<(Arc<Batcher>, usize)>> =
        const { std::cell::RefCell::new(None) };
}

/// While alive, the calling thread is lane `lane` of the batch `b`: the
/// evaluations it makes at a group's cell are posted to `b`. On drop the
/// lane leaves the batch, however the thread ends.
pub(crate) struct CellBatchLane {
    b: Arc<Batcher>,
}

impl CellBatchLane {
    pub(crate) fn enter(b: Arc<Batcher>, lane: usize) -> CellBatchLane {
        b.start();
        CELL_BATCH.with(|c| *c.borrow_mut() = Some((Arc::clone(&b), lane)));
        CellBatchLane { b }
    }
}

impl Drop for CellBatchLane {
    fn drop(&mut self) {
        CELL_BATCH.with(|c| *c.borrow_mut() = None);
        self.b.leave(std::thread::panicking());
    }
}

/// The lane batch of the calling thread, if it is a lane of one.
pub(crate) fn cell_batch() -> Option<(Arc<Batcher>, usize)> {
    CELL_BATCH.with(|c| c.borrow().clone())
}

// ---------------------------------------------------------------------------
// Lock-step rounds (D232).
// ---------------------------------------------------------------------------

/// The lists of a thread's rounds, kept from one round to the next.
#[derive(Default)]
struct RoundLists {
    own: Vec<usize>,
    pending: Vec<(usize, Request)>,
    served: Vec<std::collections::VecDeque<Served>>,
    serve: ServeLists,
}

/// What serving a round's requests works in, and its results in their order.
#[derive(Default)]
struct ServeLists {
    order: Vec<usize>,
    /// The requests of each shared call.
    groups: RequestGroups,
    times: Vec<u64>,
    /// The memory for the references to the requests of one call.
    calls: Vec<usize>,
    results: Vec<Option<Result<Vec<f64>, String>>>,
    /// The columns of a direct driver's lanes that have been read.
    columns: Vec<Vec<f64>>,
}

/// A round in progress on this thread ([`round`]).
struct RoundState {
    /// The second pass: evaluations take their served columns.
    replay: bool,
    /// The lanes are a direct driver's ([`round_of_lanes`]): what an
    /// evaluation reads is the same in both passes.
    direct: bool,
    /// The lane whose code runs.
    lane: usize,
    /// In `own` the run's parameters each of a direct driver's lanes has its
    /// own value of, such as its step length (`bind_dt`); in `pending` the
    /// first pass's requests, by lane; in `served` per lane its served
    /// requests in the order it made them.
    lists: RoundLists,
}

impl RoundState {
    /// Keeps the memory of a column that a direct driver's lane has read.
    fn read(&mut self, column: Vec<f64>) {
        if self.direct {
            self.lists.serve.columns.push(column);
        }
    }
}

/// A request and the columns served for it.
type Served = (Request, Result<Vec<f64>, String>);

thread_local! {
    static ROUND: std::cell::RefCell<Option<RoundState>> = const { std::cell::RefCell::new(None) };
    static ROUND_LISTS: std::cell::RefCell<Option<RoundLists>> = const { std::cell::RefCell::new(None) };
    static COLLECT_OUTPUT: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Lanes of lock-step rounds whose evaluation was served from a batched
/// call, and lanes whose evaluation in the second pass was not the one
/// collected (evaluated alone instead), over the process: how the tests
/// see the paths taken.
pub static ROUND_LANES_SERVED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
pub static ROUND_LANES_MISSED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// One evaluation round of a lock-step batch (D232) on the calling thread.
/// `f(l)` runs lane `l`'s code for the round, which evaluates documents at
/// the lane's cells (inside the lane's cell scope, which `f` enters); it
/// runs twice for every lane. In the first pass an evaluation that a
/// document's lane programs can serve ([`CellLanes`]) is only collected,
/// and its result there is not used; then every collected evaluation is
/// served, one lane-program call per document, forcing set and parameter
/// vector, as a batch's are ([`serve_requests`]); in the second pass each
/// evaluation takes its served column when it is the same request (the
/// same document, cell, inputs, parameters, time and forcing set, bit for
/// bit), and is evaluated alone otherwise (one whose inputs came from an
/// earlier evaluation of the same pass). So `f`'s effects are those of
/// its second pass, with every value the cell program's (spec/
/// partitioning.md §3.1 rule 4), whatever the batch. `f` must do the same
/// thing given the same state: its first pass's effects are overwritten by
/// its second's.
pub(crate) fn round(lanes: &[usize], f: impl FnMut(usize)) {
    round_served(lanes, serve_requests, None::<std::iter::Empty<usize>>, f);
}

/// [`round`] for the lanes of a direct driver ([`serve_lanes`]). No
/// evaluation of `f` may read what another one of the same pass gave: the
/// second pass takes the served columns by their order, document, cell and
/// time, and only debug builds compare the rest of the request. `own` are the
/// run's parameters each lane has its own value of, which the programs hold
/// per lane ([`CellLanes::holding`]).
///
/// With `batch` every call is as wide as that many lanes, those not in `lanes`
/// masked.
pub(crate) fn round_of_lanes(
    lanes: &[usize],
    own: impl Iterator<Item = usize>,
    batch: Option<usize>,
    f: impl FnMut(usize),
) {
    let serve = |pending: &[_], lists: &mut _| serve_lanes(pending, batch, lists);
    round_served(lanes, serve, Some(own), f);
}

/// `f` of the run's parameters each lane of the current round has its own
/// value of.
pub(crate) fn with_round_own<R>(f: impl FnOnce(&[usize]) -> R) -> R {
    ROUND.with(|r| f((r.borrow().as_ref()).map_or(&[], |st| &st.lists.own)))
}

/// Ends the calling thread's round, however its code ends.
struct EndRound;

impl Drop for EndRound {
    fn drop(&mut self) {
        let Some(RoundState { mut lists, .. }) = ROUND.with(|r| r.borrow_mut().take()) else {
            return;
        };
        // What a round that failed has left.
        lists.pending.clear();
        lists.served.iter_mut().for_each(|of| of.clear());
        ROUND_LISTS.with(|l| *l.borrow_mut() = Some(lists));
    }
}

fn set_round_lane(l: usize) {
    ROUND.with(|r| r.borrow_mut().as_mut().expect("a round").lane = l);
}

/// `serve` serves the requests of the round, each with its lane.
fn round_served(
    lanes: &[usize],
    serve: impl FnOnce(&[(usize, Request)], &mut ServeLists),
    direct: Option<impl Iterator<Item = usize>>,
    mut f: impl FnMut(usize),
) {
    crate::profile::round(lanes.len());
    let n = lanes.iter().max().map_or(0, |&l| l + 1);
    let mut lists = ROUND_LISTS
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    lists
        .served
        .resize_with(n.max(lists.served.len()), Default::default);
    let is_direct = direct.is_some();
    lists.own.clear();
    lists.own.extend(direct.into_iter().flatten());
    ROUND.with(|r| {
        let mut r = r.borrow_mut();
        assert!(r.is_none(), "a lock-step round inside another");
        *r = Some(RoundState {
            replay: false,
            direct: is_direct,
            lane: 0,
            lists,
        });
    });
    let _round = EndRound;
    for &l in lanes {
        set_round_lane(l);
        f(l);
    }
    // Out of the round while they are served: an evaluation may ask for it.
    let take = |r: &mut Option<RoundState>| {
        let lists = &mut r.as_mut().expect("a round").lists;
        (
            std::mem::take(&mut lists.pending),
            std::mem::take(&mut lists.serve),
        )
    };
    let (mut pending, mut lists) = ROUND.with(|r| take(&mut r.borrow_mut()));
    serve(&pending, &mut lists);
    ROUND.with(|r| {
        let mut r = r.borrow_mut();
        let st = r.as_mut().expect("a round");
        st.replay = true;
        for ((lane, req), col) in pending.drain(..).zip(lists.results.drain(..)) {
            let col = col.expect("every request served");
            st.lists.served[lane].push_back((req, col));
        }
        (st.lists.pending, st.lists.serve) = (pending, lists);
    });
    for &l in lanes {
        set_round_lane(l);
        f(l);
    }
}

/// Whether the calling thread is in the first pass of a [`round`], where
/// an evaluation's result is not used.
pub(crate) fn round_collecting() -> bool {
    ROUND.with(|r| r.borrow().as_ref().is_some_and(|st| !st.replay))
}

/// A document without a lane program produces no request in the collect
/// pass. Its consumer still expects a buffer of the document's output size.
/// The replay replaces all effects of consuming these placeholder values.
pub(crate) fn with_collect_output<R>(len: usize, f: impl FnOnce(&[f64]) -> R) -> R {
    COLLECT_OUTPUT.with(|buffer| {
        let mut values = std::mem::take(&mut *buffer.borrow_mut());
        values.resize(len, 0.0);
        let result = f(&values);
        *buffer.borrow_mut() = values;
        result
    })
}

/// Whether the calling thread is in a [`round`].
pub(crate) fn in_round() -> bool {
    ROUND.with(|r| r.borrow().is_some())
}

/// Whether two requests are the same evaluation, bit for bit.
fn same_request(a: &Request, b: &Request) -> bool {
    let bits = |x: &[f64], y: &[f64]| {
        x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits())
    };
    a.target.same_document(&b.target)
        && a.target.coords() == b.target.coords()
        && a.t.to_bits() == b.t.to_bits()
        && a.inputs.same(&b.inputs)
        && bits(&a.u, &b.u)
        && bits(&a.aux, &b.aux)
}

impl CellLanes {
    /// Inside a [`round`]: the evaluation of the document at `cell` (as
    /// [`CellLanes::eval_into`] takes it). In the first pass it is
    /// collected and `du` is left as it was; in the second, `du` gets its
    /// served column, or its value alone. `None` outside a round. `own` are
    /// the places in `p` the lanes hold their own values of
    /// ([`CellLanes::holding`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn round_eval(
        self: &Arc<Self>,
        u: &[f64],
        p: &[f64],
        t: f64,
        fs: &earthsci_ast::ForcingSet,
        cell: &[i32],
        own: &[usize],
        du: &mut [f64],
    ) -> Option<Result<(), String>> {
        let request = || {
            // What a lane holds of its own is no part of its inputs, by which
            // lanes share a call.
            let shared = |k: usize| if own.contains(&k) { f64::NAN } else { p[k] };
            let inputs = Inputs::new(p.len(), shared, self.parameter_reads.as_ref(), fs);
            let mut req = self.request(u, &Arc::new(inputs), t, cell);
            if !own.is_empty() {
                req.aux.extend(own.iter().map(|&k| p[k]));
            }
            req
        };
        let known = ROUND.with(|r| {
            let mut r = r.borrow_mut();
            let st = r.as_mut().filter(|st| st.replay && st.direct)?;
            let queue = st.lists.served.get_mut(st.lane)?;
            let q = &queue.front()?.0;
            let same = matches!(&q.target, Target::Cells { lanes, cell: c } if Arc::ptr_eq(lanes, self) && c[..] == *cell)
                && q.t.to_bits() == t.to_bits()
                && q.inputs.fs.epoch() == fs.epoch();
            same.then(|| queue.pop_front()).flatten()
        });
        if let Some((q, col)) = known {
            if cfg!(debug_assertions) {
                crate::debug_checks::run(|| {
                    assert!(
                        same_request(&q, &request()),
                        "{}: an evaluation of a round read another one's result",
                        self.source.label
                    );
                });
            }
            ROUND_LANES_SERVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(col.map(|c| self.read_column(c, cell, du)));
        }
        let req = request();
        let served = ROUND.with(|r| {
            let mut r = r.borrow_mut();
            let st = r.as_mut()?;
            if !st.replay {
                let lane = st.lane;
                st.lists.pending.push((lane, req));
                return Some(None);
            }
            let lane = st.lane;
            let next = st.lists.served.get_mut(lane).and_then(|q| q.pop_front());
            Some(Some(match next {
                Some((q, col)) if same_request(&q, &req) => Ok(col),
                _ => Err(req),
            }))
        })?;
        Some(match served {
            None => Ok(()),
            Some(Ok(col)) => {
                ROUND_LANES_SERVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                col.map(|c| self.read_column(c, cell, du))
            }
            Some(Err(req)) => {
                ROUND_LANES_MISSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let col = self.first().eval_requests(&[&req]).pop();
                col.expect("one request")
                    .map(|c| self.scatter(&c, cell, du))
            }
        })
    }

    /// [`Self::scatter`] of a round's column, whose memory the round keeps.
    fn read_column(&self, column: Vec<f64>, cell: &[i32], du: &mut [f64]) {
        self.scatter(&column, cell, du);
        ROUND.with(|r| r.borrow_mut().as_mut().expect("a round").read(column));
    }
}

// ---------------------------------------------------------------------------
// Node rounds (D252).
// ---------------------------------------------------------------------------

/// The message of the error an evaluation returns in a lane's run of a node
/// that has stopped (D252): the run's evaluation was collected to be served
/// with the other lanes', so nothing it computes after it is kept.
pub(crate) const STOPPED: &str = "a lock-step lane stopped at an evaluation to be served";

/// A lane of a node round (D252): a group of a lock-step batch running one
/// node of its child (or the limits at its substep) together with the other
/// lanes at the same node. The driver runs the lane's node from its start
/// again until a run makes no evaluation that has not been served: each run
/// takes the columns served to the lane's earlier runs for the evaluations
/// it makes again (the same requests, bit for bit), and its first
/// evaluation that has none is collected and stops the run, which is then
/// discarded. A loop that saved its state where an earlier run stopped
/// ([`node_loop`]) resumes there, so a solve's passes are not run again.
#[derive(Default)]
pub(crate) struct NodeLane {
    /// Every request served to the lane in this round, with its column, and
    /// their positions by a hash of the request.
    served: Vec<Served>,
    index: HashMap<u64, Vec<usize>>,
    /// The requests the current run collected.
    pending: Vec<Request>,
    /// Whether the current run collected its requests: every evaluation
    /// after that fails at once with [`STOPPED`].
    stopped: bool,
    /// The states the lane's loops saved where a run stopped, by the loop's
    /// number in the run, each with the effects made before it.
    loops: HashMap<usize, (Box<dyn std::any::Any>, RunEffects)>,
    /// The loop numbers the current run gave out.
    next_loop: usize,
    /// The side effects of this run, published only when the run is kept.
    effects: RunEffects,
    /// The evaluations the current run took from `served`.
    hits: usize,
    /// Where the columns served after the lane's last run start in
    /// `served`, and whether the current run took one of them: a run that
    /// stops without taking any made no progress.
    fresh: usize,
    progressed: bool,
    /// The lane's runs in this round.
    runs: usize,
    /// The solve's passes the current run handed over at loop `.0`, with the
    /// effects made before them, and whether an evaluation of handed-over
    /// passes failed, after which the lane runs the node alone.
    kernel: Option<(usize, RunEffects, Box<crate::algebraic::RelaxJob>)>,
    kernel_failed: bool,
    /// The kernel's shared call failed and none of its lanes alone.
    kernel_broken: Option<String>,
}

/// The most evaluations a lane's run of a node may take from those served
/// to its earlier runs before the lane runs the node alone (D252): a node
/// whose evaluations depend on one another and that cannot resume where it
/// stopped (a leaf of many steps, say) would otherwise run its start again
/// for each of them.
const NODE_RUN_HITS: usize = 32;

/// Side effects published only when the node run is retained.
#[derive(Clone)]
enum RunEffect {
    Process(&'static std::sync::atomic::AtomicU64, u64),
    Profile(std::rc::Rc<dyn Fn()>),
    Fault(std::rc::Rc<PendingFault>),
}

type RunEffects = Vec<RunEffect>;

struct PendingFault {
    slot: Arc<Mutex<Option<String>>>,
    message: String,
}

/// The `relax` solves whose passes the lanes' kernel made, over the process:
/// how the tests see that it is entered.
pub static RELAX_KERNEL_SOLVES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The evaluations of node rounds (D252) served from a batched call, over
/// the process: how the tests see the paths taken.
pub static NODE_LANES_SERVED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// The runs of a lane's node that stopped at an evaluation not yet served
/// and were discarded (D252), over the process.
pub static NODE_RUNS_STOPPED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static NODE_RUN: std::cell::RefCell<Option<NodeLane>> =
        const { std::cell::RefCell::new(None) };
}

/// A hash of everything that makes a request's value (FNV-1a over its
/// bits).
fn request_hash(r: &Request) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut put = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    match &r.target {
        Target::Leaf { ops, doc, cell } => {
            put(Arc::as_ptr(ops) as usize as u64);
            put(*doc as u64);
            put(*cell as u64);
        }
        Target::Cells { lanes, cell } => {
            put(Arc::as_ptr(lanes) as usize as u64);
            cell.iter().for_each(|&c| put(c as u64));
        }
    }
    put(r.t.to_bits());
    put(r.inputs.fs.epoch());
    r.inputs
        .p
        .iter()
        .chain(&r.u)
        .chain(&r.aux)
        .for_each(|x| put(x.to_bits()));
    h
}

impl NodeLane {
    #[cfg(test)]
    pub(crate) fn assert_shared_inputs(&self) {
        assert_eq!(self.pending.len(), 2);
        assert!(Arc::ptr_eq(
            &self.pending[0].inputs,
            &self.pending[1].inputs
        ));
    }

    /// Starts a run of the lane's node: nothing collected, no loop numbers
    /// given out, no effects.
    fn begin(&mut self) {
        self.pending.clear();
        self.stopped = false;
        self.next_loop = 0;
        self.effects.clear();
        self.hits = 0;
        self.progressed = false;
        self.runs += 1;
    }

    /// The column served for `r`, if any, and whether it was served after
    /// the lane's last run.
    fn lookup(&self, r: &Request, h: u64) -> Option<(&Result<Vec<f64>, String>, bool)> {
        self.index
            .get(&h)?
            .iter()
            .find(|&&k| same_request(&self.served[k].0, r))
            .map(|&k| (&self.served[k].1, k >= self.fresh))
    }

    /// The error of a kernel call that failed and none of whose lanes fails
    /// alone.
    pub(crate) fn kernel_broken(&mut self) -> Option<String> {
        self.kernel_broken.take()
    }

    /// Whether the lane's next run of the node is to be made alone: its
    /// last run took more than [`NODE_RUN_HITS`] served evaluations again,
    /// or stopped without taking any of those served after the run before
    /// it (its requests are not made again the same, bit for bit).
    pub(crate) fn run_alone(&self) -> bool {
        self.kernel_failed
            || self.hits > NODE_RUN_HITS
            || (self.stopped && self.runs > 1 && !self.progressed)
    }

    /// Whether the run that just ended stopped at an evaluation.
    pub(crate) fn stopped(&self) -> bool {
        self.stopped
    }

    /// Takes the requests the run collected.
    fn take_pending(&mut self) -> Vec<Request> {
        std::mem::take(&mut self.pending)
    }

    /// Adds a served request and its column.
    fn serve(&mut self, r: Request, col: Result<Vec<f64>, String>) {
        let h = request_hash(&r);
        self.index.entry(h).or_default().push(self.served.len());
        self.served.push((r, col));
    }

    /// Publishes the effects of a kept run.
    fn commit(&mut self) {
        for effect in self.effects.drain(..) {
            match effect {
                RunEffect::Process(c, n) => {
                    c.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                }
                RunEffect::Profile(update) => update(),
                RunEffect::Fault(fault) => {
                    fault
                        .slot
                        .lock()
                        .expect("fault")
                        .get_or_insert_with(|| fault.message.clone());
                }
            }
        }
    }

    /// Runs `f` as one run of the lane's node: the run is kept when it
    /// made no evaluation that had not been served ([`NodeLane::stopped`]
    /// is false after), and its effects are then published.
    pub(crate) fn run<R>(&mut self, f: impl FnOnce() -> R) -> R {
        struct Back<'a>(&'a mut NodeLane);
        impl Drop for Back<'_> {
            fn drop(&mut self) {
                if let Some(nl) = NODE_RUN.with(|n| n.borrow_mut().take()) {
                    *self.0 = nl;
                }
            }
        }
        self.begin();
        let me = std::mem::take(self);
        NODE_RUN.with(|n| {
            let mut n = n.borrow_mut();
            assert!(n.is_none(), "a node round inside another");
            *n = Some(me);
        });
        let back = Back(self);
        let r = f();
        drop(back);
        if self.stopped {
            NODE_RUNS_STOPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.commit();
        }
        r
    }
}

/// In a lane's run of a node round, whether the run has stopped at an
/// evaluation (every evaluation then fails with [`STOPPED`]); `None` outside
/// a node round.
pub(crate) fn node_stopped() -> Option<bool> {
    NODE_RUN.with(|n| n.borrow().as_ref().map(|nl| nl.stopped))
}

/// Adds `n` to the process counter `c`, or, in a lane's run of a node
/// round, buffers the increment until the run is kept (D252).
pub(crate) fn count(c: &'static std::sync::atomic::AtomicU64, n: u64) {
    let kept = NODE_RUN.with(|r| match r.borrow_mut().as_mut() {
        Some(nl) => {
            nl.effects.push(RunEffect::Process(c, n));
            true
        }
        None => false,
    });
    if !kept {
        c.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Applies a node profile update once the run is kept, or immediately
/// outside a node round.
pub(crate) fn profile_update(update: impl Fn() + 'static) {
    if node_stopped().is_some() {
        NODE_RUN.with(|r| {
            if let Some(nl) = r.borrow_mut().as_mut() {
                nl.effects
                    .push(RunEffect::Profile(std::rc::Rc::new(update)));
            }
        });
    } else {
        update();
    }
}

/// The first fault of each operator in each lane of the lock-step batch, or
/// group of the batch of trials, that the calling thread runs. The lanes share the operators, and a fault kept with
/// one would be any lane's.
struct LeafFaults {
    /// The lane whose code runs.
    lane: Option<usize>,
    /// PendingFault keeps the slot alive while its address is a key.
    of: HashMap<(usize, usize), PendingFault>,
}

thread_local! {
    static LEAF_FAULTS: std::cell::RefCell<LeafFaults> =
        std::cell::RefCell::new(LeafFaults { lane: None, of: HashMap::new() });
}

/// While alive, the faults of the calling thread's evaluations are kept as
/// those of one lane of its lock-step batch. The scopes do not nest.
pub(crate) struct LeafFaultScope(());

impl LeafFaultScope {
    /// A batch begins on the calling thread: no lane has a fault.
    pub(crate) fn begin() {
        LEAF_FAULTS.with(|f| f.borrow_mut().of.clear());
    }

    pub(crate) fn enter(lane: usize) -> LeafFaultScope {
        let was = LEAF_FAULTS.with(|f| f.borrow_mut().lane.replace(lane));
        debug_assert!(was.is_none(), "a lane's fault scope inside another");
        LeafFaultScope(())
    }
}

impl Drop for LeafFaultScope {
    fn drop(&mut self) {
        LEAF_FAULTS.with(|f| f.borrow_mut().lane = None);
    }
}

/// Stages a first fault so a retained run can publish it. A pause has
/// already marked the run as stopped and carries no diagnostic.
pub(crate) fn record_fault(slot: &Arc<Mutex<Option<String>>>, fault: impl FnOnce() -> String) {
    NODE_RUN.with(|r| match r.borrow_mut().as_mut() {
        Some(nl) => {
            if !nl.stopped && pending_fault(nl, slot).is_none() {
                nl.effects
                    .push(RunEffect::Fault(std::rc::Rc::new(PendingFault {
                        slot: Arc::clone(slot),
                        message: fault(),
                    })));
            }
        }
        None => LEAF_FAULTS.with(|f| {
            let mut f = f.borrow_mut();
            let Some(lane) = f.lane else {
                slot.lock().expect("fault").get_or_insert_with(fault);
                return;
            };
            f.of.entry((lane, Arc::as_ptr(slot) as usize))
                .or_insert_with(|| PendingFault {
                    slot: Arc::clone(slot),
                    message: fault(),
                });
        }),
    });
}

fn pending_fault<'a>(lane: &'a NodeLane, slot: &Arc<Mutex<Option<String>>>) -> Option<&'a str> {
    lane.effects.iter().find_map(|effect| match effect {
        RunEffect::Fault(fault) if Arc::ptr_eq(&fault.slot, slot) => Some(fault.message.as_str()),
        _ => None,
    })
}

/// A retained fault, or the current run's first fault for its error message.
pub(crate) fn fault(slot: &Arc<Mutex<Option<String>>>) -> Option<String> {
    let of_lane = LEAF_FAULTS.with(|f| {
        let f = f.borrow();
        let key = (f.lane?, Arc::as_ptr(slot) as usize);
        Some(f.of.get(&key).map(|p| p.message.clone()))
    });
    if let Some(own) = of_lane {
        return own;
    }
    slot.lock().expect("fault").clone().or_else(|| {
        NODE_RUN.with(|r| {
            let run = r.borrow();
            pending_fault(run.as_ref()?, slot).map(str::to_owned)
        })
    })
}

/// The number of effects recorded at the start of a resumable pass.
pub(crate) fn node_effect_checkpoint() -> usize {
    NODE_RUN.with(|n| n.borrow().as_ref().map_or(0, |nl| nl.effects.len()))
}

/// In a lane's run of a node round, a loop that can resume where an
/// earlier run of the lane stopped (D252): its number in the run and, when
/// an earlier run stopped inside it and saved its state there
/// ([`node_loop_save`]), that state; the run's effects are then those made
/// before it. `None` outside a node round. A loop's state must hold
/// everything the loop has changed since it started, so that resuming
/// from it is the run the loop would have made.
pub(crate) fn node_loop<S: Clone + 'static>() -> Option<(usize, Option<S>)> {
    NODE_RUN.with(|n| {
        let mut n = n.borrow_mut();
        let nl = n.as_mut()?;
        let id = nl.next_loop;
        nl.next_loop += 1;
        let saved = nl.loops.get(&id).and_then(|(s, effects)| {
            let s = s.downcast_ref::<S>()?.clone();
            Some((s, effects.clone()))
        });
        Some((
            id,
            saved.map(|(s, effects)| {
                nl.effects = effects;
                s
            }),
        ))
    })
}

/// Saves the state `s` of loop `id` ([`node_loop`]) for the next run of
/// the lane when the current run has stopped at an evaluation.
pub(crate) fn node_loop_save<S: 'static>(id: usize, effect_checkpoint: usize, s: S) {
    NODE_RUN.with(|n| {
        if let Some(nl) = n.borrow_mut().as_mut().filter(|nl| nl.stopped) {
            let effects = nl.effects[..effect_checkpoint].to_vec();
            nl.loops.insert(id, (Box::new(s), effects));
        }
    });
}

/// Whether the calling thread is in a lane's run of a node round that can
/// hand a solve's passes over ([`node_kernel`]).
pub(crate) fn node_kernels() -> bool {
    node_stopped() == Some(false)
}

/// Hands the passes of the solve at loop `id` ([`node_loop`]) over to be
/// made together with the other lanes' ([`serve_node_round`]), and stops the
/// run; the lane's next run finds them made at that loop.
pub(crate) fn node_kernel(
    id: usize,
    effect_checkpoint: usize,
    job: Box<crate::algebraic::RelaxJob>,
) {
    NODE_RUN.with(|n| {
        let mut n = n.borrow_mut();
        let nl = n.as_mut().expect("in a node round");
        nl.stopped = true;
        let effects = nl.effects[..effect_checkpoint].to_vec();
        nl.kernel = Some((id, effects, job));
    });
}

/// Makes the passes the lanes' runs handed over.
fn serve_kernels(lanes: &mut [&mut NodeLane]) {
    let mut at = Vec::new();
    let mut jobs = Vec::new();
    for (l, nl) in lanes.iter_mut().enumerate() {
        if let Some((id, effects, job)) = nl.kernel.take() {
            at.push((l, id, effects));
            jobs.push(job);
        }
    }
    if jobs.is_empty() {
        return;
    }
    crate::algebraic::relax_lanes(
        &mut jobs
            .iter_mut()
            .map(|j: &mut Box<_>| &mut **j)
            .collect::<Vec<_>>(),
        None,
    );
    for ((l, id, effects), job) in at.into_iter().zip(jobs) {
        let broken = job.broken().map(str::to_string);
        match job.saved() {
            Some(s) => {
                lanes[l].loops.insert(id, (s, effects));
                lanes[l].progressed = true;
            }
            None => {
                lanes[l].kernel_failed = true;
                lanes[l].kernel_broken = broken;
            }
        }
    }
}

/// Serves the requests the lanes of a node round collected (`pending`, by
/// lane), one lane-program call per document, forcing set and parameter
/// vector, and hands each lane its columns.
pub(crate) fn serve_node_round(lanes: &mut [&mut NodeLane]) {
    serve_kernels(lanes);
    let mut pending: Vec<(usize, Request)> = Vec::new();
    for (l, nl) in lanes.iter_mut().enumerate() {
        pending.extend(nl.take_pending().into_iter().map(|r| (l, r)));
    }
    if pending.is_empty() {
        return;
    }
    crate::profile::round(lanes.len());
    let res = served_requests(&pending);
    for nl in lanes.iter_mut() {
        nl.fresh = nl.served.len();
    }
    for ((l, r), col) in pending.into_iter().zip(res) {
        lanes[l].serve(r, col);
    }
}

impl CellLanes {
    /// In a lane's run of a node round (D252): the evaluation of the
    /// document at the cells `cells` (`[D, n]`, each one cell's indices on
    /// the lane sets) with the program-layout state `u`, parameters `p`,
    /// time `t` and forcing set `fs`. `None` outside a node round;
    /// `Some(Ok(true))` when every cell's column was served, written into
    /// `du` (whole-domain layout); `Some(Ok(false))` when one was served a
    /// failure, so the caller evaluates the cells as it does alone; and an
    /// error ([`STOPPED`]) when the run has stopped, or stops here because
    /// some cell's evaluation is collected.
    pub(crate) fn node_eval(
        self: &Arc<Self>,
        u: &[f64],
        p: &[f64],
        t: f64,
        fs: &earthsci_ast::ForcingSet,
        cells: &[i32],
        du: &mut [f64],
    ) -> Option<Result<bool, String>> {
        let d = self.extents.len();
        NODE_RUN.with(|n| {
            let mut n = n.borrow_mut();
            let nl = n.as_mut()?;
            if nl.stopped {
                return Some(Err(STOPPED.to_string()));
            }
            let mut cols: Vec<Option<Vec<f64>>> = Vec::new();
            let mut missing = Vec::new();
            let mut fresh = false;
            let inputs = self.inputs(p, fs);
            for cell in cells.chunks_exact(d.max(1)) {
                let r = self.request(u, &inputs, t, cell);
                let h = request_hash(&r);
                match nl.lookup(&r, h) {
                    Some((Ok(col), new)) => {
                        fresh |= new;
                        cols.push(Some(col.clone()));
                    }
                    Some((Err(_), _)) => return Some(Ok(false)),
                    None => {
                        cols.push(None);
                        missing.push(r);
                    }
                }
            }
            nl.progressed |= fresh;
            if !missing.is_empty() {
                nl.pending.extend(missing);
                nl.stopped = true;
                return Some(Err(STOPPED.to_string()));
            }
            nl.hits += 1;
            NODE_LANES_SERVED.fetch_add(cols.len(), std::sync::atomic::Ordering::Relaxed);
            for (cell, col) in cells.chunks_exact(d.max(1)).zip(cols) {
                self.scatter(&col.expect("served"), cell, du);
            }
            Some(Ok(true))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_keeps_ties_and_reads_each_key_once() {
        let keys = [2, 0, 4, 2, 1, 4, 0];
        let mut order = [0, 1, 2, 3, 4, 5, 6];
        let mut reads = 0;
        descending_by_key(&mut SortScratch::default(), &mut order, 4, |&i| {
            reads += 1;
            keys[i]
        });
        assert_eq!(order, [2, 5, 0, 3, 4, 1, 6]);
        assert_eq!(reads, keys.len());
    }

    #[test]
    fn batch_faults_are_indexed_by_lane_and_operator() {
        let slots = [Arc::default(), Arc::default()];
        LeafFaultScope::begin();
        for lane in 0..1024 {
            let _scope = LeafFaultScope::enter(lane);
            for (i, slot) in slots.iter().enumerate() {
                record_fault(slot, || format!("{lane}/{i}"));
                record_fault(slot, || panic!("already recorded"));
            }
        }
        // Check the index directly so a batch-wide scan cannot pass on results alone.
        LEAF_FAULTS.with(|f| {
            let key = (1023, Arc::as_ptr(&slots[1]) as usize);
            assert!(f.borrow().of.contains_key(&key));
        });
        for lane in (0..1024).rev() {
            let _scope = LeafFaultScope::enter(lane);
            for (i, slot) in slots.iter().enumerate() {
                assert_eq!(fault(slot), Some(format!("{lane}/{i}")));
            }
        }
        LeafFaultScope::begin();
        let _scope = LeafFaultScope::enter(0);
        assert_eq!(fault(&slots[0]), None);
    }

    /// The calls of `sizes` that serve `n` lanes, by size.
    fn calls(sizes: &[usize], n: usize) -> Vec<usize> {
        let s = CallSizes::new(sizes).unwrap();
        s.cover(n).map(|k| s.sizes()[k]).collect()
    }

    #[test]
    fn an_element_is_gathered_unless_it_is_known_not_to_be_read() {
        let gathered = |reads: Option<&[(usize, usize)]>| -> Vec<usize> {
            (0..8).filter(|&slot| may_read(reads, slot)).collect()
        };
        assert_eq!(gathered(Some(&[(1, 2), (5, 1)])), [1, 2, 5]);
        assert!(gathered(Some(&[])).is_empty());
        assert_eq!(gathered(None), [0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn inputs_hold_the_parameters_read_or_all_where_that_is_not_known() {
        let doc = serde_json::json!({
            "esm": "2.4.0", "metadata": {"name": "parameters"},
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "default": 0.0},
                    "a": {"type": "parameter", "default": 1.0},
                    "b": {"type": "parameter", "default": 2.0},
                    "c": {"type": "parameter", "default": 3.0}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "b"}
                ]
            }}
        });
        let dofs =
            earthsci_integrator_planner::numeric::Dofs::from_shapes([("M.x".into(), vec![])]);
        let prog = Program::new(&doc, (0.0, 1.0), &dofs).unwrap();
        let prog = prog.program();
        let reads: Arc<[usize]> = prog.parameter_reads().expect("a native program").into();
        let place = |name: &str| {
            let mut names = prog.parameters().iter().map(|p| &p.name);
            names.position(|n| n == name).expect("a parameter")
        };
        assert_eq!(*reads, [place("M.b")]);

        let fs = prog.default_forcing();
        let p = vec![1.0, 2.0, 3.0];
        let mut q = p.clone();
        q[place("M.c")] = 5.0;
        let of = |p: &[f64], reads| Inputs::new(p.len(), |k| p[k], reads, &fs);
        let written = |inputs: Inputs| {
            let mut to = vec![-1.0; 3];
            inputs.write(&mut to);
            to
        };
        // They differ in a parameter that is not read.
        assert!(of(&p, Some(&reads)).same(&of(&q, Some(&reads))));
        let mut read = vec![-1.0; 3];
        read[place("M.b")] = p[place("M.b")];
        assert_eq!(written(of(&p, Some(&reads))), read);

        let mut gathered = Gathered::default();
        gathered.prepare_parameters(&of(&p, None), p.len());
        let buffer = gathered.p.as_ptr();
        q[place("M.b")] = 7.0;
        gathered.prepare_parameters(&of(&q, Some(&reads)), q.len());
        assert_eq!(gathered.p.as_ptr(), buffer);
        assert_eq!(gathered.p[place("M.b")], 7.0);
        assert_eq!(gathered.p[place("M.c")], p[place("M.c")]);
        // Where it is not known what is read, every parameter counts.
        assert!(!of(&p, None).same(&of(&q, None)));
        assert_eq!(written(of(&q, None)), q);
    }

    #[test]
    fn a_rest_is_padded_into_one_call_where_that_costs_less() {
        let d = &DEFAULT_CALL_SIZES;
        assert_eq!(calls(d, 1), [1]);
        assert_eq!(calls(d, 8), [8]);
        assert_eq!(calls(d, 9), [16]);
        assert_eq!(calls(d, 40), [32, 8]);
        assert_eq!(calls(d, 50), [64]);
        assert_eq!(calls(d, 100), [128]);
        assert_eq!(calls(d, 300), [128, 128, 64]);
        // Sizes far apart: a few lanes past a full call are served apart.
        assert_eq!(calls(&[64, 1, 8, 8], 9), [8, 1]);
        assert_eq!(calls(&[1, 8, 64], 2), [8]);
        assert_eq!(calls(&[1, 8, 64], 40), [64]);
        assert_eq!(calls(&[1, 64], 63), [64]);
        assert_eq!(calls(&[1, 32, 48, 128], 64), [32, 32]);
        // One size serves everything.
        assert_eq!(calls(&[8], 1), [8]);
        assert_eq!(calls(&[8], 17), [8, 8, 8]);
        for sizes in [&[1, 8, 64][..], &[3, 5], &DEFAULT_CALL_SIZES] {
            for n in 1..200 {
                let c = calls(sizes, n);
                assert!(c.iter().sum::<usize>() >= n, "{sizes:?} {n}");
                assert!(c[..c.len() - 1].iter().sum::<usize>() < n, "{sizes:?} {n}");
            }
        }
        assert!(CallSizes::new(&[]).is_err());
        assert!(CallSizes::new(&[0, 8]).is_err());
    }
}
