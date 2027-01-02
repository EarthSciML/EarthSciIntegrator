//! Numeric evaluation for passes 5 and 8 (spec/plan.md §5.5.1, §5.4, §8):
//! the canonical DOF order, the initial state a right-hand-side document
//! builds, the sampled states, a document's right-hand side through
//! EarthSciAST's reentrant Rust right-hand side (`RhsProgram`, U4), and the
//! band Jacobian assembled from a Jacobian document's fields.

use crate::model::ModelInfo;
use earthsci_ast::operator_refs::{has_reference, reference_node, Frame, OperatorRegistry};
use earthsci_ast::provider::{DataProvider, ProviderError};
use earthsci_ast::{
    esm_problem, rhs_program, CellWorkspace, Compiler, Expr, ForcingSet, ProblemInput,
    ProblemOptions, RhsProgram, RhsWorkspace, TileBlock,
};
use earthsci_astdiff::{JacEntry, RIdx};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// The blocks of `map` (canonical start, program offset, length) clipped to
/// the program ranges `reads` (offset, length; ascending): every element a
/// program that reads only `reads` can see. All of `map` when `reads` is
/// `None`.
fn read_map(
    map: &[(usize, usize, usize)],
    reads: Option<&[(usize, usize)]>,
) -> Vec<(usize, usize, usize)> {
    let Some(reads) = reads else {
        return map.to_vec();
    };
    let mut out = Vec::new();
    for &(start, off, len) in map {
        for &(r0, rl) in reads {
            let lo = off.max(r0);
            let hi = (off + len).min(r0 + rl);
            if lo < hi {
                out.push((start + (lo - off), lo, hi - lo));
            }
        }
    }
    out
}

/// The bit patterns of `x`.
fn bits(x: &[f64]) -> &[u64] {
    // SAFETY: f64 and u64 have the same size and alignment, and every bit
    // pattern is a valid u64.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u64>(), x.len()) }
}

/// [`update_inputs`] from a slice: `dst` takes `src`, and `same` is
/// cleared unless every element was already equal bit for bit.
fn update_slice(dst: &mut [f64], src: &[f64], same: &mut bool) {
    if *same {
        if bits(dst) == bits(src) {
            return;
        }
        *same = false;
    }
    dst.copy_from_slice(src);
}

/// Write a block of workspace inputs, checking bit identity only while the
/// cached result could still be reused. The matching prefix is already in place.
fn update_inputs(dst: &mut [f64], values: impl Iterator<Item = f64>, same: &mut bool) {
    let mut pairs = dst.iter_mut().zip(values);
    if *same {
        let Some((slot, x)) = pairs.find(|(slot, x)| slot.to_bits() != x.to_bits()) else {
            return;
        };
        *slot = x;
        *same = false;
    }
    for (slot, x) in pairs {
        *slot = x;
    }
}

/// A forcing set's buffers by data-fed parameter (spec/plan.md §4.1), each
/// column-major over the parameter's declared shape (one value for a
/// scalar), with a process-unique id: the set of buffers a program's
/// forcing slots are filled from (spec/operator-interface.md §8.4.1). Cheap
/// to clone; buffers are shared.
#[derive(Debug, Clone)]
pub struct Forcing {
    id: u64,
    bufs: BTreeMap<String, Arc<[f64]>>,
}

static NEXT_FORCING: AtomicU64 = AtomicU64::new(1);

impl Forcing {
    /// Buffers by parameter name.
    pub fn new(bufs: BTreeMap<String, Arc<[f64]>>) -> Forcing {
        Forcing {
            id: NEXT_FORCING.fetch_add(1, Ordering::Relaxed),
            bufs,
        }
    }

    /// No buffers: the forcing of a model without data-fed parameters.
    pub fn empty() -> Forcing {
        Forcing {
            id: 0,
            bufs: BTreeMap::new(),
        }
    }

    /// The process-unique id; equal ids mean equal buffers.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The buffers by parameter name.
    pub fn bufs(&self) -> &BTreeMap<String, Arc<[f64]>> {
        &self.bufs
    }
}

/// The canonical forcing order (spec/plan.md §5.5.1): the used data-fed
/// parameters by code point, each with its extents. Element `m` of the
/// order is the `m`-th element of their column-major buffers in turn.
pub fn forcing_order(info: &ModelInfo) -> Vec<(String, Vec<usize>)> {
    info.used
        .iter()
        .map(|n| (n.clone(), info.param_extents(n)))
        .collect()
}

/// The element names of the canonical forcing order, as EarthSciAST writes
/// them (`P` for a scalar, `P[i,j]` for an element of an array, 1-based).
pub fn forcing_element_names(info: &ModelInfo) -> Vec<String> {
    let mut out = Vec::new();
    for (name, ext) in forcing_order(info) {
        if ext.is_empty() {
            out.push(name);
            continue;
        }
        for cell in cells(&ext.iter().map(|n| (1, *n as i64)).collect::<Vec<_>>()) {
            let idx: Vec<String> = cell.iter().map(i64::to_string).collect();
            out.push(format!("{name}[{}]", idx.join(",")));
        }
    }
    out
}

/// The sampled forcing values `F_s` of §5.5.1 for `s` = 1, 2, 3:
/// `b^F_m · (0.5 + r_{s+3,m})` over the canonical forcing order, `b^F_m`
/// the parameter's `default` at the element. Every used data-fed parameter
/// has a nonzero default by then (§4.1); one without is an error here.
pub fn sampled_forcing(info: &ModelInfo) -> Result<Vec<Forcing>, String> {
    let mut bases = Vec::new();
    for (name, _) in forcing_order(info) {
        let b = info
            .default_column_major(&name)
            .ok_or_else(|| format!("the used data-fed parameter {name} has no default"))?;
        bases.push((name, b));
    }
    Ok((1..=3u64)
        .map(|s| {
            let mut m = 0u64;
            let bufs = bases
                .iter()
                .map(|(name, b)| {
                    let buf: Arc<[f64]> = b
                        .iter()
                        .map(|x| {
                            let v = x * (0.5 + splitmix(((s + 3) << 32) + m));
                            m += 1;
                            v
                        })
                        .collect();
                    (name.clone(), buf)
                })
                .collect();
            Forcing::new(bufs)
        })
        .collect())
}

/// A provider that delivers one fixed array, whatever the time: how the
/// planner binds a data-fed parameter a derived document reads to its
/// `default` at construction (§6.3), since it reads no data.
pub struct FixedProvider {
    array: ndarray::ArrayD<f64>,
}

impl FixedProvider {
    /// A provider of the column-major `values` over `extents`.
    pub fn new(extents: &[usize], values: Vec<f64>) -> Result<FixedProvider, String> {
        use ndarray::ShapeBuilder;
        let array = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(extents).f(), values)
            .map_err(|e| format!("a fixed provider of extents {extents:?}: {e}"))?;
        Ok(FixedProvider { array })
    }
}

// A CONST provider: no refresh times, so it never refreshes.
impl DataProvider for FixedProvider {
    fn sample(&mut self) -> Result<ndarray::ArrayD<f64>, ProviderError> {
        Ok(self.array.clone())
    }
}

/// The providers that bind a right-hand-side document's data-fed
/// parameters at construction (§6.3): every used one, which every such
/// document declares, to its `default`, which an `ic` equation that reads
/// it then reads, so the document builds the planner's `u_0` (§4).
/// EarthSciAST's Rust `initial_state` reads an `ic` equation's array
/// parameter only from a provider, so one that the document declares as
/// an ordinary parameter (its operator does not read it, §6.3) is bound
/// the same way, to the same value.
pub fn default_providers(
    info: &ModelInfo,
) -> Result<HashMap<String, Box<dyn DataProvider>>, String> {
    let mut out: HashMap<String, Box<dyn DataProvider>> = HashMap::new();
    for name in &info.used {
        let values = info
            .default_column_major(name)
            .ok_or_else(|| format!("the data-fed parameter {name} has no default"))?;
        out.insert(
            name.clone(),
            Box::new(FixedProvider::new(&info.param_extents(name), values)?),
        );
    }
    Ok(out)
}

/// The canonical state order (spec/plan.md §4): states sorted by code
/// point, each array's cells in column-major order. DOF `n` is position `n`.
#[derive(Debug, Clone)]
pub struct Dofs {
    /// Per state: its first DOF and its extents (empty for a scalar).
    pub states: BTreeMap<String, (usize, Vec<usize>)>,
    /// The number of DOFs.
    pub n: usize,
}

impl Dofs {
    pub fn new(info: &ModelInfo) -> Dofs {
        Dofs::from_shapes(info.states.iter().map(|s| {
            let ext: Vec<usize> = info.shapes[s]
                .iter()
                .map(|x| info.index_sets[x] as usize)
                .collect();
            (s.clone(), ext)
        }))
    }

    /// The canonical order of states given as `(name, extents)`, in any
    /// order: sorted by code point, then numbered.
    pub fn from_shapes(states: impl IntoIterator<Item = (String, Vec<usize>)>) -> Dofs {
        let sorted: BTreeMap<String, Vec<usize>> = states.into_iter().collect();
        let mut out = BTreeMap::new();
        let mut n = 0;
        for (name, ext) in sorted {
            let len: usize = ext.iter().product();
            out.insert(name, (n, ext));
            n += len;
        }
        Dofs { states: out, n }
    }

    /// The DOFs of every cell of `state`.
    pub fn dofs_of(&self, state: &str) -> Option<std::ops::Range<usize>> {
        let (start, ext) = self.states.get(state)?;
        Some(*start..start + ext.iter().product::<usize>())
    }

    /// The DOF of `state` at the 1-based `cell`, `None` outside its extents.
    pub fn dof(&self, state: &str, cell: &[i64]) -> Option<usize> {
        let (start, ext) = self.states.get(state)?;
        if cell.len() != ext.len() {
            return None;
        }
        let mut off = 0usize;
        let mut stride = 1usize;
        for (c, n) in cell.iter().zip(ext) {
            if *c < 1 || *c as usize > *n {
                return None;
            }
            off += (*c as usize - 1) * stride;
            stride *= n;
        }
        Some(start + off)
    }

    /// Every DOF's element name as EarthSciAST writes it (`X`, `X[i,j]`), in
    /// canonical order.
    pub fn element_names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.n);
        for (name, (_, ext)) in &self.states {
            if ext.is_empty() {
                out.push(name.clone());
                continue;
            }
            for cell in cells(&ext.iter().map(|n| (1, *n as i64)).collect::<Vec<_>>()) {
                let idx: Vec<String> = cell.iter().map(i64::to_string).collect();
                out.push(format!("{name}[{}]", idx.join(",")));
            }
        }
        out
    }

    /// The state each DOF belongs to, in canonical order.
    pub fn owners(&self) -> Vec<&str> {
        let mut out = vec![""; self.n];
        for (name, (start, ext)) in &self.states {
            let len: usize = ext.iter().product();
            for o in &mut out[*start..start + len] {
                *o = name;
            }
        }
        out
    }
}

/// Every cell of the box `ranges` (1-based, inclusive), first index fastest.
pub fn cells(ranges: &[(i64, i64)]) -> Vec<Vec<i64>> {
    if ranges.iter().any(|(lo, hi)| lo > hi) {
        return vec![];
    }
    let mut out = Vec::new();
    let mut cell: Vec<i64> = ranges.iter().map(|(lo, _)| *lo).collect();
    loop {
        out.push(cell.clone());
        let mut k = 0;
        loop {
            if k == cell.len() {
                return out;
            }
            cell[k] += 1;
            if cell[k] <= ranges[k].1 {
                break;
            }
            cell[k] = ranges[k].0;
            k += 1;
        }
    }
}

/// SplitMix64 of `z` as a number in [0, 1) (spec/plan.md §5.5.1).
pub fn splitmix(z: u64) -> f64 {
    let mut z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 * (2f64).powi(-53)
}

/// The quantile of the run interval each sampled state takes (§5.5.1).
pub const SAMPLE_QUANTILES: [f64; 3] = [0.25, 0.5, 0.75];

/// A sampled state (§5.5.1).
#[derive(Debug, Clone)]
pub struct Sample {
    /// The time `t_s`.
    pub t: f64,
    /// The state `u_s`, in canonical order.
    pub u: Vec<f64>,
    /// The sampled forcing values `F_s` (§5.5.1); empty for a model
    /// without used data-fed parameters.
    pub forcing: Forcing,
}

/// The sampling base `b_n`: `u_0[n]` when nonzero, else 1.
pub fn sampling_base(u0: &[f64]) -> Vec<f64> {
    u0.iter()
        .map(|x| if *x != 0.0 { *x } else { 1.0 })
        .collect()
}

/// The sampling base of §5.5.1 with the run config's `sampling_scale`
/// (D152): every DOF of a state `scales` names takes that state's scale,
/// every other DOF [`sampling_base`]'s value.
pub fn scaled_sampling_base(u0: &[f64], dofs: &Dofs, scales: &BTreeMap<String, f64>) -> Vec<f64> {
    let mut base = sampling_base(u0);
    for (name, s) in scales {
        if let Some((start, ext)) = dofs.states.get(name) {
            let len: usize = ext.iter().product();
            base[*start..*start + len].fill(*s);
        }
    }
    base
}

/// The three sampled states of §5.5.1 over the interval `[t0, tf]`.
pub fn samples(u0: &[f64], t0: f64, tf: f64) -> Vec<Sample> {
    samples_around(&sampling_base(u0), t0, tf)
}

/// The three sampled states of §5.5.1 around the sampling base `base`
/// over the interval `[t0, tf]`.
pub fn samples_around(base: &[f64], t0: f64, tf: f64) -> Vec<Sample> {
    SAMPLE_QUANTILES
        .iter()
        .enumerate()
        .map(|(k, q)| {
            let s = k as u64 + 1;
            Sample {
                t: t0 + (tf - t0) * q,
                u: base
                    .iter()
                    .enumerate()
                    .map(|(n, b)| b * (0.5 + splitmix((s << 32) + n as u64)))
                    .collect(),
                forcing: Forcing::empty(),
            }
        })
        .collect()
}

/// The three sampled states of §5.5.1 around the planner's `u_0` (§4),
/// each with its sampled forcing values, over the interval `[t0, tf]`.
pub fn sampled_states(
    info: &ModelInfo,
    u0: &[f64],
    t0: f64,
    tf: f64,
) -> Result<Vec<Sample>, String> {
    sampled_states_around(info, &sampling_base(u0), t0, tf)
}

/// [`sampled_states`] around the sampling base `base` ([`scaled_sampling_base`]).
pub fn sampled_states_around(
    info: &ModelInfo,
    base: &[f64],
    t0: f64,
    tf: f64,
) -> Result<Vec<Sample>, String> {
    let mut out = samples_around(base, t0, tf);
    for (s, f) in out.iter_mut().zip(sampled_forcing(info)?) {
        s.forcing = f;
    }
    Ok(out)
}

/// A forcing from values by element name of the canonical forcing order
/// (§8.2's band-value files): `value(name)` for each element of
/// [`forcing_element_names`], in turn.
pub fn forcing_from_elements(
    info: &ModelInfo,
    mut value: impl FnMut(&str) -> Option<f64>,
) -> Result<Forcing, String> {
    let names = forcing_element_names(info);
    let mut it = names.iter();
    let mut bufs = BTreeMap::new();
    for (name, ext) in forcing_order(info) {
        let len: usize = ext.iter().product();
        let buf: Vec<f64> = (0..len)
            .map(|_| {
                let el = it.next().expect("one element name per element");
                value(el).ok_or_else(|| format!("no forcing value for {el}"))
            })
            .collect::<Result<_, _>>()?;
        bufs.insert(name, buf.into());
    }
    Ok(if bufs.is_empty() {
        Forcing::empty()
    } else {
        Forcing::new(bufs)
    })
}

/// [`esm_problem`] of `input` with `opts`, every unknown nothing gives a
/// starting value (no `default`, initial condition or `ic` equation:
/// EarthSciAST's `E_TREEWALK_MISSING_INITIAL_VALUE`) starting from `fill`
/// (D229). A model may leave such an unknown's value to each run, as an
/// inline test's `initial_conditions` does (esm-spec §6.6.2); the planner
/// builds its documents with `fill` 0, so they are sampled as an unknown
/// that starts at zero is (§5.5.1), and a runtime with NaN, so a run that
/// is given no value for one fails rather than starting from a made-up
/// one.
pub fn esm_problem_unset_initial(
    input: ProblemInput<'_>,
    tspan: (f64, f64),
    mut opts: impl FnMut() -> Result<ProblemOptions, String>,
    fill: f64,
) -> Result<earthsci_ast::EsmProblem, String> {
    use earthsci_ast::{CompileError, SimulateError};
    // `ProblemInput` holds only references but is neither `Copy` nor
    // `Clone`, so each attempt rebuilds it (clippy's needless_match would
    // have it copied).
    #[allow(clippy::needless_match)]
    fn again<'a>(i: &ProblemInput<'a>) -> ProblemInput<'a> {
        match *i {
            ProblemInput::Path(p) => ProblemInput::Path(p),
            ProblemInput::Json(j) => ProblemInput::Json(j),
            ProblemInput::File(f) => ProblemInput::File(f),
            ProblemInput::Flattened(f) => ProblemInput::Flattened(f),
        }
    }
    let mut filled = BTreeSet::<String>::new();
    let mut layout = None;
    loop {
        let mut o = opts()?;
        for name in &filled {
            o.u0.entry(name.clone()).or_insert(fill);
        }
        let load = earthsci_ast::LoadOptions {
            base_path: o.base_path.clone(),
            metaparameters: o.metaparameters.clone(),
        };
        match esm_problem(again(&input), tspan, o) {
            Ok(prob) => return Ok(prob),
            Err(SimulateError::Compile(CompileError::MissingInitialValue { slot, detail })) => {
                // The diagnostic names variables. An array's override needs
                // one key for each element in the compiled layout.
                if layout.is_none() {
                    layout = Some(initial_slot_names(&input, load)?);
                }
                let layout = layout.as_ref().expect("just initialized");
                let before = filled.len();
                let listed = detail
                    .split_once("('")
                    .and_then(|(_, rest)| rest.split_once(')'))
                    .map_or("", |(inside, _)| inside);
                for n in std::iter::once(slot.as_str()).chain(listed.split('\'').step_by(2)) {
                    let base = n.split('[').next().unwrap_or(n);
                    let keys = layout.get(base).or_else(|| {
                        let mut suffixes = layout.iter().filter(|(k, _)| {
                            k.strip_suffix(base)
                                .is_some_and(|prefix| prefix.ends_with('.'))
                        });
                        let (_, keys) = suffixes.next()?;
                        suffixes.next().is_none().then_some(keys)
                    });
                    if let Some(keys) = keys {
                        filled.extend(keys.iter().cloned());
                    }
                }
                if filled.len() == before {
                    return Err(CompileError::MissingInitialValue { slot, detail }.to_string());
                }
            }
            Err(e) => return Err(e.to_string()),
        }
    }
}

fn initial_slot_names(
    input: &ProblemInput<'_>,
    mut load: earthsci_ast::LoadOptions,
) -> Result<BTreeMap<String, Vec<String>>, String> {
    use earthsci_ast::simulate_array::ArrayCompiled;
    let loaded;
    let flattened;
    let flat = if let ProblemInput::Flattened(flat) = input {
        *flat
    } else {
        let file: &earthsci_ast::EsmFile = match input {
            ProblemInput::Path(path) => {
                if load.base_path.is_none() {
                    load.base_path = path.parent().map(std::path::Path::to_path_buf);
                }
                let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
                let json =
                    earthsci_ast::document_json_text(&text, path).map_err(|e| e.to_string())?;
                loaded = earthsci_ast::load_string_with_options(&json, &load)
                    .map_err(|e| e.to_string())?;
                &loaded
            }
            ProblemInput::Json(json) => {
                loaded = earthsci_ast::load_document_with_options(json, &load)
                    .map_err(|e| e.to_string())?;
                &loaded
            }
            ProblemInput::File(file) => file,
            ProblemInput::Flattened(_) => unreachable!(),
        };
        flattened = earthsci_ast::flatten(file).map_err(|e| e.to_string())?;
        &flattened
    };
    let compiled = ArrayCompiled::from_flattened(flat).map_err(|e| e.to_string())?;
    let mut names: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for key in compiled.state_variable_names() {
        let base = key.split('[').next().unwrap_or(key);
        names.entry(base.to_string()).or_default().push(key.clone());
    }
    Ok(names)
}

/// EarthSciAST's initial state, matched to the canonical DOFs by slot name.
fn problem_initial_state(prob: &earthsci_ast::EsmProblem, dofs: &Dofs) -> Result<Vec<f64>, String> {
    let u0 =
        earthsci_ast::initial_state(prob).map_err(|e| format!("EarthSciAST initial state: {e}"))?;
    let names = prob.state_variable_names();
    if names.len() != u0.len() {
        return Err(format!(
            "EarthSciAST's initial state has {} values for {} state elements",
            u0.len(),
            names.len()
        ));
    }
    let at: HashMap<&str, f64> = names.iter().map(String::as_str).zip(u0).collect();
    dofs.element_names()
        .iter()
        .map(|n| {
            at.get(n.as_str())
                .copied()
                .ok_or_else(|| format!("EarthSciAST's initial state has no {n}"))
        })
        .collect()
}

/// An evaluation workspace and the program-layout `u`, `p` and `du`; `du`
/// is `f(u, p, t)` at the `t` beside it when `valid`.
struct Scratch {
    #[cfg(test)]
    identity: Arc<()>,
    ws: RhsWorkspace,
    /// The thread budget `ws` was made with ([`DocumentThreads`]).
    threads: usize,
    u: Vec<f64>,
    p: Vec<f64>,
    du: Vec<f64>,
    t: f64,
    /// The epoch of the forcing set `du` was evaluated with.
    epoch: u64,
    valid: bool,
}

/// A compiled evaluation at cells (EarthSciAST's `cell_program`); each
/// caller makes its own workspace ([`Program::cell_scratch`]).
pub struct CellProgram {
    compiled: Arc<earthsci_ast::CellProgram>,
    reads: Arc<CellReads>,
}

impl CellProgram {
    /// Maximum number of cells evaluated in one batch.
    pub fn capacity(&self) -> usize {
        self.compiled.capacity()
    }
}

/// How [`Program::eval_cells_with_extra`] fills a cell program's lane
/// buffers for one list of cells, batch by batch, straight from the
/// caller's state: the composition of the cell program's lane slots
/// (`earthsci_ast::CellProgram::lane_slots`) with the program's read map.
struct LanePlan {
    batches: Vec<LaneBatch>,
}

/// One batch of a [`LanePlan`].
struct LaneBatch {
    /// Its cells, as a range of the list's elements.
    cells: std::ops::Range<usize>,
    /// Per lane `u` element the program reads: (lane element, canonical
    /// state index).
    reads: Vec<(u32, u32)>,
    /// (Lane element, scratch state slot) for inputs outside the canonical
    /// state, including cell-local handed and invariant values.
    staged_reads: Vec<(u32, u32)>,
    /// Every lane `u` element a block is gathered into, as (program slot,
    /// lane element), ascending in the slot: where a state the canonical
    /// order does not hold (`extra`) goes.
    by_slot: Vec<(u32, u32)>,
}

/// The runs `(canonical start, program offset, length)` of a cell
/// program's reads at one cell.
type CellRuns = Arc<[(usize, usize, usize)]>;

/// One copy from an extra state's slice into the program state.
struct ExtraRun {
    source: usize,
    start: usize,
    offset: usize,
    len: usize,
}

type ExtraRuns = Vec<ExtraRun>;

/// Per cell, the runs of the canonical state a cell program reads there
/// (see [`Program::cell_runs`]), found at a cell's first call. `None` when
/// the program's layout does not allow it: then every call copies the
/// whole of what the program reads.
struct CellReads {
    sets: Vec<String>,
    by_cell: Mutex<HashMap<Vec<i32>, Option<CellRuns>>>,
    /// Bounds common to all mapped cell reads, or `None` for a layout
    /// that requires staging the whole read map.
    lane_bounds: OnceLock<Option<Vec<(i64, i64)>>>,
}

const RECENT_LANE_PLANS: usize = 4;

#[cfg(not(test))]
type CellRunHasher = std::collections::hash_map::RandomState;
#[cfg(test)]
type CellRunHasher = tests::CountingHashBuilder;

/// A caller's evaluator and its program-layout state, parameters and result.
pub struct CellScratch {
    cp: Arc<earthsci_ast::CellProgram>,
    ws: CellWorkspace,
    reads: Arc<CellReads>,
    /// The runs of the cells this caller evaluated, taken from `reads`
    /// once each.
    runs: HashMap<Vec<i32>, Option<CellRuns>, CellRunHasher>,
    /// The program states a caller sets per evaluation (held inputs, D165;
    /// handed-on values, D262). The layout entries are `(start, offset,
    /// length)`, with a gap between source slices so runs stay within a
    /// slice. The runs cache resolves each source offset to its slice.
    extra_layout: Vec<(usize, usize, usize)>,
    extra_runs: HashMap<Vec<i32>, Option<ExtraRuns>>,
    /// Recent lists, most recently used first. Each plan can span the
    /// domain, so keep only a few as relaxation masks change.
    lane_plans: VecDeque<(Vec<i32>, Option<Arc<LanePlan>>)>,
    u: Vec<f64>,
    p: Vec<f64>,
    du: Vec<f64>,
}

impl CellScratch {
    /// The result buffer after `write`, for an evaluation made elsewhere.
    pub fn result_from(&mut self, write: impl FnOnce(&mut [f64])) -> &[f64] {
        write(&mut self.du);
        &self.du
    }

    /// For tests: sets every element of the result, those an evaluation at
    /// cells leaves unspecified ([`Program::eval_cells_with`]) among them.
    #[doc(hidden)]
    pub fn fill_result(&mut self, value: f64) {
        self.du.fill(value);
    }

    /// Sets an element of an extra state already gathered at the cells.
    /// The regular state map and extra slices must leave this element alone.
    pub fn set_extra_element(&mut self, offset: usize, value: f64) {
        self.u[offset] = value;
    }
}

/// A [`Program`]'s recent forcing sets, and the values a caller set for its
/// array parameters' slots in place of their defaults
/// ([`Program::set_array_parameter`]).
#[derive(Default)]
struct ForcingSets {
    recent: Vec<(u64, ForcingSet)>,
    /// Per slot, the value set for it, if any.
    values: Vec<Option<Arc<[f64]>>>,
    /// The defaults with the values set, once built.
    defaults: Option<ForcingSet>,
    /// Array slots' default buffers, shared by the sets that use them.
    default_bufs: Vec<Option<Arc<[f64]>>>,
}

/// The threads one whole-domain evaluation of a [`Program`] may run on,
/// the calling thread included: a handle that the programs of one loaded
/// plan share, so that the run's thread setting reaches all of them
/// (spec/partitioning.md §4, D270). Clones share the value. The
/// default, and every value below 2, is 1: the program's workspaces run
/// serially (EarthSciAST's `new_workspace`). Above 1 they are EarthSciAST's
/// threaded workspaces (`new_workspace_threaded`), whose results are the
/// serial ones bit for bit, so the budget changes no result. Evaluations at
/// cells, in groups or in lanes ([`Program::cell_program`]) are always
/// serial: they get their parallelism from the executor threads.
///
/// While a [`LoadingWorkspaces`] of the handle lives, its programs keep no
/// workspace between evaluations.
#[derive(Clone, Debug, Default)]
pub struct DocumentThreads(Arc<DocumentBudget>);

#[derive(Debug, Default)]
struct DocumentBudget {
    threads: AtomicUsize,
    /// The live [`LoadingWorkspaces`].
    loading: AtomicUsize,
}

/// While it lives, the programs sharing a [`DocumentThreads`] drop each
/// whole-domain workspace after its evaluation. Loading a plan checks every
/// document once at the initial state, and in a grouped subcycle many of
/// them are evaluated at cells only from then on: a kept workspace, which
/// grows with the domain, would never be used again.
#[derive(Debug)]
pub struct LoadingWorkspaces(DocumentThreads);

impl Drop for LoadingWorkspaces {
    fn drop(&mut self) {
        self.0 .0.loading.fetch_sub(1, Ordering::Relaxed);
    }
}

impl DocumentThreads {
    /// A budget of `threads` (values below 2 are 1).
    pub fn new(threads: usize) -> DocumentThreads {
        let d = DocumentThreads::default();
        d.set(threads);
        d
    }

    /// Sets the budget of every program sharing this handle. A program's
    /// workspaces made under another budget are replaced as it takes them.
    pub fn set(&self, threads: usize) {
        self.0.threads.store(threads.max(1), Ordering::Relaxed);
    }

    /// The budget, at least 1.
    pub fn get(&self) -> usize {
        self.0.threads.load(Ordering::Relaxed).max(1)
    }

    /// Drops the workspaces of the programs sharing this handle after each
    /// evaluation, for as long as the result lives.
    pub fn loading(&self) -> LoadingWorkspaces {
        self.0.loading.fetch_add(1, Ordering::Relaxed);
        LoadingWorkspaces(self.clone())
    }

    fn keeps_workspaces(&self) -> bool {
        self.0.loading.load(Ordering::Relaxed) == 0
    }

    /// Whether `self` and `other` are the same handle.
    pub fn same(&self, other: &DocumentThreads) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// A document's right-hand side, compiled by EarthSciAST (`rhs_program`),
/// with the permutation between its own state layout and the canonical
/// order. It may be evaluated from several threads at once: each takes a
/// workspace from a pool (an `RhsWorkspace` is not `Sync`). Its
/// whole-domain evaluations run on up to its [`DocumentThreads`] budget.
pub struct Program {
    prog: RhsProgram,
    /// The thread budget of its whole-domain workspaces.
    threads: DocumentThreads,
    /// The parameters at their defaults, in the program's order.
    p: Vec<f64>,
    forcing: ForcingSet,
    /// The forcing sets built for recent [`Forcing`]s, by their id, and
    /// the array parameters' values set for the run.
    sets: Mutex<ForcingSets>,
    /// Each variable's block in the program's `u`: (offset, length).
    blocks: BTreeMap<String, (usize, usize)>,
    /// Each canonical state's block: (canonical start, program offset,
    /// length). Every state of the DOF order has one.
    map: Vec<(usize, usize, usize)>,
    /// The part of `map` the program reads ([`RhsProgram::state_reads`]),
    /// clipped to the ranges it reads: what [`Program::eval_with_extra`]
    /// copies in. Equal to `map` when the program may read all of `u`.
    read_map: Vec<(usize, usize, usize)>,
    /// The places of the scalar parameters the program may read
    /// ([`RhsProgram::parameter_reads`]), when they are known.
    parameter_reads: Option<Vec<usize>>,
    /// Each observed [`Program::observed`] reports: its flattened name and
    /// its probe state's block (program offset, length). `None` unless the
    /// program was built by [`Program::with_observed`].
    observed: Option<Vec<(String, usize, usize)>>,
    /// Shared with the programs made by [`Program::standing_for`].
    pool: Arc<Mutex<Vec<Scratch>>>,
    /// Per slot of the program's `u`, the canonical state index `read_map`
    /// copies into it, `u32::MAX` for none; built at the first cell
    /// evaluation that fills lane buffers.
    read_of: OnceLock<Vec<u32>>,
}

impl Program {
    /// Compiles `input` with EarthSciAST's native compiler for the DOF
    /// order `dofs`. A native refusal is an error: there is no fallback to
    /// the interpreter (§8, D89). Every state of `dofs` must be a block of
    /// the program's state layout with the same number of elements.
    pub fn new<'a>(
        input: impl Into<ProblemInput<'a>>,
        tspan: (f64, f64),
        dofs: &Dofs,
    ) -> Result<Program, String> {
        Ok(Program::build(
            input.into(),
            None,
            tspan,
            dofs,
            &|| Ok(HashMap::new()),
            false,
        )?
        .0)
    }

    /// [`Program::new`] of the right-hand-side document `doc`, with the
    /// initial state it builds, in canonical order (§4: the planner's
    /// `u_0` is a right-hand-side document's). Each data-fed parameter the
    /// document reads is bound at construction to its `default` (§6.3).
    pub fn with_initial_state(
        info: &ModelInfo,
        doc: &serde_json::Value,
        tspan: (f64, f64),
        dofs: &Dofs,
    ) -> Result<(Program, Vec<f64>), String> {
        let providers = || default_providers(info);
        let (prog, u0) = Program::build(doc.into(), None, tspan, dofs, &providers, true)?;
        Ok((prog, u0.expect("asked for")))
    }

    /// Whether an optional planner rewrite can still run at a group's cells.
    pub(crate) fn supports_cells(
        info: &ModelInfo,
        doc: &serde_json::Value,
        tspan: (f64, f64),
        sets: &[String],
    ) -> bool {
        let dofs = Dofs::from_shapes([]);
        Self::build(
            doc.into(),
            None,
            tspan,
            &dofs,
            &|| default_providers(info),
            false,
        )
        .is_ok_and(|(prog, _)| prog.cell_program(sets, 1).is_ok())
    }

    /// `providers` makes the data providers, once per build EarthSciAST
    /// is asked for (D229).
    #[allow(clippy::type_complexity)]
    fn build(
        input: ProblemInput<'_>,
        base_path: Option<&std::path::Path>,
        tspan: (f64, f64),
        dofs: &Dofs,
        providers: &dyn Fn() -> Result<HashMap<String, Box<dyn DataProvider>>, String>,
        initial: bool,
    ) -> Result<(Program, Option<Vec<f64>>), String> {
        // EarthSciAST has no data providers on wasm32, so there a document
        // with data-fed parameters cannot be built.
        #[cfg(target_arch = "wasm32")]
        if let Some(name) = providers()?.keys().min() {
            return Err(format!(
                "the data-fed parameter {name} needs a data provider, which \
                 EarthSciAST does not have on wasm32"
            ));
        }
        let opts = || {
            Ok(ProblemOptions {
                compiler: Some(Compiler::Native),
                base_path: base_path.map(std::path::Path::to_path_buf),
                #[cfg(not(target_arch = "wasm32"))]
                providers: providers()?,
                ..Default::default()
            })
        };
        let prob = esm_problem_unset_initial(input, tspan, opts, 0.0)
            .map_err(|e| format!("EarthSciAST esm_problem: {e}"))?;
        let u0 = if initial {
            Some(problem_initial_state(&prob, dofs)?)
        } else {
            None
        };
        let prog = rhs_program(&prob).map_err(|e| format!("EarthSciAST rhs_program: {e}"))?;
        Ok((Program::from_program(prog, dofs)?, u0))
    }

    /// A program already built, for the DOF order `dofs`.
    pub fn from_program(prog: RhsProgram, dofs: &Dofs) -> Result<Program, String> {
        let p = prog
            .parameter_vector(&HashMap::new())
            .map_err(|e| format!("EarthSciAST parameters: {e}"))?;
        let forcing = prog.default_forcing();
        let blocks: BTreeMap<String, (usize, usize)> = prog
            .state_layout()
            .iter()
            .map(|b| {
                (
                    b.name.clone(),
                    (b.flat_offset, b.shape.iter().product::<usize>().max(1)),
                )
            })
            .collect();
        let mut map = Vec::with_capacity(dofs.states.len());
        for (name, (start, ext)) in &dofs.states {
            let n = ext.iter().product::<usize>();
            match blocks.get(name) {
                Some((off, len)) if *len == n => map.push((*start, *off, n)),
                Some((_, len)) => {
                    return Err(format!(
                        "the program's state {name} has {len} elements, the model's has {n}"
                    ))
                }
                None => return Err(format!("the program has no state {name}")),
            }
        }
        let read_map = read_map(&map, prog.state_reads().as_deref());
        Ok(Program {
            parameter_reads: prog.parameter_reads(),
            prog,
            p,
            forcing,
            sets: Mutex::new(ForcingSets::default()),
            blocks,
            map,
            read_map,
            observed: None,
            pool: Arc::default(),
            read_of: OnceLock::new(),
            threads: DocumentThreads::default(),
        })
    }

    /// This program with its whole-domain evaluations on the budget
    /// `threads` ([`DocumentThreads`]) in place of its own (serial) one.
    pub fn with_document_threads(mut self, threads: DocumentThreads) -> Program {
        self.threads = threads;
        self.pool = Arc::default();
        self
    }

    /// This program with its state `stand_in`, which `dofs` does not hold,
    /// read from `state` (spec/plan.md §7.8). The two share the compiled
    /// program and its workspaces.
    pub fn standing_for(
        &self,
        stand_in: &str,
        state: &str,
        dofs: &Dofs,
    ) -> Result<Program, String> {
        let r = dofs
            .dofs_of(state)
            .ok_or_else(|| format!("{state} is not a state"))?;
        let (off, len) = self
            .block_range(stand_in)
            .ok_or_else(|| format!("the program has no state {stand_in}"))?;
        if len != r.len() {
            return Err(format!(
                "{stand_in} has {len} elements, the state {state} it stands for {}",
                r.len()
            ));
        }
        let mut map = self.map.clone();
        map.push((r.start, off, len));
        Ok(Program {
            prog: self.prog.clone(),
            threads: self.threads.clone(),
            p: self.p.clone(),
            parameter_reads: self.parameter_reads.clone(),
            forcing: self.forcing.clone(),
            sets: Mutex::new(ForcingSets::default()),
            blocks: self.blocks.clone(),
            read_map: read_map(&map, self.prog.state_reads().as_deref()),
            map,
            observed: None,
            pool: Arc::clone(&self.pool),
            read_of: OnceLock::new(),
        })
    }

    /// The thread budget of this program's whole-domain evaluations.
    pub fn document_threads(&self) -> &DocumentThreads {
        &self.threads
    }

    /// Tests only: the thread budgets of the workspaces in this program's
    /// pool, which its whole-domain evaluations made.
    #[doc(hidden)]
    pub fn pooled_workspace_threads(&self) -> Vec<usize> {
        self.pool
            .lock()
            .expect("workspace pool")
            .iter()
            .map(|s| s.threads)
            .collect()
    }

    /// [`Program::new`] of the document `doc` with every observed of its
    /// flattened model readable by [`Program::observed`], without making
    /// the observed a state: the program is built from
    /// [`observed_document`]`(doc)`, which adds one new state per observed
    /// whose right-hand side is the observed itself. The observed keeps its
    /// definition and stays an observed, so one observed may read another
    /// and the document's own states and right-hand side are unchanged
    /// ([`Program::eval`] gives what [`Program::new`]'s program gives). A
    /// document with no states (an algebraic assembly) is accepted: `dofs`
    /// is then empty.
    pub fn with_observed(
        doc: &serde_json::Value,
        tspan: (f64, f64),
        dofs: &Dofs,
    ) -> Result<Program, String> {
        Program::with_observed_at(doc, None, tspan, dofs)
    }

    /// [`Program::with_observed`] of a document whose relative references
    /// (`operator_imports`, subsystem `ref`s, data paths) resolve against
    /// `base_path`, the directory of the file it was read from, as they do
    /// when the file is loaded from disk; `None` resolves them against the
    /// working directory.
    pub fn with_observed_at(
        doc: &serde_json::Value,
        base_path: Option<&std::path::Path>,
        tspan: (f64, f64),
        dofs: &Dofs,
    ) -> Result<Program, String> {
        let (probe, names) = observed_document_at(doc, base_path)?;
        let mut prog = Program::build(
            (&probe).into(),
            base_path,
            tspan,
            dofs,
            &|| Ok(HashMap::new()),
            false,
        )?
        .0;
        let observed = names
            .into_iter()
            .map(|(name, state)| {
                let (off, len) = prog
                    .block_range(&state)
                    .ok_or_else(|| format!("the program has no probe state {state} for {name}"))?;
                Ok((name, off, len))
            })
            .collect::<Result<_, String>>()?;
        prog.observed = Some(observed);
        Ok(prog)
    }

    /// The observeds [`Program::observed`] reports, by flattened name in
    /// code-point order; empty unless built by [`Program::with_observed`].
    pub fn observed_names(&self) -> impl Iterator<Item = &str> {
        self.observed.iter().flatten().map(|(n, _, _)| n.as_str())
    }

    /// The value of every observed of [`Program::observed_names`] at
    /// `(u, p, t)` with the forcing `forcing`, where `u` is the state in
    /// canonical order (empty for a document with no states) and `p` the
    /// program's parameters in its order ([`Program::default_parameters`]
    /// for the defaults). `forcing` `None` is the program's default forcing
    /// set, each data-fed parameter at its `default` (Julia's `F =
    /// nothing`); `Some(f)` fills the forcing slots from `f` as
    /// [`Program::forcing_set`] does. Each value is the observed over its
    /// declared shape, column-major (first index fastest); one element for
    /// a scalar. The observeds are evaluated by the compiled program, so an
    /// evaluation at the same `(u, p, t)` and forcing as the last one is
    /// not repeated. An error for a program not built by
    /// [`Program::with_observed`].
    pub fn observed(
        &self,
        u: &[f64],
        p: &[f64],
        t: f64,
        forcing: Option<&Forcing>,
    ) -> Result<BTreeMap<String, Vec<f64>>, String> {
        let Some(observed) = &self.observed else {
            return Err(
                "this program reports no observeds: build it with Program::with_observed".into(),
            );
        };
        let n: usize = self.map.iter().map(|&(_, _, len)| len).sum();
        if u.len() != n {
            return Err(format!("the state has {} values for {n} DOFs", u.len()));
        }
        if p.len() != self.p.len() {
            return Err(format!(
                "{} parameter values for the program's {} parameters",
                p.len(),
                self.p.len()
            ));
        }
        let fs = match forcing {
            Some(f) => self.forcing_set(f)?,
            None => self.default_set()?,
        };
        self.eval_with_set(
            |j| u[j],
            |i| p[i],
            t,
            &fs,
            |du| {
                observed
                    .iter()
                    .map(|(name, off, len)| (name.clone(), du[*off..off + len].to_vec()))
                    .collect()
            },
        )
    }

    /// The compiled program.
    pub fn program(&self) -> &RhsProgram {
        &self.prog
    }

    /// Each canonical state's block: (canonical start, program offset,
    /// length), in the DOF order's state order.
    pub fn state_map(&self) -> &[(usize, usize, usize)] {
        &self.map
    }

    /// The parameters at their defaults, in the program's order.
    pub fn default_parameters(&self) -> &[f64] {
        &self.p
    }

    /// The block of variable `name` in a program-layout vector: (offset,
    /// length).
    pub fn block_range(&self, name: &str) -> Option<(usize, usize)> {
        self.blocks.get(name).copied()
    }

    /// Compiles an evaluation at cells when supported by EarthSciAST and by
    /// this document. Otherwise the caller evaluates the whole document, and
    /// the error says why: EarthSciAST's refusal, or a repeated axis.
    pub fn cell_program(&self, sets: &[String], capacity: usize) -> Result<CellProgram, String> {
        // EarthSciAST's gather and scatter store only one stride per cell
        // set. A repeated axis would address the wrong element.
        let layout = self.prog.layout();
        let mut blocks = layout.u.iter().chain(&layout.aux);
        if let Some(block) = blocks.find(|block| {
            let times = |set| block.sets.iter().filter(|axis| *axis == set).count();
            sets.iter().any(|set| times(set) > 1)
        }) {
            return Err(format!(
                "the state {} carries one of the sets more than once",
                block.name
            ));
        }
        let compiled = self.prog.cell_program(sets, capacity);
        let compiled = Arc::new(compiled.map_err(|e| e.to_string())?);
        Ok(CellProgram {
            compiled,
            reads: Arc::new(CellReads {
                sets: sets.to_vec(),
                by_cell: Mutex::new(HashMap::new()),
                lane_bounds: OnceLock::new(),
            }),
        })
    }

    /// The runs `(canonical start, program offset, length)` of `entries`
    /// (blocks of the canonical state in the program's layout, as
    /// [`Program::state_map`] lists them) that lie on the cell `cell` (its
    /// 1-based indices on `sets`): every element of every state block that
    /// carries all of `sets` and is at those indices. A cell program over
    /// `sets` reads a state only at its listed cells (it refuses a rule
    /// that reads another cell along a cell set, and leaves out a state
    /// without every cell set), so these runs of the program's read map are
    /// all a call at `cell` can read; for a written map they are all it
    /// writes. `None` when a block's offset in the program's layout is not
    /// its offset in the state layout.
    pub fn cell_runs(
        &self,
        entries: &[(usize, usize, usize)],
        sets: &[String],
        cell: &[i32],
    ) -> Option<Vec<(usize, usize, usize)>> {
        let mut by_off: Vec<(usize, usize, usize)> = entries.to_vec();
        by_off.sort_by_key(|&(_, off, _)| off);
        let mut slots = Vec::new();
        for b in self.cell_run_blocks(&by_off) {
            if self.blocks.get(&b.name).map(|r| r.0) != Some(b.base) {
                return None;
            }
            let dims: Option<Vec<usize>> = sets
                .iter()
                .map(|s| b.sets.iter().position(|x| x == s))
                .collect();
            let Some(dims) = dims else {
                continue;
            };
            let mut base = b.base;
            for (&d, &c) in dims.iter().zip(cell) {
                let (lo, hi) = b.storage[d];
                let c = i64::from(c);
                if c < lo || c > hi {
                    return None;
                }
                base += (c - lo) as usize * b.strides[d];
            }
            // Every combination of the other axes, first axis fastest.
            let others: Vec<(usize, usize)> = (0..b.sets.len())
                .filter(|d| !dims.contains(d))
                .map(|d| {
                    let (lo, hi) = b.storage[d];
                    ((hi - lo + 1).max(0) as usize, b.strides[d])
                })
                .collect();
            let count: usize = others.iter().map(|&(n, _)| n).product();
            let mut idx = vec![0usize; others.len()];
            for _ in 0..count {
                let off = base
                    + idx
                        .iter()
                        .zip(&others)
                        .map(|(&i, &(_, st))| i * st)
                        .sum::<usize>();
                slots.push(off);
                for (i, &(n, _)) in idx.iter_mut().zip(&others) {
                    *i += 1;
                    if *i < n {
                        break;
                    }
                    *i = 0;
                }
            }
        }
        slots.sort_unstable();
        slots.dedup();
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for off in slots {
            let k = by_off.partition_point(|&(_, o, n)| o + n <= off);
            let Some(&(start, o, n)) = by_off.get(k) else {
                continue;
            };
            if off < o || off >= o + n {
                continue;
            }
            let j = start + (off - o);
            match runs.last_mut() {
                Some((s0, o0, l)) if *s0 + *l == j && *o0 + *l == off => *l += 1,
                _ => runs.push((j, off, 1)),
            }
        }
        Some(runs)
    }

    /// The layout blocks touched by entries sorted by program offset.
    fn cell_run_blocks<'a>(
        &'a self,
        by_off: &'a [(usize, usize, usize)],
    ) -> impl Iterator<Item = &'a TileBlock> {
        self.prog.layout().u.iter().filter(move |b| {
            let len = b.len();
            let first = by_off.partition_point(|&(_, off, n)| off + n <= b.base);
            len != 0
                && by_off
                    .get(first)
                    .is_some_and(|&(_, off, _)| off < b.base + len)
        })
    }

    /// The same layout and storage restrictions as `cell_runs`, without
    /// gathering a cell's slots or coalescing them into staged copy runs.
    fn lane_bounds(&self, sets: &[String]) -> Option<Vec<(i64, i64)>> {
        let mut by_off = self.read_map.clone();
        by_off.sort_by_key(|&(_, off, _)| off);
        let mut bounds = vec![(i64::MIN, i64::MAX); sets.len()];
        for b in self.cell_run_blocks(&by_off) {
            if self.blocks.get(&b.name).map(|r| r.0) != Some(b.base) {
                return None;
            }
            let axes: Option<Vec<_>> = sets
                .iter()
                .map(|set| b.sets.iter().position(|axis| axis == set))
                .collect();
            if let Some(axes) = axes {
                for ((lo, hi), axis) in bounds.iter_mut().zip(axes) {
                    let (start, end) = b.storage[axis];
                    *lo = (*lo).max(start);
                    *hi = (*hi).min(end);
                }
            }
        }
        Some(bounds)
    }

    /// The buffers of one caller of [`Program::eval_cells_with`] for the
    /// cell program `cp` of this program.
    pub fn cell_scratch(&self, cp: &CellProgram) -> CellScratch {
        let n = self.prog.n_states();
        CellScratch {
            cp: Arc::clone(&cp.compiled),
            ws: cp.compiled.new_workspace(),
            reads: Arc::clone(&cp.reads),
            runs: HashMap::default(),
            extra_layout: Vec::new(),
            extra_runs: Default::default(),
            lane_plans: VecDeque::new(),
            u: vec![0.0; n],
            p: vec![0.0; self.p.len()],
            du: vec![0.0; n],
        }
    }

    /// [`Program::eval_with_set`] at the cells `cells` of the cell program
    /// used to build `s` (EarthSciAST's `cell_program`, API_SPEC §5.8):
    /// `cells` is `[D, n]`, column-major, 1-based. `g` receives a
    /// program-layout vector holding, at every element on a listed cell of
    /// every state that carries the cell sets, the whole-domain evaluation's
    /// value bit for bit; its other elements are unspecified.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_cells_with<R>(
        &self,
        s: &mut CellScratch,
        u: impl Fn(usize) -> f64,
        p: impl Fn(usize) -> f64,
        t: f64,
        fs: &ForcingSet,
        cells: &[i32],
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        self.eval_cells_with_extra(s, u, p, t, fs, &[], cells, g)
    }

    /// [`Program::eval_cells_with`] with states the DOF order does not hold
    /// set as [`Program::eval_with_extra`] sets them (a held operator's held
    /// states, D165).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_cells_with_extra<R>(
        &self,
        s: &mut CellScratch,
        u: impl Fn(usize) -> f64,
        p: impl Fn(usize) -> f64,
        t: f64,
        fs: &ForcingSet,
        extra: &[(usize, &[f64])],
        cells: &[i32],
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        if let Some(plan) = self.lane_plan(s, cells) {
            self.fill_parameters(&mut s.p, p);
            for b in &plan.batches {
                s.cp.eval_batch_filled(
                    &cells[b.cells.clone()],
                    &s.p,
                    t,
                    fs,
                    &mut s.du,
                    &mut s.ws,
                    |lu, _| {
                        // Keep the cell-local values already set in scratch,
                        // then apply the canonical state and extra slices.
                        for &(dst, slot) in &b.staged_reads {
                            lu[dst as usize] = s.u[slot as usize];
                        }
                        for &(dst, src) in &b.reads {
                            lu[dst as usize] = u(src as usize);
                        }
                        for &(off, vals) in extra {
                            let lo = b
                                .by_slot
                                .partition_point(|&(slot, _)| (slot as usize) < off);
                            for &(slot, dst) in &b.by_slot[lo..] {
                                let Some(&v) = vals.get(slot as usize - off) else {
                                    break;
                                };
                                lu[dst as usize] = v;
                            }
                        }
                    },
                )
                .map_err(|e| format!("EarthSciAST evaluation at cells: {e}"))?;
            }
            return Ok(g(&s.du));
        }
        self.fill_cells(s, u, p, extra, cells);
        s.cp.eval_cells_into(&s.u, &[], &s.p, t, fs, cells, &mut s.du, &mut s.ws)
            .map_err(|e| format!("EarthSciAST evaluation at cells: {e}"))?;
        Ok(g(&s.du))
    }

    /// How `s`'s cell program fills its lane buffers at `cells` straight
    /// from the caller's state, reused for recent lists: `None` when
    /// the program reads every cell's state whole (see [`Self::cell_runs`])
    /// or reads read-only inputs, which are staged through `s.u` instead.
    fn lane_plan(&self, s: &mut CellScratch, cells: &[i32]) -> Option<Arc<LanePlan>> {
        if let Some(i) = s.lane_plans.iter().position(|(key, _)| key == cells) {
            let entry = s.lane_plans.remove(i).expect("cached lane plan");
            let plan = entry.1.clone();
            s.lane_plans.push_front(entry);
            return plan;
        }
        let plan = self.build_lane_plan(s, cells).map(Arc::new);
        if s.lane_plans.len() == RECENT_LANE_PLANS {
            s.lane_plans.pop_back();
        }
        s.lane_plans.push_front((cells.to_vec(), plan.clone()));
        plan
    }

    fn build_lane_plan(&self, s: &CellScratch, cells: &[i32]) -> Option<LanePlan> {
        let d = s.reads.sets.len();
        if d == 0 || cells.is_empty() {
            return None;
        }
        // Where `fill_cells` would copy every read whole, stage as it does.
        let bounds = s
            .reads
            .lane_bounds
            .get_or_init(|| self.lane_bounds(&s.reads.sets))
            .as_ref()?;
        if cells.chunks_exact(d).any(|cell| {
            cell.iter()
                .zip(bounds)
                .any(|(&c, &(lo, hi))| !(lo..=hi).contains(&i64::from(c)))
        }) {
            return None;
        }
        let cp = &s.cp;
        let read_of = self.read_of.get_or_init(|| {
            let mut of = vec![u32::MAX; self.prog.n_states()];
            for &(start, off, len) in &self.read_map {
                for k in 0..len {
                    of[off + k] = (start + k) as u32;
                }
            }
            of
        });
        let per = cp.capacity() * d;
        let mut batches = Vec::new();
        let mut at = 0;
        while at < cells.len() {
            let end = (at + per).min(cells.len());
            let slots = cp.lane_slots(&cells[at..end]).ok()?;
            if slots.aux.iter().any(|&a| a != usize::MAX) {
                return None;
            }
            let mut reads = Vec::new();
            let mut staged_reads = Vec::new();
            let mut by_slot = Vec::new();
            for (dst, &slot) in slots.u.iter().enumerate() {
                if slot == usize::MAX {
                    continue;
                }
                by_slot.push((slot as u32, dst as u32));
                if let Some(&src) = read_of.get(slot).filter(|&&src| src != u32::MAX) {
                    reads.push((dst as u32, src));
                } else {
                    staged_reads.push((dst as u32, slot as u32));
                }
            }
            by_slot.sort_unstable();
            batches.push(LaneBatch {
                cells: at..end,
                reads,
                staged_reads,
                by_slot,
            });
            at = end;
        }
        Some(LanePlan { batches })
    }

    /// [`Program::eval_cells_with_extra`] with the evaluation done by
    /// `eval(u, p, du)` on the program-layout state, parameters and result
    /// instead of the cell program itself: `eval` must write, at every
    /// listed cell, what the cell program writes there (an evaluation of
    /// the same cells through another lane program, D231).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_cells_by<R>(
        &self,
        s: &mut CellScratch,
        u: impl Fn(usize) -> f64,
        p: impl Fn(usize) -> f64,
        extra: &[(usize, &[f64])],
        cells: &[i32],
        eval: impl FnOnce(&[f64], &[f64], &mut [f64]) -> Result<(), String>,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        self.fill_cells(s, u, p, extra, cells);
        eval(&s.u, &s.p, &mut s.du)?;
        Ok(g(&s.du))
    }

    /// Writes into `s` what a cell program reads at `cells`: the canonical
    /// state's runs there, the states `extra` and the parameters.
    /// The runs of the canonical state the cell program reads at `cell`
    /// ([`Self::cell_runs`]): this caller's, else the program's, else
    /// found now and kept in both.
    fn runs_at(&self, s: &mut CellScratch, cell: &[i32]) -> Option<CellRuns> {
        if let Some(r) = s.runs.get(cell) {
            return r.clone();
        }
        let r = {
            let mut by_cell = s.reads.by_cell.lock().expect("cell reads");
            match by_cell.get(cell) {
                Some(r) => r.clone(),
                None => {
                    let r = self
                        .cell_runs(&self.read_map, &s.reads.sets, cell)
                        .map(Arc::from);
                    by_cell.insert(cell.to_vec(), r.clone());
                    r
                }
            }
        };
        s.runs.insert(cell.to_vec(), r.clone());
        r
    }

    /// Every element of the canonical state the program reads, with the
    /// program's state slot it is read into.
    pub fn read_slots(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.read_map
            .iter()
            .flat_map(|&(start, off, len)| (0..len).map(move |k| (start + k, off + k)))
    }

    fn fill_cells(
        &self,
        s: &mut CellScratch,
        u: impl Fn(usize) -> f64,
        p: impl Fn(usize) -> f64,
        extra: &[(usize, &[f64])],
        cells: &[i32],
    ) {
        // Only what the program can read at the listed cells; the other
        // elements of `s.u` are never read.
        let d = s.reads.sets.len();
        let mut whole = false;
        for cell in cells.chunks_exact(d.max(1)) {
            let runs = self.runs_at(s, cell);
            match runs {
                Some(runs) => {
                    for &(start, off, len) in runs.iter() {
                        for k in 0..len {
                            s.u[off + k] = u(start + k);
                        }
                    }
                }
                None => {
                    whole = true;
                    break;
                }
            }
        }
        if whole || d == 0 {
            for &(start, off, len) in &self.read_map {
                for k in 0..len {
                    s.u[off + k] = u(start + k);
                }
            }
        }
        // The states set per evaluation: at the cells only, as the state's
        // runs there, since a cell program reads a state only at its cells
        // (the whole of each state would be copied for every call of a
        // group's evaluation otherwise).
        if whole || d == 0 || !self.fill_extra_at_cells(s, extra, cells) {
            for &(off, vals) in extra {
                s.u[off..off + vals.len()].copy_from_slice(vals);
            }
        }
        self.fill_parameters(&mut s.p, p);
    }

    /// Writes the parameters the program may read into `to`; what it does not
    /// read stays as it is.
    fn fill_parameters(&self, to: &mut [f64], p: impl Fn(usize) -> f64) {
        match &self.parameter_reads {
            Some(reads) => reads.iter().for_each(|&k| to[k] = p(k)),
            None => (to.iter_mut().enumerate()).for_each(|(k, slot)| *slot = p(k)),
        }
    }

    /// Writes into `s` the elements of the states `extra` (offset, values)
    /// at `cells` (as [`Program::cell_runs`] finds them), reusing the runs
    /// found for a cell before. Returns `false` when any cell's runs could
    /// not be found, so the caller copies the full slices.
    fn fill_extra_at_cells(
        &self,
        s: &mut CellScratch,
        extra: &[(usize, &[f64])],
        cells: &[i32],
    ) -> bool {
        if extra.is_empty() {
            return true;
        }
        let d = s.reads.sets.len();
        let layout = &mut s.extra_layout;
        if layout.len() != extra.len()
            || layout
                .iter()
                .zip(extra)
                .any(|(&(_, o, n), &(off, v))| o != off || n != v.len())
        {
            layout.clear();
            let mut start = 0;
            for &(off, v) in extra {
                layout.push((start, off, v.len()));
                start += v.len() + 1;
            }
            s.extra_runs.clear();
        }
        for cell in cells.chunks_exact(d) {
            let runs = if let Some(runs) = s.extra_runs.get(cell) {
                runs
            } else {
                let runs = self.cell_runs(layout, &s.reads.sets, cell).map(|runs| {
                    runs.into_iter()
                        .map(|(j, offset, len)| {
                            let source = layout.partition_point(|&(start, _, _)| start <= j) - 1;
                            ExtraRun {
                                source,
                                start: j - layout[source].0,
                                offset,
                                len,
                            }
                        })
                        .collect()
                });
                s.extra_runs.entry(cell.to_vec()).or_insert(runs)
            };
            let Some(runs) = runs else {
                return false;
            };
            for &ExtraRun {
                source,
                start,
                offset,
                len,
            } in runs
            {
                s.u[offset..offset + len].copy_from_slice(&extra[source].1[start..start + len]);
            }
        }
        true
    }

    /// The names of the program's forcing slots, in slot order.
    pub fn forcing_slot_names(&self) -> Vec<&str> {
        self.prog
            .forcing_slots()
            .iter()
            .map(|s| s.name.as_str())
            .collect()
    }

    /// The program's forcing set filled from `f`: each slot's buffer is
    /// `f`'s buffer of the slot's parameter. A slot `f` has no buffer for,
    /// or one of the wrong length, is an error. Sets are kept for the last
    /// few `f`s, so asking again is cheap.
    pub fn forcing_set(&self, f: &Forcing) -> Result<ForcingSet, String> {
        let slots = self.prog.forcing_slots();
        if slots.is_empty() {
            return Ok(self.forcing.clone());
        }
        let mut sets = self.sets.lock().expect("forcing sets");
        if let Some((_, fs)) = sets.recent.iter().find(|(id, _)| *id == f.id()) {
            return Ok(fs.clone());
        }
        let bufs = slots
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                if slot.kind == earthsci_ast::SlotKind::ArrayParameter {
                    if let Some(Some(buf)) = sets.values.get(i) {
                        return Ok(Arc::clone(buf));
                    }
                    if sets.default_bufs.is_empty() {
                        sets.default_bufs.resize(slots.len(), None);
                    }
                    let default = sets.default_bufs[i]
                        .get_or_insert_with(|| Arc::from(self.forcing.buffer(i)));
                    return Ok(Arc::clone(default));
                }
                f.bufs().get(&slot.name).cloned().ok_or_else(|| {
                    format!(
                        "the program's forcing slot {} has no buffer in the forcing set",
                        slot.name
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let fs = ForcingSet::new(&self.prog, bufs)
            .map_err(|e| format!("EarthSciAST forcing set: {e}"))?;
        if sets.recent.len() >= 8 {
            sets.recent.remove(0);
        }
        sets.recent.push((f.id(), fs.clone()));
        Ok(fs)
    }

    /// The default forcing set, with the array parameters' values set by
    /// [`Program::set_array_parameter`].
    fn default_set(&self) -> Result<ForcingSet, String> {
        if self.prog.forcing_slots().is_empty() {
            return Ok(self.forcing.clone());
        }
        let mut sets = self.sets.lock().expect("forcing sets");
        if sets.values.iter().all(Option::is_none) {
            return Ok(self.forcing.clone());
        }
        if let Some(fs) = &sets.defaults {
            return Ok(fs.clone());
        }
        let bufs = (0..self.prog.forcing_slots().len())
            .map(|i| {
                sets.values
                    .get(i)
                    .cloned()
                    .flatten()
                    .unwrap_or_else(|| Arc::from(self.forcing.buffer(i)))
            })
            .collect();
        let fs = ForcingSet::new(&self.prog, bufs)
            .map_err(|e| format!("EarthSciAST forcing set: {e}"))?;
        sets.defaults = Some(fs.clone());
        Ok(fs)
    }

    /// Checks the length of a proposed array parameter update. Returns
    /// whether the program has a run-time slot for this parameter.
    pub fn validate_array_parameter(&self, name: &str, len: usize) -> Result<bool, String> {
        let mut found = false;
        for slot in self.prog.forcing_slots() {
            if slot.kind != earthsci_ast::SlotKind::ArrayParameter || slot.name != name {
                continue;
            }
            if slot.len() != len {
                return Err(format!(
                    "the array parameter {name} has {} elements, the value given {len}",
                    slot.len()
                ));
            }
            found = true;
        }
        Ok(found)
    }

    /// Sets the values of the array parameter `name` (column-major) for
    /// every later evaluation, in place of the document's `default`, when
    /// the program reads it from a run-time slot (EarthSciAST's
    /// `runtime_array_parameters`). Returns whether it does.
    pub fn set_array_parameter(&self, name: &str, values: &Arc<[f64]>) -> Result<bool, String> {
        if !self.validate_array_parameter(name, values.len())? {
            return Ok(false);
        }
        let slots = self.prog.forcing_slots();
        let mut sets = self.sets.lock().expect("forcing sets");
        sets.values.resize(slots.len(), None);
        for (i, slot) in slots.iter().enumerate() {
            if slot.kind == earthsci_ast::SlotKind::ArrayParameter && slot.name == name {
                sets.values[i] = Some(Arc::clone(values));
            }
        }
        sets.recent.clear();
        sets.defaults = None;
        Ok(true)
    }

    /// Evaluates `f(u, p, t)` with the forcing `forcing`, where `u(j)` is
    /// canonical DOF `j` and `p(i)` the program's parameter `i`, and hands
    /// the program-layout result to `g`. A workspace that last evaluated
    /// the same `(u, p, t)`, bit for bit, with the same forcing set, is not
    /// evaluated again.
    pub fn eval_with<R>(
        &self,
        u: impl Fn(usize) -> f64,
        p: impl Fn(usize) -> f64,
        t: f64,
        forcing: &Forcing,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let fs = self.forcing_set(forcing)?;
        self.eval_with_set(u, p, t, &fs, g)
    }

    /// [`Program::eval_with`] with the program's own forcing set `fs`.
    pub fn eval_with_set<R>(
        &self,
        u: impl Fn(usize) -> f64,
        p: impl Fn(usize) -> f64,
        t: f64,
        fs: &ForcingSet,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        self.eval_with_extra(u, p, t, fs, &[], g)
    }

    /// [`Program::eval_with_set`], with states the DOF order does not hold
    /// set too: each `(offset, values)` writes `values` into the program's
    /// `u` from `offset` (a runtime's input, such as the shifts of
    /// spec/methods.md §16.2). Empty blocks are ignored. Every other such
    /// state is 0.
    pub fn eval_with_extra<R>(
        &self,
        u: impl Fn(usize) -> f64,
        p: impl Fn(usize) -> f64,
        t: f64,
        fs: &ForcingSet,
        extra: &[(usize, &[f64])],
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        self.eval_packed(
            |s, same| {
                for &(start, off, len) in &self.read_map {
                    update_inputs(&mut s[off..off + len], (start..start + len).map(&u), same);
                }
            },
            p,
            t,
            fs,
            extra,
            g,
        )
    }

    /// [`Program::eval_with_extra`] with the canonical state as a slice:
    /// `u[j]` is canonical DOF `j`. The same evaluation, copying each block
    /// as a whole.
    pub fn eval_slice_with_extra<R>(
        &self,
        u: &[f64],
        p: impl Fn(usize) -> f64,
        t: f64,
        fs: &ForcingSet,
        extra: &[(usize, &[f64])],
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        self.eval_packed(
            |s, same| {
                for &(start, off, len) in &self.read_map {
                    update_slice(&mut s[off..off + len], &u[start..start + len], same);
                }
            },
            p,
            t,
            fs,
            extra,
            g,
        )
    }

    /// The evaluation behind [`Program::eval_with_extra`]: `pack(u, same)`
    /// writes the canonical state's blocks into the program's `u`, clearing
    /// `same` when a value changes.
    fn eval_packed<R>(
        &self,
        pack: impl FnOnce(&mut [f64], &mut bool),
        p: impl Fn(usize) -> f64,
        t: f64,
        fs: &ForcingSet,
        extra: &[(usize, &[f64])],
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let threads = self.threads.get();
        // A workspace made under another budget is dropped, and one made
        // for this budget in its place.
        let popped = self
            .pool
            .lock()
            .expect("workspace pool")
            .pop()
            .filter(|s| s.threads == threads);
        let mut s = popped.unwrap_or_else(|| {
            let n = self.prog.n_states();
            let mut ws = match std::num::NonZeroUsize::new(threads) {
                Some(t) if t.get() > 1 => self.prog.new_workspace_threaded(t),
                _ => self.prog.new_workspace(),
            };
            // `du` is this scratch's own, zero when allocated, and only the
            // program writes it: the rows it never writes stay zero.
            ws.set_keep_unwritten(true);
            Scratch {
                #[cfg(test)]
                identity: Arc::new(()),
                ws,
                threads,
                u: vec![0.0; n],
                p: vec![0.0; self.p.len()],
                du: vec![0.0; n],
                t: f64::NAN,
                epoch: 0,
                valid: false,
            }
        });
        let mut same = s.valid && s.t.to_bits() == t.to_bits() && s.epoch == fs.epoch();
        pack(&mut s.u, &mut same);
        let np = s.p.len();
        update_inputs(&mut s.p, (0..np).map(p), &mut same);
        for &(off, xs) in extra {
            if xs.is_empty() {
                continue;
            }
            update_inputs(&mut s.u[off..off + xs.len()], xs.iter().copied(), &mut same);
        }
        s.t = t;
        s.epoch = fs.epoch();
        let res = if same {
            Ok(())
        } else {
            self.prog
                .eval_into(&s.u, &[], &s.p, t, fs, &mut s.du, &mut s.ws)
                .map_err(|e| format!("EarthSciAST evaluation: {e}"))
        };
        s.valid = res.is_ok();
        let r = res.map(|()| g(&s.du));
        if self.threads.keeps_workspaces() {
            self.pool.lock().expect("workspace pool").push(s);
        }
        r
    }

    /// Evaluates `f(u, p, t)` with the parameters at their defaults and
    /// hands the program-layout result to `g`.
    pub(crate) fn with_du<R>(
        &self,
        u: &[f64],
        t: f64,
        forcing: &Forcing,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        self.eval_with(|j| u[j], |i| self.p[i], t, forcing, g)
    }

    /// [`Program::with_du`] with states the DOF order does not hold set
    /// from `extra` ([`Program::eval_with_extra`]): a held operator's held
    /// states (spec/plan.md §5.4.1).
    pub(crate) fn with_du_extra<R>(
        &self,
        u: &[f64],
        t: f64,
        forcing: &Forcing,
        extra: &[(usize, &[f64])],
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let fs = self.forcing_set(forcing)?;
        self.eval_with_extra(|j| u[j], |i| self.p[i], t, &fs, extra, g)
    }

    /// [`Program::eval`] with the states `extra` set
    /// ([`Program::with_du_extra`]).
    pub fn eval_extra(
        &self,
        dofs: &Dofs,
        u: &[f64],
        t: f64,
        forcing: &Forcing,
        extra: &[(usize, &[f64])],
    ) -> Result<Vec<f64>, String> {
        self.with_du_extra(u, t, forcing, extra, |du| {
            let mut out = vec![0.0; dofs.n];
            for &(start, off, len) in &self.map {
                out[start..start + len].copy_from_slice(&du[off..off + len]);
            }
            out
        })
    }

    /// `f(u, p, t; F)` in canonical order.
    pub fn eval(
        &self,
        dofs: &Dofs,
        u: &[f64],
        t: f64,
        forcing: &Forcing,
    ) -> Result<Vec<f64>, String> {
        self.with_du(u, t, forcing, |du| {
            let mut out = vec![0.0; dofs.n];
            for &(start, off, len) in &self.map {
                out[start..start + len].copy_from_slice(&du[off..off + len]);
            }
            out
        })
    }

    /// `S_r` (spec/plan.md §8.2, D106) at `(u, t)` with `forcing`: for every
    /// canonical DOF, the sum of the absolute values of the operator's terms
    /// there. `self` is the program of the probe document of the operator's
    /// terms `vars` (each term's variable, in term order), whose state
    /// `JacobianEval.term_k` holds the `k`-th term alone (§5.2.2).
    pub fn summand_magnitudes(
        &self,
        dofs: &Dofs,
        vars: &[&str],
        u: &[f64],
        t: f64,
        forcing: &Forcing,
    ) -> Result<Vec<f64>, String> {
        self.with_du(u, t, forcing, |du| {
            let mut s = vec![0.0; dofs.n];
            for (k, x) in vars.iter().enumerate() {
                let name = crate::derived::probe_state(k);
                let (Some(block), Some(range)) = (self.block(du, &name), dofs.dofs_of(x)) else {
                    return Err(format!("the terms' probe has no {name} for {x}"));
                };
                if block.len() != range.len() {
                    return Err(format!(
                        "{name} has {} cells, {x} {}",
                        block.len(),
                        range.len()
                    ));
                }
                for (i, v) in block.iter().enumerate() {
                    s[range.start + i] += v.abs();
                }
            }
            Ok(s)
        })?
    }

    /// The block of variable `name` in a program-layout vector.
    pub fn block<'v>(&self, v: &'v [f64], name: &str) -> Option<&'v [f64]> {
        self.blocks.get(name).map(|(off, len)| &v[*off..off + len])
    }
}

/// The model [`observed_document`] declares its probe states in. A
/// document that already has a component of this name is refused.
pub const OBSERVED_COMPONENT: &str = "ObservedEval";

/// The probe state [`observed_document`] adds for the observed at position
/// `k` (0-based) of the code-point order of the observeds' flattened names:
/// `ObservedEval.o_<k+1>`. The state's name is 1-based in both planners
/// (spec/operator-interface.md §8.5); like [`crate::derived::probe_state`],
/// each binding takes the position in its own language's indexing, so
/// Rust's `observed_state(0)` and Julia's `observed_state(1)` are both
/// `ObservedEval.o_1`.
pub fn observed_state(k: usize) -> String {
    format!("{OBSERVED_COMPONENT}.o_{}", k + 1)
}

/// The document `doc` with one new state per observed of its flattened
/// model, so that a program built from it reports the observeds' values in
/// its right-hand side: the observed at position `k` of the code-point
/// order of their flattened names gets the state [`observed_state`]`(k)`,
/// declared in the model [`OBSERVED_COMPONENT`] with the observed's
/// declared shape and `default` `0.0`, whose right-hand side is the
/// observed itself (`D(s) = o`, or for an array the `faq` of `o` over its
/// shape). Nothing else changes: each observed keeps its definition, which
/// is compiled as it is in `doc` (no definition is substituted or
/// expanded), so an observed that reads another still reads that
/// observed's value, and the document's own states keep their equations.
/// Also returns each observed's flattened name with its probe state, in
/// that order. An observed declared with no `shape` is taken as a scalar.
pub fn observed_document(
    doc: &serde_json::Value,
) -> Result<(serde_json::Value, Vec<(String, String)>), String> {
    observed_document_at(doc, None)
}

/// [`observed_document`], the document's relative references resolved
/// against `base_path` (see [`Program::with_observed_at`]).
fn observed_document_at(
    doc: &serde_json::Value,
    base_path: Option<&std::path::Path>,
) -> Result<(serde_json::Value, Vec<(String, String)>), String> {
    use serde_json::{json, Map, Value};
    let options = earthsci_ast::LoadOptions {
        base_path: base_path.map(std::path::Path::to_path_buf),
        ..Default::default()
    };
    let file = earthsci_ast::load_document_with_options(doc, &options)
        .map_err(|e| format!("EarthSciAST load: {e}"))?;
    let flat = earthsci_ast::flatten(&file).map_err(|e| format!("EarthSciAST flatten: {e}"))?;
    let mut observeds: Vec<(&String, Vec<String>)> = flat
        .observed_variables
        .iter()
        .map(|(n, v)| (n, v.shape.clone().unwrap_or_default()))
        .collect();
    observeds.sort();
    let mut out = doc.clone();
    let top = out
        .as_object_mut()
        .ok_or("the document is not a JSON object")?;
    // Every component kind (models, reaction systems, data sources, ...)
    // is a top-level map by name.
    if let Some((key, _)) = top
        .iter()
        .find(|(_, m)| m.get(OBSERVED_COMPONENT).is_some())
    {
        return Err(format!(
            "the document already has a component {OBSERVED_COMPONENT} (in {key}), the name the observed probe states take"
        ));
    }
    let mut variables = Map::new();
    let mut equations = Vec::new();
    let mut pairs = Vec::with_capacity(observeds.len());
    for (k, (name, shape)) in observeds.into_iter().enumerate() {
        let x = observed_state(k);
        let local = x.rsplit_once('.').map_or(x.as_str(), |(_, v)| v);
        let mut decl = json!({"type": "unknown", "default": 0.0});
        let rhs = if shape.is_empty() {
            json!(name)
        } else {
            decl["shape"] = json!(shape);
            let idx: Vec<String> = (1..=shape.len()).map(|i| format!("_o{i}")).collect();
            let mut args = vec![json!(name)];
            args.extend(idx.iter().map(|i| json!(i)));
            json!({
                "op": "faq",
                "args": [],
                "output_idx": idx,
                "ranges": Value::Object(crate::model::lifted_ranges(&idx, &shape)),
                "expr": {"op": "index", "args": args},
            })
        };
        variables.insert(local.to_string(), decl);
        equations.push(json!({"lhs": {"op": "D", "args": [x], "wrt": "t"}, "rhs": rhs}));
        pairs.push((name.clone(), x));
    }
    let models = top
        .entry("models")
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .ok_or("the document's models are not a JSON object")?;
    models.insert(
        OBSERVED_COMPONENT.to_string(),
        json!({"variables": variables, "equations": equations}),
    );
    Ok((out, pairs))
}

/// A band Jacobian: `(row DOF, column DOF)` to the summed band values
/// (esm-jacobian-spec §4 additivity). Its keys are the band pattern.
pub type Sparse = BTreeMap<(usize, usize), f64>;

/// Evaluate a column index or guard at one point. The AST's scalar evaluator
/// handles ordinary calls; a call that gathers a constant array needs its
/// array argument and call frame while its gathers are folded.
fn eval_band_value(
    expression: &Expr,
    bind: &HashMap<String, f64>,
    ops: &OperatorRegistry,
) -> Result<f64, String> {
    if let Ok(value) = earthsci_ast::evaluate_with_operators(expression, bind, ops) {
        return Ok(value);
    }
    let folded = fold_band_gathers(expression, bind, ops, &Frame::root())?;
    earthsci_ast::evaluate(&folded, bind).map_err(|e| format!("{e:?}"))
}

/// Fold literal gathers at this point. Call frames resolve array arguments
/// where the callee reads them, including when a nested call forwards them.
fn fold_band_gathers(
    expression: &Expr,
    bind: &HashMap<String, f64>,
    ops: &OperatorRegistry,
    frame: &Frame,
) -> Result<Expr, String> {
    let node = match expression {
        Expr::Variable(name) => {
            let (value, outer) = frame.leaf(name);
            return if matches!(value, Expr::Variable(_)) {
                Ok(value)
            } else {
                fold_band_gathers(&value, bind, ops, &outer)
            };
        }
        Expr::Operator(node) => node,
        _ => return Ok(expression.clone()),
    };
    if let Some(call) = reference_node(node) {
        let def = ops
            .resolve(&call)
            .ok_or_else(|| format!("the band operator registry does not hold {}", call.name))?;
        if let Some(param) = def.params.iter().find(|p| call.binding(p).is_none()) {
            return Err(format!(
                "the reference to {} does not bind {param}",
                call.name
            ));
        }
        let body = def
            .body
            .as_ref()
            .ok_or_else(|| format!("the band operator {} has no body", call.name))?;
        let value = fold_band_gathers(body, bind, ops, &frame.enter(&call, def))?;
        if matches!(&value, Expr::Operator(n) if n.op == "const" && n.value.as_ref().is_some_and(earthsci_ast::ConstValue::is_array))
        {
            return Ok(value);
        }
        return earthsci_ast::evaluate(&value, bind)
            .map(Expr::Number)
            .map_err(|e| format!("{e:?}"));
    }
    let mut error = None;
    let folded = node.map_children(
        &mut |child| match fold_band_gathers(child, bind, ops, frame) {
            Ok(value) => value,
            Err(e) => {
                error.get_or_insert(e);
                child.clone()
            }
        },
    );
    if let Some(e) = error {
        return Err(e);
    }
    if folded.op == "index" {
        if let Some(Expr::Operator(base)) = folded.args.first() {
            if base.op == "const" {
                let value = base.value.as_ref().ok_or("const without value")?;
                let offsets = folded.args[1..]
                    .iter()
                    .map(|arg| {
                        let number =
                            earthsci_ast::evaluate(arg, bind).map_err(|e| format!("{e:?}"))?;
                        usize::try_from(number.round() as i64)
                            .ok()
                            .and_then(|i| i.checked_sub(1))
                            .ok_or_else(|| "out-of-range const gather".to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if let Some(data) = value.as_dense() {
                    return data
                        .get(offsets.as_slice())
                        .copied()
                        .map(Expr::Number)
                        .ok_or_else(|| "out-of-range const gather".to_string());
                }
                let mut cell = value.as_json().ok_or("const without value")?;
                for i in offsets {
                    cell = cell.get(i).ok_or("out-of-range const gather")?;
                }
                return cell
                    .as_f64()
                    .map(Expr::Number)
                    .ok_or_else(|| "non-numeric const gather".to_string());
            }
        }
    }
    Ok(Expr::operator(folded))
}

pub(crate) fn band_has_references(en: &JacEntry) -> bool {
    en.band.cidx.iter().any(has_reference) || en.band.guard.as_ref().is_some_and(has_reference)
}

/// The operator registry the column indices and guards of `bands` resolve
/// against. `registry` returns that of the flattened document the bands
/// were derived from and is only called when a column index or guard holds
/// an operator reference.
pub fn band_operators(
    bands: &[serde_json::Value],
    registry: impl FnOnce() -> Result<OperatorRegistry, String>,
) -> Result<OperatorRegistry, String> {
    use serde_json::Value;
    fn has_reference(v: &Value) -> bool {
        match v {
            Value::Object(m) => {
                m.get("op").and_then(Value::as_str) == Some(earthsci_ast::operator_refs::APPLY_OP)
                    || m.values().any(has_reference)
            }
            Value::Array(a) => a.iter().any(has_reference),
            _ => false,
        }
    }
    if !bands
        .iter()
        .any(|b| has_reference(&b["col_idx"]) || has_reference(&b["where"]))
    {
        return Ok(OperatorRegistry::default());
    }
    registry()
}

/// A visitor of band points: `(row cell, contracted cell, column cell)`.
pub type PointVisitor<'a> = dyn FnMut(&[i64], &[i64], &[i64]) + 'a;

/// Every point of band `b`: `f(row cell, contracted cell, column cell)`,
/// row cells first index fastest, then contracted cells. `ops` is the
/// operator registry the band's column indices and guard resolve against.
pub fn band_points(
    en: &JacEntry,
    ops: &OperatorRegistry,
    f: &mut PointVisitor,
) -> Result<(), String> {
    // Coefficients already mask reference-free guards in existing plans.
    // A reference-based band also needs its guard to bound index evaluation.
    walk_band_points(en, ops, band_has_references(en), |cell, cc, col| {
        f(cell, cc, col);
        true
    })
    .map(|_| ())
}

/// The index names a band binds at each of its points and the current point's
/// values. A name bound twice takes its last binding, with contracted indices
/// following row indices.
struct BandBinding {
    names: Vec<String>,
    /// Per name: where its value comes from (the row cell's dimension, or
    /// the contracted cell's after the row's) and the range it takes.
    from: Vec<(usize, i64, i64)>,
    varying_dimensions: usize,
    vals: Vec<i64>,
    env: HashMap<String, f64>,
    env_current: bool,
}

impl BandBinding {
    fn of(b: &earthsci_astdiff::Band) -> Self {
        let mut out = BandBinding {
            names: vec![],
            from: vec![],
            varying_dimensions: b.rows.iter().filter(|(lo, hi)| hi > lo).count()
                + b.contracted.iter().filter(|(_, lo, hi)| hi > lo).count(),
            vals: vec![],
            env: HashMap::new(),
            env_current: false,
        };
        let mut bind = |name: &str, at: usize, lo: i64, hi: i64| {
            match out.names.iter().position(|n| n == name) {
                Some(i) => out.from[i] = (at, lo, hi),
                None => {
                    out.names.push(name.to_string());
                    out.from.push((at, lo, hi));
                }
            };
        };
        for (k, r) in b.ridx.iter().enumerate() {
            if let RIdx::Name(n) = r {
                bind(n, k, b.rows[k].0, b.rows[k].1);
            }
        }
        for (k, (n, lo, hi)) in b.contracted.iter().enumerate() {
            bind(n, b.ridx.len() + k, *lo, *hi);
        }
        out.vals.resize(out.names.len(), 0);
        out.env
            .extend(out.names.iter().map(|name| (name.clone(), 0.0)));
        out
    }

    fn set_point(&mut self, cell: &[i64], cc: &[i64]) {
        for (v, &(at, _, _)) in self.vals.iter_mut().zip(&self.from) {
            *v = if at < cell.len() {
                cell[at]
            } else {
                cc[at - cell.len()]
            };
        }
        self.env_current = false;
    }

    /// Fill the evaluator's bindings at most once per point, on a miss or
    /// when an expression is evaluated without a cache.
    fn env(&mut self) -> &HashMap<String, f64> {
        if !self.env_current {
            for (name, &val) in self.names.iter().zip(&self.vals) {
                *self.env.get_mut(name).expect("initialized band index") = val as f64;
            }
            self.env_current = true;
        }
        &self.env
    }
}

/// At most 65,536 cached values across all expressions of one band. Large
/// projections and expressions with no reuse use the usual evaluator directly.
const BAND_CACHE_SLOTS: usize = 1 << 16;

/// Per index name a cached expression reads: its position in the binding,
/// its range's low end and the stride of its values in the cache.
type CacheReads = Vec<(usize, i64, usize)>;

/// A column index or guard, optionally cached by the index names it reads.
struct BandIndexValues<'e> {
    expr: &'e Expr,
    /// Per name it reads: its position in the binding, its range's low end
    /// and the stride of its values in `values`.
    reads: CacheReads,
    values: Vec<Option<f64>>,
}

impl<'e> BandIndexValues<'e> {
    fn new(expr: &'e Expr, binding: &BandBinding, remaining: &mut usize) -> Self {
        let (reads, values) = match Self::cache_dimensions(expr, binding, *remaining) {
            Some((reads, len)) => {
                *remaining -= len;
                (reads, vec![None; len])
            }
            None => (vec![], vec![]),
        };
        Self {
            expr,
            reads,
            values,
        }
    }

    fn cache_dimensions(
        expr: &Expr,
        binding: &BandBinding,
        remaining: usize,
    ) -> Option<(CacheReads, usize)> {
        // A reference's body is read through the operator registry, so an
        // expression holding one is taken to read every name.
        let free = (!has_reference(expr)).then(|| earthsci_ast::free_variables(expr));
        let mut reads = Vec::new();
        let mut len = 1usize;
        for (i, (name, &(_, lo, hi))) in binding.names.iter().zip(&binding.from).enumerate() {
            if lo >= hi || free.as_ref().is_some_and(|f| !f.contains(name)) {
                continue;
            }
            reads.push((i, lo, len));
            let width = usize::try_from(hi.checked_sub(lo)?.checked_add(1)?).ok()?;
            len = len.checked_mul(width)?;
            if len > remaining {
                return None;
            }
        }
        // Reading every varying dimension gives a different key at each point.
        (len <= remaining && reads.len() < binding.varying_dimensions).then_some((reads, len))
    }

    fn at(&mut self, binding: &mut BandBinding, ops: &OperatorRegistry) -> Result<f64, String> {
        if self.values.is_empty() {
            return eval_band_value(self.expr, binding.env(), ops);
        }
        let slot: usize = self
            .reads
            .iter()
            .map(|&(i, lo, stride)| (binding.vals[i] - lo) as usize * stride)
            .sum();
        if let Some(v) = self.values[slot] {
            return Ok(v);
        }
        let v = eval_band_value(self.expr, binding.env(), ops)?;
        self.values[slot] = Some(v);
        Ok(v)
    }
}

/// Visit band points until `f` returns false.
pub(crate) fn walk_band_points(
    en: &JacEntry,
    ops: &OperatorRegistry,
    check_guard: bool,
    mut f: impl FnMut(&[i64], &[i64], &[i64]) -> bool,
) -> Result<bool, String> {
    let b = &en.band;
    let cranges: Vec<(i64, i64)> = b.contracted.iter().map(|(_, lo, hi)| (*lo, *hi)).collect();
    let rows = if b.rows.is_empty() {
        vec![vec![]]
    } else {
        cells(&b.rows)
    };
    let ccells = if cranges.is_empty() {
        vec![vec![]]
    } else {
        cells(&cranges)
    };
    let mut binding = BandBinding::of(b);
    let mut remaining = BAND_CACHE_SLOTS;
    let mut guard = b
        .guard
        .as_ref()
        .filter(|_| check_guard)
        .map(|g| BandIndexValues::new(g, &binding, &mut remaining));
    let mut cidx: Vec<BandIndexValues> = b
        .cidx
        .iter()
        .map(|c| BandIndexValues::new(c, &binding, &mut remaining))
        .collect();
    let mut col = vec![0i64; cidx.len()];
    for cell in &rows {
        for cc in &ccells {
            binding.set_point(cell, cc);
            if let Some(guard) = guard.as_mut() {
                let value = guard
                    .at(&mut binding, ops)
                    .map_err(|e| format!("band guard: {e}"))?;
                if value == 0.0 {
                    continue;
                }
            }
            for (c, v) in col.iter_mut().zip(cidx.iter_mut()) {
                *c = v
                    .at(&mut binding, ops)
                    .map(|v| v.round() as i64)
                    .map_err(|e| format!("column index: {e}"))?;
            }
            if !f(cell, cc, &col) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The band pattern: every `(row DOF, column DOF)` a band reaches.
pub fn pattern(
    dofs: &Dofs,
    entries: &[JacEntry],
    ops: &OperatorRegistry,
) -> Result<Sparse, String> {
    let mut out = Sparse::new();
    for en in entries {
        band_points(en, ops, &mut |cell, _, col| {
            if let (Some(r), Some(c)) = (dofs.dof(&en.u, cell), dofs.dof(&en.v, col)) {
                out.insert((r, c), 0.0);
            }
        })?;
    }
    Ok(out)
}

/// Where band `en`'s values land: for each point of the band on a DOF,
/// `(offset in the band field, row DOF, column DOF)`. The field holds the
/// row's extents then the contracted extents, column-major, in `len`
/// elements; a ghost read (a column outside its variable's extent) is left
/// out.
pub fn band_scatter(
    dofs: &Dofs,
    en: &JacEntry,
    ops: &OperatorRegistry,
    len: usize,
    field: &str,
) -> Result<Vec<(usize, usize, usize)>, String> {
    let mut ext: Vec<usize> = dofs
        .states
        .get(&en.u)
        .map(|(_, e)| e.clone())
        .unwrap_or_default();
    ext.extend(en.band.contracted.iter().map(|(_, _, hi)| *hi as usize));
    let mut out = Vec::new();
    let mut err = None;
    band_points(en, ops, &mut |cell, cc, col| {
        let (Some(r), Some(c)) = (dofs.dof(&en.u, cell), dofs.dof(&en.v, col)) else {
            return;
        };
        let mut off = 0usize;
        let mut stride = 1usize;
        for (x, n) in cell.iter().chain(cc).zip(&ext) {
            off += (*x as usize - 1) * stride;
            stride *= n;
        }
        if off < len {
            out.push((off, r, c));
        } else {
            err = Some(format!("{field} has no element {off}"));
        }
    })?;
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// The name of band `k`'s field (1-based) in a Jacobian document
/// (spec/plan.md §6.2).
pub fn band_field(k: usize) -> String {
    format!("{}.J_{k}", crate::derived::JACOBIAN_MODEL)
}

/// The band Jacobian at `(u, t)` with the forcing `forcing` from the
/// Jacobian document's program: band `k`'s field `JacobianEval.J_k`
/// scattered by [`band_scatter`] and summed.
#[allow(clippy::too_many_arguments)]
pub fn band_jacobian(
    jac: &Program,
    dofs: &Dofs,
    entries: &[JacEntry],
    ops: &OperatorRegistry,
    u: &[f64],
    t: f64,
    forcing: &Forcing,
    extra: &[(usize, &[f64])],
) -> Result<Sparse, String> {
    let mut points = Vec::new();
    for (k, en) in entries.iter().enumerate() {
        let name = band_field(k + 1);
        let (base, len) = jac
            .block_range(&name)
            .ok_or_else(|| format!("the Jacobian document's program has no {name}"))?;
        points.extend(
            band_scatter(dofs, en, ops, len, &name)?
                .into_iter()
                .map(|(off, r, c)| (base + off, r, c)),
        );
    }
    jac.with_du_extra(u, t, forcing, extra, |du| {
        let mut out = Sparse::new();
        for (k, r, c) in points {
            *out.entry((r, c)).or_insert(0.0) += du[k];
        }
        out
    })
}

/// `f_t` from a time-derivative document (spec/plan.md §6.7) at `(u, t)`,
/// in canonical order: band field `J_k`'s cell `f` adds into the canonical
/// position of its row variable's cell `f` (esm-jacobian-spec §8).
pub fn time_derivative(
    doc: &Program,
    dofs: &Dofs,
    entries: &[JacEntry],
    u: &[f64],
    t: f64,
    forcing: &Forcing,
    extra: &[(usize, &[f64])],
) -> Result<Vec<f64>, String> {
    let mut places = Vec::new();
    for (k, en) in entries.iter().enumerate() {
        let name = band_field(k + 1);
        let (base, len) = doc
            .block_range(&name)
            .ok_or_else(|| format!("the time-derivative document's program has no {name}"))?;
        let rows = dofs
            .dofs_of(&en.u)
            .ok_or_else(|| format!("time band {}: its row {} is not a state", k + 1, en.u))?;
        if rows.len() != len {
            return Err(format!(
                "time band {}: the field {name} has {len} cells, its row {} {}",
                k + 1,
                en.u,
                rows.len()
            ));
        }
        places.push((base, rows.start, len));
    }
    doc.with_du_extra(u, t, forcing, extra, |du| {
        let mut out = vec![0.0; dofs.n];
        for &(base, start, len) in &places {
            for f in 0..len {
                out[start + f] += du[base + f];
            }
        }
        out
    })
}

/// A held operator's held-values document (spec/plan.md §5.4.1, §6.9),
/// compiled, with its held observeds in order: evaluated at `(u, p, t)`,
/// the slots of `FrozenEval.frozen_k` hold the `k`-th observed.
pub struct Held {
    pub prog: Program,
    pub names: Vec<String>,
    /// Each held observed's block in `prog`: (offset, length).
    slots: Vec<(usize, usize)>,
}

impl Held {
    /// The held-values program of `doc` for the DOF order `dofs`, holding
    /// `names` in order.
    pub fn new(
        doc: &serde_json::Value,
        tspan: (f64, f64),
        dofs: &Dofs,
        names: Vec<String>,
    ) -> Result<Held, String> {
        let prog = Program::new(doc, tspan, dofs)?;
        Held::of(prog, names)
    }

    /// [`Held::new`] of a program already built.
    pub fn of(prog: Program, names: Vec<String>) -> Result<Held, String> {
        let slots = (1..=names.len())
            .map(|k| {
                let x = crate::algebraic::frozen_state(k);
                prog.block_range(&x)
                    .ok_or_else(|| format!("the held-values document has no {x}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(Held { prog, names, slots })
    }

    /// The held observeds' values at `(u, p, t)` with `forcing`, `p(i)` the
    /// program's parameter `i`; each column-major over the observed's shape.
    pub fn values_with(
        &self,
        u: impl Fn(usize) -> f64,
        p: impl Fn(usize) -> f64,
        t: f64,
        forcing: &Forcing,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.prog.eval_with(u, p, t, forcing, |du| {
            self.slots
                .iter()
                .map(|&(off, len)| du[off..off + len].to_vec())
                .collect()
        })
    }

    /// The held observeds' values at `(u, t)` with the parameters at their
    /// defaults.
    pub fn values(&self, u: &[f64], t: f64, forcing: &Forcing) -> Result<Vec<Vec<f64>>, String> {
        self.values_with(|j| u[j], |i| self.prog.default_parameters()[i], t, forcing)
    }

    /// Where each held observed's state lies in `target` (a right-hand-side,
    /// Jacobian or time-derivative document of the held operator), in
    /// order: its program offset. A document that lacks one, or holds it
    /// with another number of elements, is an error.
    pub fn offsets_in(&self, target: &Program) -> Result<Vec<usize>, String> {
        self.names
            .iter()
            .zip(&self.slots)
            .map(|(o, &(_, len))| match target.block_range(o) {
                Some((off, n)) if n == len => Ok(off),
                Some((_, n)) => Err(format!(
                    "its held state {o} has {n} elements, the held value {len}"
                )),
                None => Err(format!("it has no held state {o}")),
            })
            .collect()
    }
}

/// The `extra` states of [`Program::eval_with_extra`]: each held value at
/// its offset.
pub fn held_extra<'a>(offsets: &[usize], values: &'a [Vec<f64>]) -> Vec<(usize, &'a [f64])> {
    offsets
        .iter()
        .zip(values)
        .map(|(&o, v)| (o, v.as_slice()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::{DefaultHasher, RandomState};
    use std::hash::BuildHasher;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    #[derive(Default)]
    pub(super) struct CountingHashBuilder {
        inner: RandomState,
        hashes: AtomicUsize,
    }

    impl BuildHasher for CountingHashBuilder {
        type Hasher = DefaultHasher;

        fn build_hasher(&self) -> Self::Hasher {
            self.hashes.fetch_add(1, Relaxed);
            self.inner.build_hasher()
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn forcing_sets_share_defaults_only_for_array_slots_that_use_them() {
        let doc = serde_json::json!({
            "esm": "2.6.0", "metadata": {"name": "forcing-defaults"},
            "index_sets": {"cell": {"kind": "interval", "size": 2}},
            "data_sources": {"Field": {
                "kind": "static", "source": {"url_template": "field.nc"},
                "metadata": {"esio_format": "netcdf"}
            }},
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "shape": ["cell"], "default": 0.0},
                    "a": {"type": "parameter", "shape": ["cell"], "default": [1.0, 2.0]},
                    "b": {"type": "parameter", "shape": ["cell"], "default": [3.0, 4.0]},
                    "s": {"type": "parameter", "shape": ["cell"], "default": [5.0, 6.0],
                          "update": {"kind": "data", "source": "Field", "from": {"file_variable": "S"}}}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                     "rhs": {"op": "+", "args": ["a", "b", "s"]}}
                ]
            }}
        });
        let problem = esm_problem_unset_initial(
            (&doc).into(),
            (0.0, 1.0),
            || {
                let field: Box<dyn DataProvider> =
                    Box::new(FixedProvider::new(&[2], vec![5.0, 6.0])?);
                Ok(ProblemOptions {
                    compiler: Some(Compiler::Native),
                    runtime_array_parameters: true.into(),
                    providers: HashMap::from([("M.s".into(), field)]),
                    ..Default::default()
                })
            },
            0.0,
        )
        .unwrap();
        let dofs = Dofs::from_shapes([("M.x".into(), vec![2])]);
        let prog = Program::from_program(rhs_program(&problem).unwrap(), &dofs).unwrap();
        let slots = prog.forcing_slot_names();
        let slot = |name| slots.iter().position(|&s| s == name).unwrap();
        let (a, b, s) = (slot("M.a"), slot("M.b"), slot("M.s"));
        assert!(prog
            .set_array_parameter("M.b", &[7.0, 8.0][..].into())
            .unwrap());
        let forcing =
            |field: [f64; 2]| Forcing::new(BTreeMap::from([("M.s".into(), field.into())]));
        let first = prog.forcing_set(&forcing([9.0, 10.0])).unwrap();
        let second = prog.forcing_set(&forcing([11.0, 12.0])).unwrap();
        assert_eq!(first.buffer(a), [1.0, 2.0]);
        assert_eq!(second.buffer(b), [7.0, 8.0]);
        assert_eq!(first.buffer(s), [9.0, 10.0]);
        assert_eq!(second.buffer(s), [11.0, 12.0]);
        assert!(std::ptr::eq(first.buffer(a), second.buffer(a)));
        let sets = prog.sets.lock().unwrap();
        assert!(sets.default_bufs[b].is_none());
        assert!(sets.default_bufs[s].is_none());
    }

    /// A whole-domain program large enough for EarthSciAST to split its
    /// instructions across threads: two coupled states over 20,000 cells.
    fn threaded_test_program() -> (Program, Dofs) {
        let n = 20_000;
        let doc = serde_json::json!({
            "esm": "2.4.0", "metadata": {"name": "document-threads"},
            "index_sets": {"cell": {"kind": "interval", "size": n}},
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "shape": ["cell"], "default": 0.5},
                    "y": {"type": "unknown", "shape": ["cell"], "default": 0.25},
                    "k": {"type": "parameter", "default": 1.5}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                     "rhs": {"op": "-", "args": [
                        {"op": "sin", "args": [{"op": "*", "args": ["x", "y", "t"]}]},
                        {"op": "*", "args": ["k", "x", {"op": "exp", "args": [{"op": "-", "args": ["y"]}]}]}]}},
                    {"lhs": {"op": "D", "args": ["y"], "wrt": "t"},
                     "rhs": {"op": "/", "args": [
                        {"op": "*", "args": ["k", "x", "x"]},
                        {"op": "+", "args": [1.0, {"op": "*", "args": ["y", "y"]}]}]}}
                ]
            }}
        });
        let dofs = Dofs::from_shapes([("M.x".into(), vec![n]), ("M.y".into(), vec![n])]);
        let prog = Program::new(&doc, (0.0, 1.0), &dofs).unwrap();
        (prog, dofs)
    }

    #[test]
    fn repeated_evaluations_reuse_the_workspace() {
        let (program, dofs) = threaded_test_program();
        let u = vec![0.5; dofs.n];
        let forcing = Forcing::empty();
        program.eval(&dofs, &u, 0.0, &forcing).unwrap();

        let first = program.pool.lock().unwrap()[0].identity.clone();
        program.eval(&dofs, &u, 0.5, &forcing).unwrap();
        let pool = program.pool.lock().unwrap();
        assert_eq!(pool.len(), 1);
        assert!(Arc::ptr_eq(&first, &pool[0].identity));
    }

    /// A program's whole-domain evaluations on a thread budget give the
    /// serial program's values bit for bit, on workspaces made for that
    /// budget; a budget of 1 (the default) keeps serial workspaces, and a
    /// change of the shared budget replaces the pooled ones (D270).
    #[test]
    fn threaded_document_evaluation_is_bitwise_serial() {
        #[cfg(target_os = "linux")]
        {
            const CHILD: &str = "ESI_TEST_DOCUMENT_THREAD_WORKERS";
            if std::env::var_os(CHILD).is_none() {
                // EarthSciAST's pool is process-wide and starts workers on
                // first dispatch. Isolate this test from other evaluations.
                let (_, module) = module_path!().split_once("::").unwrap();
                let test = format!("{module}::threaded_document_evaluation_is_bitwise_serial");
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", &test, "--nocapture"])
                    .env(CHILD, "1")
                    .env("RAYON_NUM_THREADS", "4")
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    output.status.success() && stdout.contains("1 passed"),
                    "{stdout}\n{stderr}"
                );
                return;
            }
        }

        #[cfg(target_os = "linux")]
        fn tape_workers() -> usize {
            std::fs::read_dir("/proc/self/task")
                .unwrap()
                .filter_map(|task| std::fs::read_to_string(task.ok()?.path().join("comm")).ok())
                .filter(|name| name.starts_with("earthsci-tape-"))
                .count()
        }

        let (serial, dofs) = threaded_test_program();
        assert_eq!(serial.document_threads().get(), 1);
        let budget = DocumentThreads::new(4);
        let (threaded, _) = threaded_test_program();
        let threaded = threaded.with_document_threads(budget.clone());
        assert!(threaded.document_threads().same(&budget));
        let states = |seed: u64| -> Vec<f64> {
            (0..dofs.n)
                .map(|j| 0.1 + splitmix(seed.wrapping_mul(1_000_003) ^ j as u64))
                .collect()
        };
        let forcing = Forcing::empty();
        for seed in 0..4 {
            let u = states(seed);
            let t = 0.3 * seed as f64;
            let want = serial.eval(&dofs, &u, t, &forcing).unwrap();
            #[cfg(target_os = "linux")]
            if seed == 0 {
                assert_eq!(tape_workers(), 0, "serial evaluation started tape workers");
            }
            let got = threaded.eval(&dofs, &u, t, &forcing).unwrap();
            assert!(want.iter().any(|&v| v != 0.0));
            assert_eq!(
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "seed {seed}"
            );
        }
        assert_eq!(serial.pooled_workspace_threads(), [1]);
        assert_eq!(threaded.pooled_workspace_threads(), [4]);
        #[cfg(target_os = "linux")]
        assert!(
            tape_workers() > 0,
            "threaded evaluation never dispatched work"
        );
        // Concurrent evaluations: each takes its own workspace, and at most
        // one of them splits at a time (EarthSciAST's pool); all give the
        // serial values.
        let u = states(9);
        let want = serial.eval(&dofs, &u, 0.7, &forcing).unwrap();
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..3)
                .map(|_| s.spawn(|| threaded.eval(&dofs, &u, 0.7, &forcing).unwrap()))
                .collect();
            for h in hs {
                let got = h.join().unwrap();
                assert!(want
                    .iter()
                    .zip(&got)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        });
        assert!(threaded.pooled_workspace_threads().iter().all(|&t| t == 4));
        // Back to one thread: the next evaluation replaces the workspace it
        // takes with a serial one, with the same values.
        budget.set(1);
        let got = threaded.eval(&dofs, &u, 0.9, &forcing).unwrap();
        let want = serial.eval(&dofs, &u, 0.9, &forcing).unwrap();
        assert!(want
            .iter()
            .zip(&got)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(threaded.pooled_workspace_threads().contains(&1));
        budget.set(0);
        assert_eq!(budget.get(), 1, "a budget below 1 is 1");
    }

    fn cell_test_program() -> Program {
        let doc = serde_json::json!({
            "esm": "2.4.0", "metadata": {"name": "cell-runs"},
            "index_sets": {"cell": {"kind": "interval", "size": 5}},
            "models": {"M": {
                "variables": {"x": {"type": "unknown", "shape": ["cell"], "default": 0.0}},
                "equations": [{"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "x"}]
            }}
        });
        let dofs = Dofs::from_shapes([("M.x".into(), vec![5])]);
        Program::new(&doc, (0.0, 1.0), &dofs).unwrap()
    }

    #[test]
    fn warm_cell_scratch_reuses_its_runs() {
        let prog = cell_test_program();
        let cell = prog.cell_program(&["cell".into()], 1).unwrap();
        let mut scratch = prog.cell_scratch(&cell);
        let forcing = prog.forcing_set(&Forcing::empty()).unwrap();
        let eval = |scratch: &mut CellScratch, x: [f64; 2]| {
            prog.fill_cells(scratch, |i| x[i], |_| unreachable!(), &[], &[2]);
            scratch
                .cp
                .eval_cells_into(
                    &scratch.u,
                    &[],
                    &scratch.p,
                    0.0,
                    &forcing,
                    &[2],
                    &mut scratch.du,
                    &mut scratch.ws,
                )
                .unwrap();
            scratch.du[1]
        };
        assert_eq!(eval(&mut scratch, [2.0, 3.0]), 3.0);
        assert!(cell
            .reads
            .by_cell
            .lock()
            .unwrap()
            .remove(&[2][..])
            .is_some());
        let before = scratch.runs.hasher().hashes.load(Relaxed);
        assert_eq!(eval(&mut scratch, [5.0, 7.0]), 7.0);
        assert_eq!(scratch.runs.hasher().hashes.load(Relaxed) - before, 1);
        assert!(cell.reads.by_cell.lock().unwrap().is_empty());
    }

    #[test]
    fn cached_extra_runs_copy_from_the_current_strided_slices() {
        let doc = serde_json::json!({
            "esm": "2.4.0", "metadata": {"name": "extra-cell-runs"},
            "index_sets": {
                "cell": {"kind": "interval", "size": 2},
                "level": {"kind": "interval", "size": 2}
            },
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "shape": ["cell", "level"], "default": 0.0},
                    "y": {"type": "unknown", "shape": ["cell"], "default": 0.0}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "x"},
                    {"lhs": {"op": "D", "args": ["y"], "wrt": "t"}, "rhs": "y"}
                ]
            }}
        });
        let dofs = Dofs::from_shapes([("M.x".into(), vec![2, 2]), ("M.y".into(), vec![2])]);
        let prog = Program::new(&doc, (0.0, 1.0), &dofs).unwrap();
        let cell = prog.cell_program(&["cell".into()], 1).unwrap();
        let mut scratch = prog.cell_scratch(&cell);
        let (x, _) = prog.block_range("M.x").unwrap();
        let (y, _) = prog.block_range("M.y").unwrap();
        assert!(prog.fill_extra_at_cells(
            &mut scratch,
            &[(y, &[1.0, 2.0]), (x, &[3.0, 4.0, 5.0, 6.0])],
            &[2],
        ));
        let runs = scratch.extra_runs[&[2][..]].as_ref().unwrap();
        assert_eq!(runs.len(), 3);
        for r in runs {
            if r.offset == y + 1 {
                assert_eq!((r.source, r.start, r.len), (0, 1, 1));
            } else {
                assert_eq!((r.source, r.start, r.len), (1, r.offset - x, 1));
            }
        }
        assert!(prog.fill_extra_at_cells(
            &mut scratch,
            &[(y, &[7.0, 8.0]), (x, &[9.0, 10.0, 11.0, 12.0])],
            &[2],
        ));
        assert_eq!(scratch.u[x..x + 4], [0.0, 10.0, 0.0, 12.0]);
        assert_eq!(scratch.u[y..y + 2], [0.0, 8.0]);
        assert!(prog.fill_extra_at_cells(
            &mut scratch,
            &[(x, &[13.0, 14.0, 15.0, 16.0]), (y, &[17.0, 18.0])],
            &[2],
        ));
        assert_eq!(scratch.u[x..x + 4], [0.0, 14.0, 0.0, 16.0]);
        assert_eq!(scratch.u[y..y + 2], [0.0, 18.0]);
    }

    #[test]
    fn direct_cell_fill_matches_staging_across_batches() {
        let prog = cell_test_program();
        let cell = prog.cell_program(&["cell".into()], 2).unwrap();
        let forcing = prog.forcing_set(&Forcing::empty()).unwrap();
        let mut direct = prog.cell_scratch(&cell);
        let mut staged = prog.cell_scratch(&cell);
        let cells = [5, 2, 4, 1, 3];
        let selected = |du: &[f64]| cells.map(|c| du[c as usize - 1].to_bits());
        let mut first_plan = None;
        for values in [[21.0, 31.0], [22.0, 32.0]] {
            let x = [1.0, 2.0, 3.0, 4.0, 5.0];
            let extra = [(prog.block_range("M.x").unwrap().0 + 1, &values[..])];
            let actual = prog
                .eval_cells_with_extra(
                    &mut direct,
                    |i| x[i],
                    |_| unreachable!(),
                    0.0,
                    &forcing,
                    &extra,
                    &cells,
                    selected,
                )
                .unwrap();
            let plan = direct.lane_plans[0].1.as_ref().expect("direct lane plan");
            assert_eq!(plan.batches.len(), 3);
            assert_eq!(plan.batches[2].cells, 4..5);
            assert!(direct.runs.is_empty());
            if let Some(first) = &first_plan {
                assert!(Arc::ptr_eq(first, plan));
            } else {
                assert!(cell.reads.by_cell.lock().unwrap().is_empty());
                first_plan = Some(Arc::clone(plan));
            }

            prog.fill_cells(&mut staged, |i| x[i], |_| unreachable!(), &extra, &cells);
            staged
                .cp
                .eval_cells_into(
                    &staged.u,
                    &[],
                    &staged.p,
                    0.0,
                    &forcing,
                    &cells,
                    &mut staged.du,
                    &mut staged.ws,
                )
                .unwrap();
            assert_eq!(actual, selected(&staged.du));
        }
    }

    #[test]
    fn lane_plans_evict_old_relaxation_masks() {
        let prog = cell_test_program();
        let cell = prog.cell_program(&["cell".into()], 2).unwrap();
        let mut scratch = prog.cell_scratch(&cell);
        let first = [2, 3, 4, 5];
        let old = Arc::downgrade(&prog.lane_plan(&mut scratch, &first).unwrap());
        for skipped in 2..=5 {
            let cells: Vec<_> = (1..=5).filter(|&c| c != skipped).collect();
            assert!(prog.lane_plan(&mut scratch, &cells).is_some());
        }
        assert_eq!(scratch.lane_plans.len(), RECENT_LANE_PLANS);
        assert!(old.upgrade().is_none());
        assert!(prog.lane_plan(&mut scratch, &first).is_some());
    }

    #[test]
    fn read_map_clips_the_blocks_to_the_ranges_read() {
        // Blocks (canonical start, program offset, length): a at program
        // 0..4, b at 4..10 (canonical 20..26), c at 10..12.
        let map = [(10, 0, 4), (20, 4, 6), (0, 10, 2)];
        // May read everything: the whole map.
        assert_eq!(read_map(&map, None), map.to_vec());
        // Reads 2..6 (the end of a, the start of b) and 8..9 (inside b).
        assert_eq!(
            read_map(&map, Some(&[(2, 4), (8, 1)])),
            vec![(12, 2, 2), (20, 4, 2), (24, 8, 1)]
        );
        // Reads none of c, all of a, and a range past the end.
        assert_eq!(read_map(&map, Some(&[(0, 4), (12, 3)])), vec![(10, 0, 4)]);
        // Reads nothing.
        assert!(read_map(&map, Some(&[])).is_empty());
    }

    #[test]
    fn cached_inputs_compare_float_bits_across_blocks() {
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        let mut first = [nan, -0.0];
        let mut same = true;
        update_inputs(&mut first, [nan, -0.0].into_iter(), &mut same);
        assert!(same);

        update_inputs(&mut first, [nan, 0.0].into_iter(), &mut same);
        assert!(!same);
        assert_eq!(first.map(f64::to_bits), [nan, 0.0].map(f64::to_bits));

        let mut next = [0.0; 2];
        update_inputs(&mut next, [-0.0, nan].into_iter(), &mut same);
        assert!(!same);
        assert_eq!(next.map(f64::to_bits), [-0.0, nan].map(f64::to_bits));
    }

    /// The check values of spec/plan.md §5.5.1, the forcing stream's
    /// included.
    #[test]
    fn splitmix_check_values() {
        let r = |s: u64, n: u64| splitmix((s << 32) + n);
        assert_eq!(r(1, 0), 0.766301757339086);
        assert_eq!(r(1, 1), 0.12603102042098713);
        assert_eq!(r(2, 0), 0.905065227878185);
        assert_eq!(r(3, 2), 0.03750424614895098);
        assert_eq!(r(4, 0), 0.5689035232967019);
        assert_eq!(r(4, 1), 0.4280676132950757);
        assert_eq!(r(5, 0), 0.7116989708490432);
        assert_eq!(r(6, 2), 0.7714896152704298);
    }

    /// A column index holding an operator reference (a subscript
    /// `T[model_layer_index(L)]`, esm-jacobian-spec §3.6) is evaluated as a
    /// call of the definition in the band's registry, never expanded; with
    /// no registry to resolve it the band has no points.
    #[test]
    fn column_index_reference_is_called() {
        let band = serde_json::json!({
            "row": "a", "col": "T", "rows": [[1, 5]], "row_idx": ["L"],
            "col_idx": [{"op": "apply_operator", "args": [], "name": "model_layer_index",
                         "bindings": {"L": "L"}}],
            "coef": 0
        });
        let en = earthsci_astdiff::parse_band(&band).unwrap();
        let defs = [(
            "model_layer_index".to_string(),
            serde_json::json!({"params": ["L"], "body": {"op": "min", "args": ["L", 3]}}),
        )];
        let ops = OperatorRegistry::from_json(defs.iter().map(|(k, v)| (k, v)));
        let mut cols = Vec::new();
        band_points(&en, &ops, &mut |cell, _, col| cols.push((cell[0], col[0]))).unwrap();
        assert_eq!(cols, [(1, 1), (2, 2), (3, 3), (4, 3), (5, 3)]);
        assert!(band_points(&en, &OperatorRegistry::default(), &mut |_, _, _| ()).is_err());
    }

    #[test]
    fn reference_bands_gather_tables_at_guarded_points() {
        let band = serde_json::json!({
            "row": "a", "col": "a", "rows": [[1, 4]], "row_idx": ["i"],
            "where": {"op": "apply_operator", "args": [], "name": "in_table", "bindings": {"k": "i"}},
            "col_idx": [{"op": "apply_operator", "args": [], "name": "lookup", "bindings": {"k": "i"}}],
            "coef": 1
        });
        let definitions = serde_json::json!({
            "in_table": {"params": ["k"], "body": {"op": "<=", "args": ["k", 3]}},
            "lookup": {"params": ["k"], "body": {
                "op": "apply_operator", "args": [], "name": "gather",
                "bindings": {"table": {"op": "const", "args": [], "value": [3, 1, 2]}, "k": "k"}
            }},
            "gather": {"params": ["table", "k"], "body": {"op": "index", "args": ["table", "k"]}}
        });
        let ops = OperatorRegistry::from_json(definitions.as_object().unwrap());
        let en = earthsci_astdiff::parse_band(&band).unwrap();
        let mut points = Vec::new();
        band_points(&en, &ops, &mut |r, _, c| points.push((r[0], c[0]))).unwrap();
        assert_eq!(points, [(1, 3), (2, 1), (3, 2)]);

        let mut guard_only = band;
        guard_only["col_idx"] = serde_json::json!(["i"]);
        let err = band_operators(&[guard_only], || Err("load called".to_string())).unwrap_err();
        assert_eq!(err, "load called");
    }

    #[test]
    fn sampled_states() {
        let s = samples(&[2.0, 0.0], 10.0, 30.0);
        assert_eq!(
            s.iter().map(|x| x.t).collect::<Vec<_>>(),
            [15.0, 20.0, 25.0]
        );
        // b_n = u_0[n], or 1 where u_0[n] is 0.
        assert_eq!(s[0].u[0], 2.0 * (0.5 + 0.766301757339086));
        assert_eq!(s[0].u[1], 0.5 + 0.12603102042098713);
    }

    /// A band point: its row cell, contracted cell and column cell.
    type Point = (Vec<i64>, Vec<i64>, Vec<i64>);

    /// Every point of `en` with each column index and guard evaluated at
    /// the point itself: what [`walk_band_points`] gives from its values
    /// evaluated once per value of the names they read.
    fn points_one_by_one(en: &JacEntry, ops: &OperatorRegistry) -> Result<Vec<Point>, String> {
        let b = &en.band;
        let cranges: Vec<(i64, i64)> = b.contracted.iter().map(|(_, lo, hi)| (*lo, *hi)).collect();
        let rows = if b.rows.is_empty() {
            vec![vec![]]
        } else {
            cells(&b.rows)
        };
        let ccells = if cranges.is_empty() {
            vec![vec![]]
        } else {
            cells(&cranges)
        };
        let mut out = Vec::new();
        for cell in &rows {
            for cc in &ccells {
                let mut bind: HashMap<String, f64> = HashMap::new();
                for (k, r) in b.ridx.iter().enumerate() {
                    if let RIdx::Name(n) = r {
                        bind.insert(n.clone(), cell[k] as f64);
                    }
                }
                for (k, (n, _, _)) in b.contracted.iter().enumerate() {
                    bind.insert(n.clone(), cc[k] as f64);
                }
                if let Some(guard) = &b.guard {
                    if eval_band_value(guard, &bind, ops)? == 0.0 {
                        continue;
                    }
                }
                let col = b
                    .cidx
                    .iter()
                    .map(|c| eval_band_value(c, &bind, ops).map(|v| v.round() as i64))
                    .collect::<Result<_, _>>()?;
                out.push((cell.clone(), cc.clone(), col));
            }
        }
        Ok(out)
    }

    #[test]
    fn band_values_once_per_value_of_the_names_read() {
        let definitions = serde_json::json!({
            "shift": {"params": ["k"], "body": {"op": "+", "args": ["k", 1]}},
        });
        let ops = OperatorRegistry::from_json(definitions.as_object().unwrap());
        let off = |a: serde_json::Value, b: i64| serde_json::json!({"op": "+", "args": [a, b]});
        let bands = [
            // A fixed row index, an offset and a column index that reads two
            // names, under a guard that reads one.
            serde_json::json!({
                "row": "a", "col": "b", "rows": [[1, 5], [2, 2], [1, 3]], "row_idx": ["k", 2, "c"],
                "col_idx": [{"op": "+", "args": [{"op": "*", "args": [{"op": "-", "args": ["k", 1]}, 3]}, "c"]}, off("k".into(), -1), 4],
                "where": {"op": ">=", "args": ["k", 2]},
                "coef": 1
            }),
            // A contracted name, and a name bound by two row dimensions (the
            // last binding wins).
            serde_json::json!({
                "row": "a", "col": "b", "rows": [[1, 3], [2, 4]], "row_idx": ["i", "i"],
                "contracted": [["j", 1, 2]],
                "col_idx": ["j", off("i".into(), 0)],
                "coef": 1
            }),
            // A reference, read as reading every name.
            serde_json::json!({
                "row": "a", "col": "a", "rows": [[1, 4], [1, 2]], "row_idx": ["i", "m"],
                "col_idx": [{"op": "apply_operator", "args": [], "name": "shift", "bindings": {"k": "i"}}, "m"],
                "coef": 1
            }),
        ];
        for band in bands {
            let en = earthsci_astdiff::parse_band(&band).unwrap();
            let mut walked = Vec::new();
            walk_band_points(&en, &ops, true, |r, c, col| {
                walked.push((r.to_vec(), c.to_vec(), col.to_vec()));
                true
            })
            .unwrap();
            assert!(!walked.is_empty());
            assert_eq!(walked, points_one_by_one(&en, &ops).unwrap(), "{band}");
        }
    }

    #[test]
    fn oversized_band_cache_keeps_guard_and_early_exit() {
        let band = serde_json::json!({
            "row": "a", "col": "b", "rows": [[1, 512]], "row_idx": ["i"],
            "contracted": [["j", 1, 512], ["k", 1, 2]],
            "where": {"op": ">=", "args": ["j", 2]},
            "col_idx": [
                {"op": "+", "args": ["i", "j"]},
                {"op": "apply_operator", "args": [], "name": "lookup",
                 "bindings": {"j": {"op": "-", "args": ["j", 1]}}}
            ],
            "coef": 1
        });
        let definitions = serde_json::json!({
            "lookup": {"params": ["j"], "body": {"op": "index", "args": [
                {"op": "const", "args": [], "value": [2, 1]}, "j"
            ]}}
        });
        let ops = OperatorRegistry::from_json(definitions.as_object().unwrap());
        let en = earthsci_astdiff::parse_band(&band).unwrap();
        let binding = BandBinding::of(&en.band);
        let mut remaining = BAND_CACHE_SLOTS;
        let index = BandIndexValues::new(&en.band.cidx[0], &binding, &mut remaining);
        assert!(index.values.is_empty());
        let guard = BandIndexValues::new(en.band.guard.as_ref().unwrap(), &binding, &mut remaining);
        assert_eq!(guard.values.len(), 512);
        assert_eq!(remaining, BAND_CACHE_SLOTS - 512);

        // The lookup would fail at j = 1 if the guard were applied late,
        // and at j = 4 if the walk continued after the visitor stopped.
        let mut points = Vec::new();
        let complete = walk_band_points(&en, &ops, true, |row, contracted, col| {
            points.push((row.to_vec(), contracted.to_vec(), col.to_vec()));
            points.len() < 2
        })
        .unwrap();
        assert!(!complete);
        assert_eq!(
            points,
            [
                (vec![1], vec![2, 1], vec![3, 2]),
                (vec![1], vec![3, 1], vec![4, 1])
            ]
        );
    }

    #[test]
    fn column_major_cells() {
        assert_eq!(
            cells(&[(1, 2), (3, 4)]),
            [vec![1, 3], vec![2, 3], vec![1, 4], vec![2, 4]]
        );
        assert!(cells(&[(2, 1)]).is_empty());
        let dofs = Dofs {
            states: [
                ("A".to_string(), (0, vec![])),
                ("B".to_string(), (1, vec![2, 3])),
            ]
            .into(),
            n: 7,
        };
        assert_eq!(dofs.dof("A", &[]), Some(0));
        assert_eq!(dofs.dof("B", &[2, 1]), Some(2));
        assert_eq!(dofs.dof("B", &[1, 2]), Some(3));
        assert_eq!(dofs.dof("B", &[3, 1]), None);
        assert_eq!(
            dofs.element_names(),
            ["A", "B[1,1]", "B[2,1]", "B[1,2]", "B[2,2]", "B[1,3]", "B[2,3]"]
        );
        assert_eq!(dofs.owners(), ["A", "B", "B", "B", "B", "B", "B"]);
    }
}
