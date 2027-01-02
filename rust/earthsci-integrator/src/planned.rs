//! Operators supplied by a plan (spec/operator-interface.md §8).
//!
//! [`load_plan`] reads a plan directory (spec/plan.md §1): `plan.json` and
//! each operator's two derived documents. Every operator the schedule names
//! is built from its entry `operators.<name>` and its documents, whose right
//! -hand sides are EarthSciAST's public reentrant program
//! (`rhs_program_compiled(esm_problem(path, tspan), compiler)`, §8.1): a
//! native problem whose program the run's compiler builds, `native` unless
//! [`DataOptions::compiler`] says `xla`. The
//! result is a [`ToyProblem`] (the runtime's problem type: operators,
//! parameters, initial state, layout) plus the run config the schedule
//! interpreter runs, made from the plan's resolved schedule and step.
//!
//! Layout (§8.2): operators act on the whole model state in the plan's
//! canonical order (spec/plan.md §4): state names sorted by code point, each
//! array's cells column-major. A leaf advances only the union of its
//! operators' writes ([`crate::leaf::Bound`]). Parameters are the flattened model's scalar
//! parameters in code-point order of their names, at their defaults.

use crate::config::{increment_element, increment_range, Node, RunConfig};
use crate::forcing::{
    plan_forcing, AverageScope, CarryScope, DataOptions, ForcingTimeline, HeldValues, ModelData,
    PlanForcing, StartScope, StepScope, TrialHoldScope,
};
pub use crate::initial_states::InitialStates;
use crate::operator::{
    Call, ColumnOver, ColumnVariables, JacOverScratch, MatrixStorage, MuPair, Operator, Structure,
};
use crate::passes::{Builds, PassTally};
use crate::toy::ToyProblem;
use crate::{Error, Scalar};
use earthsci_ast::operator_refs::OperatorRegistry;
use earthsci_ast::{
    Compiler, ElementReads, ForcingSet, ProblemInput, ProblemOptions, RhsProgram, RhsSelection,
    RuntimeArrayParameters, SlotKind, TermOrigin,
};
use earthsci_integrator_planner::numeric::{
    band_field, band_operators, band_scatter, CellProgram, CellScratch, DocumentThreads, Dofs,
    Forcing, Program,
};
use earthsci_integrator_planner::runconfig::LIFTS_VERSION;
use earthsci_integrator_solvers::linalg::{
    CellBlockLayout, ColumnAxis, ColumnLayout, ColumnVar, PreparedScatter, ReducedScatter,
    SparseBlockMatrix,
};
use earthsci_integrator_solvers::static_block::StaticBlockPattern;
use earthsci_integrator_solvers::tableau::{tableau, Family};
use lru::LruCache;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

/// The model component that holds a Jacobian document's band fields
/// (spec/plan.md §6.2).
const JACOBIAN_MODEL: &str = earthsci_integrator_planner::derived::JACOBIAN_MODEL;
const FROZEN_MODEL: &str = earthsci_integrator_planner::derived::FROZEN_COMPONENT;

/// Build an EarthSciAST program (§8.1): the document as a native problem,
/// with the run's pass switches (D249), whose program the compiler of
/// `builds` compiles (`native`, or `xla`), kept in the plan's pass tally as
/// `label` (the document's path in the plan). Shaped step inputs use the
/// program's runtime array parameter slots. `base_path` anchors the
/// document's relative references, as the directory of the file it was
/// read from.
fn build_input(
    label: &str,
    input: ProblemInput<'_>,
    tspan: (f64, f64),
    runtime_array_parameters: RuntimeArrayParameters,
    base_path: Option<std::path::PathBuf>,
    builds: &Builds,
) -> Result<(earthsci_ast::EsmProblem, RhsProgram), String> {
    builds.program(
        label,
        input,
        tspan,
        native_options(runtime_array_parameters, base_path),
        Some(f64::NAN),
    )
}

/// [`build_input`]'s Problem without a program, for an initial state
/// (`label` in the plan's pass tally).
pub(crate) fn build_native_problem(
    label: &str,
    input: ProblemInput<'_>,
    tspan: (f64, f64),
    runtime_array_parameters: RuntimeArrayParameters,
    base_path: Option<std::path::PathBuf>,
    builds: &Builds,
) -> Result<earthsci_ast::EsmProblem, String> {
    builds
        .problem(
            label,
            input,
            tspan,
            native_options(runtime_array_parameters, base_path),
            Some(f64::NAN),
        )
        .map_err(|e| format!("EarthSciAST esm_problem: {e}"))
}

/// The options of a plan document's Problem: built `native` (its program is
/// compiled by the run's compiler), and an unknown the model gives no
/// starting value starts from NaN: a run supplies it (D218, D229).
pub(crate) fn native_options(
    runtime_array_parameters: RuntimeArrayParameters,
    base_path: Option<std::path::PathBuf>,
) -> impl FnMut() -> Result<ProblemOptions, String> {
    move || {
        Ok(ProblemOptions {
            compiler: Some(Compiler::Native),
            runtime_array_parameters: runtime_array_parameters.clone(),
            base_path: base_path.clone(),
            ..Default::default()
        })
    }
}

/// Where a plan's files are read from: its directory, or the files
/// themselves in memory, keyed by their paths relative to the plan directory
/// (`plan.json`, `derived/<op>.rhs.esm`, ...), as [`Planned::files`] gives
/// them.
///
/// [`Planned::files`]: earthsci_integrator_planner::Planned::files
#[derive(Clone, Copy)]
enum PlanFiles<'a> {
    Dir(&'a Path, &'a ArraySlots),
    /// The plan of the components that are not lifted, in the directory of
    /// the plan with the lift (spec/plan.md §7.8).
    Host(&'a Path, &'a ArraySlots),
    Memory(&'a BTreeMap<String, Vec<u8>>, &'a ArraySlots),
}

/// Which array parameters a plan's documents read from run-time slots
/// (EarthSciAST's `runtime_array_parameters`, D218, D265); the others are
/// baked into the programs. An array is in a slot only when something known
/// at load can change it (D309): the host, which names it, or the integrator
/// itself (increment parameters, gradient fields and, added for the document
/// that holds them, held arrays).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ArraySlots {
    names: BTreeSet<String>,
    /// Patterns of gradient fields.
    fields: Vec<String>,
}

/// No array named, by the host or by the integrator.
static NO_ARRAY_SLOTS: ArraySlots = ArraySlots {
    names: BTreeSet::new(),
    fields: Vec::new(),
};

impl ArraySlots {
    /// These slots plus the integrator's own names and field patterns.
    fn with(&self, extra: &BTreeSet<String>, fields: &[String]) -> ArraySlots {
        ArraySlots {
            names: self.names.union(extra).cloned().collect(),
            fields: self.fields.iter().chain(fields).cloned().collect(),
        }
    }

    /// EarthSciAST's option for a document whose shaped parameters with a
    /// value and no `update` are `declared`: the named ones it declares.
    fn for_declared(&self, declared: &BTreeSet<String>) -> RuntimeArrayParameters {
        let field = |name: &&String| {
            let mut fields = self.fields.iter();
            fields.any(|pat| crate::schedule::glob(pat, name))
        };
        let mut selected: BTreeSet<_> = self.names.intersection(declared).cloned().collect();
        selected.extend(declared.iter().filter(field).cloned());
        if selected.is_empty() {
            RuntimeArrayParameters::None
        } else {
            RuntimeArrayParameters::Named(selected)
        }
    }
}

/// The shaped parameters with a value and no `update` that the document
/// `doc` declares, by flattened name (`Model.Sub.x`): those
/// EarthSciAST's `runtime_array_parameters` can keep in slots.
pub(crate) fn declared_array_parameters(doc: &Value) -> BTreeSet<String> {
    fn walk(model: &Value, prefix: &str, out: &mut BTreeSet<String>) {
        for (name, v) in model["variables"].as_object().into_iter().flatten() {
            let shaped = v["shape"].as_array().is_some_and(|s| !s.is_empty());
            if v["type"].as_str() == Some("parameter")
                && shaped
                && !v["default"].is_null()
                && v.get("update").is_none()
            {
                out.insert(format!("{prefix}{name}"));
            }
        }
        for (name, sub) in model["subsystems"].as_object().into_iter().flatten() {
            walk(sub, &format!("{prefix}{name}."), out);
        }
    }
    let mut out = BTreeSet::new();
    for (name, model) in doc["models"].as_object().into_iter().flatten() {
        walk(model, &format!("{name}."), &mut out);
    }
    out
}

/// [`declared_array_parameters`] of a document's text, reading only its
/// variable declarations.
fn declared_array_parameters_of_text(text: &str) -> Result<BTreeSet<String>, String> {
    use serde::de::IgnoredAny;
    #[derive(serde::Deserialize)]
    struct Doc {
        #[serde(default)]
        models: BTreeMap<String, Model>,
    }
    #[derive(serde::Deserialize, Default)]
    #[serde(default)]
    struct Model {
        variables: BTreeMap<String, Var>,
        subsystems: BTreeMap<String, Model>,
    }
    #[derive(serde::Deserialize)]
    struct Var {
        #[serde(rename = "type")]
        kind: Option<String>,
        shape: Option<Vec<IgnoredAny>>,
        default: Option<IgnoredAny>,
        update: Option<IgnoredAny>,
    }
    fn walk(model: &Model, prefix: &str, out: &mut BTreeSet<String>) {
        for (name, v) in &model.variables {
            if v.kind.as_deref() == Some("parameter")
                && v.shape.as_ref().is_some_and(|s| !s.is_empty())
                && v.default.is_some()
                && v.update.is_none()
            {
                out.insert(format!("{prefix}{name}"));
            }
        }
        for (name, sub) in &model.subsystems {
            walk(sub, &format!("{prefix}{name}."), out);
        }
    }
    let doc: Doc = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let mut out = BTreeSet::new();
    for (name, model) in &doc.models {
        walk(model, &format!("{name}."), &mut out);
    }
    Ok(out)
}

impl<'a> PlanFiles<'a> {
    fn with_slots(self, slots: &'a ArraySlots) -> Self {
        match self {
            Self::Dir(dir, _) => Self::Dir(dir, slots),
            Self::Host(dir, _) => Self::Host(dir, slots),
            Self::Memory(files, _) => Self::Memory(files, slots),
        }
    }

    fn slots(self) -> &'a ArraySlots {
        match self {
            Self::Dir(_, slots) | Self::Host(_, slots) | Self::Memory(_, slots) => slots,
        }
    }

    /// The file on disk of the plan file at `rel`; `None` in memory.
    fn file(&self, rel: &str) -> Option<std::path::PathBuf> {
        match self {
            PlanFiles::Dir(d, _) => Some(d.join(rel)),
            PlanFiles::Host(d, _) => {
                Some(d.join(earthsci_integrator_planner::lift::host_path(rel)))
            }
            PlanFiles::Memory(..) => None,
        }
    }

    /// The text of the plan file at `rel`.
    fn read(&self, rel: &str) -> Result<String, String> {
        match self {
            PlanFiles::Host(d, _) if rel == "plan.json" => {
                let text = PlanFiles::Dir(d, &NO_ARRAY_SLOTS).read(rel)?;
                let plan: Value = serde_json::from_str(&text).map_err(|e| format!("{rel}: {e}"))?;
                Ok(plan["lifts"][0]["host"].to_string())
            }
            PlanFiles::Dir(..) | PlanFiles::Host(..) => {
                let file = self.file(rel).expect("a plan on disk");
                std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))
            }
            PlanFiles::Memory(m, _) => {
                let b = m
                    .get(rel)
                    .ok_or_else(|| format!("the plan has no file {rel}"))?;
                String::from_utf8(b.clone()).map_err(|e| format!("{rel}: {e}"))
            }
        }
    }

    /// The directory a derived document's relative references resolve
    /// against: that of its file. A plan held in memory has none.
    fn base_path(&self, rel: &str) -> Option<std::path::PathBuf> {
        match self {
            PlanFiles::Memory(..) => None,
            _ => Some(match self.file(rel)?.parent() {
                Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
                _ => std::path::PathBuf::from("."),
            }),
        }
    }
}

/// A plan's derived documents (§8.1). A parse shared among the program builder and
/// other readers (its index sets, switching surfaces or algebraic bounds
/// and blocks) is kept only while a reader still needs it ([`Self::doc`],
/// [`Self::forget`]).
struct PlanDocs<'a> {
    src: PlanFiles<'a>,
    parsed: RefCell<HashMap<String, Arc<Value>>>,
    /// How every Problem and program of the plan's documents is built: the
    /// compiler and the pass switches (D249).
    builds: Builds,
    /// The plan's kept observeds (spec/plan.md §6.12), whose slots the
    /// data layer does not fill.
    kept: BTreeSet<String>,
    /// Under named array slots, the array parameters the documents built so
    /// far declare (D265): one of them a run may not set is baked.
    declared: RefCell<BTreeSet<String>>,
    /// The states of the documents that stand for others (spec/plan.md §7.8):
    /// a document may declare them, and none is a state of the run.
    stand_ins: BTreeSet<String>,
}

impl<'a> PlanDocs<'a> {
    fn new(src: PlanFiles<'a>, builds: Builds, kept: BTreeSet<String>) -> Self {
        PlanDocs {
            src,
            parsed: RefCell::new(HashMap::new()),
            builds,
            kept,
            declared: RefCell::default(),
            stand_ins: BTreeSet::new(),
        }
    }

    /// EarthSciAST's `runtime_array_parameters` for the document `doc`,
    /// recording what it declares.
    fn slots_for(&self, doc: &Value) -> RuntimeArrayParameters {
        self.slots_for_declared(declared_array_parameters(doc))
    }

    /// [`Self::slots_for`] of a document's text.
    fn slots_for_text(&self, rel: &str, text: &str) -> Result<RuntimeArrayParameters, String> {
        let declared =
            declared_array_parameters_of_text(text).map_err(|e| format!("{rel}: {e}"))?;
        Ok(self.slots_for_declared(declared))
    }

    fn slots_for_declared(&self, declared: BTreeSet<String>) -> RuntimeArrayParameters {
        let r = self.src.slots().for_declared(&declared);
        self.declared.borrow_mut().extend(declared);
        r
    }

    /// The derived document at `rel`, parsed, and kept until
    /// [`Self::forget`].
    fn doc(&self, rel: &str) -> Result<Arc<Value>, String> {
        if let Some(d) = self.parsed.borrow().get(rel) {
            return Ok(d.clone());
        }
        let doc = self.parse(rel)?;
        self.parsed
            .borrow_mut()
            .insert(rel.to_string(), doc.clone());
        Ok(doc)
    }

    /// Drops the parse of the document at `rel`: no reader needs it again.
    fn forget(&self, rel: &str) {
        self.parsed.borrow_mut().remove(rel);
    }

    /// The derived document at `rel`, read and parsed. One held in memory
    /// that refers to another file is refused: from memory there is no
    /// directory to read it from (D149).
    fn parse(&self, rel: &str) -> Result<Arc<Value>, String> {
        let doc: Value =
            serde_json::from_str(&self.src.read(rel)?).map_err(|e| format!("{rel}: {e}"))?;
        if matches!(self.src, PlanFiles::Memory(..)) {
            if let Some(r) = earthsci_integrator_planner::model::file_reference(&doc) {
                return Err(format!(
                    "{rel} refers to the file {r}, and a plan loaded from memory cannot refer to other files (D149)"
                ));
            }
        }
        Ok(Arc::new(doc))
    }

    /// Reuse a kept parse or read once for both slot selection and compilation.
    fn build_program(
        &self,
        rel: &str,
        tspan: (f64, f64),
    ) -> Result<(earthsci_ast::EsmProblem, RhsProgram), String> {
        let kept = self.parsed.borrow().get(rel).cloned();
        let doc = match kept {
            Some(doc) => doc,
            None => self.parse(rel)?,
        };
        self.build_json(&doc, rel, tspan)
    }

    /// A split Jacobian's program, and whether its shaped held states are
    /// run-time array slots (D277).
    ///
    /// Evaluated over the whole domain, a shaped held state is a read-only
    /// input between samples: as a run-time slot, the expressions that read
    /// only it are evaluated once per forcing epoch (pull request #182).
    /// Evaluated through a cell program, inside a subcycle whose `group`
    /// names `cell_sets` (D196), the program is evaluated at the group's
    /// cells, where that reuse does not happen and every read of a slot at
    /// the cell is a gather of its own: there the held states stay states,
    /// read like the model's own as lane inputs, and this is the path, not a
    /// fallback. The two representations give the same bits. The cell
    /// programs built to decide are returned, for the document to keep
    /// (`Document::adopt_cells`), so that none is built twice.
    fn build_split_jacobian(
        &self,
        rel: &str,
        tspan: (f64, f64),
        held: &[String],
        cell_sets: &[Vec<String>],
    ) -> Result<(RhsProgram, bool, BuiltCells), String> {
        let mut doc = self.parse(rel).map(Arc::unwrap_or_clone);
        let promoted = doc.as_mut().is_ok_and(|doc| promote_held_arrays(doc, held));
        let original = if cell_sets.is_empty() {
            None
        } else {
            let (_, prog) = self.build_program(rel, tspan)?;
            // The compiler can read formats that the JSON promotion pass
            // cannot. Keep probing those documents for cell programs.
            if doc.is_ok() && !promoted {
                return Ok((prog, false, Vec::new()));
            }
            let cells = cell_programs(&prog, cell_sets);
            if !cells.is_empty() {
                return Ok((prog, false, cells));
            }
            Some(prog)
        };
        let doc = doc?;
        if !promoted {
            let (_, prog) = self.build_json(&doc, rel, tspan)?;
            return Ok((prog, false, Vec::new()));
        }
        // The held arrays are slots, beside what the plan's array slots name.
        let declared = declared_array_parameters(&doc);
        let slots = self.src.slots();
        let arrays = slots
            .with(&held.iter().cloned().collect(), &[])
            .for_declared(&declared);
        self.declared.borrow_mut().extend(declared);
        if let Ok((_, prog)) = build_input(
            rel,
            ProblemInput::Json(&doc),
            tspan,
            arrays,
            self.src.base_path(rel),
            &self.builds,
        ) {
            if held.iter().all(|name| {
                prog.forcing_slots()
                    .iter()
                    .any(|s| s.kind == SlotKind::ArrayParameter && &s.name == name)
            }) {
                return Ok((prog, true, Vec::new()));
            }
        }
        // An input unsupported as a slot still has its original state
        // representation. Keep the original compiler's validation and errors.
        let prog = match original {
            Some(prog) => prog,
            None => self.build_program(rel, tspan)?.1,
        };
        Ok((prog, false, Vec::new()))
    }

    /// Build a document whose program and forcing slots share its parse.
    fn build_slot_program(
        &self,
        rel: &str,
        tspan: (f64, f64),
        forcing: &BTreeMap<String, PlanForcing>,
        slots: &mut BTreeMap<String, earthsci_ast::ForcingSlot>,
    ) -> Result<RhsProgram, String> {
        let doc = self.doc(rel)?;
        let (_, prog) = self.build_program(rel, tspan)?;
        self.forget(rel);
        if prog
            .forcing_slots()
            .iter()
            .any(|slot| slot.kind != SlotKind::ArrayParameter)
        {
            register_forcing_slots(&prog, &index_set_sizes(&doc), forcing, &self.kept, slots)?;
        }
        Ok(prog)
    }

    /// [`build_input`] from a shared parse or a switching or shifted
    /// document made from the derived document at `rel` (spec/methods.md §16.2).
    fn build_json(
        &self,
        doc: &Value,
        rel: &str,
        tspan: (f64, f64),
    ) -> Result<(earthsci_ast::EsmProblem, RhsProgram), String> {
        build_input(
            rel,
            ProblemInput::Json(doc),
            tspan,
            self.slots_for(doc),
            self.src.base_path(rel),
            &self.builds,
        )
    }
}

/// A leaf owns the offsets for one operator and immutable column layout.
pub(crate) struct ColumnPoints {
    layout: Arc<ColumnLayout>,
    offsets: Vec<(usize, usize)>,
}

/// A cell block layout and the storage offsets resolved for one leaf operator.
pub(crate) type BlockOffsets = (Arc<CellBlockLayout>, Vec<(usize, usize)>);

/// The pattern and number of cells of a leaf's `static_block_lu` storage, and
/// the offsets in it resolved for one operator; `None` when they cannot be.
pub(crate) type StaticOffsets = (Arc<StaticBlockPattern>, usize, Option<Vec<(usize, usize)>>);

/// Where the Jacobian's band-field values are accumulated for this leaf.
/// A column layout is immutable, so its offsets can be resolved once.
enum JacScatter<'a, T> {
    Column(&'a mut [T], &'a [(usize, usize)]),
    Reduced(PreparedScatter<'a, T>),
    Indexed(&'a mut MatrixStorage<T>, &'a [(usize, usize, usize)]),
    /// Sparse blocks with dense storage, at offsets resolved once.
    Offsets(&'a mut SparseBlockMatrix<T>, &'a [(usize, usize)]),
    /// Blocks of one fixed pattern, at offsets resolved once.
    Static(&'a mut [T], &'a [(usize, usize)]),
}

impl<'a, T: Scalar> JacScatter<'a, T> {
    fn column<P: Iterator<Item = (usize, usize, usize)>>(
        layout: &Arc<ColumnLayout>,
        data: &'a mut [T],
        cache: &'a mut Option<ColumnPoints>,
        points: impl FnOnce() -> P,
    ) -> Self {
        if cache
            .as_ref()
            .is_none_or(|c| !Arc::ptr_eq(&c.layout, layout))
        {
            let offsets = points()
                .map(|(k, r, c)| {
                    (
                        k,
                        layout
                            .offset(r, c)
                            .unwrap_or_else(|e| panic!("column Jacobian: {e}")),
                    )
                })
                .collect();
            *cache = Some(ColumnPoints {
                layout: Arc::clone(layout),
                offsets,
            });
        }
        Self::Column(data, &cache.as_ref().unwrap().offsets)
    }

    fn add(&mut self, value: impl Fn(usize) -> T) {
        match self {
            Self::Column(data, points) | Self::Static(data, points) => {
                for &(k, offset) in points.iter() {
                    data[offset] += value(k);
                }
            }
            Self::Reduced(scatter) => scatter.for_each_run(|source, dst| {
                for (out, k) in dst.iter_mut().zip(source..) {
                    *out += value(k);
                }
            }),
            Self::Indexed(matrix, points) => {
                for &(k, r, c) in points.iter() {
                    matrix.add(r, c, value(k));
                }
            }
            Self::Offsets(matrix, offsets) => {
                for &(k, at) in offsets.iter() {
                    matrix.add_at(at, value(k));
                }
            }
        }
    }
}

/// The switching documents of an operator (spec/methods.md §16.2), built.
struct SwitchingPrograms {
    /// Its sites: plan-wide index, first slot (spec/methods.md §16.3) and
    /// cells, by index.
    ks: Vec<(usize, usize, usize)>,
    /// Per site, the side its first comparison takes where `g = 0`.
    zero: Vec<i8>,
    /// Per site, whether each of its comparisons in the operator's
    /// right-hand-side document reads no state (D266).
    state_free: Vec<bool>,
    /// The switching document.
    g: RhsProgram,
    /// The right-hand-side, Jacobian and time-derivative documents with
    /// their comparisons shifted, where they have any.
    rhs: Option<RhsProgram>,
    jac: Option<RhsProgram>,
    time: Option<RhsProgram>,
}

/// The placeholder state of the state document's build (spec/plan.md
/// §6.11), in the reserved component `FrozenEval` (§6.1.4).
const STATE_ANCHOR: &str = "state_anchor";

/// The state document `doc` with the constant placeholder state
/// `FrozenEval.state_anchor` (`D(state_anchor) = 0`), so that EarthSciAST
/// builds a program of it even when it declares no state.
fn with_state_anchor(doc: &Value) -> Value {
    let mut doc = doc.clone();
    doc["models"][FROZEN_MODEL] = serde_json::json!({
        "variables": {STATE_ANCHOR: {"type": "unknown", "default": 0.0}},
        "equations": [{
            "lhs": {"op": "D", "args": [state_anchor()], "wrt": "t"},
            "rhs": 0.0,
        }],
    });
    doc
}

/// The placeholder state's qualified name.
fn state_anchor() -> String {
    format!("{FROZEN_MODEL}.{STATE_ANCHOR}")
}

/// The canonical order of a program's states, leaving out the names `skip`
/// accepts.
fn program_dofs(prog: &RhsProgram, skip: impl Fn(&str) -> bool) -> Dofs {
    Dofs::from_shapes(
        prog.state_layout()
            .iter()
            .filter(|b| !skip(&b.name))
            .map(|b| (b.name.clone(), b.shape.clone())),
    )
}

/// The states of a layout by their first DOF.
fn names_by_dof(lv: &Dofs) -> BTreeMap<usize, String> {
    lv.states
        .iter()
        .map(|(name, (start, _))| (*start, name.clone()))
        .collect()
}

/// Where a document's parameter takes its value from.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ParamSource {
    /// The problem's `p`, at this index.
    P(usize),
    /// A fixed value: a used data-fed parameter the document declares as an
    /// ordinary parameter, which only `ic` equations read, at its `default`
    /// (spec/plan.md §6.3). It is not in `p` (§8.2).
    Fixed(f64),
}

/// A shifted document's blocks `(own offset, the plan document's offset,
/// length)` and the plan document's output length (spec/methods.md §16.2).
type Remap = (Vec<(usize, usize, usize)>, usize);

/// Counts of the work that is proportional to the parameter vector or to a
/// gridded field held in it: whole copies of the parameter vector for step
/// bindings, copies of a field's elements into a forcing buffer, and
/// comparisons of a field's elements with a kept buffer. Tests opt in to
/// these process-wide counters.
#[doc(hidden)]
pub mod field_work {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

    static ENABLED: AtomicBool = AtomicBool::new(false);
    pub(crate) static PARAMETER_VECTORS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FIELD_COPIES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FIELD_COMPARISONS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static TAPED_PARAMETER_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FORCING_OUTPUTS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FORCING_ELEMENTS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FORCING_BOX_CHECKS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FORCING_COMPLETIONS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FORCING_RECORD_CHECKS: AtomicU64 = AtomicU64::new(0);

    pub fn set_enabled(on: bool) {
        ENABLED.store(on, Relaxed);
    }

    /// The work counted while instrumentation was enabled.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct Counts {
        /// Whole copies of the parameter vector made for step bindings.
        pub parameter_vectors: u64,
        /// Copies of a field's elements out of the parameter vector.
        pub field_copies: u64,
        /// Comparisons of a field's elements with a kept buffer.
        pub field_comparisons: u64,
        /// Bytes of parameter values an adjoint's tape holds: each held
        /// vector once, and each step's own entries.
        pub taped_parameter_bytes: u64,
        /// Forcing product outputs added into records: one per matched
        /// parameter per call (spec/plan.md §6.6, D286).
        pub forcing_outputs: u64,
        /// Elements of those outputs added: each output's box.
        pub forcing_elements: u64,
        /// Checks of a forcing output's box against its buffer.
        pub forcing_box_checks: u64,
        /// Completions of forcing records the reverse pass made (one after
        /// each reverse step and one at its end, spec/adjoint.md §6.3).
        pub forcing_completions: u64,
        /// Records compared with the reverse pass's time by completions.
        pub forcing_record_checks: u64,
    }

    impl Counts {
        /// The work done since `earlier`.
        pub fn since(self, earlier: Counts) -> Counts {
            Counts {
                parameter_vectors: self.parameter_vectors - earlier.parameter_vectors,
                field_copies: self.field_copies - earlier.field_copies,
                field_comparisons: self.field_comparisons - earlier.field_comparisons,
                taped_parameter_bytes: self.taped_parameter_bytes - earlier.taped_parameter_bytes,
                forcing_outputs: self.forcing_outputs - earlier.forcing_outputs,
                forcing_elements: self.forcing_elements - earlier.forcing_elements,
                forcing_box_checks: self.forcing_box_checks - earlier.forcing_box_checks,
                forcing_completions: self.forcing_completions - earlier.forcing_completions,
                forcing_record_checks: self.forcing_record_checks - earlier.forcing_record_checks,
            }
        }
    }

    pub fn counts() -> Counts {
        Counts {
            parameter_vectors: PARAMETER_VECTORS.load(Relaxed),
            field_copies: FIELD_COPIES.load(Relaxed),
            field_comparisons: FIELD_COMPARISONS.load(Relaxed),
            taped_parameter_bytes: TAPED_PARAMETER_BYTES.load(Relaxed),
            forcing_outputs: FORCING_OUTPUTS.load(Relaxed),
            forcing_elements: FORCING_ELEMENTS.load(Relaxed),
            forcing_box_checks: FORCING_BOX_CHECKS.load(Relaxed),
            forcing_completions: FORCING_COMPLETIONS.load(Relaxed),
            forcing_record_checks: FORCING_RECORD_CHECKS.load(Relaxed),
        }
    }

    pub(crate) fn count(c: &AtomicU64) {
        if ENABLED.load(Relaxed) {
            c.fetch_add(1, Relaxed);
        }
    }

    pub(crate) fn add(c: &AtomicU64, n: usize) {
        if ENABLED.load(Relaxed) {
            c.fetch_add(n as u64, Relaxed);
        }
    }
}

/// The buffers in use of some arrays, by the array's place: columns taken
/// together that have equal values of an array have one buffer of it, as the
/// lanes of a call must ([`ForcingSet::replace`]).
#[derive(Default)]
struct SharedBuffers(Mutex<Vec<ArrayBuffers>>);

/// The buffers in use of one array. Steps bring new values all the time, so
/// the memory is kept: the first of them makes room for what the columns open
/// have before and after a change of their values, and it grows only when more
/// are in use at once, however many a run has seen.
#[derive(Default)]
struct ArrayBuffers {
    by_hash: HashMap<u64, std::sync::Weak<[f64]>>,
    /// The buffers in use whose hash `by_hash` has another one for.
    others: Vec<std::sync::Weak<[f64]>>,
    /// The most that `by_hash` holds, twice the buffers in use at most.
    room: usize,
    /// The size of `by_hash` at which those no longer in use are let go.
    sweep_at: usize,
}

impl ArrayBuffers {
    fn add(&mut self, hash: u64, values: &Arc<[f64]>) {
        let new = Arc::downgrade(values);
        match self.by_hash.get_mut(&hash) {
            Some(b) if b.strong_count() > 0 => {
                self.others.retain(|b| b.strong_count() > 0);
                self.others.push(new);
            }
            Some(b) => *b = new,
            None => {
                self.by_hash.insert(hash, new);
            }
        }
        // Look at all of them only after enough new ones to pay for it.
        if self.by_hash.len() < self.sweep_at {
            return;
        }
        self.by_hash.retain(|_, b| b.strong_count() > 0);
        let in_use = self.by_hash.len();
        if in_use > self.room / 2 {
            self.room = 4 * in_use.max(columns_open());
            // A map at most half full clears the places of removed entries
            // without new memory.
            self.by_hash.reserve(2 * self.room - in_use);
        }
        self.sweep_at = 2 * in_use;
    }
}

impl SharedBuffers {
    /// The buffer in use of array `k` with the bits of `values`, else
    /// `values`, which is in use from here on.
    fn shared(&self, k: usize, values: Arc<[f64]>) -> Arc<[f64]> {
        use std::hash::Hasher;
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        for x in &*values {
            hash.write_u64(x.to_bits());
        }
        let hash = hash.finish();
        let mut arrays = self.0.lock().expect("shared buffers");
        if arrays.len() <= k {
            arrays.resize_with(k + 1, ArrayBuffers::default);
        }
        let array = &mut arrays[k];
        // One column open shares with none.
        if columns_open() > 1 {
            let equal = |b: &Arc<[f64]>| {
                b.len() == values.len()
                    && (b.iter().zip(&*values)).all(|(x, y)| x.to_bits() == y.to_bits())
            };
            let known = array.by_hash.get(&hash).into_iter().chain(&array.others);
            let mut in_use = known.filter_map(std::sync::Weak::upgrade);
            if let Some(b) = in_use.find(equal) {
                return b;
            }
        }
        array.add(hash, &values);
        values
    }
}

/// A document's scheduled array parameters, with a reusable forcing set.
pub(crate) struct ArrayInputs {
    slots: Vec<(usize, Range<usize>)>,
    /// The buffers of `slots`, by their order.
    buffers: SharedBuffers,
    cache: Mutex<Option<CachedArraySet>>,
    /// The kept observeds' values, when the document reads some from the
    /// kept document (spec/plan.md §6.12, D250).
    kept: Option<Arc<Kept>>,
    /// The versions of the plan's array parameters, whose epoch a forcing
    /// set kept for a parameter scope was built at (D260).
    versions: crate::forcing::ArrayVersions,
    /// Its index among the plan's documents' array inputs, and an id no
    /// other array inputs of the process has.
    reader: usize,
    id: u64,
}

struct CachedArraySet {
    base_epoch: u64,
    set: ForcingSet,
    /// The scope's original field values, in slot order. A Float32 slot's
    /// forcing buffer can differ from the values in `p`.
    fields: Option<Vec<Arc<[f64]>>>,
}

/// Array inputs, scope, base forcing and array epoch.
type ScopedSets = LruCache<(u64, u64, u64, u64), ForcingSet>;

/// The parameter scopes live on a thread: each parameter vector's address,
/// length and id. And the forcing sets each array inputs last took under
/// them on this thread, by its reader index: a copy
/// of what the scope holds for every thread ([`ScopeShared`]), so that a
/// hit takes no lock.
#[derive(Default)]
struct ParamScopes {
    live: Vec<LiveParams>,
    by_address: HashMap<(usize, usize), usize>,
    by_id: HashMap<u64, usize>,
    // Indices shadowed by each live entry and the previous column count.
    previous: Vec<(Option<usize>, Option<usize>, usize)>,
    columns: usize,
    bound: HashMap<(usize, usize), BoundParams>,
    sets: Vec<Option<ScopedSets>>,
    /// Idle binding buffers for scopes without array parameters, by scope id.
    copies: Vec<(u64, Vec<f64>)>,
}

/// How many forcing sets a thread, and a scope, keeps per array inputs: a
/// macro step that ends at a forcing refresh takes two base forcings (its
/// stages before the refresh and its last stage at it), which must not
/// evict each other.
const SCOPED_SETS: usize = 4;

/// How many columns the thread's macro step takes together, at least one: a
/// lifted run takes the columns of a chunk through a node one after another,
/// each with its scope live only while it runs, or through a shared call with
/// all of them live. None may evict what another computed, and columns with
/// equal arrays share a buffer from the first node on.
fn columns_open() -> usize {
    PARAMS.with(|c| c.borrow().columns.max(1))
}

impl ParamScopes {
    fn push(&mut self, e: LiveParams) {
        let i = self.live.len();
        self.previous.push((
            self.by_address.insert(e.at, i),
            self.by_id.insert(e.id, i),
            self.columns,
        ));
        self.columns = self.columns.max(e.columns);
        self.live.push(e);
    }

    fn pop(&mut self) {
        let e = self.live.pop().unwrap();
        let (address, id, columns) = self.previous.pop().unwrap();
        self.columns = columns;
        self.by_address.remove(&e.at);
        self.by_id.remove(&e.id);
        if let Some(i) = address {
            self.by_address.insert(e.at, i);
        }
        if let Some(i) = id {
            self.by_id.insert(e.id, i);
        }
    }
}

thread_local! {
    static PARAMS: RefCell<ParamScopes> = RefCell::new(ParamScopes::default());
}

static NEXT_PARAMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static NEXT_INPUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A parameter vector the documents are evaluated at, held by the
/// macro step that evaluates them (D260). While it lives, the vector cannot
/// change (it is borrowed), so an evaluation at a vector of the same
/// address and length is at the same values: the forcing set a document
/// built for it (its array parameters' slots and its kept observeds) is
/// found again by the scope's id, without comparing the parameters.
pub(crate) struct ParamScope<'p> {
    pushed: Vec<LiveParams>,
    /// Whether the scope entered by [`ParamScope::enter`] is live, which
    /// the copies of it on other threads check (debug builds).
    #[cfg(debug_assertions)]
    origin: Option<Arc<std::sync::atomic::AtomicBool>>,
    _p: std::marker::PhantomData<&'p [f64]>,
}

/// A live scope: the vector's address and length, the scope's id, and
/// in debug builds whether the scope it was entered by is still live.
#[derive(Clone)]
#[cfg_attr(test, derive(Debug))]
struct LiveParams {
    at: (usize, usize),
    id: u64,
    /// The columns its macro step takes together.
    columns: usize,
    /// What the scope holds for every thread it is entered on.
    shared: Option<Arc<ScopeShared>>,
    #[cfg(debug_assertions)]
    origin: Arc<std::sync::atomic::AtomicBool>,
}

type BindingBuffers = Mutex<Vec<Vec<f64>>>;

/// What a parameter scope holds for every thread it is entered on, its
/// copies by [`ParamContext`] included. While the scope lives its vector
/// cannot change, so a gridded field read from it (spec/adjoint.md §6.3,
/// D279) is copied out of it at most once. Each base forcing's set is
/// shared, whichever thread, group or step binding asks first. An
/// evaluation at a cell then does no work proportional to the field.
#[derive(Default)]
#[cfg_attr(test, derive(Debug))]
struct ScopeShared {
    /// Contiguous parameter buffers for binding step sizes, when the scope
    /// was entered with them. Each idle buffer holds the original values
    /// of the scope's vector.
    buffers: Option<BindingBuffers>,
    /// The vector's values and array parameter ranges, held once.
    held: Arc<HeldParams>,
    /// The forcing sets built in the scope, by the array inputs' id: the
    /// base forcing's id, the array parameters' epoch and the set, the
    /// most recent last, at most [`SCOPED_SETS`].
    sets: Mutex<HashMap<u64, Vec<KeptSet>>>,
}

/// A range of a scope's vector and its values.
type ScopeField = (Range<usize>, Arc<[f64]>);

/// A forcing set kept in a scope: the base forcing's id, the array
/// parameters' epoch and the set.
type KeptSet = (u64, u64, ForcingSet);

/// A parameter vector held once for every reader of a scope and for an
/// adjoint's tape (spec/adjoint.md §6.3, D279): its values, copied out of
/// the scope's vector the first time a tape records a step at it, and each
/// array parameter range read so far, copied out once. Immutable once
/// copied, so the reverse pass reads what the forward steps read.
#[derive(Default, Debug)]
pub struct HeldParams {
    values: std::sync::OnceLock<Arc<[f64]>>,
    fields: Mutex<Vec<ScopeField>>,
}

impl HeldParams {
    /// The vector `p` held as it is.
    fn of(p: &[f64]) -> Arc<HeldParams> {
        let held = HeldParams::default();
        held.values(p);
        Arc::new(held)
    }

    /// The held values, copied from the scope's vector `p` the first time.
    fn values(&self, p: &[f64]) -> &Arc<[f64]> {
        self.values.get_or_init(|| {
            field_work::count(&field_work::PARAMETER_VECTORS);
            field_work::add(&field_work::TAPED_PARAMETER_BYTES, std::mem::size_of_val(p));
            Arc::from(p)
        })
    }

    /// The held values (a held vector on a tape has them).
    pub(crate) fn as_slice(&self) -> &[f64] {
        self.values.get().expect("held parameter values")
    }

    /// The values of the range `r` of the vector, of which `p` is the
    /// vector or a bound copy that agrees with it on `r`.
    fn field(&self, p: &[f64], r: &Range<usize>) -> Arc<[f64]> {
        let mut fields = self.fields.lock().expect("scope fields");
        if let Some((_, values)) = fields.iter().find(|(q, _)| q == r) {
            return Arc::clone(values);
        }
        field_work::count(&field_work::FIELD_COPIES);
        let values: Arc<[f64]> = Arc::from(&p[r.clone()]);
        fields.push((r.clone(), Arc::clone(&values)));
        values
    }
}

/// The parameters a recorded step's evaluations saw (spec/adjoint.md §3):
/// the invocation's vector, held once for every step and group of its
/// scope, the entries the step bound (its step size, D132), and the
/// switching shifts of the mode it was taken in, after the vector
/// (spec/methods.md §16.7, D254).
#[derive(Debug, Clone)]
pub(crate) struct StepParams {
    held: Arc<HeldParams>,
    bound: Vec<(usize, f64)>,
    shifts: Vec<f64>,
}

impl StepParams {
    /// The parameters of a step at the invocation's vector `p`, with the
    /// bound entries `bound` and the shifts `shifts`.
    pub(crate) fn new(p: &[f64], bound: Vec<(usize, f64)>, shifts: Vec<f64>) -> StepParams {
        field_work::add(
            &field_work::TAPED_PARAMETER_BYTES,
            std::mem::size_of_val(bound.as_slice()) + std::mem::size_of_val(shifts.as_slice()),
        );
        StepParams {
            held: ParamScope::held(p),
            bound,
            shifts,
        }
    }

    /// The held vector the step's parameters start from.
    pub(crate) fn held(&self) -> &HeldParams {
        &self.held
    }

    pub(crate) fn held_arc(&self) -> &Arc<HeldParams> {
        &self.held
    }

    pub(crate) fn into_vec(self) -> Vec<f64> {
        let mut p = Vec::with_capacity(self.held.as_slice().len() + self.shifts.len());
        self.write(&mut p);
        p
    }

    /// Writes the parameters into `p`, whose first entries hold the vector
    /// except where the last step written into it bound or shifted.
    fn write(&self, p: &mut Vec<f64>) {
        let base = self.held.as_slice();
        if p.len() < base.len() {
            p.clear();
            p.extend_from_slice(base);
        }
        p.truncate(base.len());
        p.extend_from_slice(&self.shifts);
        for &(i, x) in &self.bound {
            p[i] = x;
        }
    }

    /// Calls `f` with the step's parameters. Inside the parameter scope of
    /// its held vector ([`ParamScope::enter_held`]) they are the held
    /// vector itself, or a buffer of the thread's that holds the vector
    /// (copied when it starts holding another) with the step's own entries
    /// written, which the scope takes as a step binding of the vector.
    pub(crate) fn with<R>(&self, f: impl FnOnce(&[f64]) -> R) -> R {
        let base = self.held.as_slice();
        if self.bound.is_empty() && self.shifts.is_empty() {
            return f(base);
        }
        let (mut held, mut buf) = STEP_PARAMS
            .with(|b| b.borrow_mut().take())
            .unwrap_or_default();
        if !held.as_ref().is_some_and(|h| Arc::ptr_eq(h, &self.held)) {
            field_work::count(&field_work::PARAMETER_VECTORS);
            buf.clear();
            buf.extend_from_slice(base);
            held = Some(Arc::clone(&self.held));
        }
        self.write(&mut buf);
        let at = (buf.as_ptr() as usize, buf.len());
        let registered = PARAMS.with(|c| {
            let mut c = c.borrow_mut();
            let source = live_params(&c, base)?.id;
            c.bound.insert(
                at,
                BoundParams {
                    source,
                    restore: self.bound.iter().map(|&(i, _)| (i, base[i])).collect(),
                },
            );
            Some(())
        });
        let out = f(&buf);
        if registered.is_some() {
            PARAMS.with(|c| c.borrow_mut().bound.remove(&at));
        }
        for &(i, _) in &self.bound {
            buf[i] = base[i];
        }
        STEP_PARAMS.with(|b| *b.borrow_mut() = Some((held, buf)));
        out
    }
}

/// A thread's buffer for recorded steps' parameters ([`StepParams::with`]):
/// the held vector it holds, and the buffer.
type StepParamsBuffer = (Option<Arc<HeldParams>>, Vec<f64>);

thread_local! {
    static STEP_PARAMS: RefCell<Option<StepParamsBuffer>> = const { RefCell::new(None) };
}

/// Drops the calling thread's buffer for recorded steps' parameters when
/// a reverse pass ends.
pub(crate) struct StepParamsRelease;

impl Drop for StepParamsRelease {
    fn drop(&mut self) {
        STEP_PARAMS.with(|b| b.borrow_mut().take());
    }
}

impl ScopeShared {
    fn set(&self, inputs: u64, forcing: u64, arrays: u64) -> Option<ForcingSet> {
        let sets = self.sets.lock().expect("scope forcing sets");
        sets.get(&inputs)?
            .iter()
            .find(|e| (e.0, e.1) == (forcing, arrays))
            .map(|e| e.2.clone())
    }

    /// Fills a set once for the key, after the caller has resolved its base
    /// forcing and any kept observeds (which can read sets in this scope).
    fn get_or_fill(
        &self,
        inputs: u64,
        forcing: u64,
        arrays: u64,
        fill: impl FnOnce() -> Result<ForcingSet, String>,
    ) -> Result<ForcingSet, String> {
        let mut sets = self.sets.lock().expect("scope forcing sets");
        let kept = sets.entry(inputs).or_default();
        if let Some(e) = kept.iter().find(|e| (e.0, e.1) == (forcing, arrays)) {
            return Ok(e.2.clone());
        }
        let set = fill()?;
        if kept.len() == SCOPED_SETS {
            kept.remove(0);
        }
        kept.push((forcing, arrays, set.clone()));
        Ok(set)
    }
}

impl PartialEq for LiveParams {
    fn eq(&self, o: &Self) -> bool {
        let same = (self.at, self.id) == (o.at, o.id);
        #[cfg(debug_assertions)]
        let same = same && Arc::ptr_eq(&self.origin, &o.origin);
        same
    }
}

/// The parameter scopes of a thread, to enter on the threads it starts in
/// a [`std::thread::scope`], which end before its scopes do.
#[derive(Clone, Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct ParamContext(Vec<LiveParams>);

/// A column keeps its forcing sets between visits without keeping its
/// parameters live on the thread while other columns run.
pub(crate) struct ParamCache<'p> {
    p: &'p [f64],
    columns: usize,
    shared: Arc<ScopeShared>,
}

impl<'p> ParamCache<'p> {
    /// The cache of the parameters `p` of one of `columns` columns that a
    /// macro step takes together.
    pub(crate) fn new(p: &'p [f64], arrays: bool, columns: usize) -> Self {
        Self {
            p,
            columns,
            shared: Arc::new(ScopeShared {
                buffers: arrays.then(BindingBuffers::default),
                ..Default::default()
            }),
        }
    }

    pub(crate) fn enter(&self) -> ParamScope<'p> {
        ParamScope::activate(self.p, self.columns, Arc::clone(&self.shared))
    }
}

impl<'p> ParamScope<'p> {
    /// The scope of the parameters `p`, with thread-local binding buffers.
    #[cfg(test)]
    pub(crate) fn enter(p: &'p [f64]) -> ParamScope<'p> {
        Self::activate(p, 1, Arc::default())
    }

    /// The scope of a held vector's values, for a reverse pass over steps
    /// recorded at it: its fields are those the forward steps read.
    pub(crate) fn enter_held(held: &'p Arc<HeldParams>) -> ParamScope<'p> {
        Self::activate(
            held.as_slice(),
            1,
            Arc::new(ScopeShared {
                held: Arc::clone(held),
                ..Default::default()
            }),
        )
    }

    /// The vector `p` held for a tape: its scope's, copied out of it once,
    /// or, outside a scope that shares it, a copy of its own.
    pub(crate) fn held(p: &[f64]) -> Arc<HeldParams> {
        let held = PARAMS.with(|c| {
            let c = c.borrow();
            Some(Arc::clone(&live_params(&c, p)?.shared.as_ref()?.held))
        });
        match held {
            Some(held) => {
                held.values(p);
                held
            }
            None => HeldParams::of(p),
        }
    }

    /// The scope of the parameters `p`: its threads share what it holds
    /// ([`ScopeShared`]), and, for a problem with array parameters
    /// (`arrays`), its binding buffers. Otherwise each thread keeps its own
    /// binding buffers. Without array parameters a document
    /// has no field and the scope's forcing sets are not used; an adjoint's
    /// tape still holds the vector once for the scope's steps.
    pub(crate) fn enter_with_binding_buffers(p: &'p [f64], arrays: bool) -> ParamScope<'p> {
        ParamCache::new(p, arrays, 1).enter()
    }

    fn activate(p: &'p [f64], columns: usize, shared: Arc<ScopeShared>) -> ParamScope<'p> {
        Self::enter_all([(p, columns, shared)])
    }

    pub(crate) fn enter_columns<'a>(columns: impl Iterator<Item = &'a ParamCache<'p>>) -> Self
    where
        'p: 'a,
    {
        Self::enter_all(columns.map(|c| (c.p, c.columns, c.shared.clone())))
    }

    fn enter_all(columns: impl IntoIterator<Item = (&'p [f64], usize, Arc<ScopeShared>)>) -> Self {
        #[cfg(debug_assertions)]
        let origin = Arc::new(std::sync::atomic::AtomicBool::new(true));
        ParamScope::push(
            columns
                .into_iter()
                .map(|(p, columns, shared)| LiveParams {
                    at: (p.as_ptr() as usize, p.len()),
                    id: NEXT_PARAMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                    columns,
                    shared: Some(shared),
                    #[cfg(debug_assertions)]
                    origin: Arc::clone(&origin),
                })
                .collect(),
            #[cfg(debug_assertions)]
            Some(origin),
        )
    }

    fn push(
        pushed: Vec<LiveParams>,
        #[cfg(debug_assertions)] origin: Option<Arc<std::sync::atomic::AtomicBool>>,
    ) -> ParamScope<'p> {
        PARAMS.with(|c| {
            let mut c = c.borrow_mut();
            for e in &pushed {
                c.push(e.clone());
            }
        });
        ParamScope {
            pushed,
            #[cfg(debug_assertions)]
            origin,
            _p: std::marker::PhantomData,
        }
    }

    /// The calling thread's live scopes.
    pub(crate) fn context() -> ParamContext {
        ParamContext(PARAMS.with(|c| c.borrow().live.clone()))
    }

    pub(crate) fn has_binding_buffers(p: &[f64]) -> bool {
        PARAMS.with(|c| live_params(&c.borrow(), p).is_some())
    }
}

impl ParamContext {
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// Enters, on a thread started inside a [`std::thread::scope`] of the
    /// thread that took it, that thread's scopes. Sound only there: the
    /// scoped thread ends before the scopes copied (and the borrows of
    /// their vectors) can end on the thread that took them. A debug build
    /// checks it at each lookup through a copy.
    pub(crate) fn enter(self) -> ParamScope<'static> {
        ParamScope::push(
            self.0,
            #[cfg(debug_assertions)]
            None,
        )
    }
}

impl Drop for ParamScope<'_> {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        if let Some(origin) = &self.origin {
            origin.store(false, std::sync::atomic::Ordering::Release);
        }
        PARAMS.with(|c| {
            let mut c = c.borrow_mut();
            if self.pushed.is_empty() {
                return;
            }
            // Normally the guard owns the whole suffix. If an outer guard
            // ends first, restore the entries above it with fresh indices.
            let start = c
                .live
                .windows(self.pushed.len())
                .rposition(|w| w == self.pushed)
                .unwrap();
            let tail = c.live[start + self.pushed.len()..].to_vec();
            while c.live.len() > start {
                c.pop();
            }
            for entry in tail {
                c.push(entry);
            }
            let ParamScopes {
                live,
                copies,
                by_id,
                sets,
                ..
            } = &mut *c;
            copies.retain(|(id, _)| by_id.contains_key(id));
            if live.is_empty() {
                sets.clear();
            }
        });
    }
}

/// The live parameter scope of `p` on this thread, if any.
fn live_params<'a>(c: &'a ParamScopes, p: &[f64]) -> Option<&'a LiveParams> {
    let at = (p.as_ptr() as usize, p.len());
    let e = &c.live[*c.by_address.get(&at)?];
    #[cfg(debug_assertions)]
    debug_assert!(
        e.origin.load(std::sync::atomic::Ordering::Acquire),
        "a parameter scope entered on a thread that outlived the scope it copies"
    );
    Some(e)
}

/// A checked-out binding buffer shares its source's forcing sets for
/// documents whose forcing inputs do not read the bound entries.
struct BoundParams {
    source: u64,
    restore: Vec<(usize, f64)>,
}

/// Where an idle buffer is kept. Scalar-only scopes reuse copies on the
/// calling thread, while array scopes also share them with fresh workers.
enum BindingPool {
    Local(u64),
    Shared(Arc<ScopeShared>),
}

/// A contiguous buffer for operators that take a parameter slice. Within
/// a parameter scope, only simultaneous bindings need separate copies.
/// Returning a buffer restores just the entries that were bound.
pub(crate) struct BoundParamBuffer {
    values: Vec<f64>,
    pool: Option<BindingPool>,
    // A checked-out buffer is registered on its calling thread.
    _thread: std::marker::PhantomData<Rc<()>>,
}

impl BoundParamBuffer {
    pub(crate) fn new(p: &[f64], bound: impl Iterator<Item = usize>) -> Self {
        let mut bound = bound.peekable();
        if bound.peek().is_none() {
            return Self {
                values: Vec::new(),
                pool: None,
                _thread: std::marker::PhantomData,
            };
        }
        let (values, pool) = PARAMS.with(|c| {
            let mut c = c.borrow_mut();
            let scope = live_params(&c, p).map(|live| {
                let pool = match &live.shared {
                    Some(shared) if shared.buffers.is_some() => {
                        BindingPool::Shared(Arc::clone(shared))
                    }
                    _ => BindingPool::Local(live.id),
                };
                (live.id, pool)
            });
            let idle = match &scope {
                Some((_, BindingPool::Shared(shared))) => shared
                    .buffers
                    .as_ref()
                    .unwrap()
                    .lock()
                    .expect("parameter buffers")
                    .pop(),
                Some((id, BindingPool::Local(_))) => c
                    .copies
                    .iter()
                    .position(|(source, _)| source == id)
                    .map(|i| c.copies.swap_remove(i).1),
                None => None,
            };
            let values = idle.unwrap_or_else(|| {
                crate::profile::domain_copy("a scope's parameters, for its bound leaves", p.len());
                field_work::count(&field_work::PARAMETER_VECTORS);
                p.to_vec()
            });
            let pool = scope.map(|(source, pool)| {
                c.bound.insert(
                    (values.as_ptr() as usize, values.len()),
                    BoundParams {
                        source,
                        restore: bound.map(|i| (i, p[i])).collect(),
                    },
                );
                pool
            });
            (values, pool)
        });
        Self {
            values,
            pool,
            _thread: std::marker::PhantomData,
        }
    }

    pub(crate) fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Only the entries declared at checkout may be written.
    pub(crate) fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.values
    }
}

impl Drop for BoundParamBuffer {
    fn drop(&mut self) {
        let Some(pool) = &self.pool else {
            return;
        };
        let at = (self.values.as_ptr() as usize, self.values.len());
        PARAMS.with(|c| {
            let mut c = c.borrow_mut();
            let bound = c.bound.remove(&at).expect("bound parameters");
            for (i, x) in bound.restore {
                self.values[i] = x;
            }
            let values = std::mem::take(&mut self.values);
            match pool {
                BindingPool::Shared(pool) => pool
                    .buffers
                    .as_ref()
                    .unwrap()
                    .lock()
                    .expect("parameter buffers")
                    .push(values),
                BindingPool::Local(id) if c.by_id.contains_key(id) => {
                    c.copies.push((*id, values));
                }
                BindingPool::Local(_) => {}
            }
        });
    }
}

/// One shared buffer per kept observed.
type KeptBuffers = Vec<Arc<[f64]>>;

struct KeptValues {
    // Reuse the lookup key on hits. Its prefix holds the watched array
    // versions at epoch, followed by the watched parameter bits.
    epoch: Option<u64>,
    key: Vec<u64>,
    entries: LruCache<Vec<u64>, KeptGeneration>,
}

/// A generation of the kept values and the values (one buffer per kept
/// observed).
type KeptGeneration = (u64, KeptBuffers);

/// The kept document of a plan (spec/plan.md §6.12, D250) and its values:
/// one buffer per kept observed, which every document that reads it takes
/// in its forcing slot of the same name.
///
/// The kept observeds read no state, no `t`, no data and no parameter a
/// node changes, so their values are a function of the scalar parameters
/// the document reads, bit for bit, and of its array parameters' values:
/// they are evaluated again only when one of those changes, which a key of
/// the parameters' bits and the versions of its array parameters (which a
/// set changes only when it changes the values) detects.
pub(crate) struct Kept {
    names: Vec<String>,
    /// Parameters fixed by the kept document's build, in the plan's order.
    fixed: Vec<(usize, f64, String)>,
    prog: Arc<Program>,
    p_index: Vec<ParamSource>,
    /// The indices in `p` of the scalar parameters its equations read: the
    /// only ones whose change can change a kept value.
    watch: Vec<usize>,
    /// `watch` as runs of consecutive indices: (first, length).
    watch_runs: Vec<(usize, usize)>,
    array_inputs: Arc<ArrayInputs>,
    /// Each kept observed's block in the program's output.
    blocks: Vec<(usize, usize)>,
    /// The state it is evaluated at: it reads none.
    u: Vec<f64>,
    t: f64,
    /// The forcing it is evaluated with: it reads no data, so only its own
    /// array parameters' slots are filled.
    empty: Forcing,
    /// The array parameters of its own forcing slots, whose versions
    /// the values depend on.
    arrays: Vec<String>,
    versions: crate::forcing::ArrayVersions,
    /// The most recently used values: a run may alternate
    /// between parameter vectors (a request's and the plan's own).
    values: Mutex<KeptValues>,
    /// The buffers of `names`.
    buffers: SharedBuffers,
    generation: std::sync::atomic::AtomicU64,
    evaluations: std::sync::atomic::AtomicUsize,
    /// Its lowering for the whole-step XLA backend, once built.
    #[cfg(feature = "xla")]
    lowered: std::sync::OnceLock<Arc<crate::xla_step::OpLowering>>,
    /// The last few base forcings with the kept buffers added.
    cache: Mutex<LruCache<(u64, u64), Arc<Forcing>>>,
}

impl std::fmt::Debug for Kept {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kept").field("names", &self.names).finish()
    }
}

impl Kept {
    fn new(
        doc: Document,
        names: Vec<String>,
        fixed: Vec<(usize, f64, String)>,
        reads: &BTreeSet<String>,
        n: usize,
        t: f64,
    ) -> Result<Kept, String> {
        let mut watch: Vec<usize> = doc
            .prog
            .program()
            .parameters()
            .iter()
            .zip(&doc.p_index)
            .filter_map(|(ps, src)| match src {
                ParamSource::P(k) if reads.contains(&ps.name) => Some(*k),
                _ => None,
            })
            .collect();
        // Array parameters it takes from `p` (D218).
        for (_, r) in &doc.array_inputs.slots {
            watch.extend(r.clone());
        }
        let blocks = (1..=names.len())
            .map(|k| {
                let x = earthsci_integrator_planner::algebraic::frozen_state(k);
                doc.prog
                    .block_range(&x)
                    .ok_or_else(|| format!("the kept document has no {x}"))
            })
            .collect::<Result<_, _>>()?;
        if let Some(s) = doc
            .prog
            .program()
            .forcing_slots()
            .iter()
            .find(|s| s.kind != SlotKind::ArrayParameter)
        {
            return Err(format!("the kept document reads data ({})", s.name));
        }
        let arrays = doc
            .prog
            .program()
            .forcing_slots()
            .iter()
            .map(|s| s.name.clone())
            .collect();
        let mut watch_runs: Vec<(usize, usize)> = Vec::new();
        for &k in &watch {
            match watch_runs.last_mut() {
                Some((k0, n)) if *k0 + *n == k => *n += 1,
                _ => watch_runs.push((k, 1)),
            }
        }
        Ok(Kept {
            names,
            fixed,
            prog: doc.prog,
            p_index: doc.p_index,
            watch,
            watch_runs,
            array_inputs: doc.array_inputs,
            blocks,
            u: vec![0.0; n],
            t,
            empty: Forcing::empty(),
            arrays,
            versions: doc.timeline.array_versions(),
            values: Mutex::new(KeptValues {
                epoch: None,
                key: Vec::new(),
                entries: LruCache::unbounded(),
            }),
            buffers: SharedBuffers::default(),
            generation: std::sync::atomic::AtomicU64::new(0),
            evaluations: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(feature = "xla")]
            lowered: std::sync::OnceLock::new(),
            cache: Mutex::new(LruCache::unbounded()),
        })
    }

    /// Whether `name` is a kept observed.
    pub(crate) fn has(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name)
    }

    /// How many times the kept document has been evaluated.
    pub(crate) fn evaluations(&self) -> usize {
        self.evaluations.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The kept values at the parameters `p` (the plan's order), with their
    /// generation: evaluated again only when a parameter they read changed,
    /// which the bits of its scalars, the indices of `p` its array slots
    /// take, and the versions of its run-time array parameters detect.
    fn values(&self, p: &[f64]) -> Result<KeptGeneration, String> {
        let mut cache = self.values.lock().expect("kept values");
        let KeptValues {
            epoch,
            key,
            entries,
        } = &mut *cache;
        key.resize(self.arrays.len(), 0);
        key.extend(self.watch.iter().map(|&k| p[k].to_bits()));
        if self.arrays.is_empty() || *epoch == Some(self.versions.epoch()) {
            if let Some(hit) = entries.get(key) {
                return Ok(hit.clone());
            }
        }
        // Hold the versions stable through forcing_set on a miss. An
        // unrelated array update can leave the watched versions unchanged.
        let snapshot = (!self.arrays.is_empty()).then(|| self.versions.lock());
        if let Some(versions) = &snapshot {
            let current = self.versions.epoch();
            if *epoch != Some(current) {
                *epoch = Some(current);
                for (v, name) in key.iter_mut().zip(&self.arrays) {
                    *v = versions.get(name).map_or(0, |v| v.0);
                }
                if let Some(hit) = entries.get(key) {
                    return Ok(hit.clone());
                }
            }
        }
        if crate::lanes::node_stopped() == Some(true) {
            return Err(crate::lanes::STOPPED.to_string());
        }
        let fs = self.array_inputs.forcing_set(&self.prog, &self.empty, p)?;
        drop(snapshot);
        let pv = |i: usize| match self.p_index[i] {
            ParamSource::P(k) => p[k],
            ParamSource::Fixed(x) => x,
        };
        let values: KeptBuffers = crate::profile::cached_document("kept", || {
            eval_state(&self.prog, &self.u, pv, self.t, &fs, &[], |du| {
                self.blocks
                    .iter()
                    .enumerate()
                    .map(|(k, &(off, len))| {
                        (self.buffers).shared(k, Arc::from(&du[off..off + len]))
                    })
                    .collect()
            })
        })?;
        self.evaluations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let generation = self
            .generation
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        if entries.len() >= 4 * columns_open() {
            entries.pop_lru();
        }
        entries.put(key.clone(), (generation, values.clone()));
        Ok((generation, values))
    }

    /// `base` with the kept observeds' buffers at the parameters `p` (the
    /// plan's order) added.
    fn extend(&self, base: &Forcing, p: &[f64]) -> Result<Arc<Forcing>, String> {
        let (generation, values) = self.values(p)?;
        let mut cache = self.cache.lock().expect("kept forcing");
        let key = (base.id(), generation);
        if let Some(f) = cache.get(&key) {
            return Ok(f.clone());
        }
        let mut bufs = base.bufs().clone();
        for (n, v) in self.names.iter().zip(values) {
            bufs.insert(n.clone(), v);
        }
        let f = Arc::new(Forcing::new(bufs));
        if cache.len() >= 8 * columns_open() {
            cache.pop_lru();
        }
        cache.put(key, f.clone());
        Ok(f)
    }
}

/// The data source a reader of invariant observeds named before D269, whose
/// plans are refused at load.
const OLD_INVARIANT_SOURCE: &str = "\"esm_integrator_invariant\"";

/// An algebraic operator's invariant document (spec/plan.md §6.13, D251,
/// D269): the observeds of its residual and frozen residual documents that
/// read none of its unknowns and no parameter its solves' recovery scales,
/// which hold one value over an invocation of a `solve` node. A solve
/// evaluates the document once at its start ([`enter_invariants`]), at the
/// cells of the scope it runs in (a group of a grouped subcycle) when every
/// reader has a cell program over the scope's sets and over the whole
/// domain otherwise, and the readers take each observed's values as their
/// state of its name at every evaluation, as handed-on values (§6.14).
pub(crate) struct Invariant {
    names: Vec<String>,
    eval: PlannedFrozen,
    /// Each observed's number of elements.
    lens: Vec<usize>,
    /// The readers' programs, and per cell sets whether all have a cell
    /// program over them.
    readers: Mutex<Vec<Arc<Program>>>,
    by_sets: Mutex<Vec<(Vec<String>, bool)>>,
    evaluations: std::sync::atomic::AtomicUsize,
}

impl std::fmt::Debug for Invariant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Invariant")
            .field("names", &self.names)
            .finish()
    }
}

impl Invariant {
    fn new(eval: PlannedFrozen, names: Vec<String>) -> Invariant {
        Invariant {
            names,
            lens: eval.fdofs.iter().map(Vec::len).collect(),
            eval,
            readers: Mutex::new(Vec::new()),
            by_sets: Mutex::new(Vec::new()),
            evaluations: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Its identity among the invocations' values.
    fn id(self: &Arc<Self>) -> usize {
        Arc::as_ptr(self) as usize
    }

    /// The position of `name` among its observeds.
    fn position(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// How many solve invocations have evaluated the document.
    fn evaluations(&self) -> usize {
        self.evaluations.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether every reader has a cell program over `sets`.
    fn readers_at_cells(&self, sets: &[String]) -> bool {
        let mut by = self.by_sets.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, b)) = by.iter().find(|(s, _)| s[..] == sets[..]) {
            return *b;
        }
        let progs = self.readers.lock().unwrap_or_else(|e| e.into_inner());
        let b = progs.iter().all(|p| p.cell_program(sets, 1).is_ok());
        by.push((sets.to_vec(), b));
        b
    }

    /// The observeds' values at the model state read through `x`, the
    /// parameters `p` and the time `t`, into `vals`: inside a [`CellScope`]
    /// whose sets every reader has a cell program over, only at the scope's
    /// cells (and `true`), as the readers there read them; otherwise over
    /// the whole domain, which at the scope's cells is the same bits
    /// (spec/methods.md §18.5).
    fn values_into(
        &self,
        x: &dyn Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        vals: &mut crate::handed::Buffers,
    ) -> Result<bool, String> {
        let whole = cell_scope_sets().is_some_and(|sets| !self.readers_at_cells(&sets));
        let _scope = whole.then(whole_domain);
        self.eval.handed_values_into(x, p, t, vals)
    }
}

/// How many times the invariant documents of the operators `ops` have
/// been evaluated (spec/plan.md §6.13), for tests.
#[doc(hidden)]
pub fn invariant_evaluations<T: Scalar>(ops: &[Arc<dyn crate::operator::Operator<T>>]) -> usize {
    ops.iter()
        .filter_map(|op| {
            op.as_any()
                .and_then(|a| a.downcast_ref::<PlannedOperator>())
                .and_then(|o| o.invariant.as_ref())
        })
        .map(|i| i.evaluations())
        .sum()
}

/// One solve invocation's invariant values (D251): at the solve's state in
/// its scalar type, as the operator's residual document reads it, and in
/// `f64`, as the frozen documents read it (the same evaluation when the
/// type is `f64`).
struct InvariantEntry {
    id: usize,
    values: Arc<crate::handed::Values>,
    /// A separate evaluation only when the solve uses a different scalar type.
    values_f64: Option<Arc<crate::handed::Values>>,
    /// Whether this scope's guard made it (and may keep its buffers).
    own: bool,
}

/// The invariant values of the solve invocations the calling thread is
/// making (D251). A solve enters one at its start, and the threads it
/// evaluates on enter the same.
#[derive(Clone, Default)]
pub(crate) struct InvariantScope(Arc<Vec<Arc<InvariantEntry>>>);

thread_local! {
    static INVARIANTS: RefCell<Option<InvariantScope>> = const { RefCell::new(None) };
    // Those of the next solve on the thread, evaluated for several lanes.
    static INVARIANTS_OFFERED: RefCell<Option<InvariantScope>> = const { RefCell::new(None) };
    // The buffers of invocations that have ended, by document and state
    // type, for the next invocation on the thread.
    static INVARIANT_SPARE: RefCell<HashMap<(usize, bool), crate::handed::Buffers>> =
        RefCell::new(HashMap::new());
}

/// Restores the thread's previous [`InvariantScope`] when dropped, and
/// keeps the buffers of the invocations it entered when nothing else holds
/// them.
pub(crate) struct InvariantGuard(Option<InvariantScope>);

impl Drop for InvariantGuard {
    fn drop(&mut self) {
        let ended = INVARIANTS.with(|c| c.replace(self.0.take()));
        let Some(InvariantScope(entries)) = ended else {
            return;
        };
        let Ok(entries) = Arc::try_unwrap(entries) else {
            return;
        };
        for e in entries {
            let Ok(e) = Arc::try_unwrap(e) else {
                continue;
            };
            if !e.own {
                continue;
            }
            let buffers = [(e.values, false)]
                .into_iter()
                .chain(e.values_f64.map(|v| (v, true)));
            for (v, f) in buffers {
                if let Ok(v) = Arc::try_unwrap(v) {
                    INVARIANT_SPARE.with(|s| s.borrow_mut().insert((e.id, f), v.vals));
                }
            }
        }
    }
}

impl InvariantScope {
    /// The calling thread's scope.
    pub(crate) fn current() -> Option<InvariantScope> {
        INVARIANTS.with(|c| c.borrow().clone())
    }

    /// Makes these the values that the thread's next solve takes in place of
    /// its evaluation ([`enter_invariants`]); `None` takes back what no solve
    /// took.
    pub(crate) fn offer(scope: Option<InvariantScope>) {
        INVARIANTS_OFFERED.with(|c| *c.borrow_mut() = scope);
    }

    /// The values of the invariant document `id`, at the solve's state in
    /// its scalar type or (`f64_state`) in `f64`.
    pub(crate) fn values(&self, id: usize, f64_state: bool) -> Option<&Arc<crate::handed::Values>> {
        let e = self.0.iter().find(|e| e.id == id)?;
        Some(match &e.values_f64 {
            Some(v) if f64_state => v,
            _ => &e.values,
        })
    }

    /// Makes this the calling thread's scope until the guard is dropped.
    pub(crate) fn enter(&self) -> InvariantGuard {
        InvariantGuard(INVARIANTS.with(|c| c.replace(Some(self.clone()))))
    }
}

/// The values of the invariant document `id` in the invocation the calling
/// thread is in: at the solve's state in its scalar type, or in `f64`.
pub(crate) fn invariant_values(id: usize, f64_state: bool) -> Option<Arc<crate::handed::Values>> {
    INVARIANTS.with(|c| {
        let c = c.borrow();
        c.as_ref()?.values(id, f64_state).cloned()
    })
}

/// The invariant documents of the operators `ops` of a solve.
pub(crate) fn invariant_docs<T: Scalar>(
    ops: &[Arc<dyn crate::operator::Operator<T>>],
) -> impl Iterator<Item = &PlannedFrozen> {
    ops.iter().filter_map(|op| {
        let op: &PlannedOperator = op.as_any()?.downcast_ref()?;
        op.invariant.as_ref().map(|i| &i.eval)
    })
}

/// Evaluates the invariant documents of the operators `ops` of a solve at
/// its state `x` (spec/plan.md §6.13, D251), and makes their values the
/// calling thread's until the guard is dropped; `None` when no operator
/// has one. Every evaluation of the operators' readers during the
/// invocation is at a state that differs from `x` only in the solve's
/// unknowns, which the invariant observeds do not read, and at parameters
/// that differ from `p` only in those a `scale_param` action scales, which
/// they do not read either.
pub(crate) fn enter_invariants<T: Scalar>(
    ops: &[Arc<dyn crate::operator::Operator<T>>],
    x: &dyn Fn(usize) -> f64,
    p: &[f64],
    t: f64,
) -> Result<Option<InvariantGuard>, String> {
    let invs: Vec<&Arc<Invariant>> = ops
        .iter()
        .filter_map(|op| {
            op.as_any()
                .and_then(|a| a.downcast_ref::<PlannedOperator>())
                .and_then(|o| o.invariant.as_ref())
        })
        .collect();
    if invs.is_empty() {
        return Ok(None);
    }
    if let Some(evaluated) = INVARIANTS_OFFERED.with(|c| c.borrow_mut().take()) {
        return Ok(Some(evaluated.enter()));
    }
    let guard = enter_invariant_docs::<T>(&invs, x, p, t)?;
    for inv in invs {
        inv.evaluations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(guard)
}

/// [`enter_invariants`] of the invariant documents `invs`.
fn enter_invariant_docs<T: Scalar>(
    invs: &[&Arc<Invariant>],
    x: &dyn Fn(usize) -> f64,
    p: &[f64],
    t: f64,
) -> Result<Option<InvariantGuard>, String> {
    let mut entries: Vec<Arc<InvariantEntry>> = InvariantScope::current()
        .map(|s| {
            s.0.iter()
                .map(|e| {
                    Arc::new(InvariantEntry {
                        id: e.id,
                        values: Arc::clone(&e.values),
                        values_f64: e.values_f64.clone(),
                        own: false,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let mut any = false;
    let spare = |id: usize, f: bool| {
        INVARIANT_SPARE.with(|s| s.borrow_mut().remove(&(id, f)).unwrap_or_default())
    };
    for &inv in invs {
        let id = inv.id();
        let mut vals = spare(id, false);
        let at_cells = inv.values_into(&|j| T::from_f64(x(j)).to_f64(), p, t, &mut vals)?;
        let values = Arc::new(crate::handed::Values { vals, at_cells });
        let values_f64 = if T::NAME == "f64" {
            None
        } else {
            let mut vals = spare(id, true);
            let at_cells = inv.values_into(x, p, t, &mut vals)?;
            Some(Arc::new(crate::handed::Values { vals, at_cells }))
        };
        entries.retain(|e| e.id != id);
        entries.push(Arc::new(InvariantEntry {
            id,
            values,
            values_f64,
            own: true,
        }));
        any = true;
    }
    Ok(any.then(|| InvariantScope(Arc::new(entries)).enter()))
}

/// A scoped leaf's array parameters are fixed across all its units and stages.
#[derive(Clone, Default)]
pub(crate) struct ScopedArrayInputs(Arc<Mutex<HashMap<u64, ForcingSet>>>);

thread_local! {
    static SCOPED_ARRAY_INPUTS: RefCell<Option<ScopedArrayInputs>> = const { RefCell::new(None) };
}

pub(crate) struct ArrayInputGuard(Option<ScopedArrayInputs>);

impl ScopedArrayInputs {
    pub(crate) fn enter(&self) -> ArrayInputGuard {
        ArrayInputGuard(SCOPED_ARRAY_INPUTS.with(|scope| scope.replace(Some(self.clone()))))
    }
}

impl ArrayInputGuard {
    /// Leaves the scope of a leaf's array inputs until it is dropped.
    fn suspend() -> ArrayInputGuard {
        ArrayInputGuard(SCOPED_ARRAY_INPUTS.with(|scope| scope.replace(None)))
    }
}

/// The lifted values that follow the state of a lift's host (spec/plan.md
/// §7.8), array parameters of the host's documents: a document that reads one
/// has it evaluated anew at each of its evaluations, at the same state.
pub(crate) struct Following {
    names: BTreeSet<String>,
    /// The documents that read some, by their names in the profile. A document
    /// declares parameters it does not read, too.
    documents: BTreeSet<String>,
    source: std::sync::OnceLock<Source>,
}

/// What evaluates the values, and where the host's vector holds its states:
/// each one's first element and their number.
struct Source {
    // The host owns the cells. Their input evaluators retain this timeline.
    values: std::sync::Weak<dyn AtState>,
    states: Vec<(String, usize, usize)>,
}

/// Values over the whole field, by name.
pub(crate) type Fields = HashMap<String, Arc<[f64]>>;

/// What evaluates the lifted values.
pub(crate) trait AtState: Send + Sync {
    /// Those the host's document `label` reads, at the host's state `u`, its
    /// parameters `p` and the time `t`.
    fn values(&self, label: &str, u: &[f64], p: &[f64], t: f64) -> Result<Fields, String>;
}

impl std::fmt::Debug for Following {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Following").field(&self.names).finish()
    }
}

impl Following {
    pub(crate) fn new(names: BTreeSet<String>, documents: BTreeSet<String>) -> Arc<Self> {
        Arc::new(Following {
            names,
            documents,
            source: std::sync::OnceLock::new(),
        })
    }

    pub(crate) fn set_source(
        &self,
        values: Arc<dyn AtState>,
        states: &BTreeMap<String, (usize, Vec<usize>)>,
    ) {
        let states = states.iter();
        let states = states.map(|(x, (at, own))| (x.clone(), *at, own.iter().product()));
        let states = states.collect();
        let values = Arc::downgrade(&values);
        let _ = self.source.set(Source { values, states });
    }

    /// The forcing slots of `prog` that take one of the values, for a document
    /// whose state has the layout `dofs`.
    fn slots(self: &Arc<Self>, prog: &RhsProgram, dofs: &Dofs) -> Option<FollowingSlots> {
        let slots = prog.forcing_slots().iter().enumerate();
        let mine: Vec<(usize, String)> = slots
            .filter(|(_, s)| self.names.contains(&s.name))
            .map(|(i, s)| (i, s.name.clone()))
            .collect();
        let starts = dofs.states.iter().map(|(x, (at, _))| (x.clone(), *at));
        (!mine.is_empty()).then(|| FollowingSlots {
            of: Arc::clone(self),
            slots: mine.into(),
            starts: Arc::new(starts.collect()),
        })
    }

    /// The host's vector out of a document's `u`, which holds the states at
    /// `starts` and, as a map's does, may have others beside them.
    fn of_host<'u>(
        states: &[(String, usize, usize)],
        starts: &BTreeMap<String, usize>,
        u: &'u [f64],
    ) -> Result<std::borrow::Cow<'u, [f64]>, String> {
        let n = states.iter().map(|(_, at, len)| at + len).max();
        let n = n.unwrap_or(0);
        let moved = |(x, at, _): &(String, usize, usize)| starts.get(x) != Some(at);
        if u.len() == n && !states.iter().any(moved) {
            return Ok(u.into());
        }
        let mut out = vec![0.0; n];
        for (x, at, len) in states {
            let from = starts.get(x).and_then(|s| u.get(*s..s + len));
            let from = from.ok_or_else(|| format!("its state does not hold {x}"))?;
            out[*at..at + len].copy_from_slice(from);
        }
        Ok(out.into())
    }

    /// `set` with the values of the document `label` in their slots. A slot
    /// without one is of a value the document does not read.
    fn fill(
        &self,
        mut set: ForcingSet,
        FollowingSlots { slots, starts, .. }: &FollowingSlots,
        label: &str,
        (u, p, t): (&[f64], &[f64], f64),
    ) -> Result<ForcingSet, String> {
        let source = self.source.get().ok_or("the cells are not loaded yet")?;
        let u = Self::of_host(&source.states, starts, u)?;
        // The cells' documents are evaluated as between two pieces: neither
        // the array inputs of the leaf that asks nor its cells are theirs.
        let _inputs = ArrayInputGuard::suspend();
        let _cells = CellScope::suspend();
        let cells = source.values.upgrade().ok_or("the cells were dropped")?;
        let values = cells.values(label, &u, p, t)?;
        for (slot, name) in slots.iter() {
            let Some(value) = values.get(name) else {
                continue;
            };
            set = set
                .replace(*slot, Arc::clone(value))
                .map_err(|e| e.to_string())?;
        }
        Ok(set)
    }
}

/// The slots of a document that take lifted values.
#[derive(Clone)]
struct FollowingSlots {
    of: Arc<Following>,
    slots: Arc<[(usize, String)]>,
    /// Where the document's state holds each state's first element.
    starts: Arc<BTreeMap<String, usize>>,
}

impl Drop for ArrayInputGuard {
    fn drop(&mut self) {
        SCOPED_ARRAY_INPUTS.with(|scope| scope.replace(self.0.take()));
    }
}

impl ArrayInputs {
    fn new(
        prog: &RhsProgram,
        params: &[String],
        kept: Option<&Arc<Kept>>,
        versions: crate::forcing::ArrayVersions,
    ) -> Self {
        let slots = prog
            .forcing_slots()
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| {
                if slot.kind != SlotKind::ArrayParameter {
                    return None;
                }
                Some((i, increment_range(params, &slot.name, slot.len())?))
            })
            .collect();
        let kept = kept
            .filter(|k| prog.forcing_slots().iter().any(|s| k.has(&s.name)))
            .cloned();
        Self {
            slots,
            buffers: SharedBuffers::default(),
            cache: Mutex::new(None),
            kept,
            reader: versions.next_reader(),
            versions,
            id: NEXT_INPUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// The program's forcing set from the base forcing `forcing`, with
    /// the array parameters' slots from `p` and the kept observeds at `p`.
    /// Under a parameter scope of `p` the set built first is taken again,
    /// until the base forcing or an array parameter's values change (D260).
    pub(crate) fn forcing_set(
        &self,
        prog: &Program,
        forcing: &Forcing,
        p: &[f64],
    ) -> Result<ForcingSet, String> {
        self.forcing_set_scoped(prog, forcing, p)
    }

    /// The scope of `p`: its own, or that of the vector a step binding's
    /// buffer `p` was copied from, when the entries bound are none that
    /// the document's array parameters or kept observeds read.
    fn scope_of<'c>(&self, c: &'c ParamScopes, p: &[f64]) -> Option<&'c LiveParams> {
        if let Some(live) = live_params(c, p) {
            return Some(live);
        }
        let at = (p.as_ptr() as usize, p.len());
        let bound = c.bound.get(&at)?;
        let changed = bound.restore.iter().any(|&(i, _)| {
            self.slots.iter().any(|(_, r)| r.contains(&i))
                || self.kept.as_ref().is_some_and(|k| {
                    k.watch_runs
                        .iter()
                        .any(|&(start, len)| (start..start + len).contains(&i))
                })
        });
        if changed {
            return None;
        }
        c.by_id.get(&bound.source).map(|&i| &c.live[i])
    }

    /// The forcing set: under a parameter scope of `p` the set built first
    /// is taken again (D260), on any thread the scope is entered on.
    fn forcing_set_scoped(
        &self,
        prog: &Program,
        forcing: &Forcing,
        p: &[f64],
    ) -> Result<ForcingSet, String> {
        if prog.program().forcing_slots().is_empty() {
            return prog.forcing_set(forcing);
        }
        // A scoped leaf's set is its scope's (in `build`).
        if !self.slots.is_empty() && SCOPED_ARRAY_INPUTS.with(|scope| scope.borrow().is_some()) {
            let shared = PARAMS.with(|c| {
                self.scope_of(&c.borrow(), p)
                    .and_then(|live| live.shared.clone())
            });
            return self.build(prog, forcing, p, shared.as_deref());
        }
        let arrays = self.versions.epoch();
        let key = |params| (self.id, params, forcing.id(), arrays);
        let found = PARAMS.with(|c| {
            let c = c.borrow();
            let live = self.scope_of(&c, p)?;
            let hit = c
                .sets
                .get(self.reader)
                .and_then(Option::as_ref)
                .and_then(|kept| kept.peek(&key(live.id)).cloned());
            Some(match hit {
                Some(set) => Err(set),
                None => Ok((live.id, live.shared.clone())),
            })
        });
        let (params, shared) = match found {
            Some(Err(set)) => return Ok(set),
            Some(Ok(k)) => k,
            None => return self.build(prog, forcing, p, None),
        };
        let set = match shared.as_deref().filter(|_| !self.slots.is_empty()) {
            Some(shared) => match shared.set(self.id, forcing.id(), arrays) {
                Some(set) => set,
                None => {
                    let base = self.base(prog, forcing, p)?;
                    shared.get_or_fill(self.id, forcing.id(), arrays, || {
                        self.cached_fill(base, p, Some(shared))
                    })?
                }
            },
            None => self.build(prog, forcing, p, None)?,
        };
        PARAMS.with(|c| {
            let mut c = c.borrow_mut();
            if c.live.is_empty() {
                return;
            }
            if c.sets.len() <= self.reader {
                c.sets.resize_with(self.reader + 1, || None);
            }
            let sets = SCOPED_SETS * c.live.len().max(1);
            let kept = c.sets[self.reader].get_or_insert_with(LruCache::unbounded);
            if kept.len() >= sets {
                kept.pop_lru();
            }
            kept.put(key(params), set.clone());
        });
        Ok(set)
    }

    fn base(&self, prog: &Program, forcing: &Forcing, p: &[f64]) -> Result<ForcingSet, String> {
        match &self.kept {
            Some(k) => prog.forcing_set(&*k.extend(forcing, p)?),
            None => prog.forcing_set(forcing),
        }
    }

    fn build(
        &self,
        prog: &Program,
        forcing: &Forcing,
        p: &[f64],
        shared: Option<&ScopeShared>,
    ) -> Result<ForcingSet, String> {
        let base = self.base(prog, forcing, p)?;
        if self.slots.is_empty() {
            return Ok(base);
        }
        if let Some(scope) = SCOPED_ARRAY_INPUTS.with(|scope| scope.borrow().clone()) {
            let mut sets = scope.0.lock().expect("scoped array inputs");
            let epoch = base.epoch();
            if let Some(fs) = sets.get(&epoch) {
                return Ok(fs.clone());
            }
            crate::profile::domain_copy(
                "array parameters compared or copied",
                self.slots.iter().map(|(_, r)| r.len()).sum(),
            );
            let fields = shared.map(|s| self.fields(s, p));
            let fs = self.fill(base, p, fields.as_deref())?;
            sets.insert(epoch, fs.clone());
            return Ok(fs);
        }
        self.cached_fill(base, p, shared)
    }

    /// Reuse the last epoch across scopes when the base and fields agree.
    fn cached_fill(
        &self,
        base: ForcingSet,
        p: &[f64],
        shared: Option<&ScopeShared>,
    ) -> Result<ForcingSet, String> {
        crate::profile::domain_copy(
            "array parameters compared or copied",
            self.slots.iter().map(|(_, r)| r.len()).sum(),
        );
        let mut cache = self.cache.lock().expect("array inputs");
        if let Some(kept) = &*cache {
            if kept.base_epoch == base.epoch()
                && self.slots.iter().enumerate().all(|(i, (slot, r))| {
                    let values = match &kept.fields {
                        Some(fields) => &fields[i],
                        None => kept.set.buffer(*slot),
                    };
                    field_work::count(&field_work::FIELD_COMPARISONS);
                    values
                        .iter()
                        .zip(&p[r.clone()])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                })
            {
                return Ok(kept.set.clone());
            }
        }
        let epoch = base.epoch();
        let fields = shared.map(|s| self.fields(s, p));
        let set = self.fill(base, p, fields.as_deref())?;
        *cache = Some(CachedArraySet {
            base_epoch: epoch,
            set: set.clone(),
            fields,
        });
        Ok(set)
    }

    fn fields(&self, shared: &ScopeShared, p: &[f64]) -> Vec<Arc<[f64]>> {
        self.slots
            .iter()
            .map(|(_, r)| shared.held.field(p, r))
            .collect()
    }

    fn fill(
        &self,
        mut fs: ForcingSet,
        p: &[f64],
        fields: Option<&[Arc<[f64]>]>,
    ) -> Result<ForcingSet, String> {
        for (i, (slot, r)) in self.slots.iter().enumerate() {
            let values = match fields {
                Some(fields) => Arc::clone(&fields[i]),
                None => {
                    field_work::count(&field_work::FIELD_COPIES);
                    Arc::from(&p[r.clone()])
                }
            };
            let values = self.buffers.shared(i, values);
            fs = fs.replace(*slot, values).map_err(|e| e.to_string())?;
        }
        Ok(fs)
    }
}

#[path = "planned_columns.rs"]
mod columns;
#[path = "planned_wide.rs"]
pub(crate) mod wide;

/// A derived document's right-hand side (§8.1) and, for each of its
/// parameters, where its value comes from.
pub(crate) struct Document {
    pub(crate) prog: Arc<Program>,
    /// Where the direct driver takes the elements of its inputs from.
    sources: std::sync::OnceLock<wide::Sources>,
    pub(crate) p_index: Vec<ParamSource>,
    pub(crate) array_inputs: Arc<ArrayInputs>,
    /// The forcing epochs of the run (§8.4).
    pub(crate) timeline: Arc<ForcingTimeline>,
    /// A shifted document (spec/methods.md §16.2): per site, the program
    /// offset of its shift state, where its values start in `p` and its
    /// cells; empty for a plan document.
    shifts: Vec<(usize, usize, usize)>,
    /// A shifted document: its blocks `(own offset, the plan document's
    /// offset, length)` and the plan document's output length, so that its
    /// output is handed on in the plan document's layout.
    remap: Option<Remap>,
    /// A held operator's document (spec/plan.md §5.4.1, D165): the held
    /// values and, per held observed in order, the program offset of its
    /// state in this document.
    held: Option<(Arc<HeldState>, HeldBinding)>,
    /// The held values that an operator evaluated for several states has once
    /// for all of them (spec/plan.md §7.8), as those of `held`.
    held_once: Option<(Arc<HeldState>, Vec<usize>)>,
    /// A reader of handed-on values (spec/plan.md §6.14, D262): its handed
    /// states, set from the open spans' values at every evaluation.
    handed: crate::handed::Binding,
    /// The lifted values it reads that follow the state (§7.8).
    following: Option<FollowingSlots>,
    /// Its evaluations at cells, by cell sets, built on first use inside a
    /// [`CellScope`] (D196), or why it has none.
    at_cells: ScopePrograms,
    /// Its lane programs over cell sets for the relaxation's evaluations in
    /// node rounds (D252), by sets, shared by every group's solve: built on
    /// first use, once.
    relax_lanes: Mutex<Vec<(Vec<String>, LaneSlot)>>,
    /// Its relaxation cell programs (D190), by cell sets, built on first
    /// use and shared by every solve that evaluates it there: the groups of
    /// a grouped subcycle each keep their own cells and offsets (D245).
    relax_cells: RelaxPrograms,
    /// Bitmap of the places of its program's output that its reader takes
    /// ([`Document::handing_back`]); `None` for any.
    results: Option<Vec<u64>>,
    /// The document's name in the run profile (spec/profile.md §3.5): its
    /// plan file's name without `.esm`.
    pub(crate) label: String,
}

/// A document's lane programs over some cell sets, built on first use;
/// `None` inside when it has none.
type LaneSlot = Arc<std::sync::OnceLock<Option<Arc<crate::lanes::CellLanes>>>>;

/// A document's name in the run profile (spec/profile.md §3.5): its plan
/// file's name without the `.esm` extension.
pub(crate) fn profile_name(path: &str) -> String {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    file.strip_suffix(".esm").unwrap_or(file).to_string()
}

/// A [`CellScope`]'s sets and its cells' 1-based indices on them (`[D, n]`,
/// column-major).
type Scope = (Arc<[String]>, Arc<[i32]>);

/// A resolved cell program and the cells it will evaluate.
type ResolvedScope = (Arc<ScopeCells>, Arc<[i32]>);

/// A document's evaluations at cells, by cell sets; for sets it has no cell
/// program over, why.
type ScopePrograms = Mutex<Vec<(Arc<[String]>, Result<Arc<ScopeCells>, Arc<str>>)>>;
type CellsTogether = (CellProgram, Mutex<Vec<CellScratch>>);
type RelaxPrograms = Mutex<Vec<(Vec<String>, Option<Arc<DocCells>>)>>;

/// A document's evaluation at the cells of some sets (EarthSciAST's
/// `cell_program`), with the buffers of its callers.
pub(crate) struct ScopeCells {
    cp: CellProgram,
    pool: Mutex<Vec<CellScratch>>,
    /// The cell program of a call at more than one cell, which evaluates
    /// [`SCOPE_CELLS_TOGETHER`] of them together, with its callers' buffers:
    /// built at the first such call. The values are the same bits.
    several: std::sync::OnceLock<Option<CellsTogether>>,
    /// The sets the cell program is over.
    sets: Arc<[String]>,
    /// Per cell, the runs of the operator's written fields that lie on it
    /// ([`Program::cell_runs`]); `None` when the layout does not allow it.
    writes: Mutex<HashMap<Vec<i32>, Option<WriteRuns>>>,
    /// The document's lane programs over the sets, for a group run as a
    /// lane of a batch (D231); `None` inside when it has none.
    lanes: std::sync::OnceLock<Option<Arc<crate::lanes::CellLanes>>>,
    /// Where the groups' columns take their inputs, for the direct driver.
    wide: Mutex<wide::WideInputs>,
}

impl ScopeCells {
    fn new(cp: CellProgram, sets: Arc<[String]>) -> Arc<Self> {
        Arc::new(ScopeCells {
            cp,
            pool: Mutex::new(Vec::new()),
            several: std::sync::OnceLock::new(),
            sets,
            writes: Mutex::new(HashMap::new()),
            lanes: std::sync::OnceLock::new(),
            wide: Mutex::default(),
        })
    }
}

/// An evaluation of a document alone, which gives its result to its argument.
type Alone<'a> = dyn Fn(&mut dyn FnMut(&[f64])) -> Result<(), String> + 'a;

/// Runs `(canonical start, program offset, length)` of written fields.
type WriteRuns = Arc<[(usize, usize, usize)]>;

/// How many cells one batch of an evaluation inside a [`CellScope`] of one
/// cell holds, a group's of a grouped subcycle.
const SCOPE_CELL_CAPACITY: usize = 1;

/// How many cells one batch holds inside a [`CellScope`] of several, such as
/// the blocks a solve has yet to converge (spec/methods.md §15.2). EarthSciAST's
/// `smaller_batches` runs each batch at the smallest capacity that fits
/// among 32, 8, 2 and 1. Of 1, 16, 32 and 64 it
/// takes the least work on the chemistry column, whose solves have two or
/// about fifty blocks left.
const SCOPE_CELLS_TOGETHER: usize = 32;

thread_local! {
    /// The cells of the innermost [`CellScope`] on this thread: the sets and
    /// the cells' 1-based indices on them (`[D, n]`, column-major).
    static CELL_SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
    // A whole-domain override changes CELL_SCOPE but stays in the group.
    static GROUP_SETS: RefCell<Option<Arc<[String]>>> = const { RefCell::new(None) };
}

pub(crate) struct GroupScope {
    _cells: CellScope,
    prev: Option<Arc<[String]>>,
}

impl GroupScope {
    pub(crate) fn enter(sets: Arc<[String]>, cells: Arc<[i32]>) -> Self {
        Self {
            prev: GROUP_SETS.with(|g| g.replace(Some(sets.clone()))),
            _cells: CellScope::enter(sets, cells),
        }
    }
}

impl Drop for GroupScope {
    fn drop(&mut self) {
        GROUP_SETS.with(|g| g.replace(self.prev.take()));
    }
}

/// While alive, the plan documents this thread evaluates are evaluated
/// only at the listed cells of the sets (spec/methods.md §18.5, D196),
/// each value there the whole-domain one bit for bit; elsewhere their
/// results are unspecified. A document with no cell program over the sets
/// (a rule reading another cell along a set, a state without a set) is
/// evaluated over the whole domain as it is outside a scope. A subcycle
/// with `group` enters one per group, so the callers read only the group's
/// elements.
pub struct CellScope {
    prev: Option<Scope>,
}

impl CellScope {
    /// Enters the scope of the cells `cells` (`[D, n]`, 1-based,
    /// column-major) of the sets `sets`; an empty `sets` leaves the
    /// documents evaluated over the whole domain.
    pub fn enter(sets: Arc<[String]>, cells: Arc<[i32]>) -> CellScope {
        let next = (!sets.is_empty()).then_some((sets, cells));
        CellScope {
            prev: CELL_SCOPE.with(|c| std::mem::replace(&mut *c.borrow_mut(), next)),
        }
    }

    /// Leaves the scope until it is dropped.
    fn suspend() -> CellScope {
        CellScope {
            prev: CELL_SCOPE.with(|c| c.borrow_mut().take()),
        }
    }
}

impl Drop for CellScope {
    fn drop(&mut self) {
        let prev = self.prev.take();
        CELL_SCOPE.with(|c| *c.borrow_mut() = prev);
    }
}

/// Whether the calling thread is in a [`CellScope`] of some cells.
pub(crate) fn in_cell_scope() -> bool {
    CELL_SCOPE.with(|c| c.borrow().is_some())
}

/// Whether the current scope is of the cells `cells`.
pub(crate) fn scope_is(cells: &[i32]) -> bool {
    CELL_SCOPE.with(|c| c.borrow().as_ref().is_some_and(|(_, at)| at[..] == *cells))
}

/// The current scope's sets, if any.
pub(crate) fn cell_scope_sets() -> Option<Arc<[String]>> {
    CELL_SCOPE.with(|c| c.borrow().as_ref().map(|(s, _)| s.clone()))
}

/// The current scope's sets and cells, if any.
fn cell_scope() -> Option<Scope> {
    CELL_SCOPE.with(|c| c.borrow().clone())
}

/// Until it is dropped, the calling thread's evaluations are over the whole
/// domain, for a reader in a cell scope that reads beyond its cells.
pub(crate) fn whole_domain() -> CellScope {
    CellScope::enter(Arc::from([]), Arc::from([]))
}

static UNSPECIFIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What [`set_unspecified`] asks for.
pub(crate) fn unspecified() -> Option<f64> {
    let left = UNSPECIFIED.load(std::sync::atomic::Ordering::Relaxed);
    (left != 0).then(|| f64::from_bits(left))
}

/// For tests: what an evaluation at cells leaves at the elements of its
/// result it does not specify, and a group's held sample at those it does
/// not define, from now on (0.0: whatever was there).
#[doc(hidden)]
pub fn set_unspecified(value: f64) {
    UNSPECIFIED.store(value.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// Cell programs built for a document before it is, by the sets they are
/// over.
type BuiltCells = Vec<(Vec<String>, CellProgram)>;

/// `prog`'s cell programs over those of `cell_sets` it has one over, built
/// as a [`Document`] inside a cell scope of the sets builds them.
fn cell_programs(prog: &RhsProgram, cell_sets: &[Vec<String>]) -> BuiltCells {
    let dofs = Dofs::from_shapes([]);
    let Ok(p) = Program::from_program(prog.clone(), &dofs) else {
        return Vec::new();
    };
    cell_sets
        .iter()
        .filter_map(|sets| {
            let cp = p.cell_program(sets, SCOPE_CELL_CAPACITY).ok()?;
            Some((sets.clone(), cp))
        })
        .collect()
}

/// Recognize the planner's shaped, zero-rate held placeholders. Leave any
/// other valid document on the regular held-state path.
fn promote_held_arrays(doc: &mut Value, held: &[String]) -> bool {
    fn component_keys(path: &str) -> impl Iterator<Item = &str> {
        let mut components = path.split('.');
        [
            "models",
            components.next().expect("split always yields a model"),
        ]
        .into_iter()
        .chain(components.flat_map(|name| ["subsystems", name]))
    }

    let sizes = index_set_sizes(doc);
    let mut places = Vec::with_capacity(held.len());
    for name in held {
        let Some((path, field)) = name.rsplit_once('.') else {
            return false;
        };
        let Some(m) = component_keys(path).try_fold(&*doc, |value, key| value.get(key)) else {
            return false;
        };
        let var = &m["variables"][field];
        let Some(shape) = var["shape"].as_array().filter(|s| !s.is_empty()) else {
            return false;
        };
        let Some(region) = shape
            .iter()
            .map(|axis| Some(json!([1, sizes.get(axis.as_str()?)?])))
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let zero = json!({"op": "makearray", "args": [], "regions": [region], "values": [0.0]});
        let derivative = json!({"op":"D", "args":[name], "wrt":"t"});
        let Some(equations) = m["equations"].as_array() else {
            return false;
        };
        let Some(i) = equations
            .iter()
            .position(|e| e["lhs"] == derivative && e["rhs"] == zero)
        else {
            return false;
        };
        if var["type"] != "unknown" || var["default"].as_f64() != Some(0.0) {
            return false;
        }
        if places.contains(&(path, field, i)) {
            return false;
        }
        places.push((path, field, i));
    }
    // Remove equations from the end of each component so their indices hold.
    places.sort_unstable_by_key(|&(_, _, i)| std::cmp::Reverse(i));
    for (path, field, i) in places {
        let m = component_keys(path)
            .try_fold(&mut *doc, |value, key| value.get_mut(key))
            .expect("validated component path");
        m["variables"][field]["type"] = json!("parameter");
        m["equations"].as_array_mut().unwrap().remove(i);
    }
    !held.is_empty()
}

enum HeldBinding {
    State(Vec<usize>),
    Array(Vec<usize>),
}

/// A held operator's held inputs (spec/plan.md §5.4.1, §6.9, D165): its
/// held-values document and its initial values. Step values are carried by
/// the bound leaf invocation, so concurrent runs can share this document.
pub(crate) struct HeldState {
    names: Vec<String>,
    values: Document,
    /// Each held observed's block in the held-values document's program.
    slots: Vec<(usize, usize)>,
    initial: Vec<Vec<f64>>,
    /// What it lends its groups' samples.
    pool: Arc<crate::forcing::HeldPool>,
    /// A `split_explicit` fast operator's lagged observeds (D177).
    lag: Option<LagState>,
    /// The held inputs of a split scalar operator, by sampling policy.
    averaged: Option<HeldSample>,
    step_start: Option<HeldSample>,
}

/// One scalar sampling policy. New mixed-policy plans give each group its own
/// document. Single-policy and older plans read from the combined document.
struct HeldSample {
    names: Vec<String>,
    doc: Option<Document>,
    /// The position in the combined held values and the sample's output block.
    entries: Vec<(usize, (usize, usize))>,
}

impl HeldSample {
    fn new(held: &HeldState, names: Vec<String>, doc: Option<Document>) -> Result<Self, String> {
        let entries = names
            .iter()
            .enumerate()
            .map(|(k, o)| {
                let i =
                    held.names.iter().position(|v| v == o).ok_or_else(|| {
                        format!("sampled observed {o} is not among its held inputs")
                    })?;
                let slot = if let Some(doc) = &doc {
                    let x = earthsci_integrator_planner::algebraic::frozen_state(k + 1);
                    doc.prog
                        .block_range(&x)
                        .filter(|&(_, len)| len == held.slots[i].1)
                        .ok_or_else(|| {
                            format!("sampled observed {o} has no compatible {x} block")
                        })?
                } else {
                    held.slots[i]
                };
                Ok((i, slot))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            names,
            doc,
            entries,
        })
    }

    fn sample<T: Scalar>(
        &self,
        held: &HeldState,
        u: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.doc
            .as_ref()
            .unwrap_or(&held.values)
            .eval(u, p, t, |du| {
                self.entries
                    .iter()
                    .map(|&(_, (off, len))| du[off..off + len].to_vec())
                    .collect()
            })
    }
}

/// The lagged observeds of a held operator (D177): its lagged-values
/// document, which computes them with the operator's other held observeds
/// as states, set to their held values.
struct LagState {
    doc: Document,
    /// Each lagged or carried observed's index among the held names, its
    /// block in the lagged-values document's program, and whether it is
    /// carried (`carry`) rather than lagged (`lag`).
    lagged: Vec<(usize, (usize, usize), bool)>,
    /// Each other held observed's index among the held names and its
    /// program offset in the lagged-values document.
    rest: Vec<(usize, usize)>,
}

impl HeldState {
    fn new<T: Scalar>(
        names: Vec<String>,
        values: Document,
        u: &[T],
        p: &[f64],
        t: f64,
    ) -> Result<HeldState, String> {
        let slots = (1..=names.len())
            .map(|k| {
                let x = earthsci_integrator_planner::algebraic::frozen_state(k);
                values
                    .prog
                    .block_range(&x)
                    .ok_or_else(|| format!("its held-values document has no {x}"))
            })
            .collect::<Result<Vec<(usize, usize)>, _>>()?;
        let taken = slots.iter().flat_map(|&(off, len)| off..off + len);
        let mut state = HeldState {
            names,
            values: values.handing_back(taken),
            slots,
            initial: Vec::new(),
            pool: Arc::default(),
            lag: None,
            averaged: None,
            step_start: None,
        };
        state.initial = match state.values.waits() {
            // Read by nothing: a document that would is not evaluated then.
            true => state.slots.iter().map(|s| vec![f64::NAN; s.1]).collect(),
            false => state
                .sample(u, p, t)
                .map_err(|e| format!("at the initial state: {e}"))?,
        };
        Ok(state)
    }

    /// Adds the lagged-values document `doc` of the held observeds
    /// `lagged` then `carried` (D177).
    fn with_lag(
        mut self,
        lagged: &[String],
        carried: &[String],
        doc: Document,
    ) -> Result<HeldState, String> {
        let mut lag = Vec::new();
        let mut rest = Vec::new();
        let all: Vec<&String> = lagged.iter().chain(carried).collect();
        for (i, o) in self.names.iter().enumerate() {
            match all.iter().position(|l| *l == o) {
                Some(k) => {
                    let x = earthsci_integrator_planner::algebraic::frozen_state(k + 1);
                    let slot = doc
                        .prog
                        .block_range(&x)
                        .ok_or_else(|| format!("its lagged-values document has no {x}"))?;
                    lag.push((i, slot, k >= lagged.len()));
                }
                None => {
                    let len = self.slots[i].1;
                    match doc.prog.block_range(o) {
                        Some((off, n)) if n == len => rest.push((i, off)),
                        Some((_, n)) => {
                            return Err(format!(
                                "its lagged-values document's held state {o} has {n} elements, the held value {len}"
                            ));
                        }
                        // A held observed the lagged ones do not read.
                        None => {}
                    }
                }
            }
        }
        if lag.len() != all.len() {
            return Err(format!(
                "it lags or carries {}, which are not all among its held observeds",
                all.iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        self.lag = Some(LagState {
            doc,
            lagged: lag,
            rest,
        });
        Ok(self)
    }

    /// Evaluates the lagged observeds at `(u, p, t)` with the other held
    /// observeds at `held` (D177), in the order of `LagState::lagged`.
    fn sample_lagged<T: Scalar>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        held: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, String> {
        let l = self.lag.as_ref().expect("a lagged held state");
        let extra: Vec<(usize, &[f64])> = l
            .rest
            .iter()
            .map(|&(i, off)| (off, held[i].as_slice()))
            .collect();
        l.doc.eval_extra(u, p, t, &extra, |du| {
            l.lagged
                .iter()
                .map(|&(_, (off, len), _)| du[off..off + len].to_vec())
                .collect()
        })
    }

    /// Evaluates the held observeds at `(u, p, t)`.
    fn sample<T: Scalar>(&self, u: &[T], p: &[f64], t: f64) -> Result<Vec<Vec<f64>>, String> {
        crate::profile::domain_copy("held inputs", self.slots.iter().map(|s| s.1).sum());
        self.values.eval(u, p, t, |du| {
            self.slots
                .iter()
                .map(|&(off, len)| du[off..off + len].to_vec())
                .collect()
        })
    }

    /// The held observeds at `(u, p, t)`: with `group`, at the elements and
    /// the cells it gives; without, over the whole domain, for readers that
    /// are evaluated there. There another cell's undefined value would be
    /// read, and can fault, as one used as a subscript does
    /// (spec/methods.md §18.5, D283).
    fn sample_held<T: Scalar>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        group: Option<&GroupReads>,
    ) -> Result<crate::forcing::HeldSampled, String> {
        let at = group.map(|g| Arc::clone(&g.elements));
        // Count the copies before a whole sample leaves the group.
        if crate::profile::enabled() {
            for (k, &(_, len)) in self.slots.iter().enumerate() {
                if at.as_ref().is_none_or(|a| a[k].is_none()) {
                    crate::profile::domain_copy("held inputs", len);
                }
            }
        }
        let scope = group.and_then(|g| g.scope.clone());
        let _scope = match &scope {
            Some((sc, cells)) => CellScope::enter(Arc::clone(&sc.sets), Arc::clone(cells)),
            None => whole_domain(),
        };
        let mut buf = self.pool.take(self.slots.iter().map(|s| s.1));
        self.values.eval_resolved_scope(u, p, t, scope, |du| {
            for (k, (to, &(off, len))) in buf.vals.iter_mut().zip(&self.slots).enumerate() {
                match at.as_ref().and_then(|at| at[k].as_ref()) {
                    Some(es) => es.iter().for_each(|&e| to[e] = du[off + e]),
                    None => to.copy_from_slice(&du[off..off + len]),
                }
            }
        })?;
        Ok(crate::forcing::HeldSampled { buf, at })
    }

    /// Where each held observed's state is in the program `prog`.
    fn offsets_in(&self, prog: &Program) -> Result<Vec<usize>, String> {
        self.names
            .iter()
            .zip(&self.slots)
            .map(|(o, &(_, len))| match prog.block_range(o) {
                Some((off, n)) if n == len => Ok(off),
                Some((_, n)) => Err(format!(
                    "its held state {o} has {n} elements, the held value {len}"
                )),
                None => Err(format!("it has no held state {o}")),
            })
            .collect()
    }
}

/// `u` as `f64` values when `T` is `f64`.
pub(crate) fn as_f64s<T: Scalar>(u: &[T]) -> Option<&[f64]> {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        // SAFETY: `T` is `f64`.
        Some(unsafe { std::slice::from_raw_parts(u.as_ptr().cast::<f64>(), u.len()) })
    } else {
        None
    }
}

/// [`Program::eval_with_extra`] at the canonical state `u`, copying whole
/// blocks when `u` holds `f64` values.
fn eval_state<T: Scalar, R>(
    prog: &Program,
    u: &[T],
    p: impl Fn(usize) -> f64,
    t: f64,
    fs: &ForcingSet,
    extra: &[(usize, &[f64])],
    g: impl FnOnce(&[f64]) -> R,
) -> Result<R, String> {
    // D252: a lane's run of a node round that has stopped evaluates nothing.
    if crate::lanes::node_stopped() == Some(true) {
        return Err(crate::lanes::STOPPED.to_string());
    }
    match as_f64s(u) {
        Some(u) => prog.eval_slice_with_extra(u, p, t, fs, extra, g),
        None => prog.eval_with_extra(|j| u[j].to_f64(), p, t, fs, extra, g),
    }
}

/// A lane's evaluation at the cells `cells` in its run of a node round
/// (D252): the cells' columns through the lane programs `lanes`, served
/// with the other lanes' requests, or [`crate::lanes::STOPPED`] when they
/// are collected; when a column was served a failure, the cells are
/// evaluated as alone, by the cell program a scratch of `pool` (or
/// `scratch()`) holds, so the run fails as it fails alone.
#[allow(clippy::too_many_arguments)]
fn node_eval_cells<R>(
    prog: &Program,
    pool: &Mutex<Vec<CellScratch>>,
    scratch: impl FnOnce() -> CellScratch,
    lanes: &Arc<crate::lanes::CellLanes>,
    cells: &[i32],
    read: impl Fn(usize) -> f64,
    pv: impl Fn(usize) -> f64,
    t: f64,
    fs: &ForcingSet,
    extra: &[(usize, &[f64])],
    fill_extra: impl FnOnce(&mut CellScratch),
    g: impl FnOnce(&[f64]) -> R,
) -> Result<R, String> {
    const ALONE: &str = "served a failure: evaluated alone";
    let popped = pool.lock().expect("cell pool").pop();
    let mut s = popped.unwrap_or_else(scratch);
    fill_extra(&mut s);
    let mut g = Some(g);
    let mut r = prog.eval_cells_by(
        &mut s,
        &read,
        &pv,
        extra,
        cells,
        |uu, pp, du| match lanes
            .node_eval(uu, pp, t, fs, cells, du)
            .expect("in a node round")
        {
            Ok(true) => Ok(()),
            Ok(false) => Err(ALONE.to_string()),
            Err(e) => Err(e),
        },
        |du| (g.take().expect("called once"))(du),
    );
    if matches!(&r, Err(e) if e == ALONE) {
        let g = g.take().expect("not called");
        r = prog.eval_cells_with_extra(&mut s, &read, &pv, t, fs, extra, cells, g);
    }
    pool.lock().expect("cell pool").push(s);
    r
}

impl Document {
    /// Whether a document reads external forcing that can introduce time stops.
    fn reads_data(&self) -> bool {
        self.prog.program().forcing_slots().iter().any(|slot| {
            slot.kind != SlotKind::ArrayParameter
                && self
                    .array_inputs
                    .kept
                    .as_ref()
                    .is_none_or(|kept| !kept.has(&slot.name))
        })
    }

    fn new(
        prog: RhsProgram,
        dofs: &Dofs,
        params: &[String],
        forcing: &BTreeMap<String, PlanForcing>,
        timeline: Arc<ForcingTimeline>,
    ) -> Result<Document, String> {
        Self::reading(prog, dofs, params, forcing, timeline, None)
    }

    /// [`Document::new`] of a document that reads the invariant observeds
    /// of `invariant` (spec/plan.md §6.13, D251, D269) as its states of
    /// their names, at the solve's state in its scalar type or (`true`) in
    /// `f64`.
    fn reading(
        prog: RhsProgram,
        dofs: &Dofs,
        params: &[String],
        forcing: &BTreeMap<String, PlanForcing>,
        timeline: Arc<ForcingTimeline>,
        invariant: Option<(&Arc<Invariant>, bool)>,
    ) -> Result<Document, String> {
        let p_index = prog
            .parameters()
            .iter()
            .map(|ps| match params.iter().position(|q| *q == ps.name) {
                Some(i) => Ok(ParamSource::P(i)),
                None if forcing.contains_key(&ps.name) => ps
                    .default
                    .map(ParamSource::Fixed)
                    .ok_or_else(|| format!("its data-fed parameter {} has no default", ps.name)),
                None => Err(format!(
                    "its parameter {} is not one of the plan's",
                    ps.name
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        // §8.4.1: every forcing slot is a data-fed parameter of the plan or
        // a kept observed (spec/plan.md §6.12).
        // D270: its whole-domain evaluations on the run's thread budget.
        let prog = Program::from_program(prog, dofs)?
            .with_document_threads(timeline.document_threads().clone());
        let kept = timeline.kept();
        if let Some(slot) = prog.program().forcing_slots().iter().find(|s| {
            s.kind != SlotKind::ArrayParameter
                && !forcing.contains_key(&s.name)
                && !kept.is_some_and(|k| k.has(&s.name))
        }) {
            return Err(format!(
                "its forcing slot {} is not a data-fed parameter of the plan's forcing",
                slot.name
            ));
        }
        let array_inputs = Arc::new(ArrayInputs::new(
            prog.program(),
            params,
            kept,
            timeline.array_versions(),
        ));
        let following = timeline.following();
        let following = following.and_then(|f| f.slots(prog.program(), dofs));
        let prog = Arc::new(prog);
        timeline.register(&prog);
        // §6.13 (D269): its invariant states, set at every evaluation.
        let mut handed = crate::handed::Binding::default();
        if let Some((inv, f64_state)) = invariant {
            for (idx, q) in inv.names.iter().enumerate() {
                if let Some((off, len)) = prog.block_range(q) {
                    if len != inv.lens[idx] {
                        return Err(format!(
                            "its state {q} has {len} elements, the invariant observed {}",
                            inv.lens[idx]
                        ));
                    }
                    handed.slots.push((
                        crate::handed::Source::Invariant(inv.id(), f64_state),
                        idx,
                        off,
                        len,
                    ));
                }
            }
            if !handed.slots.is_empty() {
                inv.readers
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(Arc::clone(&prog));
            }
        }
        Ok(Document {
            prog,
            sources: Default::default(),
            p_index,
            array_inputs,
            timeline,
            shifts: Vec::new(),
            remap: None,
            held: None,
            held_once: None,
            handed,
            following,
            at_cells: Mutex::new(Vec::new()),
            relax_lanes: Mutex::new(Vec::new()),
            relax_cells: Mutex::new(Vec::new()),
            results: None,
            label: String::new(),
        })
    }

    /// The program's forcing set at the parameters `p` and the time `t`. A
    /// lifted value that follows the state takes its value at `u`, the whole
    /// state; `None` where a caller has only a part of it.
    fn inputs<T: Scalar>(&self, u: Option<&[T]>, p: &[f64], t: f64) -> Result<ForcingSet, String> {
        let forcing = self.timeline.at(t);
        let set = self.array_inputs.forcing_set(&self.prog, forcing, p)?;
        let Some(following) = self.reads_following() else {
            return Ok(set);
        };
        let Some(u) = u else {
            return Err(self.whole_field().expect_err("it reads one"));
        };
        let u: Vec<f64> = u.iter().map(|x| x.to_f64()).collect();
        (following.of).fill(set, following, &self.label, (&u, p, t))
    }

    /// The lifted values the document takes at the state of each evaluation.
    fn reads_following(&self) -> Option<&FollowingSlots> {
        let of = self.following.as_ref()?;
        of.of.documents.contains(&self.label).then_some(of)
    }

    /// Whether the document reads values that the cells give, itself or through
    /// its held inputs, so that it has none while the plan is loaded: the cells
    /// start from the host's initial state. Its first evaluation is the run's.
    fn waits(&self) -> bool {
        let held = self.held.iter().map(|h| &h.0);
        let held = held.chain(self.held_once.iter().map(|h| &h.0));
        self.reads_following().is_some() || held.into_iter().any(|h| h.values.waits())
    }

    /// Evaluates the document at the initial state, to refuse at the load what
    /// has no value there.
    fn check_at(&self, u: &[f64], p: &[f64], t: f64) -> Result<(), String> {
        match self.waits() {
            true => Ok(()),
            false => self.eval(u, p, t, |_| ()),
        }
    }

    /// Refuses an evaluation at a part of the field to a document that reads
    /// lifted values that follow the state (§7.8).
    pub(crate) fn whole_field(&self) -> Result<(), String> {
        match self.reads_following() {
            None => Ok(()),
            Some(following) => Err(format!(
                "{} reads {}, a lifted value that follows the state, and is evaluated over the whole field only (spec/plan.md §7.8)",
                self.label, following.slots[0].1
            )),
        }
    }

    /// This document for a reader that takes only the places `slots` of the
    /// program's output. A document has a row for every state of the model it
    /// was derived from, most of them zero, so the shared calls hand back only
    /// what is taken; the other places of a served result are unspecified.
    fn handing_back(mut self, slots: impl IntoIterator<Item = usize>) -> Document {
        let mut taken = Vec::new();
        for slot in slots {
            let word = slot / 64;
            if word >= taken.len() {
                taken.resize(word + 1, 0);
            }
            taken[word] |= 1u64 << (slot % 64);
        }
        self.results = Some(taken);
        self
    }

    /// Whether the document's reader may take the place `slot` of its
    /// program's output.
    pub(crate) fn hands_back(&self, slot: usize) -> bool {
        self.results.as_ref().is_none_or(|taken| {
            taken
                .get(slot / 64)
                .is_some_and(|word| word & (1u64 << (slot % 64)) != 0)
        })
    }

    /// The evaluation at cells of the current [`CellScope`]'s sets, when
    /// there is a scope and this document has a cell program over them.
    fn scope_cells(&self) -> Option<ResolvedScope> {
        let (sets, cells) = cell_scope()?;
        self.cells_over(&sets).map(|c| (c, cells))
    }

    /// Whether it reads held values.
    pub(crate) fn holds(&self) -> bool {
        self.held.is_some() || self.held_once.is_some()
    }

    /// Whether an evaluation here is at the current scope's cells and reads
    /// the state only there ([`Document::eval_by`]).
    fn plain_at_cells(&self) -> bool {
        !self.holds()
            && self.remap.is_none()
            && self.shifts.is_empty()
            && self.scope_cells().is_some()
    }

    /// This document with its state `stand_in` read from `state`
    /// ([`Program::standing_for`]).
    fn standing_for(&self, stand_in: &str, state: &str, dofs: &Dofs) -> Result<Document, String> {
        let prog = Arc::new(self.prog.standing_for(stand_in, state, dofs)?);
        let following = self.following.as_ref();
        let following = following.and_then(|f| f.of.slots(prog.program(), dofs));
        self.timeline.register(&prog);
        Ok(Document {
            prog,
            p_index: self.p_index.clone(),
            array_inputs: self.array_inputs.clone(),
            timeline: self.timeline.clone(),
            shifts: Vec::new(),
            remap: None,
            held: None,
            held_once: None,
            handed: crate::handed::Binding::default(),
            following,
            at_cells: Mutex::new(Vec::new()),
            relax_lanes: Mutex::new(Vec::new()),
            relax_cells: Mutex::new(Vec::new()),
            sources: Default::default(),
            results: self.results.clone(),
            label: self.label.clone(),
        })
    }

    /// Whether the document has an evaluation at cells of `sets` (built
    /// here when it is not yet, as inside a [`CellScope`] of the sets).
    pub(crate) fn has_cells_over(&self, sets: &[String]) -> bool {
        self.cells_over(sets).is_some()
    }

    /// The document's cell program over `sets`, built once.
    fn cells_over(&self, sets: &[String]) -> Option<Arc<ScopeCells>> {
        self.cells_or_why(sets).ok()
    }

    /// Record a whole-domain evaluation inside a group even when profiling
    /// is off. Capability checks alone never enter the tally.
    fn whole_in_group(&self) -> Option<Arc<str>> {
        let sets = GROUP_SETS.with(|g| g.borrow().clone())?;
        match self.cells_or_why(&sets) {
            Err(why) => {
                self.timeline.whole_in_groups.push(&self.label, &sets, &why);
                Some(why)
            }
            Ok(_) => crate::profile::enabled().then(|| Arc::from(crate::profile::BEYOND_THE_GROUP)),
        }
    }

    fn cells_or_why(&self, sets: &[String]) -> Result<Arc<ScopeCells>, Arc<str>> {
        let mut built = self.at_cells.lock().expect("cell programs");
        if let Some((_, c)) = built.iter().find(|(s, _)| s[..] == sets[..]) {
            return c.clone();
        }
        let sets: Arc<[String]> = Arc::from(sets);
        let c = self
            .prog
            .cell_program(&sets, SCOPE_CELL_CAPACITY)
            .map(|cp| ScopeCells::new(cp, Arc::clone(&sets)))
            .map_err(Arc::<str>::from);
        built.push((sets, c.clone()));
        c
    }

    /// Keeps cell programs already built from this document's program
    /// ([`cell_programs`]), as [`Self::cells_over`] would build them.
    fn adopt_cells(&self, cells: BuiltCells) {
        let mut built = self.at_cells.lock().expect("cell programs");
        for (sets, cp) in cells {
            if built.iter().all(|(s, _)| s[..] != sets[..]) {
                let sets: Arc<[String]> = Arc::from(sets);
                let c = ScopeCells::new(cp, Arc::clone(&sets));
                built.push((sets, Ok(c)));
            }
        }
    }

    /// Inside a [`CellScope`] where this document is evaluated at the
    /// scope's cells, the runs of `writes` (the operator's written fields,
    /// always the same list for one document) on each of the cells: the
    /// only elements of an evaluation's result that are specified there.
    /// `None` outside such a scope, or when the layout does not allow it.
    fn scoped_write_runs(&self, writes: &[(usize, usize, usize)]) -> Option<Vec<WriteRuns>> {
        // A shifted document's result is remapped from a whole-domain one.
        if self.remap.is_some() {
            return None;
        }
        let (sc, cells) = self.scope_cells()?;
        self.cell_write_runs(&sc, &cells, writes).collect()
    }

    fn cell_write_runs<'a>(
        &'a self,
        sc: &'a ScopeCells,
        cells: &'a [i32],
        writes: &'a [(usize, usize, usize)],
    ) -> impl Iterator<Item = Option<WriteRuns>> + 'a {
        let d = sc.sets.len();
        // Repeated cells overwrite the same output rows in the cell program.
        // Add each row once, and skip the set lookup for a single cell.
        let mut seen = HashSet::new();
        cells
            .chunks_exact(d)
            .filter(move |&cell| cells.len() <= d || seen.insert(cell))
            .map(move |cell| {
                let mut map = sc.writes.lock().expect("write runs");
                if let Some(r) = map.get(cell) {
                    return r.clone();
                }
                let r: Option<WriteRuns> =
                    self.prog.cell_runs(writes, &sc.sets, cell).map(Arc::from);
                map.insert(cell.to_vec(), r.clone());
                r
            })
    }

    /// The document's lane programs over the scope's sets, when they serve
    /// an evaluation at the one cell `cells` (D231, D232).
    fn cell_lanes(&self, sc: &ScopeCells, cells: &[i32]) -> Option<Arc<crate::lanes::CellLanes>> {
        if cells.len() != sc.sets.len() {
            return None;
        }
        let lanes = sc
            .lanes
            .get_or_init(|| {
                crate::profile::document(&self.label, crate::profile::At::LaneBuild, 0, || {
                    crate::lanes::CellLanes::new(self, &sc.sets)
                })
            })
            .clone()?;
        lanes.holds(cells).then_some(lanes)
    }

    /// Evaluates the program at the scope's cells with the states `extra`
    /// set (see [`Program::eval_cells_with_extra`]).
    #[allow(clippy::too_many_arguments)]
    fn eval_scoped<R>(
        &self,
        sc: &ScopeCells,
        cells: &[i32],
        read: impl Fn(usize) -> f64,
        pv: impl Fn(usize) -> f64,
        t: f64,
        fs: &ForcingSet,
        extra: &[(usize, &[f64])],
        keep: &[Arc<crate::handed::Values>],
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        // D252: a lane's run of a node round takes its column served with
        // the other lanes' when the document has lane programs over the
        // scope's sets; otherwise it evaluates as alone.
        if let Some(stopped) = crate::lanes::node_stopped() {
            if stopped {
                return Err(crate::lanes::STOPPED.to_string());
            }
            if let Some(lanes) = self.cell_lanes(sc, cells) {
                return node_eval_cells(
                    &self.prog,
                    &sc.pool,
                    || self.prog.cell_scratch(&sc.cp),
                    &lanes,
                    cells,
                    read,
                    pv,
                    t,
                    fs,
                    extra,
                    |s| self.handed.fill_cells(keep, s),
                    g,
                );
            }
        }
        let round = crate::lanes::in_round();
        let mut lanes = round.then(|| self.cell_lanes(sc, cells)).flatten();
        // The document's places of the parameters each lane has its own
        // value of. Programs that cannot hold them are shared by lanes whose
        // parameters are equal.
        let mut own: Vec<usize> = Vec::new();
        if let Some(of) = &lanes {
            crate::lanes::with_round_own(|bound| {
                if !bound.is_empty() {
                    own.extend((self.p_index.iter().enumerate()).filter_map(|(k, s)| {
                        matches!(s, ParamSource::P(i) if bound.contains(i)).then_some(k)
                    }));
                }
            });
            if !own.is_empty() {
                match of.holding(&own) {
                    Some(holding) => lanes = Some(holding),
                    None => own.clear(),
                }
            }
        }
        if round && lanes.is_none() && crate::lanes::round_collecting() {
            return Ok(crate::lanes::with_collect_output(
                self.prog.program().n_states(),
                g,
            ));
        }
        let several = (cells.len() > sc.sets.len()).then(|| {
            let build = || {
                let cp = self
                    .prog
                    .cell_program(&sc.sets, SCOPE_CELLS_TOGETHER)
                    .ok()?;
                Some((cp, Mutex::default()))
            };
            sc.several.get_or_init(build).as_ref()
        });
        let (cp, pool) = match several.flatten() {
            Some((cp, pool)) => (cp, pool),
            None => (&sc.cp, &sc.pool),
        };
        let popped = pool.lock().expect("cell pool").pop();
        let mut s = popped.unwrap_or_else(|| self.prog.cell_scratch(cp));
        if let Some(left) = unspecified() {
            s.fill_result(left);
        }
        self.handed.fill_cells(keep, &mut s);
        // A lane of a lock-step batch (D232) evaluates in rounds: its one
        // cell's evaluation is collected, served with the other lanes' in
        // one lane-program call, and taken in the round's second pass.
        if round {
            let r = match lanes {
                Some(lanes) => self.prog.eval_cells_by(
                    &mut s,
                    &read,
                    pv,
                    extra,
                    cells,
                    |uu, pp, du| {
                        lanes
                            .round_eval(uu, pp, t, fs, cells, &own, du)
                            .expect("inside a round")
                    },
                    g,
                ),
                None => self
                    .prog
                    .eval_cells_with_extra(&mut s, &read, pv, t, fs, extra, cells, g),
            };
            pool.lock().expect("cell pool").push(s);
            return r;
        }
        // A group run as a lane of a batch (D231) posts its one cell's
        // evaluation to the batch, served with the other groups' in one
        // lane-program call; each lane's value is the cell program's, bit
        // for bit (spec/partitioning.md §3.1 rule 4).
        let batched = crate::lanes::cell_batch().and_then(|(b, lane)| {
            let lanes = self.cell_lanes(sc, cells)?;
            Some((b, lane, lanes))
        });
        let r = match batched {
            Some((b, lane, lanes)) => self.prog.eval_cells_by(
                &mut s,
                &read,
                pv,
                extra,
                cells,
                |uu, pp, du| lanes.eval_into(&b, lane, uu, pp, t, fs, cells, du),
                g,
            ),
            None => self
                .prog
                .eval_cells_with_extra(&mut s, &read, pv, t, fs, extra, cells, g),
        };
        pool.lock().expect("cell pool").push(s);
        r
    }

    /// Evaluates the document's right-hand side at the canonical state `u`
    /// with the forcing of the epoch `t` falls in (§8.4.1) and hands its
    /// program-layout result to `g`.
    fn eval<T: Scalar, R>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        self.eval_with_scope(u, p, t, true, g)
    }

    /// [`Document::eval`] with the program states `extra` set as given:
    /// the lagged-values document's held states (D177).
    fn eval_extra<T: Scalar, R>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        extra: &[(usize, &[f64])],
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let pv = |i: usize| match self.p_index[i] {
            ParamSource::P(k) => p[k],
            ParamSource::Fixed(x) => x,
        };
        let whole = self.whole_in_group();
        crate::profile::whole_document(&self.label, whole, || {
            let fs = self.inputs(Some(u), p, t)?;
            let mut keep = Vec::new();
            self.handed.values(false, &mut keep)?;
            eval_state(
                &self.prog,
                u,
                pv,
                t,
                &fs,
                &self.handed.extra(extra, &keep),
                g,
            )
        })
    }

    /// [`Document::eval`] with the option to read the whole output in a scope.
    fn eval_with_scope<T: Scalar, R>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        at_cells: bool,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let scoped = at_cells.then(|| self.scope_cells()).flatten();
        self.eval_resolved_scope(u, p, t, scoped, g)
    }

    fn eval_resolved_scope<T: Scalar, R>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        scoped: Option<ResolvedScope>,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let g = match &scoped {
            Some((sc, cells)) => {
                let again = || Some((Arc::clone(sc), Arc::clone(cells)));
                let alone = |out: &mut dyn FnMut(&[f64])| {
                    self.eval_with_scope_inner(u, p, t, again(), |du: &[f64]| out(du))
                };
                match self.take_served(sc, cells, g, &alone) {
                    Ok(done) => return done,
                    Err(g) => g,
                }
            }
            None => g,
        };
        // A lane's evaluation in a lock-step round's first pass is only
        // collected: the evaluation counted is the second pass's.
        if (scoped.is_some() && !crate::profile::enabled()) || crate::lanes::round_collecting() {
            return self.eval_with_scope_inner(u, p, t, scoped, g);
        }
        let Some((sc, cells)) = &scoped else {
            let whole = self.whole_in_group();
            return crate::profile::whole_document(&self.label, whole, || {
                self.eval_with_scope_inner(u, p, t, None, g)
            });
        };
        let served = cells.len() / sc.sets.len().max(1);
        crate::profile::document(&self.label, crate::profile::At::Cells, served, || {
            self.eval_with_scope_inner(u, p, t, scoped, g)
        })
    }

    /// [`Document::eval`] at the canonical state read through `read`, of
    /// length `n`: inside a [`CellScope`] where the document is evaluated
    /// at the scope's cells, only what the cell program reads there is
    /// read, so a group's evaluation needs no whole-domain state
    /// (spec/methods.md §18.5); elsewhere the state is formed in `scratch`.
    /// The result is [`Document::eval`]'s at that state, bit for bit.
    fn eval_by<R>(
        &self,
        read: impl Fn(usize) -> f64,
        n: usize,
        scratch: &Mutex<Vec<f64>>,
        p: &[f64],
        t: f64,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let scoped = (!self.holds() && self.remap.is_none() && self.shifts.is_empty())
            .then(|| self.scope_cells())
            .flatten();
        let Some((sc, cells)) = scoped else {
            let mut u = std::mem::take(&mut *scratch.lock().unwrap_or_else(|e| e.into_inner()));
            u.clear();
            u.extend((0..n).map(read));
            let out = self.eval(&u, p, t, g);
            *scratch.lock().unwrap_or_else(|e| e.into_inner()) = u;
            return out;
        };
        let alone = |out: &mut dyn FnMut(&[f64])| {
            self.eval_at_scope(&sc, &cells, &read, p, t, |du: &[f64]| out(du))
        };
        let g = match self.take_served(&sc, &cells, g, &alone) {
            Ok(done) => return done,
            Err(g) => g,
        };
        let inner = |g| self.eval_at_scope(&sc, &cells, &read, p, t, g);
        if !crate::profile::enabled() || crate::lanes::round_collecting() {
            return inner(g);
        }
        let served = cells.len() / sc.sets.len().max(1);
        crate::profile::document(&self.label, crate::profile::At::Cells, served, || inner(g))
    }

    /// The evaluation at the scope's cells of a document without held inputs.
    fn eval_at_scope<R>(
        &self,
        sc: &ScopeCells,
        cells: &[i32],
        read: impl Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let pv = |i: usize| match self.p_index[i] {
            ParamSource::P(k) => p[k],
            ParamSource::Fixed(x) => x,
        };
        let fs = self.inputs::<f64>(None, p, t)?;
        let mut keep = Vec::new();
        self.handed.values(true, &mut keep)?;
        let extra = self.handed.extra(&[], &keep);
        self.eval_scoped(sc, cells, read, pv, t, &fs, &extra, &keep, g)
    }

    /// The evaluation at `cells` in a lane of the direct driver, from a shared
    /// call; `Err(g)` when none has it. One that failed there is evaluated
    /// alone (`alone`) for its error; a value where the call had none is an
    /// error of its own, never the result.
    fn take_served<R, G: FnOnce(&[f64]) -> R>(
        &self,
        sc: &ScopeCells,
        cells: &[i32],
        g: G,
        alone: &Alone<'_>,
    ) -> Result<Result<R, String>, G> {
        match wide::served(self, cells) {
            None => Err(g),
            Some(wide::Served::Values(results, k, lane)) => {
                // The evaluation the group makes alone has the same bits.
                if cfg!(debug_assertions) {
                    let mut same = false;
                    let done = crate::debug_checks::run(|| {
                        alone(&mut |du| same = results[k].matches(lane, cells, du))
                    });
                    if let Err(e) = done {
                        return Ok(Err(e));
                    }
                    assert!(
                        same,
                        "{} at {cells:?}: not the bits of the group alone",
                        self.label
                    );
                }
                let popped = sc.pool.lock().expect("cell pool").pop();
                let mut s = popped.unwrap_or_else(|| self.prog.cell_scratch(&sc.cp));
                if let Some(left) = unspecified() {
                    s.fill_result(left);
                }
                let out = g(s.result_from(|du| results[k].scatter(lane, cells, du)));
                sc.pool.lock().expect("cell pool").push(s);
                Ok(Ok(out))
            }
            Some(wide::Served::Failed(e)) => {
                let (mut g, mut out) = (Some(g), None);
                let done = alone(&mut |du| out = g.take().map(|g| g(du)));
                match &done {
                    Ok(()) => wide::broken(&self.label, cells, &e),
                    Err(_) => wide::repeated(),
                }
                Ok(done.map(|()| out.expect("an evaluation gives its result")))
            }
        }
    }

    fn eval_with_scope_inner<T: Scalar, R>(
        &self,
        u: &[T],
        p: &[f64],
        t: f64,
        scoped: Option<ResolvedScope>,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        if scoped.is_none() && crate::lanes::round_collecting() {
            let len = self
                .remap
                .as_ref()
                .map_or_else(|| self.prog.program().n_states(), |(_, len)| *len);
            return Ok(crate::lanes::with_collect_output(len, g));
        }
        let pv = |i: usize| match self.p_index[i] {
            ParamSource::P(k) => p[k],
            ParamSource::Fixed(x) => x,
        };
        let fs = self.inputs(scoped.is_none().then_some(u), p, t)?;
        // §6.14: a reader's handed states.
        let mut keep = Vec::new();
        self.handed.values(scoped.is_some(), &mut keep)?;
        if self.holds() {
            // §5.4.1: the held states from the values held at the step's
            // start.
            let scope = StepScope::holds();
            let id = |state: &Arc<HeldState>| Arc::as_ptr(state) as usize;
            let current = |state| {
                match &scope {
                Some(holds) => holds.get(id(state)).map(Some).ok_or_else(|| {
                    "its held inputs were not evaluated at the start of a step (spec/plan.md §5.4.1)".to_string()
                }),
                None => Ok(None),
            }
            };
            let mut taken: Vec<(&Arc<HeldState>, Option<HeldValues>, &[usize])> = Vec::new();
            match &self.held {
                None => {}
                Some((state, HeldBinding::State(offs))) => {
                    taken.push((state, current(state)?, offs))
                }
                Some((state, HeldBinding::Array(slots))) => {
                    let current = current(state)?;
                    let vals = current.as_deref().unwrap_or(&state.initial);
                    let fill = || {
                        let mut set = fs.clone();
                        for (&slot, v) in slots.iter().zip(vals) {
                            set = set
                                .replace(slot, Arc::from(v.as_slice()))
                                .map_err(|e| e.to_string())?;
                        }
                        Ok(set)
                    };
                    let set = match &scope {
                        Some(holds) => holds.forcing_set(id(state), fs.epoch(), fill)?,
                        None => fill()?,
                    };
                    if let Some((sc, cells)) = scoped {
                        return self.eval_scoped(
                            &sc,
                            &cells,
                            |j| u[j].to_f64(),
                            pv,
                            t,
                            &set,
                            &self.handed.extra(&[], &keep),
                            &keep,
                            g,
                        );
                    }
                    return eval_state(
                        &self.prog,
                        u,
                        pv,
                        t,
                        &set,
                        &self.handed.extra(&[], &keep),
                        g,
                    );
                }
            }
            if let Some((state, offs)) = &self.held_once {
                taken.push((state, current(state)?, offs));
            }
            let mut extra: Vec<(usize, &[f64])> = Vec::new();
            for (state, current, offs) in &taken {
                let vals = current.as_deref().unwrap_or(&state.initial);
                extra.extend(offs.iter().zip(vals).map(|(&o, v)| (o, v.as_slice())));
            }
            if let Some((sc, cells)) = scoped {
                return self.eval_scoped(
                    &sc,
                    &cells,
                    |j| u[j].to_f64(),
                    pv,
                    t,
                    &fs,
                    &self.handed.extra(&extra, &keep),
                    &keep,
                    g,
                );
            }
            return eval_state(
                &self.prog,
                u,
                pv,
                t,
                &fs,
                &self.handed.extra(&extra, &keep),
                g,
            );
        }
        if self.remap.is_none() && self.shifts.is_empty() {
            if let Some((sc, cells)) = scoped {
                return self.eval_scoped(
                    &sc,
                    &cells,
                    |j| u[j].to_f64(),
                    pv,
                    t,
                    &fs,
                    &self.handed.extra(&[], &keep),
                    &keep,
                    g,
                );
            }
            return eval_state(&self.prog, u, pv, t, &fs, &self.handed.extra(&[], &keep), g);
        }
        // A shifted document: its shift states from `p` (0 past its end),
        // its output in the plan document's layout; a shifted product
        // (D254) keeps its own layout.
        let vals: Vec<Vec<f64>> = self
            .shifts
            .iter()
            .map(|&(_, at, len)| {
                (0..len)
                    .map(|c| p.get(at + c).copied().unwrap_or(0.0))
                    .collect()
            })
            .collect();
        let extra: Vec<(usize, &[f64])> = self
            .shifts
            .iter()
            .zip(&vals)
            .map(|(&(off, _, _), v)| (off, &v[..]))
            .collect();
        let Some((blocks, n)) = self.remap.as_ref() else {
            if let Some((sc, cells)) = scoped {
                return self.eval_scoped(
                    &sc,
                    &cells,
                    |j| u[j].to_f64(),
                    pv,
                    t,
                    &fs,
                    &self.handed.extra(&extra, &keep),
                    &keep,
                    g,
                );
            }
            return eval_state(
                &self.prog,
                u,
                pv,
                t,
                &fs,
                &self.handed.extra(&extra, &keep),
                g,
            );
        };
        let remap = |du: &[f64]| {
            let mut out = vec![0.0; *n];
            for &(own, at, len) in blocks {
                out[at..at + len].copy_from_slice(&du[own..own + len]);
            }
            g(&out)
        };
        if let Some((sc, cells)) = scoped {
            return self.eval_scoped(
                &sc,
                &cells,
                |j| u[j].to_f64(),
                pv,
                t,
                &fs,
                &self.handed.extra(&extra, &keep),
                &keep,
                remap,
            );
        }
        eval_state(
            &self.prog,
            u,
            pv,
            t,
            &fs,
            &self.handed.extra(&extra, &keep),
            remap,
        )
    }

    /// Reads the shifts of `p` past the plan's parameters into this shifted
    /// product's shift states (spec/methods.md §16.2): `shifts` as
    /// [`Self::shifted_of`]'s. A product keeps its own layout.
    fn set_shifts(&mut self, shifts: &[(String, usize, usize)]) -> Result<(), String> {
        let own = self.prog.program().state_layout();
        self.shifts = shifts
            .iter()
            .map(|(name, at, len)| {
                own.iter()
                    .find(|b| &b.name == name)
                    .map(|b| (b.flat_offset, *at, *len))
                    .ok_or_else(|| format!("its shifted product has no {name}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    /// This document as the shifted version of the plan document `plan`
    /// (spec/methods.md §16.2): `shifts` gives, per site, the name of its
    /// shift state, where its values start in `p` and its cells.
    fn shifted_of(
        mut self,
        plan: &RhsProgram,
        shifts: &[(String, usize, usize)],
    ) -> Result<Document, String> {
        let own = self.prog.program().state_layout();
        let find = |name: &str| own.iter().find(|b| b.name == name);
        let mut blocks = Vec::new();
        for b in plan.state_layout() {
            let len = b.shape.iter().product::<usize>().max(1);
            let o =
                find(&b.name).ok_or_else(|| format!("its shifted document has no {}", b.name))?;
            blocks.push((o.flat_offset, b.flat_offset, len));
        }
        self.shifts = shifts
            .iter()
            .map(|(name, at, len)| {
                find(name)
                    .map(|b| (b.flat_offset, *at, *len))
                    .ok_or_else(|| format!("its shifted document has no {name}"))
            })
            .collect::<Result<_, _>>()?;
        self.remap = Some((blocks, plan.n_states()));
        Ok(self)
    }
}

/// A time-derivative document and, per band field, `(program offset, row
/// variable's first canonical DOF, cells)`.
pub(crate) type TimeDocument = (Document, Vec<(usize, usize, usize)>);
/// An operator's sites and the shift states of its shifted products
/// (spec/methods.md §16.7): `(k, site)` and `(shift name, slot, cells)`.
type ProductShifts = (
    Vec<(usize, crate::switching::Site)>,
    Vec<(String, usize, usize)>,
);

/// An operator's switching documents (spec/methods.md §16.2).
pub(crate) struct Switching {
    g: Document,
    sites: Vec<SwitchingSite>,
    /// Per site, the side its first comparison takes where `g = 0`, as
    /// written (spec/methods.md §16.3, D180).
    zero: Vec<i8>,
    /// Per site, whether each of its comparisons in the operator's
    /// right-hand-side document reads no state (D266).
    state_free: Vec<bool>,
    /// The plan's number of parameters: a longer `p` carries shifts.
    n_params: usize,
    /// The right-hand-side, Jacobian and time-derivative documents with
    /// their comparisons shifted, where they have any.
    rhs: Option<Document>,
    jac: Option<Document>,
    time: Option<Document>,
    /// The products of spec/plan.md §6.6 the adjoint calls, in their
    /// shifted forms, by kind, built on first use (D254).
    products: BTreeMap<String, ShiftedProduct>,
}

/// A product the adjoint calls in a step's mode (spec/methods.md §16.7,
/// D254), built on first use: only a gradient needs it.
pub(crate) struct ShiftedProduct {
    built: std::sync::OnceLock<Result<Option<ShiftedKind>, String>>,
    #[allow(clippy::type_complexity)]
    build: Box<dyn Fn() -> Result<Option<ShiftedKind>, String> + Send + Sync>,
}

/// A shifted product document; `None` from the build when the document
/// compares nothing a site holds, so that it holds every mode as it is.
enum ShiftedKind {
    Vjp(PlannedProduct),
    Hvp(PlannedHvp),
}

impl ShiftedProduct {
    fn get(&self) -> Result<Option<&ShiftedKind>, String> {
        match self.built.get_or_init(|| (self.build)()) {
            Ok(k) => Ok(k.as_ref()),
            Err(e) => Err(e.clone()),
        }
    }
}

struct SwitchingSite {
    /// First plan-wide surface slot and number of cells at this site.
    slot: usize,
    cells: usize,
    /// Index of the switching function's block in the document layout.
    block: usize,
}

impl Switching {
    fn bind_sites(
        g: &RhsProgram,
        sites: &[(usize, usize, usize)],
    ) -> Result<Vec<SwitchingSite>, String> {
        let blocks: HashMap<_, _> = g
            .layout()
            .u
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        sites
            .iter()
            .map(|&(k, slot, cells)| {
                let name = crate::switching::function_name(k);
                let block = *blocks
                    .get(name.as_str())
                    .ok_or_else(|| format!("its switching document has no {name}"))?;
                Ok(SwitchingSite { slot, cells, block })
            })
            .collect()
    }

    /// Limit the monitored sites when the shifted documents can use only
    /// this group's shift values. Otherwise keep the whole switching mode.
    fn scoped_cells(&self) -> Option<Scope> {
        let scope = cell_scope()?;
        self.g.scope_cells()?;
        for doc in [&self.rhs, &self.jac, &self.time].into_iter().flatten() {
            doc.scope_cells()?;
        }
        Some(scope)
    }

    fn state_free_points(&self) -> Vec<(usize, bool)> {
        let mut flags = Vec::new();
        self.for_each_point(self.scoped_cells().as_ref(), |slot, _, site| {
            flags.push((slot, self.state_free[site]));
        });
        flags
    }

    /// Visit each surface this evaluation of `g` writes, giving its plan slot,
    /// program slot and site index. A cell program leaves the other cells'
    /// outputs untouched.
    fn for_each_point(&self, scope: Option<&Scope>, mut f: impl FnMut(usize, usize, usize)) {
        let layout = self.g.prog.program().layout();
        if let Some((sets, cells)) = scope {
            for (i, site) in self.sites.iter().enumerate() {
                let block = &layout.u[site.block];
                for cell in cells.chunks_exact(sets.len()) {
                    let mut offsets = vec![0];
                    for ((set, &(lo, hi)), &stride) in
                        block.sets.iter().zip(&block.storage).zip(&block.strides)
                    {
                        let bounds = sets.iter().position(|s| s == set).map_or((lo, hi), |i| {
                            let c = i64::from(cell[i]);
                            (c, c)
                        });
                        offsets = (bounds.0.max(lo)..=bounds.1.min(hi))
                            .flat_map(|i| {
                                offsets
                                    .iter()
                                    .map(move |off| off + (i - lo) as usize * stride)
                            })
                            .collect();
                    }
                    for off in offsets {
                        f(site.slot + off, block.base + off, i);
                    }
                }
            }
            return;
        }
        for (i, site) in self.sites.iter().enumerate() {
            let block = &layout.u[site.block];
            for c in 0..site.cells {
                f(site.slot + c, block.base + c, i);
            }
        }
    }
}

/// A column operator's index sets (spec/plan.md §5.4, D131, D153, D191):
/// its vertical axis (`structure.column.axis`), the index sets that are
/// that axis or one of its face sets (`faces`), and the other axes
/// (`other`). Every other index set of a state's shape is horizontal.
#[derive(Debug, Clone)]
struct ColumnSets {
    axis: String,
    vertical: Vec<String>,
    other: Vec<String>,
}

/// Band points `(k, row, column)` by row: `(row, index in points)`,
/// ascending.
fn points_by_row(points: &[(usize, usize, usize)]) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = points
        .iter()
        .enumerate()
        .map(|(i, &(_, r, _))| (r, i))
        .collect();
    v.sort_unstable();
    v
}

/// The band points of `points` whose row and column are both in `dofs`
/// (ascending): per point, its index in `points` and its row's and
/// column's positions in `dofs`, in the order of `points`. Found from the
/// rows of `dofs` through `by_row` ([`points_by_row`] of `points`), so a
/// leaf over a few cells of a large domain (a grouped subcycle's group)
/// does not look at every point of the domain.
fn points_among(
    points: &[(usize, usize, usize)],
    by_row: &[(usize, usize)],
    dofs: &[usize],
) -> Vec<(usize, usize, usize)> {
    let mut found = Vec::new();
    for (lr, &r) in dofs.iter().enumerate() {
        let lo = by_row.partition_point(|&(row, _)| row < r);
        for &(row, i) in &by_row[lo..] {
            if row != r {
                break;
            }
            if let Ok(lc) = dofs.binary_search(&points[i].2) {
                found.push((i, lr, lc));
            }
        }
    }
    found.sort_unstable();
    found
}

type JacobianEntry = (usize, usize, usize);

/// Scan when the estimated heap work reaches the cost of a scan.
fn scan_scoped_entries(all: usize, count: usize, groups: usize) -> bool {
    groups > 1 && count.saturating_mul(groups.ilog2() as usize) >= all
}

/// Where `index` has the entries of a cell, given by its 1-based indices:
/// its column-major position over the axes.
fn cell_position(index: &crate::operator::CellEntries, cell: &[i32]) -> Option<usize> {
    let (mut pos, mut stride) = (0usize, 1usize);
    for (&i, &n) in cell.iter().zip(&index.extents) {
        pos += (i as usize).checked_sub(1)? * stride;
        stride *= n;
    }
    Some(pos)
}

/// The entries at a scope's cells.
enum ScopedEntries<'a> {
    /// Those of one cell, at its position in the index.
    Cell(Arc<crate::operator::CellEntries>, usize),
    Cells(Cow<'a, [JacobianEntry]>),
}

impl std::ops::Deref for ScopedEntries<'_> {
    type Target = [JacobianEntry];
    fn deref(&self) -> &[JacobianEntry] {
        match self {
            Self::Cell(index, pos) => index.cells.get(pos).map_or(&[], Vec::as_slice),
            Self::Cells(entries) => entries,
        }
    }
}

/// Select the entries at these cells in point order. The cell buckets are
/// disjoint and each is already in point order.
fn entries_at_cells<'a>(
    all: &'a [JacobianEntry],
    index: &crate::operator::CellEntries,
    cells: &[i32],
) -> Option<Cow<'a, [JacobianEntry]>> {
    let d = index.extents.len().max(1);
    let mut seen = HashSet::new();
    let mut groups = Vec::new();
    let mut count = 0;
    for cell in cells.chunks(d) {
        let pos = cell_position(index, cell)?;
        if let Some(entries) = index.cells.get(&pos) {
            // Repeated cells overwrite the same slots in the document.
            if cells.len() <= d || seen.insert(pos) {
                groups.push(entries.as_slice());
                count += entries.len();
            }
        }
    }
    // A team part's DOFs already restrict its entries to the scope.
    if count == all.len() {
        return Some(Cow::Borrowed(all));
    }
    if let [group] = groups.as_slice() {
        return Some(Cow::Owned(group.to_vec()));
    }
    if scan_scoped_entries(all.len(), count, groups.len()) {
        #[cfg(test)]
        tests::SCANNED_SCOPED_ENTRIES.set(true);
        // Every entry in a row belongs to the same cell. Reuse the set of
        // seen cells to record their rows and scan in the original order.
        seen.clear();
        seen.extend(groups.into_iter().flatten().map(|&(_, row, _)| row));
        let mut at = Vec::with_capacity(count);
        at.extend(
            all.iter()
                .copied()
                .filter(|&(_, row, _)| seen.contains(&row)),
        );
        return Some(Cow::Owned(at));
    }
    // Each bucket's first entry gives it a unique position in the merge.
    let mut next = BinaryHeap::from(groups.into_iter().map(Reverse).collect::<Vec<_>>());
    let mut at = Vec::with_capacity(count);
    while let Some(Reverse(group)) = next.pop() {
        at.push(group[0]);
        if group.len() > 1 {
            next.push(Reverse(&group[1..]));
        }
    }
    Some(Cow::Owned(at))
}

/// An operator's elimination order of a leaf's variables and the entries
/// `(row, col)` of a cell's block its Jacobian can fill
/// ([`PlannedOperator::static_block`], D246).
pub(crate) type StaticBlock = (Vec<usize>, BTreeSet<(usize, usize)>);

/// An operator built from a plan (§8).
pub struct PlannedOperator {
    pub(crate) name: String,
    /// Its structure over the model state (§2): `block_diagonal` when it is
    /// pointwise with `structure.block` and every model state shares one
    /// shape. Its `jac` fills storage of this structure; its `jac_over`
    /// fills a leaf's storage directly.
    structure: Structure,
    /// Pointwise, with `structure.block`: a leaf of such operators whose own
    /// state variables share a shape is `block_diagonal` (§8.3).
    blockable: bool,
    /// Every model state's first canonical DOF and extents, in canonical
    /// order (§8.2).
    pub(crate) states: Vec<(usize, Vec<usize>)>,
    /// Every model state's index sets, in the order of `states`.
    shapes: Vec<Vec<String>>,
    /// Pointwise with `structure.block`: `None` for a `block_diagonal`
    /// block, the block's `cell_axes` for a `cell_block` one (D179).
    cell_axes: Option<Option<Vec<String>>>,
    /// A `block_diagonal` `structure.block`'s elimination order (its
    /// `ordering`), as each variable's canonical DOFs; empty without one.
    /// `static_block_lu` eliminates a leaf's blocks in it (D246).
    block_order: Vec<std::ops::Range<usize>>,
    depends_on_t: bool,
    linear_in_u: bool,
    /// Canonical DOFs written, ascending.
    pub(crate) writes: Vec<usize>,
    /// Contiguous written fields as (canonical start, program offset, length).
    rhs_writes: Vec<(usize, usize, usize)>,
    pub(crate) rhs: Document,
    /// `None` for an operator the schedule runs only frozen (D151): it
    /// provides `rhs` only.
    pub(crate) jacobian: Option<Document>,
    /// The time-derivative document (spec/plan.md §6.7) with, per band
    /// field, `(program offset, row variable's first canonical DOF,
    /// cells)`; `None` when the plan has none for this operator.
    pub(crate) time: Option<TimeDocument>,
    /// Every band point that lands on a DOF (§8.3):
    /// (program-layout offset of its `J_k` element, row DOF, column DOF).
    /// Ghost reads (a column outside its variable's extent) are left out.
    pub(crate) points: Vec<(usize, usize, usize)>,
    /// `points` by row: (row DOF, index in `points`), ascending; built at
    /// the first [`PlannedOperator::points_in`].
    by_row: std::sync::OnceLock<Vec<(usize, usize)>>,
    /// The parameter product `<op>.vjp.esm` (spec/plan.md §6.6, M4), when
    /// the plan gives one: `vjp_p` (§8.3).
    vjp: Option<PlannedProduct>,
    /// An algebraic operator's invariant document (spec/plan.md §6.13,
    /// D251), when the plan gives one.
    pub(crate) invariant: Option<Arc<Invariant>>,
    /// The state product (`vjp_u`) and the second-order products (`hess_u`,
    /// `hess_p`, `ft_vjp_u`, `ft_vjp_p`; spec/plan.md §6.6, D130) by kind,
    /// those the plan gives.
    pub(crate) hvp: BTreeMap<String, PlannedHvp>,
    /// The forcing products by kind (`vjp_forcing`, `hess_forcing`,
    /// `ft_vjp_forcing`; spec/plan.md §6.6, D286), those the plan gives.
    pub(crate) fprod: BTreeMap<String, PlannedHvp>,
    /// Canonical columns read, including bands without an executable field.
    reads: Vec<usize>,
    /// The derivative program only covers columns of the written variables.
    split_jacobian: bool,
    /// Its locality class (spec/plan.md §5.2).
    class: String,
    /// A column operator's index sets (D131, D153, D191).
    column: Option<ColumnSets>,
    /// The switching surfaces (spec/methods.md §16.2), `None` for an
    /// operator without any.
    pub(crate) switching: Option<Switching>,
    /// Its held inputs (spec/plan.md §5.4.1, D165), `None` without any.
    held: Option<Arc<HeldState>>,
    /// What its documents read of the held inputs in a group, by the
    /// group's sets and the calls its leaves make.
    held_scopes: std::sync::RwLock<Vec<Arc<HeldScope>>>,
    /// Whether its document has switching surfaces that are not located
    /// because it has held inputs.
    unlocated: bool,
    /// `jvp_u`/`vjp_u` accumulators, one per thread that is evaluating.
    acc: Mutex<Vec<Vec<f64>>>,
    /// The first evaluation fault (see [`Operator::fault`]).
    fault: Arc<Mutex<Option<String>>>,
    /// See [`Operator::fixed_parameters`].
    fixed: Vec<(usize, f64, String)>,
}

/// The initial condition's products (spec/plan.md §6.15, D287): the
/// products of the initial state the `ic` equations give, with respect to
/// the parameters and fields (`vjp`) and the data-fed parameters
/// (`vjp_forcing`) they read.
pub struct InitialProducts {
    pub(crate) vjp: Option<PlannedHvp>,
    pub(crate) forcing: Option<PlannedHvp>,
    timeline: Arc<ForcingTimeline>,
}

impl InitialProducts {
    pub(crate) const DOCUMENT_VJP: &'static str = "derived/initial-condition.vjp.esm";
    pub(crate) const DOCUMENT_VJP_FORCING: &'static str =
        "derived/initial-condition.vjp_forcing.esm";

    #[allow(clippy::too_many_arguments)]
    fn load(
        files: &PlanDocs<'_>,
        tspan: (f64, f64),
        entry: &Value,
        dofs: &Dofs,
        params: &[String],
        forcing: &BTreeMap<String, PlanForcing>,
        timeline: &Arc<ForcingTimeline>,
    ) -> Result<Self, Error> {
        let one = |kind: &str, path: &str| -> Result<Option<PlannedHvp>, Error> {
            let Some(io) = entry.get(kind) else {
                return Ok(None);
            };
            // A first-order product: its cotangent input is the one stage
            // pair's `μ`, as for an operator's `vjp_forcing`.
            let io = serde_json::json!({"mu": [io["lam"]], "w": [{}], "hvp": io["vjp"], "boxes": io["boxes"]});
            PlannedHvp::load(
                files,
                tspan,
                "initial condition",
                &io,
                dofs,
                params,
                forcing,
                timeline,
                path,
            )
            .map(Some)
        };
        Ok(Self {
            vjp: one("vjp", Self::DOCUMENT_VJP)?,
            forcing: one("vjp_forcing", Self::DOCUMENT_VJP_FORCING)?,
            timeline: timeline.clone(),
        })
    }

    /// `ū0ᵀ ∂u0/∂θ` at the initial state `u0`, parameters `p` and time
    /// `t0`: added into `pbar` (the parameters and fields), and into the
    /// forcing gradient `a` at the epoch taken at `t0`.
    pub(crate) fn add(
        &self,
        pbar: &mut [f64],
        a: Option<&crate::forcing_adjoint::ForcingAdjoint>,
        u0: &[f64],
        p: &[f64],
        t0: f64,
        u0bar: &[f64],
    ) -> Result<(), Error> {
        let tl = &self.timeline;
        let pairs = [(u0bar.to_vec(), Vec::new())];
        let fail = |e: String| Error::Run(format!("the initial condition's product: {e}"));
        if let Some(h) = &self.vjp {
            h.add(pbar, u0, p, t0, &pairs).map_err(fail)?;
        }
        if let (Some(h), Some(a)) = (&self.forcing, a) {
            h.eval_pairs(u0, p, t0, &pairs, |du| {
                for (n, off, len, bx) in &h.fout {
                    if !a.wants(n) {
                        continue;
                    }
                    let two = tl.adjoint.records.get(n) == Some(&2);
                    a.add(
                        n,
                        tl.epoch_taken(two, t0),
                        &du[*off..off + len],
                        bx.as_ref(),
                    );
                }
            })
            .map_err(fail)?;
        }
        Ok(())
    }
}

impl InitialProducts {
    /// The data-fed parameters its forcing product writes a cotangent for.
    pub(crate) fn forcing_names(&self) -> impl Iterator<Item = &str> {
        self.forcing
            .iter()
            .flat_map(|h| h.fout.iter().map(|(n, _, _, _)| n.as_str()))
    }
}

/// The forcing epochs of the plan a schedule's planned operators come
/// from, or, when none of them reads data, its initial condition `ic`
/// (D287: data that only the `ic` equations read, also with no operator
/// at all).
pub(crate) fn forcing_timeline<T: Scalar>(
    schedule: &crate::schedule::Schedule<T>,
    ic: Option<&InitialProducts>,
) -> Result<Arc<ForcingTimeline>, Error> {
    schedule
        .leaves
        .iter()
        .flat_map(|l| l.ops.iter())
        .filter_map(|o| o.as_any()?.downcast_ref::<PlannedOperator>())
        .map(|o| o.rhs.timeline.clone())
        .chain(ic.map(|ic| ic.timeline.clone()))
        .find(|tl| !tl.adjoint.records.is_empty())
        .ok_or_else(|| {
            Error::Config(
                "the run's wrt has forcing: entries, but no operator or initial condition reads data"
                    .into(),
            )
        })
}

/// The data-fed parameters the schedule's leaves' planned operators read,
/// and those the initial condition's forcing product `ic` takes (D287),
/// ascending.
pub(crate) fn forcing_read<T: Scalar>(
    schedule: &crate::schedule::Schedule<T>,
    ic: Option<&InitialProducts>,
) -> Vec<String> {
    let mut out: BTreeSet<String> = ic
        .into_iter()
        .flat_map(|ic| ic.forcing_names())
        .filter(|n| ic.is_some_and(|ic| ic.timeline.adjoint.records.contains_key(*n)))
        .map(String::from)
        .collect();
    for o in schedule.leaves.iter().flat_map(|l| l.ops.iter()) {
        if let Some(o) = o.as_any().and_then(|o| o.downcast_ref::<PlannedOperator>()) {
            let records = &o.rhs.timeline.adjoint.records;
            for n in o.rhs.prog.forcing_slot_names() {
                if records.contains_key(n) {
                    out.insert(n.to_string());
                }
            }
        }
    }
    out.into_iter().collect()
}

/// Which documents a leaf evaluates beside the right-hand side: the
/// Jacobian and the time derivative.
type HeldCalls = (bool, bool);

fn held_calls(calls: &[Call]) -> HeldCalls {
    (calls.contains(&Call::Jac), calls.contains(&Call::Ft))
}

/// What the documents some calls evaluate read of an operator's held inputs
/// in the groups of some sets (spec/methods.md §18.5).
struct HeldScope {
    sets: Vec<String>,
    calls: HeldCalls,
    /// Per evaluated document with held inputs, its reads of them; `None`
    /// for one that has no report.
    reads: Vec<Option<ElementReads>>,
    /// Whether one of the documents is evaluated over the whole domain.
    /// Its held inputs are then sampled there.
    whole: bool,
    /// The held-values document's evaluation at cells of the sets.
    values: Option<Arc<ScopeCells>>,
    /// Per held input, the cell of each element; `None` when it lacks a set.
    cells: Vec<Option<Vec<Vec<i32>>>>,
    /// By the group's cells.
    groups: std::sync::RwLock<HashMap<Arc<[i32]>, Arc<GroupReads>>>,
}

/// The elements a group's documents read of each held input, and the
/// held-values document's evaluation at their cells (`None`: it is
/// evaluated over the whole domain).
struct GroupReads {
    elements: crate::forcing::GroupElements,
    scope: Option<ResolvedScope>,
}

impl HeldScope {
    /// The reads of the group at `cells`.
    fn group(&self, held: &HeldState, cells: &Arc<[i32]>) -> Arc<GroupReads> {
        if let Some(g) = self.groups.read().expect("held reads").get(cells) {
            return Arc::clone(g);
        }
        let mut elements: Vec<Option<Vec<usize>>> = vec![Some(Vec::new()); held.names.len()];
        for reads in &self.reads {
            let Some(reads) = reads else {
                elements.fill(None);
                break;
            };
            for (name, read) in reads.at_cells(&self.sets, cells) {
                let k = held.names.iter().position(|n| *n == name);
                let to = &mut elements[k.expect("a held input")];
                match (to.as_mut(), read.at) {
                    (Some(to), Some(at)) => to.extend(at),
                    _ => *to = None,
                }
            }
        }
        for es in elements.iter_mut().flatten() {
            es.sort_unstable();
            es.dedup();
        }
        let scope = self.values.as_ref().and_then(|values| {
            let mut at = Vec::new();
            for (es, of) in elements.iter().zip(&self.cells) {
                // An input without one of the sets has its value at every cell.
                if let Some(of) = of {
                    at.extend(es.as_ref()?.iter().map(|&e| &of[e][..]));
                }
            }
            Some((Arc::clone(values), with_cells(cells, self.sets.len(), at)))
        });
        let g = Arc::new(GroupReads {
            elements: Arc::new(elements),
            scope,
        });
        let mut groups = self.groups.write().expect("held reads");
        Arc::clone(groups.entry(Arc::clone(cells)).or_insert(g))
    }
}

/// The cells `cells` over `d` sets and those of `more` not among them.
fn with_cells<'a>(
    cells: &Arc<[i32]>,
    d: usize,
    more: impl IntoIterator<Item = &'a [i32]>,
) -> Arc<[i32]> {
    let own: HashSet<&[i32]> = cells.chunks_exact(d).collect();
    let more: std::collections::BTreeSet<&[i32]> =
        more.into_iter().filter(|c| !own.contains(c)).collect();
    if more.is_empty() {
        return Arc::clone(cells);
    }
    let more = more.into_iter().flatten();
    cells.iter().chain(more).copied().collect()
}

impl PlannedOperator {
    /// What `calls` read of the held inputs in a group of `sets`, found once.
    fn held_scope(&self, held: &HeldState, sets: &[String], calls: HeldCalls) -> Arc<HeldScope> {
        let find = |scopes: &[Arc<HeldScope>]| {
            let same = |s: &&Arc<HeldScope>| s.calls == calls && s.sets[..] == *sets;
            scopes.iter().find(same).cloned()
        };
        if let Some(s) = find(&self.held_scopes.read().expect("held scopes")) {
            return s;
        }
        let mut scopes = self.held_scopes.write().expect("held scopes");
        if let Some(s) = find(&scopes) {
            return s;
        }
        let docs: Vec<&Document> = std::iter::once(&self.rhs)
            .chain(self.jacobian.iter().filter(|_| calls.0))
            .chain(self.time.iter().map(|t| &t.0).filter(|_| calls.1))
            .filter(|d| d.holds())
            .collect();
        let reads = docs.iter().map(|d| {
            let mut reads = d.prog.program().element_reads().ok()?;
            reads.reads.retain(|r| held.names.contains(&r.variable));
            Some(reads)
        });
        let cells = held.slots.iter().enumerate().map(|(k, &(_, len))| {
            let name = earthsci_integrator_planner::algebraic::frozen_state(k + 1);
            block_cells(&held.values.prog, &name, sets).filter(|at| at.len() == len)
        });
        let s = Arc::new(HeldScope {
            sets: sets.to_vec(),
            calls,
            reads: reads.collect(),
            whole: !docs.iter().all(|d| d.has_cells_over(sets)),
            values: held.values.cells_over(sets),
            cells: cells.collect(),
            groups: Default::default(),
        });
        scopes.push(Arc::clone(&s));
        s
    }

    /// The first forcing product (D286) the adjoint of `method` needs that
    /// this operator lacks, when its right-hand side reads a parameter of
    /// the forcing gradient `wrt_forcing` (sorted): the forcing products
    /// mirror the parameter products of [`LeafMethod::adjoint_calls`]
    /// (`vjp_p` → `vjp_forcing`, `hess_p` → `hess_forcing`, `ft_vjp_p` →
    /// `ft_vjp_forcing`), `in_w` whether the operator enters the leaf's
    /// `W`.
    pub(crate) fn missing_forcing_product(
        &self,
        method: &crate::leaf::LeafMethod,
        in_w: bool,
        wrt_forcing: &[String],
    ) -> Option<&'static str> {
        if !self
            .rhs
            .prog
            .forcing_slot_names()
            .iter()
            .any(|n| wrt_forcing.binary_search_by(|w| w.as_str().cmp(n)).is_ok())
        {
            return None;
        }
        method
            .adjoint_calls(true, self.depends_on_t, self.linear_in_u, in_w)
            .into_iter()
            .filter_map(|c| match c {
                Call::VjpP => Some("vjp_forcing"),
                Call::HessP => Some("hess_forcing"),
                Call::FtVjpP => Some("ft_vjp_forcing"),
                _ => None,
            })
            .find(|k| !self.fprod.contains_key(*k))
    }

    /// The first requested parameter that the compiled VJP omits, if any.
    pub(crate) fn missing_parameter_column(&self, wrt: &[bool]) -> Option<usize> {
        let vjp = self.vjp.as_ref()?;
        let mut covered = vec![false; wrt.len()];
        for &(k, _) in &vjp.out {
            covered[k] = true;
        }
        wrt.iter()
            .zip(covered)
            .position(|(&selected, covered)| selected && !covered)
    }

    /// The stage pairs as f64 vectors.
    fn pairs_f64<T: Scalar>(mu: &[MuPair<'_, T>]) -> Vec<(Vec<f64>, Vec<f64>)> {
        mu.iter()
            .map(|(m, w)| {
                (
                    m.iter().map(|v| v.to_f64()).collect(),
                    w.iter().map(|v| v.to_f64()).collect(),
                )
            })
            .collect()
    }

    /// How the reverse product `kind` (`vjp` or a second-order product) reads
    /// the model, when the plan gives it: for its lanes.
    pub(crate) fn product_map(&self, kind: &str) -> Option<crate::lanes::ProductMap<'_>> {
        if kind == "vjp" {
            let v = self.vjp.as_ref()?;
            return Some(crate::lanes::ProductMap {
                doc: &v.doc,
                names: &v.names,
                src: &v.src,
                mu: vec![&v.lam],
                w: vec![],
                time: false,
                out: &v.out,
            });
        }
        let h = self.hvp.get(kind)?;
        Some(crate::lanes::ProductMap {
            doc: &h.doc,
            names: &h.names,
            src: &h.src,
            mu: h.mu.iter().map(Vec::as_slice).collect(),
            w: h.w.iter().map(Vec::as_slice).collect(),
            time: h.time,
            out: &h.out,
        })
    }

    /// Adds the second-order product `kind` (spec/plan.md §6.6, D130) at
    /// the model state `u` to `out`; a fault makes `out` NaN.
    fn second_order<T: Scalar>(
        &self,
        kind: &str,
        out: &mut [f64],
        u: &[T],
        p: &[f64],
        t: f64,
        pairs: Vec<(Vec<f64>, Vec<f64>)>,
    ) {
        let Some(mut h) = self.hvp.get(kind) else {
            unimplemented!("{}: {kind} without its product document", self.name)
        };
        match self.shifted_product(kind, p) {
            Ok(Some(ShiftedKind::Hvp(s))) => h = s,
            Ok(_) => {}
            Err(e) => {
                self.record(kind, e);
                out.iter_mut().for_each(|o| *o = f64::NAN);
                return;
            }
        }
        let x: Vec<f64> = u.iter().map(|v| v.to_f64()).collect();
        if let Err(e) = h.add(out, &x, p, t, &pairs) {
            self.record(kind, e);
            out.iter_mut().for_each(|o| *o = f64::NAN);
        }
    }

    /// [`second_order`](Self::second_order) of a product over the states,
    /// summed in `f64` and then added into `out`.
    fn hvp_into<T: Scalar>(
        &self,
        kind: &str,
        out: &mut [T],
        u: &[T],
        p: &[f64],
        t: f64,
        pairs: Vec<(Vec<f64>, Vec<f64>)>,
    ) {
        let mut o = vec![0.0; out.len()];
        self.second_order(kind, &mut o, u, p, t, pairs);
        for (a, b) in out.iter_mut().zip(&o) {
            if *b != 0.0 {
                *a += T::from_f64(*b);
            }
        }
    }

    /// Its right-hand side as an emission fragment bound to the model
    /// state (slot 0) and its held values (slot 1, [`held_offsets`]), for
    /// the whole-step XLA backend ([`crate::xla_step`]); or why it cannot be.
    #[cfg(feature = "xla")]
    pub(crate) fn rhs_lowering(&self) -> Result<crate::xla_step::OpLowering, String> {
        if self.switching.is_some() {
            return Err("switching surfaces".into());
        }
        let mut l = self.rhs.lowering(&self.name)?;
        l.writes = self.rhs_writes.clone();
        Ok(l)
    }

    /// Its Jacobian document as an emission fragment, bound as
    /// [`Self::rhs_lowering`] binds its right-hand side, with its band
    /// points `(output offset, row DOF, column DOF)`.
    #[cfg(feature = "xla")]
    pub(crate) fn jac_lowering(
        &self,
    ) -> Result<(crate::xla_step::OpLowering, Vec<(usize, usize, usize)>), String> {
        if self.switching.is_some() {
            return Err("switching surfaces".into());
        }
        let doc = self
            .jacobian
            .as_ref()
            .ok_or("it has no Jacobian document")?;
        Ok((doc.lowering(&self.name)?, self.points.clone()))
    }

    /// Its held inputs' documents (spec/plan.md §5.4.1, D165, D177, D178),
    /// or `None` when it holds nothing.
    #[cfg(feature = "xla")]
    pub(crate) fn held_lowering(&self) -> Result<Option<crate::xla_step::HeldLowering>, String> {
        let Some(h) = &self.held else {
            return Ok(None);
        };
        Ok(Some(h.lowering(&self.name)?))
    }

    /// The band points whose row and column DOFs are both in `dofs`
    /// (ascending), as [`points_among`] gives them.
    fn points_in(&self, dofs: &[usize]) -> Vec<(usize, usize, usize)> {
        let by_row = self.by_row.get_or_init(|| points_by_row(&self.points));
        points_among(&self.points, by_row, dofs)
    }

    /// Inside a [`CellScope`] where the Jacobian document is evaluated at
    /// the scope's cells, the entries of `all` (from
    /// [`points_in`](Self::points_in) over `dofs`) whose row lies at one of
    /// those cells, in the order of `all`: the document's values elsewhere
    /// are unspecified, and the caller reads only the scope's rows (a
    /// solve's blocks still iterating, D256; a team part's cells, D217).
    /// The entries by cell over the scope's sets are kept in `kept` (a solve
    /// node's selection), so a call visits only its own cells' entries.
    /// When the operator's states have no cells over the scope's sets,
    /// returns `None` and the caller visits every entry of `all`.
    fn scoped_entries<'a>(
        &self,
        dofs: &[usize],
        all: &'a [JacobianEntry],
        kept: Option<&crate::operator::EntrySelection>,
        (scope, cells): &ResolvedScope,
    ) -> Option<ScopedEntries<'a>> {
        let sets = &scope.sets;
        let build = || -> Option<Arc<crate::operator::CellEntries>> {
            let extents = self.cell_extents(sets)?;
            let row_cell = <Self as Operator<f64>>::cells_over(self, dofs, sets)?;
            let mut by: HashMap<usize, Vec<JacobianEntry>> = HashMap::new();
            for &(i, a, b) in all {
                by.entry(row_cell[a]).or_default().push((i, a, b));
            }
            Some(Arc::new(crate::operator::CellEntries {
                extents,
                cells: by,
            }))
        };
        let index = match kept {
            Some(sel) => {
                let mut list = sel.by_cell.lock().unwrap_or_else(|e| e.into_inner());
                match list.iter().find(|(s, _)| s[..] == sets[..]) {
                    Some((_, c)) => c.clone(),
                    None => {
                        let c = build();
                        list.push((Arc::clone(sets), c.clone()));
                        c
                    }
                }
            }
            None => build(),
        }?;
        if cells.len() == index.extents.len() {
            let pos = cell_position(&index, cells)?;
            return Some(ScopedEntries::Cell(index, pos));
        }
        entries_at_cells(all, &index, cells).map(ScopedEntries::Cells)
    }

    /// The extents along the cell axes `axes` of the operator's states that
    /// hold them, when they agree (as [`Operator::cells_over`] requires).
    fn cell_extents(&self, axes: &[String]) -> Option<Vec<usize>> {
        let mut out: Option<Vec<usize>> = None;
        for ((_, ext), shape) in self.states.iter().zip(&self.shapes) {
            let e: Option<Vec<usize>> = axes
                .iter()
                .map(|a| {
                    shape
                        .iter()
                        .position(|s| s == a)
                        .and_then(|d| ext.get(d).copied())
                })
                .collect();
            let Some(e) = e else { continue };
            match &out {
                None => out = Some(e),
                Some(o) if *o == e => {}
                _ => return None,
            }
        }
        out
    }

    /// The Jacobian's entries over `dofs` at the current scope, in point
    /// order, handed to `f`; NaN where the document cannot be evaluated.
    fn entries_at<T: Scalar>(
        &self,
        dofs: &[usize],
        kept: Option<&crate::operator::EntrySelection>,
        u: &[T],
        p: &[f64],
        t: f64,
        f: &mut dyn FnMut(usize, usize, T),
    ) {
        let all = match kept {
            Some(selection) => Cow::Borrowed(
                selection
                    .whole
                    .get_or_init(|| self.points_in(dofs))
                    .as_slice(),
            ),
            None => Cow::Owned(self.points_in(dofs)),
        };
        let doc = self.jac_doc(p);
        let scoped = doc.scope_cells();
        let at = scoped
            .as_ref()
            .and_then(|scope| self.scoped_entries(dofs, &all, kept, scope));
        let at = at.as_deref().unwrap_or(&all);
        let done = doc.eval_resolved_scope(u, p, t, scoped, |du| {
            for &(i, a, b) in at {
                f(a, b, T::from_f64(du[self.points[i].0]));
            }
        });
        if let Err(e) = done {
            self.record("Jacobian", e);
            for &(_, a, b) in at {
                f(a, b, T::from_f64(f64::NAN));
            }
        }
    }

    /// For `static_block_lu` (D246) on a `block_diagonal` leaf over `dofs`
    /// with `ncells` cells: the operator's recorded elimination order of the
    /// leaf's variables that it holds (each the variable's index in the
    /// leaf, `dofs` being species-major, §8.3), and the entries `(row, col)`
    /// of a cell's block that its Jacobian can fill. `None` when the
    /// operator records no `block_diagonal` order.
    pub(crate) fn static_block(&self, dofs: &[usize], ncells: usize) -> Option<StaticBlock> {
        if self.block_order.is_empty() || ncells == 0 {
            return None;
        }
        let order = self
            .block_order
            .iter()
            .filter_map(|r| {
                let k = dofs.partition_point(|&d| d < r.start);
                (k < dofs.len() && dofs[k] < r.end).then_some(k / ncells)
            })
            .collect();
        let edges = self
            .points_in(dofs)
            .into_iter()
            .map(|(_, lr, lc)| (lr / ncells, lc / ncells))
            .collect();
        Some((order, edges))
    }

    fn leaf_points<'a>(
        &'a self,
        dofs: &'a [usize],
    ) -> impl Iterator<Item = (usize, usize, usize)> + 'a {
        self.points_in(dofs)
            .into_iter()
            .map(|(i, lr, lc)| (self.points[i].0, lr, lc))
    }

    fn assemble<T: Scalar>(&self, u: &[T], p: &[f64], t: f64, mut scatter: JacScatter<'_, T>) {
        let done = self.jac_doc(p).eval(u, p, t, |du| {
            scatter.add(|k| T::from_f64(du[k]));
            self.note_bands(du);
        });
        if let Err(e) = done {
            self.record("Jacobian", e);
            scatter.add(|_| T::from_f64(f64::NAN));
        }
    }

    /// This operator's key among kept Jacobian values.
    fn bands_key(&self) -> usize {
        self as *const Self as usize
    }

    /// Offers the Jacobian document's values at the band points to a replay
    /// that keeps them for the adjoint.
    fn note_bands(&self, du: &[f64]) {
        crate::kept_steps::note_bands(self.bands_key(), || {
            self.points.iter().map(|&(k, _, _)| du[k]).collect()
        });
    }

    pub(crate) fn jac_column<T: Scalar>(
        &self,
        column: (&Arc<ColumnLayout>, &mut [T]),
        leaf_dofs: Option<&[usize]>,
        u: &[T],
        p: &[f64],
        t: f64,
        cache: &mut Option<ColumnPoints>,
    ) {
        let (layout, data) = column;
        let scatter = match leaf_dofs {
            Some(dofs) => JacScatter::column(layout, data, cache, || self.leaf_points(dofs)),
            None => JacScatter::column(layout, data, cache, || self.points.iter().copied()),
        };
        self.assemble(u, p, t, scatter);
    }

    /// Assemble into certified block-reduction slots. With unsupported points or
    /// layouts, use the ordinary indexed path and its value-dependent checks.
    pub(crate) fn jac_reduced<T: Scalar>(
        &self,
        matrix: &mut SparseBlockMatrix<T>,
        leaf_dofs: Option<&[usize]>,
        u: &[T],
        p: &[f64],
        t: f64,
        cache: &mut ReducedScatter,
    ) -> bool {
        let scatter = match leaf_dofs {
            Some(dofs) => matrix.prepare_scatter(cache, || self.leaf_points(dofs)),
            None => matrix.prepare_scatter(cache, || self.points.iter().copied()),
        };
        let Some(scatter) = scatter else {
            return false;
        };
        self.assemble(u, p, t, JacScatter::Reduced(scatter));
        true
    }

    /// Assemble into sparse blocks with dense storage, resolving offsets once per layout.
    pub(crate) fn jac_dense_blocks<T: Scalar>(
        &self,
        matrix: &mut SparseBlockMatrix<T>,
        leaf_dofs: Option<&[usize]>,
        u: &[T],
        p: &[f64],
        t: f64,
        cache: &mut Option<BlockOffsets>,
    ) -> bool {
        let Some(layout) = matrix.block_layout() else {
            return false;
        };
        if cache.as_ref().is_none_or(|(l, _)| !Arc::ptr_eq(l, layout)) {
            let offsets = match leaf_dofs {
                Some(dofs) => matrix.dense_offsets(|| self.leaf_points(dofs)),
                None => matrix.dense_offsets(|| self.points.iter().copied()),
            };
            *cache = offsets.map(|o| (Arc::clone(layout), o));
        }
        let Some((_, offsets)) = cache else {
            return false;
        };
        self.assemble(u, p, t, JacScatter::Offsets(matrix, offsets));
        true
    }

    /// Assemble into blocks of one fixed pattern, resolving offsets once per
    /// pattern. With a point outside it, use the ordinary indexed path and its
    /// value-dependent check.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn jac_static_blocks<T: Scalar>(
        &self,
        (ncells, pattern, data): (usize, &Arc<StaticBlockPattern>, &mut [T]),
        leaf_dofs: Option<&[usize]>,
        u: &[T],
        p: &[f64],
        t: f64,
        cache: &mut Option<StaticOffsets>,
    ) -> bool {
        if (cache.as_ref()).is_none_or(|(q, n, _)| !Arc::ptr_eq(q, pattern) || *n != ncells) {
            let offsets = match leaf_dofs {
                Some(dofs) => pattern.offsets(ncells, self.leaf_points(dofs)),
                None => pattern.offsets(ncells, self.points.iter().copied()),
            };
            *cache = Some((Arc::clone(pattern), ncells, offsets));
        }
        let Some((_, _, Some(offsets))) = cache else {
            return false;
        };
        self.assemble(u, p, t, JacScatter::Static(data, offsets));
        true
    }

    /// The shifted documents when `p` carries shifts (spec/methods.md §16.2).
    fn shifted(&self, p: &[f64]) -> Option<&Switching> {
        self.switching.as_ref().filter(|s| p.len() > s.n_params)
    }
    /// Product `kind` in its shifted form when `p` carries shifts and the
    /// product's document compares a site; `Ok(None)` for the plan's own.
    fn shifted_product(&self, kind: &str, p: &[f64]) -> Result<Option<&ShiftedKind>, String> {
        let Some(s) = self.shifted(p) else {
            return Ok(None);
        };
        match s.products.get(kind) {
            Some(sp) => sp.get(),
            None => Err(format!(
                "no shifted {kind} product, which its switching surfaces need \
                 (spec/methods.md §16.7)"
            )),
        }
    }

    /// The right-hand-side document a call with `p` evaluates.
    fn rhs_doc(&self, p: &[f64]) -> &Document {
        self.shifted(p)
            .and_then(|s| s.rhs.as_ref())
            .unwrap_or(&self.rhs)
    }
    /// The Jacobian document a call with `p` evaluates.
    fn jac_doc(&self, p: &[f64]) -> &Document {
        self.shifted(p)
            .and_then(|s| s.jac.as_ref())
            .or(self.jacobian.as_ref())
            .expect("an operator without a Jacobian document provides no Jacobian call (D151)")
    }

    /// Records the first evaluation fault.
    fn record(&self, doc: &str, e: String) {
        crate::switching::note_fault(|| format!("operator {}: its {doc} document: {e}", self.name));
        crate::lanes::record_fault(&self.fault, || format!("its {doc} document: {e}"));
    }

    /// `out += J v` (`transpose` false) or `out += Jᵀ v` from the assembled
    /// band entries.
    fn jprod<T: Scalar>(
        &self,
        out: &mut [T],
        u: &[T],
        p: &[f64],
        t: f64,
        v: &[T],
        transpose: bool,
    ) {
        let popped = self.acc.lock().expect("accumulator pool").pop();
        let mut acc = popped.unwrap_or_default();
        acc.clear();
        acc.resize(out.len(), 0.0);
        // Each output's contributions are summed in f64, then added into
        // out once.
        let kept = transpose
            && crate::kept_steps::given(self.bands_key(), |values| {
                for (&(_, r, c), &a) in self.points.iter().zip(values) {
                    acc[c] += a * v[r].to_f64();
                }
            })
            .is_some();
        let eval = |acc: &mut Vec<f64>| {
            self.jac_doc(p).eval(u, p, t, |du| {
                for &(k, r, c) in &self.points {
                    if transpose {
                        acc[c] += du[k] * v[r].to_f64();
                    } else {
                        acc[r] += du[k] * v[c].to_f64();
                    }
                }
            })
        };
        let done = if kept { Ok(()) } else { eval(&mut acc) };
        if let Err(e) = done {
            // A fault of EarthSciAST's evaluation makes the product NaN,
            // which the leaf's step rejects.
            self.record("Jacobian", e);
            for &(_, r, c) in &self.points {
                acc[if transpose { c } else { r }] = f64::NAN;
            }
        }
        for (o, a) in out.iter_mut().zip(&acc) {
            if *a != 0.0 {
                *o += T::from_f64(*a);
            }
        }
        self.acc.lock().expect("accumulator pool").push(acc);
    }
}

impl<T: Scalar> Operator<T> for PlannedOperator {
    fn name(&self) -> &str {
        &self.name
    }
    fn structure(&self) -> Structure {
        self.structure
    }
    fn depends_on_t(&self) -> bool {
        self.depends_on_t
    }
    fn linear_in_u(&self) -> bool {
        self.linear_in_u
    }
    fn writes(&self) -> Vec<usize> {
        self.writes.clone()
    }
    fn writes_among(&self, dofs: &[usize]) -> Vec<usize> {
        dofs.iter()
            .copied()
            .filter(|j| self.writes.binary_search(j).is_ok())
            .collect()
    }
    fn structure_over(&self, dofs: &[usize], _n_model: usize) -> Result<Structure, String> {
        // §8.3: block_diagonal when every operator of the leaf has a
        // structure.block of class block_diagonal and the leaf's own state variables (those
        // with a DOF in `dofs`) are all arrays of one shape (ncells its
        // cells) or all scalars (ncells = 1), n being their number. The
        // model's other states do not matter.
        if !self.blockable {
            return Ok(Structure::Dense);
        }
        // Each state must have the same shape and contribute the same cells.
        // A grouped subcycle (D196) can contribute a subset of those cells.
        // In canonical order the leaf is still species-major: leaf index
        // k·ncells + c is cell c of the k-th state.
        let mut layout: Option<(&[usize], usize, &[usize])> = None;
        let mut covered = 0;
        let mut n = 0;
        for (start, ext) in &self.states {
            let len: usize = ext.iter().product();
            let lo = dofs.partition_point(|&j| j < *start);
            let hi = dofs.partition_point(|&j| j < start + len);
            if lo == hi {
                continue;
            }
            let cells = &dofs[lo..hi];
            let (shape, first_start, first_cells) = *layout.get_or_insert((ext, *start, cells));
            if ext.as_slice() != shape
                || cells.len() != first_cells.len()
                || (cells.len() != len
                    && !cells
                        .iter()
                        .map(|&j| j - *start)
                        .eq(first_cells.iter().map(|&j| j - first_start)))
            {
                return Ok(Structure::Dense);
            }
            covered += cells.len();
            n += 1;
        }
        let Some((_, _, first_cells)) = layout else {
            return Ok(Structure::Dense);
        };
        if covered != dofs.len() {
            return Ok(Structure::Dense);
        }
        let ncells = first_cells.len();
        // The operator's Jacobian entries in the leaf stay inside their cell.
        for (i, lr, lc) in self.points_in(dofs) {
            if lr % ncells != lc % ncells {
                let (_, r, c) = self.points[i];
                return Err(format!(
                    "structure.block, but its band entry ({r}, {c}) joins two cells \
                     (operator-interface.md §8.3)"
                ));
            }
        }
        Ok(Structure::BlockDiagonal { ncells, n })
    }
    fn locality_class(&self) -> Option<&str> {
        Some(&self.class)
    }
    fn column_over(&self, dofs: &[usize]) -> Option<ColumnOver> {
        // D131's uniform columns: every variable of one shape, its vertical
        // dimension preceded by horizontal ones only, no other axes.
        let ColumnVariables { axis, ncols, vars } =
            <Self as Operator<T>>::column_variables(self, dofs)?;
        let uniform = |v: &ColumnVar| -> Option<(usize, usize)> {
            let at = v.dims.iter().position(|d| d.1 == ColumnAxis::Vertical)?;
            if v.dims.iter().any(|d| d.1 == ColumnAxis::Other) {
                return None;
            }
            Some((v.dims[at].0, v.dims[..at].iter().map(|d| d.0).product()))
        };
        let first = uniform(vars.first()?)?;
        vars.iter()
            .all(|v| uniform(v) == Some(first))
            .then_some(ColumnOver {
                axis,
                ncols,
                n: vars.len(),
                nv: first.0,
                stride: first.1,
            })
    }
    fn column_variables(&self, dofs: &[usize]) -> Option<ColumnVariables> {
        // §8.3, D131, D153, D191: the state variables at `dofs`, whole, each
        // holding the axis or a face set of it at one dimension at most and
        // the same horizontal index sets of the same extents; at least one
        // holds the axis.
        let cs = self.column.as_ref()?;
        let mut horizontal: Option<Vec<(&str, usize)>> = None;
        let mut vars = Vec::new();
        let (mut whole, mut levels) = (0, false);
        for ((start, ext), shape) in self.states.iter().zip(&self.shapes) {
            let len: usize = ext.iter().product();
            let lo = dofs.partition_point(|&j| j < *start);
            let hi = dofs.partition_point(|&j| j < start + len);
            if hi == lo {
                continue;
            }
            if shape.len() != ext.len() {
                return None;
            }
            let mut dims = Vec::with_capacity(ext.len());
            let mut h = Vec::new();
            for (a, &e) in shape.iter().zip(ext) {
                let role = if cs.vertical.contains(a) {
                    ColumnAxis::Vertical
                } else if cs.other.contains(a) {
                    ColumnAxis::Other
                } else {
                    h.push((a.as_str(), e));
                    ColumnAxis::Horizontal
                };
                dims.push((e, role));
            }
            match dims.iter().filter(|d| d.1 == ColumnAxis::Vertical).count() {
                0 => {}
                1 => levels = true,
                _ => return None,
            }
            match &horizontal {
                None => horizontal = Some(h),
                Some(h0) if *h0 == h => {}
                _ => return None,
            }
            vars.push(ColumnVar {
                start: *start,
                dims,
            });
            whole += len;
        }
        if !levels || whole != dofs.len() {
            return None;
        }
        Some(ColumnVariables {
            axis: cs.axis.clone(),
            ncols: horizontal?.iter().map(|h| h.1).product(),
            vars,
        })
    }
    fn cell_axes(&self) -> Option<Option<Vec<String>>> {
        self.cell_axes.clone()
    }
    fn residual_is_cell_local(&self, sets: &[String]) -> bool {
        self.held.is_none() && self.switching.is_none() && self.rhs.has_cells_over(sets)
    }
    fn evaluates_at_cells(&self, sets: &[String]) -> bool {
        // D256: the residual (right-hand-side) and Jacobian documents, as
        // a solve evaluates them; a document with held inputs or switching
        // surfaces is evaluated over the whole domain.
        <Self as Operator<T>>::residual_is_cell_local(self, sets)
            && self
                .jacobian
                .as_ref()
                .is_none_or(|j| j.has_cells_over(sets))
    }
    fn cells_over(&self, dofs: &[usize], axes: &[String]) -> Option<Vec<usize>> {
        // §8.3, D179: every state variable at `dofs` holding each cell axis
        // at one dimension, with the same extents along them. A variable
        // need not be whole: a leaf restricted to a subcycle's group (D196)
        // holds the group's elements, its blocks the group's cells.
        let mut cells = Vec::with_capacity(dofs.len());
        let mut cext: Option<Vec<usize>> = None;
        for ((start, ext), shape) in self.states.iter().zip(&self.shapes) {
            let len: usize = ext.iter().product();
            let lo = dofs.partition_point(|&j| j < *start);
            let hi = dofs.partition_point(|&j| j < start + len);
            if hi == lo {
                continue;
            }
            if shape.len() != ext.len() {
                return None;
            }
            let mut at = Vec::with_capacity(axes.len());
            for a in axes {
                let mut d = (0..shape.len()).filter(|&i| shape[i] == *a);
                let first = d.next()?;
                if d.next().is_some() {
                    return None;
                }
                at.push(first);
            }
            let e: Vec<usize> = at.iter().map(|&d| ext[d]).collect();
            match &cext {
                None => cext = Some(e),
                Some(c) if *c == e => {}
                _ => return None,
            }
            // Element f (column-major over `ext`) lies in the cell its
            // indices along the cell axes give, column-major over them.
            for f in dofs[lo..hi].iter().map(|&j| j - start) {
                let (mut rest, mut idx) = (f, vec![0; ext.len()]);
                for (i, &n) in ext.iter().enumerate() {
                    idx[i] = rest % n;
                    rest /= n;
                }
                let (mut cell, mut stride) = (0, 1);
                for &d in &at {
                    cell += idx[d] * stride;
                    stride *= ext[d];
                }
                cells.push(cell);
            }
        }
        (cells.len() == dofs.len()).then_some(cells)
    }
    fn band_entries(&self) -> Vec<(usize, usize)> {
        self.points.iter().map(|&(_, r, c)| (r, c)).collect()
    }
    fn reads(&self) -> Option<Vec<usize>> {
        Some(self.reads.clone())
    }
    fn switches(&self) -> Vec<usize> {
        let mut slots = Vec::new();
        if let Some(s) = &self.switching {
            s.for_each_point(s.scoped_cells().as_ref(), |slot, _, _| slots.push(slot));
        }
        slots
    }
    fn switch_zero_sides(&self) -> Vec<(usize, i8)> {
        self.switching
            .as_ref()
            .map(|s| {
                s.sites
                    .iter()
                    .zip(&s.zero)
                    .flat_map(|(site, &z)| (site.slot..site.slot + site.cells).map(move |k| (k, z)))
                    .collect()
            })
            .unwrap_or_default()
    }
    fn switch_state_free(&self) -> Vec<(usize, bool)> {
        self.switching
            .as_ref()
            .map(Switching::state_free_points)
            .unwrap_or_default()
    }
    fn switching(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64) {
        let Some(s) = &self.switching else {
            return;
        };
        let scope = s.scoped_cells();
        let done = s.g.eval_with_scope(u, p, t, scope.is_some(), |du| {
            s.for_each_point(scope.as_ref(), |slot, off, _| out[slot] = du[off]);
        });
        if let Err(e) = done {
            self.record("switching", e);
            s.for_each_point(scope.as_ref(), |slot, _, _| out[slot] = f64::NAN);
        }
    }
    fn forcing_refresh_times(&self) -> Vec<f64> {
        // The run's epochs are shared by every operator that reads data
        // (§8.4.3); one that reads none adds no stops.
        if self.rhs.reads_data()
            || self.jacobian.as_ref().is_some_and(Document::reads_data)
            || self.time.as_ref().is_some_and(|(doc, _)| doc.reads_data())
            || self
                .invariant
                .as_ref()
                .is_some_and(|inv| inv.eval.resid.reads_data())
            || self
                .held
                .as_ref()
                .is_some_and(|held| held.values.reads_data())
        {
            self.rhs.timeline.refresh_times().to_vec()
        } else {
            Vec::new()
        }
    }
    fn provides_jac_over(&self, dofs: &[usize]) -> bool {
        // A split_jacobian document gives the columns of the operator's own
        // writes (spec/plan.md §6.2). Search the written variables' ranges,
        // whose number does not grow with grid size.
        self.jacobian.is_some()
            && (!self.split_jacobian
                || dofs.iter().all(|&d| {
                    let i = self
                        .rhs_writes
                        .partition_point(|&(start, _, len)| start + len <= d);
                    self.rhs_writes
                        .get(i)
                        .is_some_and(|&(start, _, _)| start <= d)
                }))
    }
    fn provides(&self, call: Call) -> bool {
        // ft from the time-derivative document (or zero for an operator
        // that does not depend on t, §8.3, D102); vjp_p from the parameter
        // product, the second-order calls from the second-order products
        // (§6.6, D130).
        match call {
            Call::Rhs => true,
            Call::JvpU | Call::VjpU | Call::Jac => self.jacobian.is_some() && !self.split_jacobian,
            Call::Ft => !self.depends_on_t || self.time.is_some(),
            Call::VjpP => self.vjp.is_some(),
            Call::HessU => self.hvp.contains_key("hess_u"),
            Call::HessP => self.hvp.contains_key("hess_p"),
            Call::FtVjpU => self.hvp.contains_key("ft_vjp_u"),
            Call::FtVjpP => self.hvp.contains_key("ft_vjp_p"),
        }
    }
    fn fault(&self) -> Option<String> {
        crate::lanes::fault(&self.fault)
    }
    fn fixed_parameters(&self) -> &[(usize, f64, String)] {
        &self.fixed
    }
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn holds(&self) -> bool {
        self.held.is_some()
    }
    fn unlocated_switching(&self) -> bool {
        self.unlocated
    }
    fn lags(&self) -> bool {
        self.held.as_ref().is_some_and(|h| h.lag.is_some())
    }
    fn carries(&self) -> bool {
        self.held
            .as_ref()
            .and_then(|h| h.lag.as_ref())
            .is_some_and(|l| l.lagged.iter().any(|e| e.2))
    }
    fn lag(&self, u: &[T], p: &[f64], t: f64, first: bool) {
        let (Some(h), Some(holds)) = (&self.held, StepScope::holds()) else {
            return;
        };
        let Some(l) = &h.lag else { return };
        let id = Arc::as_ptr(h) as usize;
        let Some(cur) = holds.get(id) else {
            self.record(
                "lagged-values",
                "its held inputs were not held at the stage's predictor before its lagged ones (D177)".into(),
            );
            return;
        };
        let now: HeldValues = match h.sample_lagged(u, p, t, &cur) {
            Ok(v) => v.into(),
            Err(e) => {
                self.record("lagged-values", e);
                holds.set(id, None);
                return;
            }
        };
        let take = if first {
            now.clone()
        } else {
            holds.last(id).unwrap_or_else(|| now.clone())
        };
        // The carried ones from the end of the step's last substep, 0 at
        // its first.
        let carried = CarryScope::current().and_then(|c| c.get(id));
        // The held values with the lagged ones replaced: in place when
        // nothing else holds them, which is the usual case once the holds
        // drop theirs, and otherwise a copy.
        let mut next = cur;
        holds.set(id, None);
        let slots = next.unshared();
        for (j, &(i, (_, len), is_carried)) in l.lagged.iter().enumerate() {
            let v = &mut slots[i];
            match (is_carried, carried.as_ref()) {
                (true, None) => {
                    v.clear();
                    v.resize(len, 0.0);
                }
                (true, Some(c)) => {
                    v.clear();
                    v.extend_from_slice(&c[j]);
                }
                (false, _) => {
                    v.clear();
                    v.extend_from_slice(&take[j]);
                }
            }
        }
        holds.set(id, Some(next));
        holds.set_last(id, now);
    }
    fn carry(&self, u: &[T], p: &[f64], t: f64) {
        let (Some(h), Some(holds), Some(store)) =
            (&self.held, StepScope::holds(), CarryScope::current())
        else {
            return;
        };
        let Some(l) = &h.lag else { return };
        if !l.lagged.iter().any(|e| e.2) {
            return;
        }
        let id = Arc::as_ptr(h) as usize;
        let Some(cur) = holds.get(id) else {
            self.record(
                "lagged-values",
                "its held inputs were not held at the stage's predictor before its carried ones (D177)".into(),
            );
            return;
        };
        match h.sample_lagged(u, p, t, &cur) {
            Ok(v) => store.set(id, Some(v.into())),
            Err(e) => {
                self.record("lagged-values", e);
                store.set(id, None);
            }
        }
    }
    fn averaged(&self) -> &[String] {
        self.held
            .as_ref()
            .and_then(|h| h.averaged.as_ref())
            .map_or(&[], |sample| &sample.names)
    }
    fn accumulate(&self, u: &[T], p: &[f64], t: f64) {
        let (Some(h), Some(sums)) = (&self.held, AverageScope::current()) else {
            return;
        };
        let Some(sample) = &h.averaged else { return };
        let id = Arc::as_ptr(h) as usize;
        match sample.sample(h, u, p, t) {
            Ok(v) => {
                let next: Vec<Vec<f64>> = match sums.get(id) {
                    Some(prev) => prev
                        .iter()
                        .zip(v)
                        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect())
                        .collect(),
                    None => v,
                };
                sums.set(id, Some(next.into()));
            }
            Err(e) => {
                self.record("averaged-values", e);
                let nan: Vec<Vec<f64>> = sample
                    .entries
                    .iter()
                    .map(|&(_, (_, len))| vec![f64::NAN; len])
                    .collect();
                sums.set(id, Some(nan.into()));
            }
        }
    }
    fn average(&self, m: usize) {
        let (Some(h), Some(holds)) = (&self.held, StepScope::holds()) else {
            return;
        };
        if h.averaged.is_none() && h.step_start.is_none() {
            return;
        }
        let id = Arc::as_ptr(h) as usize;
        let mut values = vec![Vec::new(); h.names.len()];
        if let Some(sample) = &h.averaged {
            let Some((sums, sum)) =
                AverageScope::current().and_then(|s| s.get(id).map(|sum| (s, sum)))
            else {
                self.record(
                    "averaged-values",
                    "its averaged inputs were not sampled at the end of any substep of the stage (D178)".into(),
                );
                holds.set(id, None);
                return;
            };
            let mf = m as f64;
            for (&(i, _), field) in sample.entries.iter().zip(sum.iter()) {
                values[i] = field.iter().map(|v| v / mf).collect();
            }
            sums.set(id, None);
        }
        if let Some(sample) = &h.step_start {
            let Some(start) = StartScope::current().and_then(|c| c.get(id)) else {
                self.record(
                    "step-start-values",
                    "its step-start inputs were not taken at the start of the step (D181)".into(),
                );
                holds.set(id, None);
                return;
            };
            for (&(i, _), field) in sample.entries.iter().zip(start.iter()) {
                values[i] = field.clone();
            }
        }
        holds.set(id, Some(values.into()));
    }
    fn started(&self) -> &[String] {
        self.held
            .as_ref()
            .and_then(|h| h.step_start.as_ref())
            .map_or(&[], |sample| &sample.names)
    }
    fn start_step(&self, u: &[T], p: &[f64], t: f64) {
        let (Some(h), Some(store)) = (&self.held, StartScope::current()) else {
            return;
        };
        let Some(sample) = &h.step_start else { return };
        let id = Arc::as_ptr(h) as usize;
        match sample.sample(h, u, p, t) {
            Ok(v) => store.set(id, Some(v.into())),
            Err(e) => {
                self.record("step-start-values", e);
                store.set(id, None);
            }
        }
    }
    fn visit_held_key(&self, calls: &[Call], visit: &mut dyn FnMut(&[f64]) -> bool) -> bool {
        let Some(h) = &self.held else { return true };
        let id = Arc::as_ptr(h) as usize;
        let Some(held) = StepScope::holds().and_then(|holds| holds.get(id)) else {
            return false;
        };
        let Some((sets, cells)) = cell_scope() else {
            return held.iter().all(|v| visit(v));
        };
        // No key, so the leaf forms its Jacobian, where the sample is taken
        // over the whole domain or at another group's cell too (D283, D284).
        let scope = self.held_scope(h, &sets, held_calls(calls));
        if scope.whole {
            return false;
        }
        let group = scope.group(h, &cells);
        if group.scope.as_ref().is_none_or(|(_, at)| *at != cells) {
            return false;
        }
        // Where the leaf reads nothing the sample is unspecified (D281).
        let mut inputs = held.iter().zip(group.elements.iter());
        inputs.all(|(v, elements)| match elements {
            Some(es) => es.iter().all(|&e| visit(&v[e..=e])),
            None => visit(v),
        })
    }
    fn hold_first_inputs(&self) -> Option<&[String]> {
        self.held.as_ref().map(|h| h.names.as_slice())
    }
    fn held_reads(&self, calls: &[Call], visit: &mut dyn FnMut(&str, Option<&[usize]>)) -> bool {
        let Some(h) = &self.held else { return true };
        let Some((sets, cells)) = cell_scope() else {
            return false;
        };
        let g = self
            .held_scope(h, &sets, held_calls(calls))
            .group(h, &cells);
        for (name, es) in h.names.iter().zip(g.elements.iter()) {
            visit(name, es.as_deref());
        }
        true
    }
    fn prepare_held(&self, sets: &[String], calls: &[Call]) {
        if let Some(h) = &self.held {
            self.held_scope(h, sets, held_calls(calls));
        }
    }
    fn zero_held(&self, names: &[String]) -> Result<(), Error> {
        let Some(h) = &self.held else { return Ok(()) };
        if !h.names.iter().any(|o| names.contains(o)) {
            return Ok(());
        }
        let Some(holds) = StepScope::holds() else {
            return Err(Error::Run(format!(
                "operator {}: hold_first must run inside a split stage",
                self.name
            )));
        };
        let id = Arc::as_ptr(h) as usize;
        let cur = holds.get(id).ok_or_else(|| {
            let fault = <Self as Operator<T>>::fault(self)
                .map(|fault| format!(" ({fault})"))
                .unwrap_or_default();
            Error::Run(format!(
                "operator {}: hold_first has no stage sample{fault}",
                self.name
            ))
        })?;
        let zeroed: Vec<Vec<f64>> = h
            .names
            .iter()
            .zip(cur.iter())
            .map(|(o, v)| {
                if names.contains(o) {
                    vec![0.0; v.len()]
                } else {
                    v.clone()
                }
            })
            .collect();
        holds.set(id, Some(zeroed.into()));
        Ok(())
    }
    fn hold(&self, u: &[T], p: &[f64], t: f64) {
        self.hold_for(&[Call::Rhs, Call::Jac, Call::Ft], u, p, t);
    }
    fn hold_for(&self, calls: &[Call], u: &[T], p: &[f64], t: f64) {
        if let (Some(h), Some(holds)) = (&self.held, StepScope::holds()) {
            let id = Arc::as_ptr(h) as usize;
            // D209: inside a step-doubling trial, the entries its
            // subcycle's hold names keep the trial's first values.
            let sample = || {
                let Some((sets, cells)) = cell_scope() else {
                    return h.sample_held(u, p, t, None);
                };
                let scope = self.held_scope(h, &sets, held_calls(calls));
                let group = (!scope.whole).then(|| scope.group(h, &cells));
                crate::profile::group_sample(
                    crate::profile::Sample::HeldInputs,
                    group.as_ref().is_none_or(|g| g.scope.is_none()),
                );
                h.sample_held(u, p, t, group.as_deref())
            };
            let current = match TrialHoldScope::take(id, &h.names, sample) {
                Ok(values) => Some(values),
                Err(e) => {
                    self.record("held-values", e);
                    None
                }
            };
            holds.set(id, current);
        }
    }
    fn rhs(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        let doc = self.rhs_doc(p);
        // At a scope's cells only their rows of the result are specified:
        // add only those (the others are never read).
        let rows = doc.scoped_write_runs(&self.rhs_writes);
        let done = doc.eval(u, p, t, |du| {
            let add = |out: &mut [T], &(start, off, len): &(usize, usize, usize)| {
                for (dst, &value) in out[start..start + len].iter_mut().zip(&du[off..off + len]) {
                    *dst += T::from_f64(value);
                }
            };
            match &rows {
                Some(rows) => {
                    for runs in rows {
                        for r in runs.iter() {
                            add(out, r);
                        }
                    }
                }
                None => {
                    for r in &self.rhs_writes {
                        add(out, r);
                    }
                }
            }
        });
        if let Err(e) = done {
            // NaN, which the leaf's step rejects.
            self.record("right-hand-side", e);
            for &(start, _, len) in &self.rhs_writes {
                out[start..start + len].fill(T::from_f64(f64::NAN));
            }
        }
    }
    fn jvp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, v: &[T]) {
        self.jprod(out, u, p, t, v, false)
    }
    fn hess_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]) {
        self.hvp_into("hess_u", out, u, p, t, Self::pairs_f64(mu));
    }
    fn hess_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, mu: &[MuPair<'_, T>]) {
        self.second_order("hess_p", out, u, p, t, Self::pairs_f64(mu));
    }
    fn ft_vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, nu: &[T]) {
        let pairs = vec![(nu.iter().map(|v| v.to_f64()).collect(), vec![1.0])];
        self.hvp_into("ft_vjp_u", out, u, p, t, pairs);
    }
    fn ft_vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, nu: &[T]) {
        let pairs = vec![(nu.iter().map(|v| v.to_f64()).collect(), vec![1.0])];
        self.second_order("ft_vjp_p", out, u, p, t, pairs);
    }
    fn forcing_active(&self) -> bool {
        self.rhs.timeline.adjoint.current().is_some()
    }
    fn forcing_cotangent(
        &self,
        kind: crate::operator::ForcingKind,
        u: &[T],
        p: &[f64],
        t: f64,
        x: &[&[T]],
    ) {
        use crate::operator::ForcingKind;
        let tl = &self.rhs.timeline;
        let Some(a) = tl.adjoint.current() else {
            return;
        };
        let Some(mut h) = self.fprod.get(kind.document()) else {
            // The planner gives a product to every operator that reads a
            // matched parameter (spec/plan.md §6.6).
            if self
                .rhs
                .prog
                .forcing_slot_names()
                .iter()
                .any(|n| a.wants(n))
            {
                a.fail(format!(
                    "operator {}: the plan gives it no {} product, and it reads a parameter of the forcing gradient",
                    self.name,
                    kind.document()
                ));
            }
            return;
        };
        // A step in a mode of its switching surfaces takes the product in
        // its shifted form (spec/methods.md §16.7, D254), as `vjp_p` does.
        match self.shifted_product(kind.document(), p) {
            Ok(Some(ShiftedKind::Hvp(s))) => h = s,
            Ok(_) => {}
            Err(e) => {
                a.fail(format!("operator {}: {e}", self.name));
                return;
            }
        }
        let f = |v: &[T]| -> Vec<f64> { v.iter().map(|y| y.to_f64()).collect() };
        let pairs: Vec<(Vec<f64>, Vec<f64>)> = match kind {
            ForcingKind::Vjp => vec![(f(x[0]), vec![])],
            ForcingKind::Ft => vec![(f(x[0]), vec![1.0])],
            ForcingKind::Hess => x.chunks(2).map(|c| (f(c[0]), f(c[1]))).collect(),
        };
        let r = h.eval_pairs(&f(u), p, t, &pairs, |du| {
            for (n, off, len, bx) in &h.fout {
                if !a.wants(n) {
                    continue;
                }
                let two = tl.adjoint.records.get(n) == Some(&2);
                a.add(n, tl.epoch_taken(two, t), &du[*off..off + len], bx.as_ref());
            }
        });
        if let Err(e) = r {
            a.fail(format!(
                "operator {}: its {} document: {e}",
                self.name,
                kind.document()
            ));
        }
    }
    fn vjp_p(&self, out: &mut [f64], u: &[T], p: &[f64], t: f64, w: &[T]) {
        let Some(mut pr) = self.vjp.as_ref() else {
            unimplemented!("{}: vjp_p without a parameter product", self.name)
        };
        match self.shifted_product("vjp", p) {
            Ok(Some(ShiftedKind::Vjp(s))) => pr = s,
            Ok(_) => {}
            Err(e) => {
                self.record("parameter product", e);
                out.iter_mut().for_each(|o| *o = f64::NAN);
                return;
            }
        }
        let x: Vec<f64> = u.iter().map(|v| v.to_f64()).collect();
        let wf: Vec<f64> = w.iter().map(|v| v.to_f64()).collect();
        if let Err(e) = crate::algebraic::ProductEval::add(pr, out, &x, p, t, &wf, &[]) {
            // NaN in every parameter cotangent: never mistaken for a gradient.
            self.record("parameter product", e);
            out.iter_mut().for_each(|o| *o = f64::NAN);
        }
    }
    fn vjp_u(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        self.jprod(out, u, p, t, w, true)
    }
    fn state_product(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, w: &[T]) {
        // A plan written before the kind existed has no document: its
        // products go through the Jacobian (spec/plan.md §6.6).
        let Some(base) = self.hvp.get("vjp_u") else {
            return self.jprod(out, u, p, t, w, true);
        };
        let result = self.shifted_product("vjp_u", p).and_then(|shifted| {
            let h = match shifted {
                Some(ShiftedKind::Hvp(h)) => h,
                _ => base,
            };
            h.add_state_product(out, u, p, t, w)
        });
        if let Err(e) = result {
            self.record("vjp_u", e);
            out.fill(T::from_f64(f64::NAN));
        }
    }
    fn jac_over(
        &self,
        out: &mut MatrixStorage<T>,
        dofs: &[usize],
        u: &[T],
        p: &[f64],
        t: f64,
        scratch: &mut JacOverScratch<T>,
    ) {
        // Each band point at the leaf's rows and columns, at its leaf
        // indices; a column outside the leaf is one of its constants. A
        // block_diagonal leaf's points stay inside their cell (checked by
        // structure_over), so either storage takes every point. They depend
        // only on the leaf's DOFs, so they are found at the first call.
        let at = scratch
            .points
            .get_or_insert_with(|| self.leaf_points(dofs).collect());
        self.assemble(u, p, t, JacScatter::Indexed(out, at));
    }
    fn ft(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        let Some((doc, places)) = &self.time else {
            return;
        };
        let doc = self.shifted(p).and_then(|s| s.time.as_ref()).unwrap_or(doc);
        let done = doc.eval(u, p, t, |du| {
            for &(base, start, len) in places {
                for f in 0..len {
                    out[start + f] += T::from_f64(du[base + f]);
                }
            }
        });
        if let Err(e) = done {
            self.record("time-derivative", e);
            for &(_, start, len) in places {
                for f in 0..len {
                    out[start + f] = T::from_f64(f64::NAN);
                }
            }
        }
    }

    fn jac_entries_in(
        &self,
        dofs: &[usize],
        selection: &crate::operator::EntrySelection,
        u: &[T],
        p: &[f64],
        t: f64,
        f: &mut dyn FnMut(usize, usize, T),
    ) {
        self.entries_at(dofs, Some(selection), u, p, t, f);
    }
    fn jac_entries(
        &self,
        dofs: &[usize],
        u: &[T],
        p: &[f64],
        t: f64,
        f: &mut dyn FnMut(usize, usize, T),
    ) {
        self.entries_at(dofs, None, u, p, t, f);
    }

    fn jac(&self, out: &mut MatrixStorage<T>, u: &[T], p: &[f64], t: f64) {
        // A block_diagonal operator's points stay inside their cell (checked
        // when it was built), so either storage takes every point.
        let done = self.jac_doc(p).eval(u, p, t, |du| {
            for &(k, r, c) in &self.points {
                out.add(r, c, T::from_f64(du[k]));
            }
            self.note_bands(du);
        });
        if let Err(e) = done {
            self.record("Jacobian", e);
            for &(_, r, c) in &self.points {
                out.add(r, c, T::from_f64(f64::NAN));
            }
        }
    }
}

/// Sets the budget on the timelines carried by the problem's planned
/// evaluators. The timeline also supplies the budget for documents built
/// on first use.
pub(crate) fn set_document_threads<T: Scalar>(problem: &ToyProblem<T>, threads: usize) {
    let operators = problem
        .operators
        .iter()
        .filter_map(|op| crate::applied::planned(op.as_any()?))
        .map(|op| op.rhs.timeline.document_threads());
    let maps = problem
        .maps
        .iter()
        .filter_map(|op| PlannedMap::of(op.as_ref()))
        .map(|op| op.frozen.resid.timeline.document_threads());
    let frozen = problem
        .limits
        .values()
        .chain(problem.abstols.values())
        .chain(problem.switching.values())
        .chain(
            problem
                .algebraic
                .values()
                .filter_map(|info| info.frozen.as_ref().map(|frozen| &frozen.0)),
        )
        .filter_map(|eval| eval.document_threads());
    let handed = problem
        .handed
        .iter()
        .map(|h| h.eval.resid.timeline.document_threads());
    for budget in operators.chain(maps).chain(frozen).chain(handed) {
        budget.set(threads);
    }
}

/// A plan loaded for running: the problem its operators make and the run
/// config of its resolved schedule and step.
pub struct LoadedPlan<T: Scalar> {
    pub problem: ToyProblem<T>,
    pub run_config: RunConfig,
    /// The run interval the plan was made for (`time`, spec/plan.md §7.2).
    pub tspan: (f64, f64),
    /// The canonical DOFs of each state, by its flattened name, for writing
    /// results in another layout.
    pub state_dofs: BTreeMap<String, Vec<usize>>,
    /// The forcing epochs (spec/operator-interface.md §8.4.3); one empty
    /// epoch for a plan without `forcing`. Its refresh times are the
    /// `forcing_refresh` tstops.
    pub timeline: Arc<ForcingTimeline>,
    /// The plan's initial state for other defaults (D218). The plan loaders
    /// populate it for plans from disk or memory.
    pub initial: Option<InitialStates>,
    /// What EarthSciAST's optimization passes did in the programs and
    /// Problems built for the plan, under the switches of
    /// [`DataOptions::passes`] (D249): each build's pass records
    /// ([`PassTally::builds`]) and their sum ([`PassTally::summary`]).
    /// Builds made later (an initial state with other defaults,
    /// [`InitialStates::with_defaults`]; a shifted product on first use)
    /// add to it.
    pub passes: PassTally,
}

/// The documents of values the other side of a lift takes, by path
/// (spec/plan.md §7.8).
pub(crate) type Crossings = BTreeMap<String, Arc<dyn crate::algebraic::FrozenEval>>;

/// One side of a lifted plan, with the documents it evaluates for the other.
pub(crate) struct LoadedSide<T: Scalar> {
    pub(crate) plan: LoadedPlan<T>,
    pub(crate) crossings: Crossings,
}

/// The program's parameters that EarthSciAST baked into `prob`'s build
/// (for example, because a join key reads them), with their build values and
/// the reasons [`earthsci_ast::remake`] refuses to substitute them (D229).
pub(crate) fn baked_parameters(
    prob: &earthsci_ast::EsmProblem,
    prog: &RhsProgram,
) -> Result<Vec<(String, f64, String)>, String> {
    use earthsci_ast::{Remake, SimulateError};
    let mut left: Vec<_> = prog.parameters().iter().map(|s| &s.name).collect();
    let mut baked = Vec::new();
    while !left.is_empty() {
        let changes = Remake {
            p: left.iter().map(|n| ((*n).clone(), 0.0)).collect(),
            ..Default::default()
        };
        match earthsci_ast::remake(prob, &changes) {
            // One refusal at a time, the first name in order.
            Err(SimulateError::UnsubstitutableBinding { name, class }) => {
                let before = left.len();
                left.retain(|n| **n != name);
                if left.len() == before {
                    break;
                }
                if class.starts_with("baked") {
                    baked.push((name, class));
                }
            }
            _ => break,
        }
    }
    if baked.is_empty() {
        return Ok(Vec::new());
    }
    let values = prog
        .parameter_vector(&HashMap::new())
        .map_err(|e| format!("parameters: {e}"))?;
    Ok(baked
        .into_iter()
        .filter_map(|(name, why)| {
            let i = prog
                .parameters()
                .iter()
                .position(|slot| slot.name == name)?;
            Some((name, values[i], why))
        })
        .collect())
}

fn refuse(op: &str, doc: &str, m: impl std::fmt::Display) -> Error {
    Error::Config(format!(
        "operator {op}: {doc}: {m} (operator-interface.md §8.1)"
    ))
}

/// How a schedule node uses an operator (spec/run-config.md §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// A term operator of a `leaf`, `coupled` or `split_explicit` node.
    Term,
    /// A term operator that appears only in `frozen` entries.
    Frozen,
    /// A map operator (`{"map": op}`, §4.10).
    Map,
    /// An algebraic operator (`{"solve": op}`, §4.10).
    Algebraic,
}

/// Adds `name` in order of first appearance. Direct use supersedes frozen use.
fn add_operator(out: &mut Vec<(String, Role)>, name: &str, role: Role) {
    match out.iter_mut().find(|(n, _)| n == name) {
        Some((_, previous)) if *previous == Role::Frozen => *previous = role,
        Some(_) => {}
        None => out.push((name.to_string(), role)),
    }
}

// Leave invalid leaves to schedule validation and prepare conservatively.
fn uses_jacobian(node: &Value, name: &str) -> bool {
    let Some(tab) = node["alg"].as_str().and_then(tableau) else {
        return true;
    };
    if tab.family != Family::Imex {
        return crate::schedule::has_w_matrix(tab.family, node["theta"].as_f64());
    }
    crate::schedule::imex_parts(node.get("imex"), "")
        .map_or(true, |(implicit, _)| implicit.iter().any(|n| n == name))
}

/// The schedule's operators in order of first use, with their roles and the
/// distinct group scopes (D196) in which a leaf may evaluate each one's
/// Jacobian: neither an explicit leaf nor one it is frozen in does.
fn schedule_operators(
    node: &Value,
    out: &mut Vec<(String, Role)>,
) -> HashMap<String, Vec<Vec<String>>> {
    let mut grouped: HashMap<String, Vec<Vec<String>>> = HashMap::new();
    visit_schedule_operators(node, &mut Vec::new(), &mut |name, role, node, groups| {
        add_operator(out, name, role);
        if role != Role::Frozen && !groups.is_empty() && uses_jacobian(node, name) {
            let sets = grouped.entry(name.to_owned()).or_default();
            for group in groups {
                if !sets.contains(group) {
                    sets.push(group.clone());
                }
            }
        }
    });
    grouped
}

/// Visit uses in tree order, with each leaf's own operators before its frozen ones.
fn visit_schedule_operators(
    node: &Value,
    groups: &mut Vec<Vec<String>>,
    visit: &mut impl FnMut(&str, Role, &Value, &[Vec<String>]),
) {
    match node {
        Value::Object(o) => {
            for (k, v) in o {
                let role = match k.as_str() {
                    "subcycle" => {
                        let sets: Option<Vec<String>> = node["group"].as_array().and_then(|a| {
                            a.iter().map(|s| s.as_str().map(str::to_owned)).collect()
                        });
                        let depth = groups.len();
                        groups.extend(sets);
                        visit_schedule_operators(v, groups, visit);
                        groups.truncate(depth);
                        continue;
                    }
                    // A split_explicit node's body holds its slow and fast
                    // operators (D175), its scalar ones (D178) and its
                    // last stage's (D181).
                    // And its last stage's finishing operators (D183).
                    "leaf" | "coupled" | "slow" | "fast" | "scalar" | "scalar_last"
                    | "finish_last" => Some(Role::Term),
                    // And the maps applied to each of its stages (D184).
                    "map" | "stage_map" => Some(Role::Map),
                    "solve" => Some(Role::Algebraic),
                    // A split_explicit node's first-stage frozen operators
                    // (D186) are frozen ones, added below.
                    "frozen"
                    | "frozen_first"
                    | "bind_dt"
                    | "scalar_bind_dt"
                    | "finish_bind_dt"
                    | "stage_map_bind_dt"
                    | "implicit_after_bind_dt" => continue,
                    // D185: each implicit_after entry's operator, a term;
                    // its `after` is a fast operator listed already.
                    "implicit_after" => {
                        for e in v.as_array().into_iter().flatten() {
                            if let Some(name) = e["op"].as_str() {
                                visit(name, Role::Term, node, groups);
                            }
                        }
                        continue;
                    }
                    _ => None,
                };
                match (role, v) {
                    (Some(r), Value::String(s)) => visit(s, r, node, groups),
                    (Some(r), Value::Array(a)) if a.iter().all(Value::is_string) => {
                        for x in a {
                            visit(x.as_str().expect("a string"), r, node, groups);
                        }
                    }
                    _ => visit_schedule_operators(v, groups, visit),
                }
            }
            // A leaf's frozen operators (D145): names, or every entries.
            for e in node["frozen"].as_array().into_iter().flatten() {
                let name = e.as_str().or_else(|| e["every"].as_str());
                if let Some(name) = name {
                    visit(name, Role::Frozen, node, groups);
                }
            }
            // A split_explicit node's first-stage frozen operators (D186).
            for e in node["frozen_first"].as_array().into_iter().flatten() {
                if let Some(name) = e.as_str() {
                    visit(name, Role::Frozen, node, groups);
                }
            }
        }
        Value::Array(a) => a
            .iter()
            .for_each(|v| visit_schedule_operators(v, groups, visit)),
        _ => {}
    }
}

/// Reads the plan directory `dir` and builds every operator its schedule
/// names (operator-interface.md §8). A plan with `forcing` needs the data
/// options' model: see [`load_plan_with`].
pub fn load_plan<T: Scalar>(dir: &Path) -> Result<LoadedPlan<T>, Error> {
    load_plan_with(dir, &DataOptions::default())
}

/// [`load_plan`], fetching the data of a plan with `forcing` as `data`
/// says (operator-interface.md §8.4). The documents have every array
/// parameter baked in at its value but those the integrator binds itself
/// (increment parameters, gradient fields, held arrays), and setting one is
/// refused (D309): see [`load_plan_with_array_inputs`].
pub fn load_plan_with<T: Scalar>(dir: &Path, data: &DataOptions) -> Result<LoadedPlan<T>, Error> {
    load_plan_from(PlanFiles::Dir(dir, &NO_ARRAY_SLOTS), data)
}

/// [`load_plan_with`], the documents reading the array parameters `names`
/// from run-time slots (EarthSciAST's `runtime_array_parameters`), so that
/// the loaded plan can be run again with other values of them, set by
/// [`ForcingTimeline::set_array_parameter`] on its
/// [`timeline`](LoadedPlan::timeline) (D218). Every other array parameter
/// is baked into the programs at its value, as [`load_plan_with`] bakes
/// them, and setting one is refused (D265); the integrator adds the ones it
/// binds itself (increment parameters, held arrays). A name that no
/// document declares as a shaped parameter with a value and no `update` is
/// refused. The documents compute what they compute with the array
/// parameters folded in, at the values set.
pub fn load_plan_with_array_inputs<T: Scalar, S: AsRef<str>>(
    dir: &Path,
    data: &DataOptions,
    names: impl IntoIterator<Item = S>,
) -> Result<LoadedPlan<T>, Error> {
    let slots = named_slots(names);
    load_plan_from(PlanFiles::Dir(dir, &slots), data)
}

/// The array slots of the host's `names` (D265).
fn named_slots<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> ArraySlots {
    ArraySlots {
        names: names.into_iter().map(|n| n.as_ref().to_string()).collect(),
        fields: Vec::new(),
    }
}

/// Marks the names a solve method's `scale` gives anywhere in `node` as
/// fixed at load (D218).
fn fix_scales(node: &Value, timeline: &ForcingTimeline) {
    match node {
        Value::Object(o) => {
            if let Some(Value::Object(scale)) = o.get("method").and_then(|m| m.get("scale")) {
                for (z, v) in scale {
                    if let Some(name) = v.as_str() {
                        timeline.fix(name, format!("the scale of {z}"));
                    }
                }
            }
            o.values().for_each(|v| fix_scales(v, timeline));
        }
        Value::Array(a) => a.iter().for_each(|v| fix_scales(v, timeline)),
        _ => {}
    }
}

/// [`load_plan`] of a plan held in memory: its files by their paths
/// relative to the plan directory, as
/// [`Planned::files`](earthsci_integrator_planner::Planned::files) gives
/// them. Needs no filesystem, so it serves wasm32. A plan with `forcing` is
/// refused: its data is read from files.
pub fn load_plan_files<T: Scalar>(
    files: &BTreeMap<String, Vec<u8>>,
) -> Result<LoadedPlan<T>, Error> {
    load_plan_files_with(files, &DataOptions::default())
}

/// [`load_plan_files`] with the run-time options of `data`: its compiler
/// and pass switches (D237, D249). A plan held in memory reads no data, so
/// `data`'s model and data locations are not used.
pub fn load_plan_files_with<T: Scalar>(
    files: &BTreeMap<String, Vec<u8>>,
    data: &DataOptions,
) -> Result<LoadedPlan<T>, Error> {
    load_plan_from(PlanFiles::Memory(files, &NO_ARRAY_SLOTS), data)
}

/// [`load_plan_files`] with the documents reading the array parameters
/// `names` from run-time slots, as [`load_plan_with_array_inputs`] (D218,
/// D265).
pub fn load_plan_files_with_array_inputs<T: Scalar, S: AsRef<str>>(
    files: &BTreeMap<String, Vec<u8>>,
    names: impl IntoIterator<Item = S>,
) -> Result<LoadedPlan<T>, Error> {
    load_plan_files_with_array_inputs_and_options(files, &DataOptions::default(), names)
}

/// [`load_plan_files_with_array_inputs`] with the compiler and pass
/// switches of `data`, as in [`load_plan_files_with`].
pub fn load_plan_files_with_array_inputs_and_options<T: Scalar, S: AsRef<str>>(
    files: &BTreeMap<String, Vec<u8>>,
    data: &DataOptions,
    names: impl IntoIterator<Item = S>,
) -> Result<LoadedPlan<T>, Error> {
    let slots = named_slots(names);
    load_plan_from(PlanFiles::Memory(files, &slots), data)
}

/// The gridded fields a run differentiates (spec/adjoint.md §6.3, D279):
/// the array parameters [`DataOptions::fields`] names or matches, and those
/// the `fields:` patterns of the plan's own adjoint (its `output.adjoint`)
/// match. The plan does not say which array parameters are fields
/// (spec/plan.md §7.6): the loader is told.
struct GradientFields {
    /// The names given without a `*`, each of which must be a field.
    exact: Vec<String>,
    /// Every name and pattern (`*` matches any characters).
    patterns: Vec<String>,
}

impl GradientFields {
    fn new(
        data: &DataOptions,
        output: Option<&earthsci_integrator_planner::output::Output>,
    ) -> Self {
        let mut patterns = data.fields.clone();
        let wrt = output
            .and_then(|o| o.adjoint.as_ref())
            .and_then(|a| a["wrt"].as_array());
        patterns.extend(
            wrt.into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter_map(|w| w.strip_prefix("fields:"))
                .map(str::to_string),
        );
        let exact = data
            .fields
            .iter()
            .filter(|f| !f.contains('*'))
            .cloned()
            .collect();
        Self { exact, patterns }
    }

    fn matches(&self, name: &str) -> bool {
        self.patterns
            .iter()
            .any(|pat| crate::schedule::glob(pat, name))
    }

    /// Refuses a field named exactly that is data-fed, or that no document
    /// reads as an array parameter; `found` are the fields the documents
    /// read.
    fn check(
        &self,
        found: &BTreeMap<String, Vec<f64>>,
        forcing: &BTreeMap<String, PlanForcing>,
    ) -> Result<(), String> {
        for x in &self.exact {
            if forcing.contains_key(x) {
                return Err(format!(
                    "field {x} is data-fed: its gradient is the forcing stage's"
                ));
            }
            if !found.contains_key(x) {
                return Err(format!(
                    "field {x}: no derived document reads it as an array parameter"
                ));
            }
        }
        Ok(())
    }
}

/// Each state's extents and its values, column-major.
pub(crate) type StateValues = BTreeMap<String, (Vec<usize>, Vec<f64>)>;

/// The plan's `output`, refused where this build cannot write its streams.
pub(crate) fn planned_output(
    plan: &Value,
    in_memory: bool,
) -> Result<Option<earthsci_integrator_planner::output::Output>, Error> {
    let Some(v) = plan.get("output") else {
        return Ok(None);
    };
    let output = serde_json::from_value(v.clone())
        .map_err(|e| Error::Config(format!("plan output: {e}")))?;
    if !cfg!(all(feature = "zarr-output", not(target_arch = "wasm32"))) {
        return Err(Error::Unimplemented(
            "planned Zarr sinks require the native zarr-output feature".into(),
        ));
    }
    if in_memory {
        return Err(Error::Unimplemented(
            "planned Zarr sinks require loading from the filesystem".into(),
        ));
    }
    Ok(Some(output))
}

/// Where a lifted plan is read from ([`crate::lifted`]).
#[derive(Clone, Copy)]
pub(crate) enum LiftedFiles<'a> {
    Dir(&'a Path),
    Memory(&'a BTreeMap<String, Vec<u8>>),
}

impl<'a> LiftedFiles<'a> {
    fn files(self) -> PlanFiles<'a> {
        match self {
            Self::Dir(dir) => PlanFiles::Dir(dir, &NO_ARRAY_SLOTS),
            Self::Memory(files) => PlanFiles::Memory(files, &NO_ARRAY_SLOTS),
        }
    }

    pub(crate) fn plan(self) -> Result<Value, Error> {
        let text = self.files().read("plan.json").map_err(Error::Config)?;
        serde_json::from_str(&text).map_err(|e| Error::Config(format!("plan.json: {e}")))
    }

    /// The one cell a lifted plan describes (spec/plan.md §7.8), its array
    /// parameters `arrays` held in the parameter vector, with its documents
    /// `crossings`.
    pub(crate) fn cell<T: Scalar>(
        self,
        data: &DataOptions,
        arrays: &[String],
        crossings: &[String],
    ) -> Result<LoadedSide<T>, Error> {
        let part = Part {
            lifts: true,
            arrays,
            crossings,
            following: None,
        };
        load_side(self.files(), data, Some(part))
    }

    /// The plan of the components that are not lifted, as [`cell`](Self::cell).
    pub(crate) fn host<T: Scalar>(
        self,
        data: &DataOptions,
        arrays: &[String],
        crossings: &[String],
        following: &Arc<Following>,
    ) -> Result<LoadedSide<T>, Error> {
        let part = Some(Part {
            lifts: false,
            arrays,
            crossings,
            following: Some(following),
        });
        let all = match self {
            Self::Dir(dir) => return load_side(PlanFiles::Host(dir, &NO_ARRAY_SLOTS), data, part),
            Self::Memory(all) => all,
        };
        let prefix = earthsci_integrator_planner::lift::HOST_DOCUMENTS;
        let own = all.iter().filter_map(|(path, bytes)| {
            Some((
                format!("derived/{}", path.strip_prefix(prefix)?),
                bytes.clone(),
            ))
        });
        let mut files: BTreeMap<String, Vec<u8>> = own.collect();
        let plan = self.plan()?["lifts"][0]["host"].to_string();
        files.insert("plan.json".into(), plan.into_bytes());
        load_side(PlanFiles::Memory(&files, &NO_ARRAY_SLOTS), data, part)
    }

    /// The extents of the frozen states a document declares, by name.
    pub(crate) fn frozen_extents(self, rel: &str) -> Result<BTreeMap<String, Vec<usize>>, Error> {
        let bad = |m: String| Error::Config(format!("{rel}: {m}"));
        let text = self.files().read(rel).map_err(Error::Config)?;
        let doc: Value = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        let component = earthsci_integrator_planner::derived::FROZEN_COMPONENT;
        let variables = doc["models"][component]["variables"].as_object();
        variables
            .into_iter()
            .flatten()
            .map(|(name, v)| {
                let sets = v["shape"].as_array().into_iter().flatten();
                let extent = |s: &Value| {
                    let size = &doc["index_sets"][s.as_str().unwrap_or_default()]["size"];
                    let size = size.as_u64().map(|n| n as usize);
                    size.ok_or_else(|| bad(format!("{name}: the index set {s} has no size")))
                };
                Ok((
                    format!("{component}.{name}"),
                    sets.map(extent).collect::<Result<_, _>>()?,
                ))
            })
            .collect()
    }

    /// The values of a document's states' right-hand sides at the time `t`,
    /// with the document's own defaults.
    pub(crate) fn evaluate(
        self,
        rel: &str,
        data: &DataOptions,
        tspan: (f64, f64),
    ) -> Result<StateValues, Error> {
        let docs = PlanDocs::new(self.files(), Builds::new(data), BTreeSet::new());
        let run = || -> Result<_, String> {
            let (_, prog) = docs.build_program(rel, tspan)?;
            let dofs = program_dofs(&prog, |_| false);
            let prog = Program::from_program(prog, &dofs)?;
            let values = prog.eval(&dofs, &vec![0.0; dofs.n], tspan.0, &Forcing::empty())?;
            Ok(dofs
                .states
                .iter()
                .map(|(name, (at, ext))| {
                    let n: usize = ext.iter().product();
                    (name.clone(), (ext.clone(), values[*at..at + n].to_vec()))
                })
                .collect())
        };
        run().map_err(|e| Error::Config(format!("{rel}: {e}")))
    }
}

/// Refuses a plan with a precision role this runtime does not implement
/// (spec/plan.md §7.5, D307), naming the first by node, then role.
fn check_plan_precision(plan: &Value) -> Result<(), Error> {
    let nodes: BTreeMap<_, _> = plan["precision"]
        .as_object()
        .into_iter()
        .flatten()
        .collect();
    for (node, roles) in nodes {
        let roles: BTreeMap<_, _> = roles.as_object().into_iter().flatten().collect();
        if let Some((role, v)) = roles.into_iter().find(|(_, v)| *v != "f64") {
            let v = v.as_str().map_or_else(|| v.to_string(), str::to_string);
            return Err(Error::Unimplemented(format!(
                "precision {role} = {v} on node {node}: {}",
                crate::F64_ONLY
            )));
        }
    }
    Ok(())
}

/// The top-level entries of a plan this runtime knows (spec/plan.md §3), in
/// code-point order. A plan with another one is refused (D305): what the
/// entry asks for would otherwise be left out without a word.
pub const PLAN_ENTRIES: [&str; 20] = [
    "backend",
    "checkpoint_schedule",
    "derived",
    "esm_integrator",
    "forcing",
    "gradient_output",
    "handed",
    "initial_condition",
    "inputs",
    "kept",
    "lifts",
    "operators",
    "output",
    "partition",
    "precision",
    "restart",
    "schedule",
    "step",
    "time",
    "validation",
];

/// Refuses a plan with a top-level entry this runtime does not know, naming
/// the first in code-point order.
fn check_plan_entries(entries: &serde_json::Map<String, Value>) -> Result<(), Error> {
    let unknown = entries
        .keys()
        .filter(|k| !PLAN_ENTRIES.contains(&k.as_str()))
        .min();
    match unknown {
        Some(k) => Err(Error::Config(format!(
            "plan_entry_unknown: plan.json has the top-level entry `{k}`, which this runtime does not know"
        ))),
        None => Ok(()),
    }
}

/// One side of a lifted plan (spec/plan.md §7.8).
#[derive(Clone, Copy)]
struct Part<'a> {
    /// Whether its plan is the one that holds the entry `lifts`.
    lifts: bool,
    /// The array parameters to hold in the parameter vector.
    arrays: &'a [String],
    /// The documents of values the other side takes.
    crossings: &'a [String],
    /// The values of the other side that follow the state.
    following: Option<&'a Arc<Following>>,
}

/// Loads a plan, or with `part` one side of a lifted plan.
fn load_plan_from<T: Scalar>(
    src: PlanFiles<'_>,
    data: &DataOptions,
) -> Result<LoadedPlan<T>, Error> {
    load_side(src, data, None).map(|side| side.plan)
}

/// [`load_plan_from`] of one side of a lifted plan.
fn load_side<T: Scalar>(
    src: PlanFiles<'_>,
    data: &DataOptions,
    part: Option<Part<'_>>,
) -> Result<LoadedSide<T>, Error> {
    if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f64>() {
        return Err(Error::Unimplemented(format!(
            "state scalar {}: {}",
            T::NAME,
            crate::F64_ONLY
        )));
    }
    load_plan_impl(src, data, part, check_plan_precision)
}

#[cfg(feature = "field-work-test")]
#[doc(hidden)]
pub fn load_field_work_plan<T: Scalar>(
    dir: &Path,
    data: &DataOptions,
) -> Result<LoadedPlan<T>, Error> {
    let side = load_plan_impl(PlanFiles::Dir(dir, &NO_ARRAY_SLOTS), data, None, |_| Ok(()))?;
    Ok(side.plan)
}

fn load_plan_impl<T: Scalar>(
    src: PlanFiles<'_>,
    data: &DataOptions,
    part: Option<Part<'_>>,
    check_precision: fn(&Value) -> Result<(), Error>,
) -> Result<LoadedSide<T>, Error> {
    let cfg = |m: String| Error::Config(m);
    let text = src.read("plan.json").map_err(cfg)?;
    let plan: Value = serde_json::from_str(&text).map_err(|e| cfg(format!("plan.json: {e}")))?;
    let Some(entries) = plan.as_object() else {
        return Err(cfg("plan.json is not a JSON object".into()));
    };
    let version = plan["esm_integrator"].as_str();
    if version == Some(crate::SPEC_VERSION) && entries.contains_key("lifts") {
        return Err(cfg("plan.json: lifts requires esm_integrator 0.2.0".into()));
    }
    let lifts = part.is_some_and(|p| p.lifts);
    if !lifts && (version == Some(LIFTS_VERSION) || plan.get("lifts").is_some()) {
        return Err(cfg(
            "plan.json: the plan describes one cell of a lifted component (its entry lifts, spec/plan.md §7.8): load it with earthsci_integrator::lifted".into(),
        ));
    }
    let expected = if lifts {
        LIFTS_VERSION
    } else {
        crate::SPEC_VERSION
    };
    if version != Some(expected) {
        return Err(cfg(format!(
            "plan.json: esm_integrator {} is not {expected}",
            plan["esm_integrator"]
        )));
    }
    check_plan_entries(entries)?;
    check_precision(&plan)?;
    let tspan = match (plan["time"]["start"].as_f64(), plan["time"]["end"].as_f64()) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(cfg("plan.json: no time interval".into())),
    };
    // The streams of a lifted plan hold the whole field, not a cell's states:
    // `lifted` opens them (spec/plan.md §7.8).
    let output = match lifts {
        true => None,
        false => planned_output(&plan, matches!(src, PlanFiles::Memory(..)))?,
    };
    let schedule = Node::parse_schedule(&plan["schedule"])?.root;
    let mut increment_params = BTreeSet::new();
    schedule.increment_parameters(&mut increment_params);
    if !increment_params.is_empty() && plan.get("checkpoint_schedule").is_some() {
        return Err(Error::Unimplemented(
            "the adjoint through uses_increment is not implemented".into(),
        ));
    }
    // The gridded fields a run differentiates (spec/adjoint.md §6.3, D279).
    let mut fields = GradientFields::new(data, output.as_ref());
    // A cell's array inputs are held the same way: each cell has its own
    // parameter vector (spec/plan.md §7.8).
    let arrays = part.map_or(&[][..], |p| p.arrays);
    fields.patterns.extend(arrays.iter().cloned());
    // The increment parameters are slots: the schedule sets them (D218). So
    // are the gridded fields: the parameter vector holds them.
    let host_slots = src.slots();
    let array_slots = host_slots.with(&increment_params, &fields.patterns);
    let src = src.with_slots(&array_slots);
    // §6.12 (D250): the kept observeds and their document.
    let kept_names: Vec<String> = plan
        .get("kept")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    let kept_path = plan["derived"]
        .as_object()
        .into_iter()
        .flatten()
        .find(|(_, d)| d["kind"].as_str() == Some("kept"))
        .map(|(path, _)| path.clone());
    if kept_names.is_empty() != kept_path.is_none() {
        return Err(cfg(
            "plan.json: kept observeds without a kept document, or a kept document without kept observeds".into(),
        ));
    }
    // §6.14 (D262): the handed-on observeds' spans, and per reader
    // document its handed states `(span, value, name)`.
    let handed_specs = crate::handed::parse(&plan).map_err(cfg)?;
    if !handed_specs.is_empty() {
        let adjoint = plan.get("checkpoint_schedule").is_some()
            || output.as_ref().is_some_and(|o| o.adjoint.is_some());
        if adjoint {
            return Err(cfg(
                "plan.json: the plan hands observeds on (its pass handed_observeds, spec/plan.md §6.14), which an adjoint does not differentiate through: plan it with passes.handed_observeds false".into(),
            ));
        }
        for h in &handed_specs {
            if plan["derived"][&h.document]["kind"].as_str() != Some(crate::handed::HANDED_KIND) {
                return Err(cfg(format!(
                    "plan.json: the handed document {} is not in derived with kind handed",
                    h.document
                )));
            }
        }
    }
    let mut readers: HashMap<String, Vec<(usize, usize, String)>> = HashMap::new();
    for (key, h) in handed_specs.iter().enumerate() {
        for (path, names) in &h.readers {
            readers
                .entry(path.clone())
                .or_default()
                .extend(names.iter().map(|(q, i)| (key, *i, q.clone())));
        }
    }
    // §6.13 (D251): each solved operator's invariant observeds and
    // document.
    let mut invariant_docs: BTreeMap<String, (Vec<String>, String)> = BTreeMap::new();
    for (path, d) in plan["derived"].as_object().into_iter().flatten() {
        if d["kind"].as_str() != Some("invariant") {
            continue;
        }
        let op = d["operator"].as_str().unwrap_or_default().to_string();
        let names: Vec<String> = plan["operators"][op.as_str()]["invariant"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        if names.is_empty() {
            return Err(cfg(format!(
                "plan.json: an invariant document {path} without invariant observeds"
            )));
        }
        invariant_docs.insert(op, (names, path.clone()));
    }
    if let Some((op, _)) = plan["operators"]
        .as_object()
        .into_iter()
        .flatten()
        .find(|(o, e)| e.get("invariant").is_some() && !invariant_docs.contains_key(o.as_str()))
    {
        return Err(cfg(format!(
            "plan.json: operator {op} has invariant observeds and no invariant document"
        )));
    }
    // Switches that would do nothing are refused before anything is built
    // (D249).
    crate::passes::check(data.passes, data.compiler.unwrap_or(Compiler::Native))
        .map_err(|e| cfg(format!("passes: {e}")))?;
    let mut files = PlanDocs::new(src, Builds::new(data), kept_names.iter().cloned().collect());
    files.stand_ins = crate::applied::stand_ins(&plan["operators"]);
    // D269: a reader of invariant observeds declares them as states; one
    // that names the former data source was written by an older planner,
    // and its values would never be filled.
    for op in invariant_docs.keys() {
        for kind in ["residual", "frozen_residual"] {
            let rel = format!("derived/{op}.{kind}.esm");
            if plan["derived"].get(&rel).is_none() {
                continue;
            }
            if files
                .src
                .read(&rel)
                .map_err(cfg)?
                .contains(OLD_INVARIANT_SOURCE)
            {
                return Err(cfg(format!(
                    "{rel} reads its invariant observeds from the data source \
                     esm_integrator_invariant: the plan was written by an older planner \
                     (before D269) and has to be planned again"
                )));
            }
        }
    }
    let mut names = Vec::new();
    let grouped = schedule_operators(&plan["schedule"], &mut names);
    // Only an adaptive leaf locates switching surfaces (spec/methods.md
    // §16.1).
    let locating = earthsci_integrator_planner::handed::adaptive_operators(&plan["schedule"]);
    // A plan with no right-hand-side or residual document has the state
    // document instead (spec/plan.md §6.11, D226).
    let state_path = plan["derived"]
        .as_object()
        .into_iter()
        .flatten()
        .find(|(_, d)| d["kind"].as_str() == Some("state"))
        .map(|(path, _)| path.clone());
    if names.is_empty() && state_path.is_none() {
        return Err(cfg(
            "plan.json: the schedule names no operator and the plan has no state document".into(),
        ));
    }
    // Map operators are built from their map documents below (§6.8, D132),
    // not as term operators.
    names.retain(|(_, role)| !matches!(role, Role::Map));
    // Each operator's documents, by the plan's `derived` list.
    let mut docs: HashMap<(String, String), String> = HashMap::new();
    for (path, d) in plan["derived"].as_object().into_iter().flatten() {
        if let (Some(op), Some(kind)) = (d["operator"].as_str(), d["kind"].as_str()) {
            docs.insert((op.to_string(), kind.to_string()), path.clone());
        }
    }

    // The canonical order, parameters, initial state and index sets come
    // from the first operator's right-hand-side document, or from the state
    // document of a plan with none (spec/plan.md §6.11); every derived
    // document of a plan declares the same states (§8.2), so the others
    // must agree.
    struct Model {
        /// The document they come from, relative to the plan directory.
        path: String,
        /// The names its `ic` equations read (§8.4.5).
        ic_reads: BTreeSet<String>,
        dofs: Dofs,
        params: Vec<String>,
        p: Vec<f64>,
        u0: Vec<f64>,
        /// Each state's index sets (empty for a scalar).
        shapes: BTreeMap<String, Vec<String>>,
        sizes: BTreeMap<String, usize>,
        /// The number of cells of the states' one shape, when they share
        /// one (§8.3).
        ncells: Option<usize>,
    }
    let forcing = plan_forcing(&plan).map_err(cfg)?;
    let new_model = |path: &str,
                     prob: &earthsci_ast::EsmProblem,
                     prog: &RhsProgram,
                     this: Dofs,
                     sizes: BTreeMap<String, usize>|
     -> Result<Model, String> {
        let p = prog
            .parameter_vector(&HashMap::new())
            .map_err(|e| format!("parameters: {e}"))?;
        // p is the scalar parameters other than data-fed ones (§8.2).
        let (mut params, mut p): (Vec<String>, Vec<f64>) = prog
            .parameters()
            .iter()
            .map(|ps| ps.name.clone())
            .zip(p)
            .filter(|(n, _)| !forcing.contains_key(n))
            .unzip();
        let defaults = prog.default_forcing();
        for (i, slot) in prog.forcing_slots().iter().enumerate() {
            if slot.kind == SlotKind::ArrayParameter && increment_params.contains(&slot.name) {
                params.extend((0..slot.len()).map(|j| increment_element(&slot.name, j)));
                p.extend_from_slice(defaults.buffer(i));
            }
        }
        let u0 = initial_state(prob, &this)?;
        let shapes = state_shapes(prog.flattened(), &this)?;
        let exts: BTreeSet<&Vec<usize>> = this.states.values().map(|(_, e)| e).collect();
        let ncells = match exts.len() {
            1 => exts.first().map(|e| e.iter().product::<usize>()),
            _ => None,
        };
        Ok(Model {
            path: path.to_string(),
            ic_reads: earthsci_integrator_planner::model::ic_reads(prog.flattened()),
            dofs: this,
            params,
            p,
            u0,
            shapes,
            sizes,
            ncells,
        })
    };
    let stand_ins = &files.stand_ins;
    let mut model: Option<Model> = None;
    // Every operator's programs first: their forcing slots are what the
    // data layer fills (§8.4.2 item 3).
    struct Built {
        name: String,
        rhs_path: String,
        // `None` for an operator the schedule runs only frozen (D151).
        jac_path: Option<String>,
        rhs_prog: RhsProgram,
        jac_prog: Option<RhsProgram>,
        held_arrays: bool,
        /// The split Jacobian's cell programs built to choose its held
        /// states' representation (D277).
        jac_cells: BuiltCells,
        time_path: Option<String>,
        time_prog: Option<RhsProgram>,
        /// The switching surfaces of a term operator's right-hand-side
        /// document (spec/methods.md §16.1).
        sites: Vec<crate::switching::Site>,
        /// The parameters its right-hand-side document's build baked in,
        /// by name, with their build values and the reason (D229).
        baked: Vec<(String, f64, String)>,
    }
    let mut built = Vec::new();
    let mut slots: BTreeMap<String, earthsci_ast::ForcingSlot> = BTreeMap::new();
    let mut sample_programs = BTreeMap::new();
    for (name, role) in &names {
        let entry = &plan["operators"][name];
        if !entry.is_object() {
            return Err(cfg(format!(
                "plan.json: the schedule names {name}, which has no operators entry"
            )));
        }
        // An algebraic operator's first document is its residual document
        // (spec/plan.md §6.4), evaluated as a right-hand side; a `solve` node
        // or a `coupled` node advances it.
        let first = match entry["kind"].as_str() {
            Some("rhs") => "rhs",
            Some("algebraic") => "residual",
            _ => {
                return Err(cfg(format!(
                    "operator {name}: its kind {} is not one a plan's runtime runs",
                    entry["kind"]
                )));
            }
        };
        let path_of = |kind: &str| -> Result<String, Error> {
            docs.get(&(name.clone(), kind.to_string()))
                .cloned()
                .ok_or_else(|| cfg(format!("operator {name}: the plan has no {kind} document")))
        };
        let rhs_path = path_of(first)?;
        let usage = earthsci_integrator_planner::schedule::jacobian_use(&plan["schedule"], name);
        let rhs_only = usage.is_some_and(|u| {
            u.rhs_only(entry["structure"]["bands"].as_array().is_none_or(|bs| {
                bs.iter().any(|b| {
                    entry["writes"]
                        .as_array()
                        .is_none_or(|ws| ws.contains(&b["col"]))
                })
            }))
        });
        let split_path = docs.get(&(name.clone(), "split_jacobian".to_string()));
        let jac_path = if let Some(path) = split_path {
            // spec/plan.md §6.2, D257: an implicit split's fast stage, or
            // uses that each read only the operator's own columns, without
            // an adjoint (the plan's checkpoint_schedule, §7.6).
            let writes: Vec<String> = entry["writes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|w| w.as_str().map(str::to_string))
                .collect();
            let own = plan.get("checkpoint_schedule").is_none()
                && earthsci_integrator_planner::schedule::own_columns_only(
                    &plan["schedule"],
                    name,
                    &writes,
                );
            if (usage != Some(earthsci_integrator_planner::schedule::JacobianUse::ImplicitSplit)
                && !own)
                || rhs_only
                || docs.contains_key(&(name.clone(), "jacobian".to_string()))
            {
                return Err(cfg(format!(
                    "operator {name}: split_jacobian requires an implicit split use, or uses that read only its own columns, and one Jacobian document"
                )));
            }
            Some(path.clone())
        } else if *role == Role::Frozen || rhs_only || entry.get("applied").is_some() {
            docs.get(&(name.clone(), "jacobian".to_string())).cloned()
        } else {
            Some(path_of("jacobian")?)
        };
        let time_path = docs
            .get(&(name.clone(), "time_derivative".to_string()))
            .cloned();
        // The right-hand-side document is read again below (its index sets,
        // its switching surfaces, an algebraic operator's bounds and blocks);
        // the Jacobian and time-derivative documents of one with switching
        // surfaces are rewritten with them (spec/methods.md §16.2).
        let rhs_doc = files
            .doc(&rhs_path)
            .map_err(|e| refuse(name, &rhs_path, e))?;
        let sites = if first == "rhs" && locating.contains(name) {
            crate::switching::discover(&rhs_doc)
        } else {
            Vec::new()
        };
        if !sites.is_empty() && !entry["held"].is_array() {
            for p in [&jac_path, &time_path].into_iter().flatten() {
                files.doc(p).map_err(|e| refuse(name, p, e))?;
            }
        }
        let time_prog = match &time_path {
            Some(tp) => Some(
                files
                    .build_program(tp, tspan)
                    .map_err(|e| refuse(name, tp, e))?
                    .1,
            ),
            None => None,
        };
        let (rhs_prob, rhs_prog) = files
            .build_program(&rhs_path, tspan)
            .map_err(|e| refuse(name, &rhs_path, e))?;
        // A held operator's documents hold its held observeds as states
        // beside the model's (spec/plan.md §5.4.1).
        let held_names: Vec<String> = entry["held"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        // Lagged and carried inputs replace the held set before every split
        // substep, so there is no forcing set to reuse across substeps.
        let resampled = ["lagged", "carried"].into_iter().any(|kind| {
            entry[kind]
                .as_array()
                .is_some_and(|names| !names.is_empty())
        });
        let (jac_prog, held_arrays, jac_cells) = match &jac_path {
            Some(jp) if split_path.is_some() && !held_names.is_empty() && !resampled => {
                let cell_sets = grouped.get(name).map(Vec::as_slice).unwrap_or_default();
                let (prog, promoted, cells) = files
                    .build_split_jacobian(jp, tspan, &held_names, cell_sets)
                    .map_err(|e| refuse(name, jp, e))?;
                (Some(prog), promoted, cells)
            }
            Some(jp) => (
                Some(
                    files
                        .build_program(jp, tspan)
                        .map_err(|e| refuse(name, jp, e))?
                        .1,
                ),
                false,
                Vec::new(),
            ),
            None => (None, false, Vec::new()),
        };
        // §6.14: a reader's handed states are its own, not the model's; an
        // operator something differentiates never reads them.
        let handed_names: Vec<&str> = readers
            .get(&rhs_path)
            .into_iter()
            .flatten()
            .map(|(_, _, q)| q.as_str())
            .collect();
        // An operator with held inputs does not locate its switching
        // surfaces: its right-hand side is evaluated as written.
        let located = !sites.is_empty() && !entry["held"].is_array();
        if !handed_names.is_empty() && (first != "rhs" || located) {
            return Err(refuse(
                name,
                &rhs_path,
                "it reads handed-on values (spec/plan.md §6.14), and it is a residual document or has located switching surfaces",
            ));
        }
        // A handed value is a constant to anything that differentiates its
        // reader: the operator's derivative documents must be built from the
        // full right-hand side, before the substitution, so they declare
        // none of the handed states.
        for (prog, path) in [(&jac_prog, &jac_path), (&time_prog, &time_path)] {
            if let (Some(prog), Some(path)) = (prog, path) {
                if let Some(q) = handed_names
                    .iter()
                    .find(|q| prog.state_layout().iter().any(|b| b.name == **q))
                {
                    return Err(refuse(
                        name,
                        path,
                        format!("it declares {q}, a handed-on value of its right-hand-side document (spec/plan.md §6.14): a derivative built after the substitution, to which the value would be a constant"),
                    ));
                }
            }
        }
        // §6.13 (D269): a solved operator's residual document declares its
        // invariant observeds as states of its own.
        let invariant_names: &[String] = invariant_docs
            .get(name)
            .map(|(n, _)| n.as_slice())
            .unwrap_or_default();
        let this = program_dofs(&rhs_prog, |n| {
            stand_ins.contains(n)
                || held_names.iter().any(|h| h == n)
                || handed_names.contains(&n)
                || invariant_names.iter().any(|q| q == n)
        });
        if let (Some(jp), Some(jprog)) = (&jac_path, &jac_prog) {
            let jac_states = program_dofs(jprog, |n| {
                stand_ins.contains(n)
                    || n.starts_with(&format!("{JACOBIAN_MODEL}."))
                    || held_names.iter().any(|h| h == n)
            });
            if jac_states.states != this.states {
                return Err(refuse(
                    name,
                    jp,
                    "its states are not those of the right-hand-side document",
                ));
            }
        }
        // §8.4.1: a slot names a data-fed parameter of the plan, with its
        // shape.
        let sizes = index_set_sizes(&rhs_doc);
        let mut progs = vec![(&rhs_prog, &rhs_path)];
        if let (Some(jp), Some(path)) = (&jac_prog, &jac_path) {
            progs.push((jp, path));
        }
        if let (Some(tp), Some(path)) = (&time_prog, &time_path) {
            progs.push((tp, path));
        }
        for (prog, path) in progs {
            register_forcing_slots(prog, &sizes, &forcing, &files.kept, &mut slots)
                .map_err(|e| refuse(name, path, e))?;
        }
        // The sampled observeds can be the only readers of a data slot.
        // Build their documents before selecting the timeline's providers.
        for kind in [
            "held",
            "lagged",
            "averaged",
            "step_start",
            "held_once",
            "averaged_once",
            "step_start_once",
        ] {
            if let Some(path) = docs.get(&(name.clone(), kind.to_string())) {
                let prog = files
                    .build_slot_program(path, tspan, &forcing, &mut slots)
                    .map_err(|e| refuse(name, path, e))?;
                sample_programs.insert(path.as_str(), prog);
            }
        }
        match &model {
            None => {
                model = Some(
                    new_model(&rhs_path, &rhs_prob, &rhs_prog, this, sizes)
                        .map_err(|e| refuse(name, &rhs_path, e))?,
                );
            }
            Some(m) if m.dofs.states != this.states => {
                return Err(refuse(
                    name,
                    &rhs_path,
                    "its states are not those of the other operators' documents",
                ));
            }
            Some(_) => {}
        }
        if sites.is_empty() && first == "rhs" {
            files.forget(&rhs_path);
        }
        let baked =
            baked_parameters(&rhs_prob, &rhs_prog).map_err(|e| refuse(name, &rhs_path, e))?;
        built.push(Built {
            baked,
            name: name.clone(),
            rhs_path,
            jac_path,
            rhs_prog,
            jac_prog,
            held_arrays,
            jac_cells,
            time_path,
            time_prog,
            sites,
        });
    }
    // The map and limit documents' programs, built before the forcing
    // timeline so that a data-fed parameter only they read (a map's source,
    // spec/plan.md §4.1, D193) has its slot, and so its records.
    let mut aux_programs = BTreeMap::new();
    for ((name, kind), path) in &docs {
        if !matches!(kind.as_str(), "limit" | "abstol" | "map" | "switching") {
            continue;
        }
        let prog = files
            .build_slot_program(path, tspan, &forcing, &mut slots)
            .map_err(|e| refuse(name, path, e))?;
        aux_programs.insert(path.as_str(), prog);
    }
    for h in &handed_specs {
        let prog = files
            .build_slot_program(&h.document, tspan, &forcing, &mut slots)
            .map_err(|e| refuse(&h.node, &h.document, e))?;
        aux_programs.insert(h.document.as_str(), prog);
    }
    for path in part.map_or(&[][..], |p| p.crossings) {
        let prog = files
            .build_slot_program(path, tspan, &forcing, &mut slots)
            .map_err(|e| refuse(path, path, e))?;
        aux_programs.insert(path.as_str(), prog);
    }
    let mut invariant_programs = BTreeMap::new();
    for (op, (_, path)) in &invariant_docs {
        let prog = files
            .build_slot_program(path, tspan, &forcing, &mut slots)
            .map_err(|e| refuse(op, path, e))?;
        invariant_programs.insert(path.as_str(), prog);
    }
    if !fields.patterns.is_empty() {
        // A field can be read only by the frozen observeds of an algebraic operator.
        for b in &built {
            if plan["operators"][&b.name]["kind"].as_str() != Some("algebraic") {
                continue;
            }
            if let Some(path) = docs.get(&(b.name.clone(), "frozen_residual".to_string())) {
                let (_, prog) = files
                    .build_program(path, tspan)
                    .map_err(|e| refuse(&b.name, path, e))?;
                aux_programs.insert(path.as_str(), prog);
            }
        }
    }
    let mut state_program = None;
    let mut m = match (model, &state_path) {
        (Some(m), _) => m,
        (None, Some(path)) => {
            let what = |e: String| cfg(format!("the state document {path}: {e}"));
            let doc = files.doc(path).map_err(what)?;
            // EarthSciAST builds no program of a document with no state (a
            // model of parameters and observeds only), so the document is
            // built with one constant placeholder state in the reserved
            // component, which the layout leaves out.
            let anchor = state_anchor();
            let (prob, prog) = files
                .build_json(&with_state_anchor(&doc), path, tspan)
                .map_err(what)?;
            register_forcing_slots(&prog, &index_set_sizes(&doc), &forcing, &files.kept, &mut slots)
                .map_err(what)?;
            let this = program_dofs(&prog, |n| n == anchor || stand_ins.contains(n));
            let model = new_model(path, &prob, &prog, this, index_set_sizes(&doc)).map_err(what)?;
            state_program = Some(prog);
            model
        }
        (None, None) => {
            return Err(cfg(
                "plan.json: no operator has a right-hand-side or residual document, and the plan has no state document".into(),
            ))
        }
    };
    // The gridded fields (spec/adjoint.md §6.3, D279): each element a
    // parameter `x[k]` (column-major) after the scalar ones, at the value of
    // the documents' default, as an increment parameter is held; every
    // document that reads the field reads it from `p`.
    let kept_program = kept_path
        .as_ref()
        .map(|path| {
            let what = |e: String| cfg(format!("the kept document {path}: {e}"));
            files.doc(path).map_err(what)?;
            files.build_program(path, tspan).map_err(what)
        })
        .transpose()?;
    let mut field_values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    if !fields.patterns.is_empty() {
        let programs = built.iter().flat_map(|b| {
            [Some(&b.rhs_prog), b.jac_prog.as_ref(), b.time_prog.as_ref()]
                .into_iter()
                .flatten()
        });
        for prog in programs
            .chain(state_program.as_ref())
            .chain(sample_programs.values())
            .chain(aux_programs.values())
            .chain(invariant_programs.values())
            .chain(kept_program.as_ref().map(|(_, prog)| prog))
        {
            let defaults = prog.default_forcing();
            for (i, slot) in prog.forcing_slots().iter().enumerate() {
                if slot.kind == SlotKind::ArrayParameter
                    && fields.matches(&slot.name)
                    && !forcing.contains_key(&slot.name)
                    && !increment_params.contains(&slot.name)
                {
                    field_values
                        .entry(slot.name.clone())
                        .or_insert_with(|| defaults.buffer(i).to_vec());
                }
            }
        }
    }
    fields.check(&field_values, &forcing).map_err(cfg)?;
    let mut host_names = host_slots.names.iter();
    if let Some(name) = host_names.find(|name| field_values.contains_key(*name)) {
        return Err(cfg(format!(
            "field {name} is held in p: update its parameter range in p instead of using set_array_parameter"
        )));
    }
    let parameter_fields = field_values.keys().cloned().collect();
    for (x, values) in field_values {
        if increment_range(&m.params, &x, values.len()).is_none() {
            m.params
                .extend((0..values.len()).map(|j| increment_element(&x, j)));
            m.p.extend(values);
        }
    }

    // §8.4.5: the initial-state document, of a plan whose initial state no
    // operator's document gives (spec/plan.md §6.16). What the `ic`
    // equations read is then read from it, the only document that holds all
    // of them.
    let initial_path = plan["derived"]
        .as_object()
        .into_iter()
        .flatten()
        .find(|(_, d)| d["kind"].as_str() == Some("initial_state"))
        .map(|(path, _)| path.clone());
    if let Some(path) = &initial_path {
        let what = |e: String| cfg(format!("{path}: {e}"));
        let doc = files.doc(path).map_err(what)?;
        let flat = earthsci_ast::load_string(&doc.to_string())
            .map_err(|e| e.to_string())
            .and_then(|file| earthsci_ast::flatten(&file).map_err(|e| e.to_string()))
            .map_err(what)?;
        m.ic_reads = earthsci_integrator_planner::model::ic_reads(&flat);
    }
    let started_by: BTreeMap<String, PlanForcing> = forcing
        .iter()
        .filter(|(n, _)| m.ic_reads.contains(*n))
        .map(|(n, f)| (n.clone(), f.clone()))
        .collect();
    let ic_reads_data = !started_by.is_empty();
    if ic_reads_data && initial_path.is_none() {
        return Err(cfg(format!(
            "an ic equation reads the data-fed parameter {}, and the plan has no initial-state \
             document (spec/plan.md §6.16): it was written by an older planner and has to be \
             planned again",
            started_by.keys().next().map_or("", String::as_str)
        )));
    }
    // The data (§8.4): the plan's model, its providers, the forcing epochs
    // and, when an `ic` equation reads data, the initial state at t0.
    let timeline = if forcing.is_empty() {
        Arc::new(ForcingTimeline::empty(tspan.0).with_call_sizes(data.call_sizes.clone()))
    } else {
        if src.file(&m.path).is_none() {
            return Err(cfg(
                "the plan has forcing, and a plan held in memory cannot read data: load it from its directory".into(),
            ));
        }
        let model_path = data.model.as_ref().ok_or_else(|| {
            cfg("the plan has forcing, so building it needs its model (DataOptions::model, the plan's inputs.model)".into())
        })?;
        let bytes =
            std::fs::read(model_path).map_err(|e| cfg(format!("{}: {e}", model_path.display())))?;
        let want = plan["inputs"]["model"]["sha256"]
            .as_str()
            .unwrap_or_default();
        let got = earthsci_integrator_planner::settings::sha256_hex(&bytes);
        if got != want {
            return Err(cfg(format!(
                "the model {} has the hash {got}, the plan's inputs.model {want}: the plan is stale",
                model_path.display()
            )));
        }
        // Both sides of a recorded lift were planned from the model with its
        // lifts recorded.
        let recorded = lifts || matches!(src, PlanFiles::Host(..));
        let md = if recorded {
            ModelData::load_recording_lifts(model_path)
        } else {
            ModelData::load(model_path)
        };
        let md = md.map_err(cfg)?;
        // Data that only an `ic` equation reads has no operator slot; the
        // initial condition's documents (D287) take its buffer at t0: every
        // data-fed parameter the `ic` equations read, whichever products the
        // plan gives, so a parameter product reads the provider's values and
        // not the declared defaults.
        if plan.get("initial_condition").is_some_and(|v| !v.is_null()) {
            for name in m.ic_reads.iter().filter(|n| forcing.contains_key(*n)) {
                if slots.contains_key(name) {
                    continue;
                }
                let planned = &forcing[name];
                let shape: Option<Vec<usize>> = planned
                    .shape
                    .iter()
                    .map(|x| m.sizes.get(x).copied())
                    .collect();
                let shape = shape.ok_or_else(|| {
                    cfg(format!(
                        "{}: {name}'s shape {:?} names an index set the document does not declare",
                        m.path, planned.shape
                    ))
                })?;
                slots.insert(
                    name.clone(),
                    earthsci_ast::ForcingSlot {
                        name: name.clone(),
                        shape,
                        kind: SlotKind::Forcing,
                    },
                );
            }
        }
        let read: BTreeMap<String, PlanForcing> = forcing
            .iter()
            .filter(|(n, _)| slots.contains_key(*n))
            .map(|(n, f)| (n.clone(), f.clone()))
            .collect();
        let timeline = md
            .timeline(&read, &slots, tspan, data)
            .map_err(|e| cfg(format!("the data: {e}")))?;
        if let (Some(path), true) = (&initial_path, ic_reads_data) {
            // §8.4.5: the initial state of EarthSciAST's Problem of the
            // initial-state document with the providers of the parameters
            // it reads, permuted into canonical order.
            let prob = md
                .derived_problem(
                    &src.file(path).expect("a plan on disk"),
                    &started_by,
                    tspan,
                    data,
                    &files.builds,
                )
                .map_err(|e| cfg(format!("the data: {e}")))?;
            m.u0 = initial_state(&prob, &m.dofs)
                .map_err(|e| cfg(format!("the initial state with data: {e}")))?;
        }
        Arc::new(timeline.with_call_sizes(data.call_sizes.clone()))
    };
    if let (Some(path), false) = (&initial_path, ic_reads_data) {
        let what = |e: String| cfg(format!("the initial state: {path}: {e}"));
        let doc = files.doc(path).map_err(what)?;
        let prob = build_native_problem(
            "initial state",
            ProblemInput::Json(&doc),
            tspan,
            RuntimeArrayParameters::None,
            src.base_path(path),
            &files.builds,
        )
        .map_err(what)?;
        m.u0 = initial_state(&prob, &m.dofs).map_err(what)?;
    }
    timeline.register_parameter_fields(parameter_fields);
    // What loading evaluates whole, a grouped subcycle may evaluate at cells
    // only: the first step makes the workspaces it needs.
    let _loading = timeline.document_threads().loading();
    // D286: where a forcing gradient is written, when the run config asks.
    if let Some(go) = plan.get("gradient_output").filter(|v| !v.is_null()) {
        let _ = timeline.adjoint.gradient_output.set(go.clone());
    }
    // D287: the initial condition's products, when an `ic` equation reads
    // something of the gradient.
    let ic_products = match plan.get("initial_condition").filter(|v| !v.is_null()) {
        Some(entry) => Some(Arc::new(InitialProducts::load(
            &files, tspan, entry, &m.dofs, &m.params, &forcing, &timeline,
        )?)),
        None => None,
    };
    // A solve's scales are read from its residual document's defaults
    // (spec/methods.md §15.1), not from the run-time slots.
    fix_scales(&plan["schedule"], &timeline);
    let fixed_parameters = |baked: &[(String, f64, String)], path: &str| {
        baked
            .iter()
            .filter_map(|(p, value, why)| {
                let i = m.params.iter().position(|x| x == p)?;
                Some((i, *value, format!("{path}: {why}")))
            })
            .collect::<Vec<_>>()
    };
    // §7.8: the lifted values that follow the state, before every document
    // that reads one.
    if let Some(following) = part.and_then(|p| p.following) {
        timeline.set_following(Arc::clone(following));
    }
    // §6.12 (D250): the kept document, before every document that reads it.
    if let (Some(path), Some((prob, prog))) = (&kept_path, kept_program) {
        let what = |e: String| cfg(format!("the kept document {path}: {e}"));
        // The names its equations read: the parameters a kept value can
        // depend on are among them.
        let mut reads = BTreeSet::new();
        fn equations(c: &Value, out: &mut BTreeSet<String>) {
            for eq in c["equations"].as_array().into_iter().flatten() {
                earthsci_integrator_planner::operator_refs::for_each_read_string(eq, &mut |s| {
                    out.insert(s.to_string());
                });
            }
            for s in c["subsystems"].as_object().into_iter().flatten() {
                equations(s.1, out);
            }
        }
        for c in files.doc(path).map_err(what)?["models"]
            .as_object()
            .into_iter()
            .flatten()
        {
            equations(c.1, &mut reads);
        }
        let baked = baked_parameters(&prob, &prog).map_err(what)?;
        let fixed = fixed_parameters(&baked, path);
        files.forget(path);
        let doc =
            Document::new(prog, &m.dofs, &m.params, &forcing, timeline.clone()).map_err(what)?;
        let kept = Kept::new(doc, kept_names, fixed, &reads, m.u0.len(), tspan.0).map_err(what)?;
        timeline.set_kept(Arc::new(kept));
    }
    // §6.13 (D251): the invariant documents, after the kept document (they
    // may read kept observeds) and before the documents that read them.
    let mut invariants: BTreeMap<String, Arc<Invariant>> = BTreeMap::new();
    // D269: each a document of its observeds as a handed document is.
    for (op, (names, path)) in &invariant_docs {
        let f = PlannedFrozen::load(
            &files,
            tspan,
            op,
            &json!({ "frozen": names }),
            &m.dofs,
            &m.params,
            &forcing,
            &timeline,
            &[],
            path,
            None,
            invariant_programs.remove(path.as_str()),
            &[],
            None,
        )?;
        invariants.insert(op.clone(), Arc::new(Invariant::new(f, names.clone())));
    }
    // D218: the initial state with other defaults, from the document the
    // plan's own is taken from.
    let initial_path = initial_path.as_ref().unwrap_or(&m.path);
    let (path, text) = match src {
        PlanFiles::Dir(..) | PlanFiles::Host(..) => {
            (src.file(initial_path).expect("a plan on disk"), None)
        }
        PlanFiles::Memory(files, _) => (
            std::path::PathBuf::from(initial_path),
            files.get(initial_path).map(|b| Arc::from(b.as_slice())),
        ),
    };
    let initial = Some(InitialStates::new(
        path,
        text,
        tspan,
        &m.dofs,
        &m.u0,
        &m.ic_reads,
        ic_reads_data.then(|| {
            "the initial state with other defaults where an ic equation reads data".to_string()
        }),
        &files.builds,
    ));

    let mut operators: Vec<Arc<dyn Operator<T>>> = Vec::new();
    // §6.14: every reader's handed states, by document, checked against the
    // handed documents once they are built.
    let mut handed_bound: Vec<(String, crate::handed::Binding, Arc<Program>)> = Vec::new();
    // Each algebraic operator's unknowns and bounds (spec/plan.md §5.9.7).
    let mut algebraic = BTreeMap::new();
    for b in &built {
        let entry = &plan["operators"][&b.name];
        if entry["kind"].as_str() != Some("algebraic") {
            continue;
        }
        let doc = files
            .doc(&b.rhs_path)
            .map_err(|e| refuse(&b.name, &b.rhs_path, e))?;
        let mut info = crate::algebraic::AlgebraicInfo {
            dofs: vec![],
            names: vec![],
            lower: vec![],
            upper: vec![],
            frozen: None,
            blocks: None,
            doc: None,
            extents: BTreeMap::new(),
            vjp: vec![],
            fvjp: vec![],
            relax_cells: None,
            block_cells: None,
            elems: None,
        };
        let frozen_names: Vec<&str> = entry["frozen"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        for z in entry["writes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            let r = m
                .dofs
                .dofs_of(z)
                .ok_or_else(|| refuse(&b.name, &b.rhs_path, format!("no state {z}")))?;
            let ext: Vec<usize> = m.dofs.states[z].1.clone();
            let n = r.len();
            info.extents.insert(z.to_string(), ext.clone());
            info.dofs.extend(r);
            info.names.extend(std::iter::repeat_n(z.to_string(), n));
            let bnds = &entry["bounds"][z];
            for (key, dest) in [("lb", &mut info.lower), ("ub", &mut info.upper)] {
                let v = &bnds[key];
                let src: Vec<Option<crate::algebraic::Bound>> = if v.is_null() {
                    vec![None; n]
                } else if let Some(x) = v.as_f64() {
                    vec![Some(crate::algebraic::Bound::Const(x)); n]
                } else {
                    let pn = v.as_str().unwrap_or_default();
                    match m.params.iter().position(|x| x == pn) {
                        Some(i) => vec![Some(crate::algebraic::Bound::Param(i)); n],
                        // An observed bound reads the frozen
                        // residual document once per invocation (D125).
                        None if frozen_names.contains(&pn) => (0..n)
                            .map(|e| Some(crate::algebraic::Bound::Obs(pn.to_string(), e)))
                            .collect(),
                        None => {
                            if let Some(range) = increment_range(&m.params, pn, n) {
                                range
                                    .map(|i| Some(crate::algebraic::Bound::Param(i)))
                                    .collect()
                            } else {
                                timeline
                                    .fix(pn, format!("the bound of {z} of operator {}", b.name));
                                crate::algebraic::array_default(&doc, pn, &ext)
                                    .map_err(|e| refuse(&b.name, &b.rhs_path, e))?
                                    .into_iter()
                                    .map(|x| Some(crate::algebraic::Bound::Const(x)))
                                    .collect()
                            }
                        }
                    }
                };
                dest.extend(src);
            }
        }
        // The frozen documents (spec/plan.md §6.5), when the plan has them.
        let mut frozen_layout = None;
        if let Some(rp) = docs.get(&(b.name.clone(), "frozen_residual".to_string())) {
            let jp = docs.get(&(b.name.clone(), "frozen_jacobian".to_string()));
            let f = PlannedFrozen::load(
                &files,
                tspan,
                &b.name,
                entry,
                &m.dofs,
                &m.params,
                &forcing,
                &timeline,
                &info.dofs,
                rp,
                jp,
                aux_programs.remove(rp.as_str()),
                &[],
                invariants.get(&b.name),
            )?;
            frozen_layout = Some(f.layout.clone());
            info.frozen = Some(crate::algebraic::Frozen(Arc::new(f)));
        }
        // The parameter products (spec/plan.md §6.6, D127), when the plan
        // has them.
        for kind in ["vjp", "frozen_vjp"] {
            let Some(path) = docs.get(&(b.name.clone(), kind.to_string())) else {
                continue;
            };
            // The frozen product's layout is the frozen residual document's,
            // built above.
            let frozen = if kind == "frozen_vjp" {
                Some(frozen_layout.as_ref().ok_or_else(|| {
                    refuse(
                        &b.name,
                        path,
                        "a frozen_vjp without a frozen_residual document",
                    )
                })?)
            } else {
                None
            };
            let pr = PlannedProduct::load(
                &files,
                tspan,
                &b.name,
                &entry[kind],
                &m.dofs,
                frozen,
                &m.params,
                &forcing,
                &timeline,
                path,
            )?;
            let pr = crate::algebraic::Product(Arc::new(pr));
            if kind == "vjp" {
                info.vjp.push(pr);
            } else {
                info.fvjp.push(pr);
            }
        }
        let blocks = solve_blocks(&b.name, entry, &m.dofs, &doc, &info.names)
            .map_err(|e| refuse(&b.name, &b.rhs_path, format!("its block structure: {e}")))?;
        (info.blocks, info.block_cells) = match blocks {
            Some((bs, cells)) => (Some(bs), cells),
            None => (None, None),
        };
        files.forget(&b.rhs_path);
        info.doc = Some(doc);
        algebraic.insert(b.name.clone(), info);
    }
    // The switching surfaces (spec/methods.md §16.1, §16.2): the comparison
    // sites of each term operator's right-hand-side document, operators in
    // schedule order, numbered plan-wide, a site two operators share once;
    // each site's cells take consecutive slots.
    let mut sites: Vec<(crate::switching::Site, usize)> = Vec::new();
    let mut site_index = crate::switching::SiteIndex::default();
    let mut nslots = 0;
    let mut switch_progs: HashMap<String, SwitchingPrograms> = HashMap::new();
    let mut unlocated: BTreeSet<String> = BTreeSet::new();
    for b in &built {
        if plan["operators"][&b.name]["kind"].as_str() != Some("rhs") {
            continue;
        }
        if b.sites.is_empty() {
            continue;
        }
        let found = b.sites.clone();
        // An operator with held inputs (spec/plan.md §5.4.1) has no
        // switching documents: an adaptive leaf that advances it is refused
        // when it is built (`unlocated_switching`).
        if plan["operators"][&b.name]["held"].is_array() {
            unlocated.insert(b.name.clone());
            files.forget(&b.rhs_path);
            continue;
        }
        let read = |path: &str| files.doc(path).map_err(|e| refuse(&b.name, path, e));
        let doc = read(&b.rhs_path)?;
        let mut mine: Vec<(usize, crate::switching::Site)> = Vec::new();
        // A site is state-free here when each of its comparisons in this
        // document is (D266).
        let mut free: BTreeMap<usize, bool> = BTreeMap::new();
        for s in found {
            let state_free = s.state_free;
            let k = match site_index.find(&s, |k| k) {
                Some((k, _, _)) => k,
                None => {
                    let n = s.cells();
                    sites.push((s.clone(), nslots));
                    nslots += n;
                    site_index.add(s)
                }
            };
            mine.push((k, sites[k].0.clone()));
            *free.entry(k).or_insert(true) &= state_free;
        }
        // Two of the document's sites may be cells of one found before.
        mine.sort_by_key(|(k, _)| *k);
        mine.dedup_by_key(|(k, _)| *k);
        let build = |d: &Value, path: &str| {
            files
                .build_json(d, path, tspan)
                .map(|(_, program)| program)
                .map_err(|e| refuse(&b.name, path, format!("with its switching surfaces: {e}")))
        };
        let shifted = |d: &Value, path: &str| -> Result<Option<RhsProgram>, Error> {
            match crate::switching::with_shifts(d, &mine).map_err(|e| refuse(&b.name, path, e))? {
                Some(x) => build(&x, path).map(Some),
                None => Ok(None),
            }
        };
        let g = crate::switching::switching_document(&doc, &mine)
            .map_err(|e| refuse(&b.name, &b.rhs_path, e))?;
        let g = build(&g, &b.rhs_path)?;
        let rhs = shifted(&doc, &b.rhs_path)?;
        let jac = match &b.jac_path {
            Some(jp) => shifted(&*read(jp)?, jp)?,
            None => None,
        };
        let time = match &b.time_path {
            Some(tp) => shifted(&*read(tp)?, tp)?,
            None => None,
        };
        for p in [Some(&b.rhs_path), b.jac_path.as_ref(), b.time_path.as_ref()]
            .into_iter()
            .flatten()
        {
            files.forget(p);
        }
        switch_progs.insert(
            b.name.clone(),
            SwitchingPrograms {
                ks: mine
                    .iter()
                    .map(|(k, s)| (*k, sites[*k].1, s.cells()))
                    .collect(),
                zero: mine.iter().map(|(k, _)| sites[*k].0.zero).collect(),
                state_free: mine.iter().map(|(k, _)| free[k]).collect(),
                g,
                rhs,
                jac,
                time,
            },
        );
    }
    for b in built {
        if let Some(applied) = crate::applied::Applied::of(&plan["operators"][&b.name]) {
            let entry = &plan["operators"][&b.name];
            if readers.contains_key(b.rhs_path.as_str()) || invariants.contains_key(&b.name) {
                return Err(refuse(
                    &b.name,
                    &b.rhs_path,
                    "an operator evaluated for several states takes no handed or invariant values",
                ));
            }
            let document = |prog: RhsProgram, path: &str| -> Result<Document, Error> {
                let mut d = Document::new(prog, &m.dofs, &m.params, &forcing, timeline.clone())
                    .map_err(|e| refuse(&b.name, path, e))?;
                d.label = profile_name(path);
                Ok(d)
            };
            let mut samples: BTreeMap<String, (String, Document)> = BTreeMap::new();
            let kinds = ["held", "averaged", "step_start"];
            for kind in kinds
                .map(|k| [k.to_string(), format!("{k}_once")])
                .as_flattened()
            {
                if let Some(path) = docs.get(&(b.name.clone(), kind.clone())) {
                    let prog = sample_programs
                        .remove(path.as_str())
                        .expect("sample program was built before the forcing timeline");
                    samples.insert(kind.clone(), (path.clone(), document(prog, path)?));
                }
            }
            let rhs = document(b.rhs_prog, &b.rhs_path)?;
            let mut fixed = fixed_parameters(&b.baked, &b.rhs_path);
            if let Some(kept) = timeline.kept() {
                fixed.extend_from_slice(&kept.fixed);
            }
            let hold = |state: &str, once: bool| {
                applied_held(
                    entry,
                    &samples,
                    once,
                    applied.state,
                    state,
                    &m.dofs,
                    |d, names| HeldState::new(names, d, &m.u0, &m.p, tspan.0),
                )
            };
            // What no state changes is held by one operator without writes.
            let first = applied.states[0];
            let shared = hold(first, true).map_err(|(path, e)| refuse(&b.name, &path, e))?;
            let mut each = Vec::new();
            let mut once = None;
            let holder = shared.is_some().then_some((first, true));
            let states = applied.states.iter().map(|&state| (state, false));
            for (state, holds_shared) in holder.into_iter().chain(states) {
                let bad = |path: &str, e: String| {
                    refuse(
                        &b.name,
                        path,
                        format!("evaluated for the state {state}: {e}"),
                    )
                };
                let mut rhs = rhs
                    .standing_for(applied.state, state, &m.dofs)
                    .map_err(|e| bad(&b.rhs_path, e))?;
                let own = if holds_shared {
                    None
                } else {
                    hold(state, false).map_err(|(path, e)| bad(&path, e))?
                };
                let offsets = |held: &HeldState, rhs: &Document| {
                    held.offsets_in(&rhs.prog).map_err(|e| bad(&b.rhs_path, e))
                };
                if let Some(held) = &own {
                    let offs = offsets(held, &rhs)?;
                    rhs.held = Some((held.clone(), HeldBinding::State(offs)));
                }
                if let Some(held) = &shared {
                    rhs.held_once = Some((held.clone(), offsets(held, &rhs)?));
                }
                rhs.check_at(&m.u0, &m.p, tspan.0)
                    .map_err(|e| bad(&b.rhs_path, format!("at the initial state: {e}")))?;
                let mut own_entry = applied.entry_for(entry, state);
                if holds_shared {
                    own_entry["writes"] = json!([]);
                }
                let mut op = build_operator(
                    &b.name,
                    &own_entry,
                    &m.dofs,
                    &m.shapes,
                    m.ncells,
                    rhs,
                    None,
                    None,
                    None,
                    &OperatorRegistry::default(),
                    false,
                    if holds_shared { shared.clone() } else { own },
                    unlocated.contains(&b.name) || switch_progs.contains_key(&b.name),
                    Some(applied.state),
                )?;
                op.fixed = fixed.clone();
                if holds_shared {
                    once = Some(op);
                } else {
                    each.push(op);
                }
            }
            let op = crate::applied::AppliedOperator::new(b.name, each, once);
            operators.push(Arc::new(op));
            continue;
        }
        let (name, rhs_path, jac_path) = (&b.name, &b.rhs_path, &b.jac_path);
        let entry = &plan["operators"][name];
        // The operator's sites and their shift states, for its shifted
        // products (§16.7, D254).
        let product_shifts: Option<ProductShifts> = switch_progs.get(name).map(|sp| {
            (
                sp.ks
                    .iter()
                    .map(|&(k, _, _)| (k, sites[k].0.clone()))
                    .collect(),
                sp.ks
                    .iter()
                    .map(|&(k, slot, n)| {
                        (crate::switching::shift_name(k), m.params.len() + slot, n)
                    })
                    .collect(),
            )
        });
        let switching = match switch_progs.remove(name) {
            None => None,
            Some(sp) => {
                let doc = |prog: RhsProgram, path: &str| {
                    Document::new(prog, &m.dofs, &m.params, &forcing, timeline.clone())
                        .map_err(|e| refuse(name, path, e))
                        .map(|mut d| {
                            d.label = profile_name(path);
                            d
                        })
                };
                let shifts: Vec<(String, usize, usize)> = sp
                    .ks
                    .iter()
                    .map(|&(k, slot, n)| {
                        (crate::switching::shift_name(k), m.params.len() + slot, n)
                    })
                    .collect();
                let shifted = |prog: Option<RhsProgram>, plan_prog: &RhsProgram, path: &str| {
                    prog.map(|pg| {
                        doc(pg, path)?
                            .shifted_of(plan_prog, &shifts)
                            .map_err(|e| refuse(name, path, e))
                    })
                    .transpose()
                };
                let sites =
                    Switching::bind_sites(&sp.g, &sp.ks).map_err(|e| refuse(name, rhs_path, e))?;
                let g = doc(sp.g, rhs_path)?;
                g.check_at(&m.u0, &m.p, tspan.0).map_err(|e| {
                    refuse(
                        name,
                        rhs_path,
                        format!("its switching functions at the initial state: {e}"),
                    )
                })?;
                let time = match (&b.time_prog, &b.time_path) {
                    (Some(tp), Some(path)) => shifted(sp.time, tp, path)?,
                    _ => None,
                };
                Some(Switching {
                    g,
                    sites,
                    zero: sp.zero,
                    state_free: sp.state_free,
                    n_params: m.params.len(),
                    rhs: shifted(sp.rhs, &b.rhs_prog, rhs_path)?,
                    jac: match (&b.jac_prog, jac_path) {
                        (Some(jp), Some(path)) => shifted(sp.jac, jp, path)?,
                        _ => None,
                    },
                    time,
                    products: BTreeMap::new(),
                })
            }
        };
        let (rhs_prog, jac_prog, time_prog) = (b.rhs_prog, b.jac_prog, b.time_prog);
        let jac_cells = b.jac_cells;
        let mut rhs = Document::reading(
            rhs_prog,
            &m.dofs,
            &m.params,
            &forcing,
            timeline.clone(),
            invariants.get(name).map(|i| (i, false)),
        )
        .map_err(|e| refuse(name, rhs_path, e))?;
        rhs.label = profile_name(rhs_path);
        if let Some(r) = readers.get(rhs_path.as_str()) {
            rhs.bind_handed(r).map_err(|e| refuse(name, rhs_path, e))?;
            handed_bound.push((rhs_path.clone(), rhs.handed.clone(), rhs.prog.clone()));
        }
        let mut jacobian = match (jac_prog, jac_path) {
            (Some(jp), Some(path)) => Some({
                let mut d = Document::new(jp, &m.dofs, &m.params, &forcing, timeline.clone())
                    .map_err(|e| refuse(name, path, e))?;
                d.label = profile_name(path);
                d.adopt_cells(jac_cells);
                d
            }),
            _ => None,
        };
        // §5.4.1, §6.9 (D165): the held inputs, held first at the initial
        // state so that the documents can be checked there.
        let held_names: Vec<String> = entry["held"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        let held = if held_names.is_empty() {
            None
        } else {
            let hp = docs
                .get(&(name.clone(), "held".to_string()))
                .ok_or_else(|| cfg(format!("operator {name}: the plan has no held document")))?;
            let hprog = sample_programs
                .remove(hp.as_str())
                .expect("held program was built before the forcing timeline");
            let mut values = Document::new(hprog, &m.dofs, &m.params, &forcing, timeline.clone())
                .map_err(|e| refuse(name, hp, e))?;
            values.label = profile_name(hp);
            let mut state = HeldState::new(held_names, values, &m.u0, &m.p, tspan.0)
                .map_err(|e| refuse(name, hp, e))?;
            // D177: a split_explicit fast operator's lagged observeds.
            let names_of = |k: &str| -> Vec<String> {
                entry[k]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            };
            let lagged = names_of("lagged");
            let carried = names_of("carried");
            // D178: a split_explicit scalar operator's averaged observeds,
            // which are all of its held ones.
            // D181: or taken at the step's start state; the two together
            // are all of its held ones.
            let averaged = names_of("averaged");
            let started = names_of("step_start");
            if !averaged.is_empty() || !started.is_empty() {
                let mut both: Vec<&String> = averaged.iter().chain(&started).collect();
                both.sort();
                let mut held_sorted: Vec<&String> = state.names.iter().collect();
                held_sorted.sort();
                if both != held_sorted {
                    return Err(cfg(format!(
                        "operator {name}: its averaged observeds {averaged:?} and step-start ones {started:?} are not its held ones {:?} (D178, D181)",
                        state.names
                    )));
                }
                let mut sample = |kind: &str, names: Vec<String>| -> Result<_, Error> {
                    if names.is_empty() {
                        return Ok(None);
                    }
                    let path = docs.get(&(name.clone(), kind.to_string()));
                    let doc = if let Some(path) = path {
                        let prog = sample_programs
                            .remove(path.as_str())
                            .expect("sample program was built before the forcing timeline");
                        Some({
                            let mut d =
                                Document::new(prog, &m.dofs, &m.params, &forcing, timeline.clone())
                                    .map_err(|e| refuse(name, path, e))?;
                            d.label = profile_name(path);
                            d
                        })
                    } else {
                        None
                    };
                    HeldSample::new(&state, names, doc)
                        .map(Some)
                        .map_err(|e| refuse(name, path.unwrap_or(hp), e))
                };
                let averaged = sample("averaged", averaged)?;
                let started = sample("step_start", started)?;
                state.averaged = averaged;
                state.step_start = started;
            }
            if !lagged.is_empty() || !carried.is_empty() {
                let lp = docs
                    .get(&(name.clone(), "lagged".to_string()))
                    .ok_or_else(|| {
                        cfg(format!("operator {name}: the plan has no lagged document"))
                    })?;
                let lprog = sample_programs
                    .remove(lp.as_str())
                    .expect("lagged program was built before the forcing timeline");
                let mut ldoc = Document::new(lprog, &m.dofs, &m.params, &forcing, timeline.clone())
                    .map_err(|e| refuse(name, lp, e))?;
                ldoc.label = profile_name(lp);
                state = state
                    .with_lag(&lagged, &carried, ldoc)
                    .map_err(|e| refuse(name, lp, e))?;
            }
            let state = Arc::new(state);
            let offs = state
                .offsets_in(&rhs.prog)
                .map_err(|e| refuse(name, rhs_path, e))?;
            rhs.held = Some((state.clone(), HeldBinding::State(offs)));
            if let (Some(j), Some(path)) = (jacobian.as_mut(), jac_path) {
                let binding = if b.held_arrays {
                    let slots = j.prog.program().forcing_slots();
                    let indices = state
                        .names
                        .iter()
                        .zip(&state.slots)
                        .map(|(n, &(_, len))| {
                            slots
                                .iter()
                                .position(|s| {
                                    s.kind == SlotKind::ArrayParameter
                                        && &s.name == n
                                        && s.len() == len
                                })
                                .ok_or_else(|| {
                                    refuse(
                                        name,
                                        path,
                                        format!("no compatible held input slot for {n}"),
                                    )
                                })
                        })
                        .collect::<Result<_, _>>()?;
                    HeldBinding::Array(indices)
                } else {
                    HeldBinding::State(
                        state
                            .offsets_in(&j.prog)
                            .map_err(|e| refuse(name, path, e))?,
                    )
                };
                j.held = Some((state.clone(), binding));
            }
            Some(state)
        };
        // A document that cannot be evaluated at the initial state is
        // refused here, with EarthSciAST's message, rather than failing
        // every step of the run.
        // A reader of handed-on values (§6.14) is evaluated only inside its
        // spans; its handed documents are checked at the initial state
        // instead, below.
        let mut checked = vec![];
        if !rhs.handed.reads_spans() {
            checked.push((&rhs, rhs_path));
        }
        if let (Some(j), Some(path)) = (&jacobian, jac_path) {
            checked.push((j, path));
        }
        // §6.13 (D251): an operator's residual document is checked with
        // its invariant observeds at the initial state.
        let _invariants = match invariants.get(name) {
            Some(inv) => enter_invariant_docs::<f64>(&[inv], &|j| m.u0[j], &m.p, tspan.0)
                .map_err(|e| refuse(name, rhs_path, format!("at the initial state: {e}")))?,
            None => None,
        };
        for (doc, path) in checked {
            doc.check_at(&m.u0, &m.p, tspan.0)
                .map_err(|e| refuse(name, path, format!("at the initial state: {e}")))?;
        }
        let time_doc = match (time_prog, &b.time_path) {
            (Some(tp), Some(path)) => {
                let mut d = Document::new(tp, &m.dofs, &m.params, &forcing, timeline.clone())
                    .map_err(|e| refuse(name, path, e))?;
                d.label = profile_name(path);
                if let Some(state) = &held {
                    let offs = state
                        .offsets_in(&d.prog)
                        .map_err(|e| refuse(name, path, e))?;
                    d.held = Some((state.clone(), HeldBinding::State(offs)));
                }
                d.check_at(&m.u0, &m.p, tspan.0)
                    .map_err(|e| refuse(name, path, format!("at the initial state: {e}")))?;
                Some(d)
            }
            _ => None,
        };
        // §6.6 (M4): a right-hand-side operator's parameter product.
        let vjp = match docs.get(&(name.clone(), "vjp".to_string())) {
            Some(path) => Some(PlannedProduct::load(
                &files,
                tspan,
                name,
                &entry["vjp"],
                &m.dofs,
                None,
                &m.params,
                &forcing,
                &timeline,
                path,
            )?),
            None => None,
        };
        // An operator reference in a band's column index resolves against
        // the right-hand-side document's registry, the bands' source.
        let band_ops = if jacobian.is_some() {
            band_operators(
                entry["structure"]["bands"]
                    .as_array()
                    .map_or(&[][..], Vec::as_slice),
                || Ok(rhs.prog.program().flattened().operators()),
            )
            .map_err(|e| refuse(name, rhs_path, e))?
        } else {
            OperatorRegistry::default()
        };
        let mut op = build_operator(
            name,
            entry,
            &m.dofs,
            &m.shapes,
            m.ncells,
            rhs,
            jacobian,
            time_doc,
            switching,
            &band_ops,
            docs.contains_key(&(name.clone(), "split_jacobian".to_string())),
            held,
            unlocated.contains(name),
            None,
        )?;
        op.vjp = vjp;
        op.invariant = invariants.get(name).cloned();
        let rhs_path = b.rhs_path;
        // A state product is used or refused, never passed over (§6.6).
        let path = format!("derived/{name}.vjp_u.esm");
        if docs.contains_key(&(name.clone(), "vjp_u".to_string())) != entry["vjp_u"].is_object() {
            return Err(refuse(
                name,
                &path,
                "the plan has one of this document and the operator's `vjp_u` entry without the other",
            ));
        }
        // §6.6: the state product and the second-order products the plan gives.
        for kind in ["vjp_u", "hess_u", "hess_p", "ft_vjp_u", "ft_vjp_p"] {
            if let Some(path) = docs.get(&(name.clone(), kind.to_string())) {
                let io = hvp_io(kind, &entry[kind]);
                let h = PlannedHvp::load(
                    &files, tspan, name, &io, &m.dofs, &m.params, &forcing, &timeline, path,
                )?;
                op.hvp.insert(kind.to_string(), h);
            }
        }
        // §6.6 (D286): the forcing products the plan gives. A first-order
        // one has its cotangent input as the one stage pair's `μ`.
        for kind in ["vjp_forcing", "hess_forcing", "ft_vjp_forcing"] {
            if let Some(path) = docs.get(&(name.clone(), kind.to_string())) {
                let io = hvp_io(kind, &entry[kind]);
                let h = PlannedHvp::load(
                    &files, tspan, name, &io, &m.dofs, &m.params, &forcing, &timeline, path,
                )?;
                op.fprod.insert(kind.to_string(), h);
            }
        }
        op.fixed = fixed_parameters(&b.baked, &rhs_path);
        if let Some(kept) = timeline.kept() {
            op.fixed.extend_from_slice(&kept.fixed);
        }
        if let (Some(sw), Some((mine, shifts))) = (op.switching.as_mut(), product_shifts) {
            for kind in [
                "vjp",
                "vjp_u",
                "hess_u",
                "hess_p",
                "ft_vjp_u",
                "ft_vjp_p",
                "vjp_forcing",
                "hess_forcing",
                "ft_vjp_forcing",
            ] {
                let Some(path) = docs.get(&(name.clone(), kind.to_string())) else {
                    continue;
                };
                let build = shifted_product_builder(
                    &files,
                    tspan,
                    ShiftedProductSpec {
                        name: name.clone(),
                        kind: kind.to_string(),
                        io: hvp_io(kind, &entry[kind]),
                        dofs: m.dofs.clone(),
                        params: m.params.clone(),
                        forcing: forcing.clone(),
                        timeline: timeline.clone(),
                        path: path.clone(),
                        sites: mine.clone(),
                        shifts: shifts.clone(),
                    },
                )?;
                sw.products.insert(
                    kind.to_string(),
                    ShiftedProduct {
                        built: std::sync::OnceLock::new(),
                        build,
                    },
                );
            }
        }
        operators.push(Arc::new(op));
    }

    // The problem: names and layout for run configs' variable references.
    // The toy problems' one index set is `cell` (spec/toy-problems.md), so
    // a cell index is given exactly when every state's shape is `[cell]`.
    let mut variables = vec![String::new(); m.dofs.n];
    let mut cell_of = vec![0usize; m.dofs.n];
    let mut state_dofs = BTreeMap::new();
    for name in m.dofs.states.keys() {
        let r = m.dofs.dofs_of(name).expect("a state");
        for (k, j) in r.clone().enumerate() {
            variables[j] = name.clone();
            cell_of[j] = k;
        }
        state_dofs.insert(name.clone(), r.collect());
    }
    // §6.8 (D132): the map operators, the observed step limits and the named
    // absolute tolerances, each a
    // document built as a frozen residual document.
    let mut maps: Vec<Arc<dyn crate::operator::MapOperator<T>>> = Vec::new();
    let mut limits: BTreeMap<String, Arc<dyn crate::algebraic::FrozenEval>> = BTreeMap::new();
    let mut abstols: BTreeMap<String, Arc<dyn crate::algebraic::FrozenEval>> = BTreeMap::new();
    // §6.10 (D212): each subcycle's switching document, of its located
    // regimes and then their switching functions.
    let mut switching: BTreeMap<String, Arc<dyn crate::algebraic::FrozenEval>> = BTreeMap::new();
    let mut observed: Vec<(&(String, String), &String)> = docs
        .iter()
        .filter(|((_, k), _)| matches!(k.as_str(), "map" | "limit" | "abstol" | "switching"))
        .collect();
    observed.sort();
    for ((o, kind), path) in observed {
        let entry = &plan["operators"][o.as_str()];
        let (targets, names): (Vec<String>, Vec<String>) = if kind == "switching" {
            let node = find_node(&plan["schedule"], o)
                .ok_or_else(|| refuse(o, path, "the schedule has no subcycle with this id"))?;
            let tol = &node["tolerance"];
            let strs = |k: &str| -> Vec<String> {
                tol[k]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            };
            let mut names = strs("locate");
            names.extend(
                strs("switching")
                    .iter()
                    .enumerate()
                    .map(|(k, r)| format!("{r} (switching function {})", k + 1)),
            );
            (vec![], names)
        } else if kind == "map" {
            entry["writes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(|t| {
                    let src = entry["map"][t].as_str().unwrap_or_default().to_string();
                    (t.to_string(), src)
                })
                .unzip()
        } else {
            (vec![], vec![o.clone()])
        };
        let f = PlannedFrozen::load(
            &files,
            tspan,
            o,
            &json!({ "frozen": names }),
            &m.dofs,
            &m.params,
            &forcing,
            &timeline,
            &[],
            path,
            None,
            aux_programs.remove(path.as_str()),
            readers.get(path.as_str()).map_or(&[][..], Vec::as_slice),
            None,
        )?;
        if readers.contains_key(path.as_str()) {
            handed_bound.push((path.clone(), f.resid.handed.clone(), f.resid.prog.clone()));
        }
        if kind == "switching" {
            switching.insert(o.clone(), Arc::new(f));
            continue;
        }
        if kind == "abstol" {
            if f.fdofs.len() != 1 {
                return Err(refuse(o, path, "an abstol document evaluates one value"));
            }
            abstols.insert(o.clone(), Arc::new(f));
            continue;
        }
        if kind == "map" {
            let mut tdofs = Vec::new();
            let mut ptargets = Vec::new();
            for (k, (t, fd)) in targets.iter().zip(&f.fdofs).enumerate() {
                // D146: a scalar parameter target.
                if m.dofs.dofs_of(t).is_none() {
                    let i = m.params.iter().position(|x| x == t).ok_or_else(|| {
                        refuse(
                            o,
                            path,
                            format!("its target {t} is neither a state nor a scalar parameter"),
                        )
                    })?;
                    if fd.len() != 1 {
                        return Err(refuse(
                            o,
                            path,
                            format!(
                                "its parameter target {t} is scalar, its source has {} elements",
                                fd.len()
                            ),
                        ));
                    }
                    ptargets.push((k, i));
                    tdofs.push(0..0);
                    continue;
                }
                let r = m
                    .dofs
                    .dofs_of(t)
                    .ok_or_else(|| refuse(o, path, format!("its target {t} is not a state")))?;
                if r.len() != fd.len() {
                    return Err(refuse(
                        o,
                        path,
                        format!(
                            "its target {t} has {} elements, its source {}",
                            r.len(),
                            fd.len()
                        ),
                    ));
                }
                tdofs.push(r);
            }
            maps.push(Arc::new(PlannedMap {
                name: o.clone(),
                frozen: f,
                targets: tdofs,
                params: ptargets,
            }));
        } else {
            // One value, or one per group of a subcycle with `group`
            // (D196), which the schedule checks against its groups.
            if f.fdofs.len() != 1 || f.fdofs[0].is_empty() {
                return Err(refuse(o, path, "a limit document evaluates one observed"));
            }
            limits.insert(o.clone(), Arc::new(f));
        }
    }
    // §7.8: the documents of values the other side of a lift takes, each a
    // document of observeds as a map document is.
    let mut crossings = Crossings::new();
    for path in part.map_or(&[][..], |p| p.crossings) {
        let f = PlannedFrozen::load(
            &files,
            tspan,
            path,
            &Value::Null,
            &m.dofs,
            &m.params,
            &forcing,
            &timeline,
            &[],
            path,
            None,
            aux_programs.remove(path.as_str()),
            &[],
            None,
        )?;
        crossings.insert(path.clone(), Arc::new(f));
    }
    if let Some(output) = &output {
        crate::output::validate(output, tspan, &m.shapes, &m.sizes)?;
    }
    // §6.14 (D262): the handed documents, each a document of its observeds
    // as a limit or map document is, and every reader's handed states of
    // their lengths.
    let mut handed = Vec::new();
    for h in &handed_specs {
        let f = PlannedFrozen::load(
            &files,
            tspan,
            &h.node,
            &json!({ "frozen": h.observeds }),
            &m.dofs,
            &m.params,
            &forcing,
            &timeline,
            &[],
            &h.document,
            None,
            aux_programs.remove(h.document.as_str()),
            &[],
            None,
        )?;
        if !f.resid.waits() {
            use crate::algebraic::FrozenEval;
            f.values(&m.u0, &m.p, tspan.0)
                .map_err(|e| refuse(&h.node, &h.document, format!("at the initial state: {e}")))?;
        }
        let key = handed.len();
        let progs = handed_bound
            .iter()
            .filter(|(_, b, _)| {
                b.slots
                    .iter()
                    .any(|s| s.0 == crate::handed::Source::Span(key))
            })
            .map(|(_, _, p)| p.clone())
            .collect();
        handed.push(crate::handed::HandedRun {
            spec: h.clone(),
            lens: f.fdofs.iter().map(Vec::len).collect(),
            eval: Arc::new(f),
            readers: Arc::new(crate::handed::ReaderCells::new(progs)),
        });
    }
    for (path, binding, _) in &handed_bound {
        for &(source, idx, _, len) in &binding.slots {
            let crate::handed::Source::Span(key) = source else {
                continue;
            };
            let want = handed[key].lens[idx];
            if len != want {
                return Err(cfg(format!(
                    "{path}: its handed state for {} has {len} elements, the handed value {want}",
                    handed_specs[key].observeds[idx]
                )));
            }
        }
    }
    for path in readers.keys() {
        if !handed_bound.iter().any(|(p, _, _)| p == path) {
            return Err(cfg(format!(
                "plan.json: handed lists the reader {path}, which is not a right-hand-side, map or limit document the plan runs"
            )));
        }
    }
    let by_cell = m.shapes.values().all(|s| s.len() == 1 && s[0] == "cell");
    let problem = ToyProblem {
        name: plan["inputs"]["model"]["path"]
            .as_str()
            .unwrap_or("plan")
            .to_string(),
        n: m.dofs.n,
        param_names: m.params,
        p: m.p,
        u0: m.u0,
        tspan,
        variables,
        cells: by_cell.then_some(cell_of),
        operators,
        maps,
        invariants: vec![],
        extents: m.dofs.states.clone(),
        algebraic,
        limits,
        abstols,
        switching,
        handed,
        shapes: m.shapes,
        initial_condition: ic_products,
    };

    // The run config of the resolved schedule and step (spec/plan.md §7.1,
    // §7.3), each leaf given its partition from the plan's (§7.4,
    // spec/partitioning.md §10.2). The plan's precision is f64 throughout
    // and not read.
    let mut schedule = plan["schedule"].clone();
    leaf_partitions(&mut schedule, &plan["partition"]);
    let mut rc = json!({
        "esm_integrator": crate::SPEC_VERSION,
        "model": problem.name,
        "schedule": schedule,
    });
    if !plan["step"].is_null() {
        rc["step"] = plan["step"].clone();
    }
    if !plan["backend"].is_null() {
        rc["backend"] = plan["backend"].clone();
    }
    if let Some(output) = output {
        if let Some(adjoint) = output.adjoint {
            rc["adjoint"] = adjoint;
        }
        rc["output"] = plan["output"].clone();
    }
    // The resolved restart (spec/plan.md §7.3, D198).
    // Its restart files carry the plan's identity, which a resumed run
    // checks (spec/tape.md §6).
    if !plan["restart"].is_null() {
        rc["restart"] = plan["restart"].clone();
        if let Some(r) = rc["restart"].as_object_mut() {
            r.insert(
                "plan_sha256".into(),
                crate::restart::plan_sha256(&plan).into(),
            );
        }
    }
    let mut run_config = RunConfig::from_value(&rc)?;
    run_config.compiler = files.builds.compiler;
    // D265, D309: every array parameter the host named is one a document
    // declares, and a run may set only those.
    {
        let (names, declared) = (&host_slots.names, files.declared.borrow());
        timeline.name_array_inputs(names.clone(), declared.clone());
        timeline.check_array_inputs(names)?;
    }
    let whole_in_groups = timeline.whole_in_groups.clone();
    let plan = LoadedPlan {
        problem,
        run_config,
        tspan,
        state_dofs,
        timeline,
        initial,
        passes: files.builds.tally().with_whole_in_groups(whole_in_groups),
    };
    Ok(LoadedSide { plan, crossings })
}

/// Gives every leaf of the resolved schedule `node` its partition from the
/// plan's `partition` (its `shards`, `lanes` and `reshard` by node id).
fn leaf_partitions(node: &mut Value, partition: &Value) {
    match node {
        Value::Object(o) => {
            if o.contains_key("leaf") {
                if let Some(id) = o.get("id").and_then(Value::as_str).map(str::to_string) {
                    let mut part = serde_json::Map::new();
                    for k in ["shards", "lanes", "reshard"] {
                        if let Some(v) = partition.get(k).and_then(|m| m.get(&id)) {
                            part.insert(k.to_string(), v.clone());
                        }
                    }
                    if !part.is_empty() {
                        o.insert("partition".into(), Value::Object(part));
                    }
                }
            }
            for v in o.values_mut() {
                leaf_partitions(v, partition);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|v| leaf_partitions(v, partition)),
        _ => {}
    }
}

/// EarthSciAST's initial state of a right-hand-side document (defaults and
/// `ic` equations), in canonical order (spec/plan.md §4, §6.1.2).
pub(crate) fn initial_state(
    prob: &earthsci_ast::EsmProblem,
    dofs: &Dofs,
) -> Result<Vec<f64>, String> {
    let u0 =
        earthsci_ast::initial_state(prob).map_err(|e| format!("EarthSciAST initial_state: {e}"))?;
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

/// Add the program's data slots to the timeline, checking their planned shapes.
fn register_forcing_slots(
    prog: &RhsProgram,
    sizes: &BTreeMap<String, usize>,
    forcing: &BTreeMap<String, PlanForcing>,
    kept: &BTreeSet<String>,
    slots: &mut BTreeMap<String, earthsci_ast::ForcingSlot>,
) -> Result<(), String> {
    for slot in prog.forcing_slots() {
        // A kept observed's slot is filled from the kept document
        // (spec/plan.md §6.12), not by the data layer.
        if slot.kind == SlotKind::ArrayParameter || kept.contains(&slot.name) {
            continue;
        }
        let planned = forcing.get(&slot.name).ok_or_else(|| {
            format!(
                "its forcing slot {} is not in the plan's forcing",
                slot.name
            )
        })?;
        let want: Option<Vec<usize>> = planned
            .shape
            .iter()
            .map(|x| sizes.get(x).copied())
            .collect();
        if want.as_ref() != Some(&slot.shape) {
            return Err(format!(
                "its forcing slot {} has the shape {:?}, the plan's forcing {:?}",
                slot.name, slot.shape, planned.shape
            ));
        }
        slots.insert(slot.name.clone(), slot.clone());
    }
    Ok(())
}

/// The sizes of a derived document's index sets (spec/plan.md §6.1: every
/// one an interval).
pub(crate) fn index_set_sizes(doc: &Value) -> BTreeMap<String, usize> {
    doc["index_sets"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(k, v)| Some((k.clone(), v["size"].as_u64()? as usize)))
        .collect()
}

/// Each state's index sets, as the flattened document declares them
/// (spec/plan.md §6.1: a derived document writes every state's shape): the
/// flattened system its program was built from.
fn state_shapes(
    flat: &earthsci_ast::FlattenedSystem,
    dofs: &Dofs,
) -> Result<BTreeMap<String, Vec<String>>, String> {
    dofs.states
        .iter()
        .map(|(name, (_, ext))| {
            let v = flat
                .state_variables
                .get(name)
                .ok_or_else(|| format!("the flattened document has no state {name}"))?;
            let shape = v.shape.clone().unwrap_or_default();
            if shape.len() != ext.len() {
                return Err(format!(
                    "the state {name} has the index sets {shape:?} for {} dimensions",
                    ext.len()
                ));
            }
            Ok((name.clone(), shape))
        })
        .collect()
}

/// An algebraic operator's frozen documents (spec/plan.md §6.5), bound to
/// their own canonical layout: the model's states and the frozen states
/// `FrozenEval.frozen_m`.
pub(crate) struct PlannedFrozen {
    /// The frozen observeds, in order (the plan entry's `frozen`).
    names: Vec<String>,
    resid: Document,
    /// The frozen observeds alone, when `resid` also computes G.
    observeds: Option<Document>,
    jac: Option<Document>,
    /// The length of the frozen layout.
    nf: usize,
    /// Each model DOF's DOF in the frozen layout.
    tolf: Vec<usize>,
    /// Each frozen-layout DOF's model DOF, `usize::MAX` for a frozen state.
    fromf: Arc<[usize]>,
    read_slots_by_dof: ReadSlotsByDof,
    /// Per frozen observed: its frozen state's DOFs in the frozen layout,
    /// and its slots in the frozen residual document's output.
    fdofs: Vec<Vec<usize>>,
    fslots: Vec<Vec<usize>>,
    /// The frozen Jacobian's band points among the unknowns: (output slot,
    /// row position, column position), sorted by row.
    points: Vec<(usize, usize, usize)>,
    /// When the document also gives the residual (the plan entry's
    /// `frozen_gives_residual`, spec/plan.md §6.5, D245): each model DOF's
    /// slot in its output.
    gslots: Option<Vec<usize>>,
    /// The frozen residual document's canonical layout.
    layout: Dofs,
    /// A frozen-layout state buffer, reused for whole-domain evaluations.
    scratch: Mutex<Vec<f64>>,
    /// Per cell sets, each frozen observed's elements by cell, built once
    /// ([`PlannedFrozen::cell_elements`]).
    cell_elements: Mutex<Vec<(Vec<String>, Arc<CellElements>)>>,
    /// Per cell sets and list of cells, the observeds' elements there
    /// ([`PlannedFrozen::group_elements`]).
    groups: Mutex<Vec<(Vec<String>, GroupsElements)>>,
    /// The inverse, by element, found at the first located trial.
    element_cells: Mutex<Vec<(Vec<String>, ElementCells)>>,
    /// The programs that evaluate the document at several columns in one call.
    columns: columns::ColumnLanes,
    /// Those of a document that has none of the former: what depends on a
    /// column's inputs alone is computed for one column after another.
    whole: wide::WholeLanes,
}

/// Per cell (its indices on some cell sets), each frozen observed's
/// elements there: `(observed, element)`.
#[derive(Default)]
struct CellElements {
    by_cell: HashMap<Vec<i32>, Vec<(usize, usize)>>,
    whole: Vec<usize>,
}

/// By list of cells, the observeds' elements there; `None` where an observed
/// is not over the cells.
type GroupsElements = HashMap<Vec<i32>, Option<Arc<crate::handed::GroupElements>>>;

/// Per frozen observed, the cell of each element; `None` for one that lacks
/// one of the sets.
type ElementCells = Arc<Vec<Option<Vec<Vec<i32>>>>>;

fn read_frozen_state(fromf: &[usize], j: usize, x: impl FnOnce(usize) -> f64) -> f64 {
    match fromf[j] {
        usize::MAX => 0.0,
        i => x(i),
    }
}

impl PlannedFrozen {
    /// Evaluates the frozen document with its added states zeroed.
    fn eval_by<R>(
        &self,
        x: impl Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let read = |j| read_frozen_state(&self.fromf, j, &x);
        self.observeds.as_ref().unwrap_or(&self.resid).eval_by(
            read,
            self.nf,
            &self.scratch,
            p,
            t,
            g,
        )
    }

    /// A span's values (§6.14) into `vals`, whose buffers are reused, and
    /// whether the document was evaluated at a group's cells. In a cell
    /// scope, gather only the group's elements when the mapping is known.
    pub(crate) fn handed_values_into(
        &self,
        x: &dyn Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        vals: &mut crate::handed::Buffers,
    ) -> Result<bool, String> {
        use crate::handed::Buffers;

        let at_cells = crate::algebraic::FrozenEval::at_cells(self);
        let at = if at_cells { cell_scope() } else { None };
        let at = at.and_then(|(sets, cells)| self.group_elements(&sets, &cells));
        let Some(at) = at else {
            self.eval_by(x, p, t, |du| {
                if !matches!(vals, Buffers::Whole(_)) {
                    *vals = Buffers::Whole(Vec::new());
                }
                let Buffers::Whole(full) = vals else {
                    unreachable!()
                };
                full.resize_with(self.fslots.len(), Vec::new);
                for (v, s) in full.iter_mut().zip(&self.fslots) {
                    v.clear();
                    v.extend(s.iter().map(|&k| du[k]));
                }
            })?;
            return Ok(at_cells);
        };
        let mut values = match std::mem::take(vals) {
            Buffers::Cells(_, values) => values,
            Buffers::Whole(_) => Vec::new(),
        };
        values.clear();
        let doc = self.observeds.as_ref().unwrap_or(&self.resid);
        let served = cell_scope()
            .is_some_and(|(_, cells)| wide::served_elements(doc, &cells, &at, &mut values));
        // The group's own evaluation has the same bits ([`Document::eval_by`]
        // checks them where the shared call's are not taken here).
        if !served || cfg!(debug_assertions) {
            let taken = served.then(|| std::mem::take(&mut values));
            self.eval_by(x, p, t, |du| {
                values.extend(at.slots.iter().map(|&k| du[k]));
            })?;
            let same = |(a, b): (&f64, &f64)| a.to_bits() == b.to_bits();
            assert!(taken.is_none_or(|v| v.iter().zip(&values).all(same)));
        }
        *vals = Buffers::Cells(at, values);
        Ok(at_cells)
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        files: &PlanDocs<'_>,
        tspan: (f64, f64),
        name: &str,
        entry: &Value,
        dofs: &Dofs,
        params: &[String],
        forcing: &BTreeMap<String, PlanForcing>,
        timeline: &Arc<ForcingTimeline>,
        zdofs: &[usize],
        rpath: &str,
        jpath: Option<&String>,
        residual: Option<RhsProgram>,
        handed: &[(usize, usize, String)],
        invariant: Option<&Arc<Invariant>>,
    ) -> Result<PlannedFrozen, Error> {
        let rprog = match residual {
            Some(program) => program,
            None => {
                files
                    .build_program(rpath, tspan)
                    .map_err(|e| refuse(name, rpath, e))?
                    .1
            }
        };
        // §6.14, §6.13: a reader's handed and invariant states are its own.
        let lf = program_dofs(&rprog, |n| {
            files.stand_ins.contains(n)
                || handed.iter().any(|(_, _, q)| q == n)
                || invariant.is_some_and(|i| i.position(n).is_some())
        });
        let mut tolf = vec![0usize; dofs.n];
        for (st, (start, ext)) in &dofs.states {
            let r = lf.dofs_of(st).ok_or_else(|| {
                refuse(name, rpath, format!("it does not declare the state {st}"))
            })?;
            if lf.states[st].1 != *ext {
                return Err(refuse(
                    name,
                    rpath,
                    format!("its state {st} has other extents than the model's"),
                ));
            }
            for (k, j) in r.enumerate() {
                tolf[start + k] = j;
            }
        }
        // The frozen bands resolve their references against this document's
        // registry (§6.5).
        let resid_ops = || Ok(rprog.flattened().operators());
        let band_ops = match entry["frozen_bands"].as_array() {
            Some(bands) if jpath.is_some() => {
                band_operators(bands, resid_ops).map_err(|e| refuse(name, rpath, e))?
            }
            _ => OperatorRegistry::default(),
        };
        let mut resid = Document::reading(
            rprog,
            &lf,
            params,
            forcing,
            timeline.clone(),
            invariant.map(|i| (i, true)),
        )
        .map_err(|e| refuse(name, rpath, e))?;
        resid.label = profile_name(rpath);
        resid
            .bind_handed(handed)
            .map_err(|e| refuse(name, rpath, e))?;
        let (mut fdofs, mut fslots): (Vec<Vec<usize>>, Vec<Vec<usize>>) = (vec![], vec![]);
        loop {
            let x = format!(
                "{}.frozen_{}",
                earthsci_integrator_planner::derived::FROZEN_COMPONENT,
                fdofs.len() + 1
            );
            let Some(r) = lf.dofs_of(&x) else { break };
            let (off, _) = resid
                .prog
                .block_range(&x)
                .ok_or_else(|| refuse(name, rpath, format!("no block {x}")))?;
            fslots.push(r.clone().map(|j| off + j - r.start).collect());
            fdofs.push(r.collect());
        }
        // D245: the residual's slots, by model DOF.
        let gslots = if entry["frozen_gives_residual"].as_bool() == Some(true) {
            let mut g = vec![0usize; dofs.n];
            for (st, (start, _)) in &dofs.states {
                let r = lf.dofs_of(st).expect("checked above");
                let (off, _) = resid
                    .prog
                    .block_range(st)
                    .ok_or_else(|| refuse(name, rpath, format!("no block {st}")))?;
                for (k, j) in r.clone().enumerate() {
                    g[start + k] = off + j - r.start;
                }
            }
            Some(g)
        } else {
            None
        };
        let observeds = if gslots.is_some() {
            // Keep the original state and output layout, including the zero
            // derivatives of model states, when selecting the frozen terms.
            // Its invariant states too (D269): one the selection did not
            // write would be an input of the cut program, which an
            // evaluation at cells does not fill.
            let mut writes: Vec<String> = lf.states.keys().cloned().collect();
            if let Some(inv) = invariant {
                writes.extend(
                    inv.names
                        .iter()
                        .filter(|n| resid.prog.block_range(n).is_some())
                        .cloned(),
                );
            }
            let selection = RhsSelection {
                writes: Some(writes),
                terms: Some(vec![TermOrigin::Component {
                    component: FROZEN_MODEL.into(),
                }]),
            };
            let prog = resid
                .prog
                .program()
                .select(&selection)
                .map_err(|e| refuse(name, rpath, e))?;
            // A program of its own, cut from the residual's under its
            // switches: one of the plan's builds (D249).
            files
                .builds
                .note_selection(&format!("{rpath} (frozen observeds)"), &prog);
            let mut doc = Document::reading(
                prog,
                &lf,
                params,
                forcing,
                timeline.clone(),
                invariant.map(|i| (i, true)),
            )
            .map_err(|e| refuse(name, rpath, e))?;
            doc.label = resid.label.clone();
            doc.bind_handed(handed)
                .map_err(|e| refuse(name, rpath, e))?;
            Some(doc)
        } else {
            None
        };
        if lf.n != dofs.n + fdofs.iter().map(Vec::len).sum::<usize>() {
            return Err(refuse(
                name,
                rpath,
                "it declares states other than the model's and its frozen states",
            ));
        }
        let mut points = vec![];
        let jac = match jpath {
            None => None,
            Some(jp) => {
                let (_, jprog) = files
                    .build_program(jp, tspan)
                    .map_err(|e| refuse(name, jp, e))?;
                let mut jac = Document::new(jprog, &lf, params, forcing, timeline.clone())
                    .map_err(|e| refuse(name, jp, e))?;
                jac.label = profile_name(jp);
                let zpos: HashMap<usize, usize> = zdofs
                    .iter()
                    .enumerate()
                    .map(|(i, &d)| (tolf[d], i))
                    .collect();
                let frozen_bands = entry["frozen_bands"]
                    .as_array()
                    .ok_or_else(|| refuse(name, jp, "the plan entry has no frozen_bands"))?;
                for (k, b) in frozen_bands.iter().enumerate() {
                    let field = band_field(k + 1);
                    let (base, len) = jac
                        .prog
                        .block_range(&field)
                        .ok_or_else(|| refuse(name, jp, format!("it has no {field}")))?;
                    let mut with_coef = b.clone();
                    with_coef["coef"] = json!(0);
                    let en = earthsci_astdiff::parse_band(&with_coef)
                        .map_err(|e| refuse(name, jp, format!("band {}: {e}", k + 1)))?;
                    let scatter = band_scatter(&lf, &en, &band_ops, len, &field)
                        .map_err(|e| refuse(name, jp, format!("band {}: {e}", k + 1)))?;
                    for (off, r, c) in scatter {
                        if let (Some(&ri), Some(&ci)) = (zpos.get(&r), zpos.get(&c)) {
                            points.push((base + off, ri, ci));
                        }
                    }
                }
                Some(jac)
            }
        };
        let mut names: Vec<String> = entry["frozen"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        // A document that belongs to no operator has no entry to name them.
        if entry.is_null() {
            names = (1..=fdofs.len())
                .map(earthsci_integrator_planner::algebraic::frozen_state)
                .collect();
        }
        if names.len() != fdofs.len() {
            return Err(refuse(
                name,
                rpath,
                format!(
                    "the plan entry lists {} frozen observeds, the document {}",
                    names.len(),
                    fdofs.len()
                ),
            ));
        }
        // Preserve the accumulation order of bands that contribute to the same entry.
        points.sort_by_key(|&(_, row, _)| row);
        let values = || fslots.iter().flatten().copied();
        Ok(PlannedFrozen {
            names,
            resid: resid.handing_back(values().chain(gslots.iter().flatten().copied())),
            observeds: observeds.map(|doc| doc.handing_back(values())),
            jac: jac.map(|doc| doc.handing_back(points.iter().map(|&(k, _, _)| k))),
            nf: lf.n,
            fromf: {
                let mut fromf = vec![usize::MAX; lf.n];
                for (i, &j) in tolf.iter().enumerate() {
                    fromf[j] = i;
                }
                fromf.into()
            },
            tolf,
            fdofs,
            fslots,
            points,
            gslots,
            layout: lf,
            scratch: Mutex::new(Vec::new()),
            cell_elements: Mutex::new(Vec::new()),
            groups: Mutex::new(Vec::new()),
            element_cells: Mutex::new(Vec::new()),
            columns: Default::default(),
            whole: Default::default(),
            read_slots_by_dof: Default::default(),
        })
    }

    /// The elements of the observeds at `cells` of `sets`, found once per
    /// list; `None` when an observed lacks a set.
    fn group_elements(
        &self,
        sets: &[String],
        cells: &[i32],
    ) -> Option<Arc<crate::handed::GroupElements>> {
        let mut found = self.groups.lock().unwrap_or_else(|e| e.into_inner());
        let of = match found.iter().position(|(s, _)| s[..] == *sets) {
            Some(k) => &mut found[k].1,
            None => {
                found.push((sets.to_vec(), HashMap::new()));
                &mut found.last_mut().expect("just pushed").1
            }
        };
        if let Some(at) = of.get(cells) {
            return at.clone();
        }
        let by = self.cell_elements(sets);
        let at = by.whole.is_empty().then(|| {
            let mut at = crate::handed::GroupElements::default();
            at.of.resize_with(self.fslots.len(), Vec::new);
            for cell in cells.chunks_exact(sets.len().max(1)) {
                for &(m, e) in by.by_cell.get(cell).into_iter().flatten() {
                    at.of[m].push((e, at.slots.len()));
                    at.slots.push(self.fslots[m][e]);
                }
            }
            Arc::new(at)
        });
        of.insert(cells.to_vec(), at.clone());
        at
    }

    /// Each frozen observed's elements by cell of `sets`, built once.
    fn cell_elements(&self, sets: &[String]) -> Arc<CellElements> {
        let mut built = self.cell_elements.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, c)) = built.iter().find(|(s, _)| s[..] == sets[..]) {
            return c.clone();
        }
        let doc = self.observeds.as_ref().unwrap_or(&self.resid);
        let mut by = CellElements::default();
        for (m, slots) in self.fslots.iter().enumerate() {
            let name = earthsci_integrator_planner::algebraic::frozen_state(m + 1);
            match block_cells(&doc.prog, &name, sets) {
                Some(coords) if coords.len() == slots.len() => {
                    for (e, c) in coords.into_iter().enumerate() {
                        by.by_cell.entry(c).or_default().push((m, e));
                    }
                }
                _ => by.whole.push(m),
            }
        }
        let c = Arc::new(by);
        built.push((sets.to_vec(), c.clone()));
        c
    }

    /// The elements of each frozen observed at the scope's cells.
    fn elements_at_cells(&self) -> Option<Arc<crate::algebraic::HeldElements>> {
        let (sets, cells) = cell_scope()?;
        let sizes: Vec<usize> = self.fslots.iter().map(Vec::len).collect();
        let by = self.cell_elements(&sets);
        let mut elements = vec![Vec::new(); sizes.len()];
        for cell in cells.chunks_exact(sets.len().max(1)) {
            for &(m, e) in by.by_cell.get(cell).into_iter().flatten() {
                elements[m].push(e);
            }
        }
        for v in &mut elements {
            v.sort_unstable();
            v.dedup();
        }
        for &m in &by.whole {
            elements[m] = (0..sizes[m]).collect();
        }
        Some(Arc::new(crate::algebraic::HeldElements {
            cells,
            sizes,
            elements,
        }))
    }

    /// Per frozen observed, the cell of each element over `sets`, built
    /// once; `None` for one that lacks a set.
    fn element_cells(&self, sets: &[String]) -> ElementCells {
        let mut built = self.element_cells.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, c)) = built.iter().find(|(s, _)| s[..] == sets[..]) {
            return Arc::clone(c);
        }
        let doc = self.observeds.as_ref().unwrap_or(&self.resid);
        let cells = self.fslots.iter().enumerate().map(|(m, slots)| {
            let name = earthsci_integrator_planner::algebraic::frozen_state(m + 1);
            block_cells(&doc.prog, &name, sets).filter(|at| at.len() == slots.len())
        });
        let c: ElementCells = Arc::new(cells.collect());
        built.push((sets.to_vec(), Arc::clone(&c)));
        c
    }

    /// The frozen layout's state at the model state `x`, its frozen states
    /// zero, into `uf`.
    fn state_into(&self, x: &[f64], uf: &mut Vec<f64>) {
        crate::profile::domain_copy("a frozen document's state", self.nf);
        uf.clear();
        uf.resize(self.nf, 0.0);
        for (i, &j) in self.tolf.iter().enumerate() {
            uf[j] = x[i];
        }
    }

    /// The frozen layout's state at the model state `x`, its frozen states
    /// zero.
    fn state(&self, x: &[f64]) -> Vec<f64> {
        let mut uf = vec![0.0; self.nf];
        for (i, &j) in self.tolf.iter().enumerate() {
            uf[j] = x[i];
        }
        uf
    }
}

/// A map operator a plan supplies (spec/plan.md §5.1.5, §6.8, D132): its map
/// document, evaluated as a frozen residual document, and each target's
/// canonical DOFs, in target order. It takes no discrete decisions; its
/// adjoint calls are refused, as the planner refuses an adjoint through a
/// map (`unsupported_map_adjoint`).
pub(crate) struct PlannedMap {
    name: String,
    frozen: PlannedFrozen,
    /// Per target, in the plan's order, its state DOFs (empty for a
    /// parameter target).
    targets: Vec<std::ops::Range<usize>>,
    /// The parameter targets (D146): `(target position, parameter index)`.
    params: Vec<(usize, usize)>,
}

impl PlannedMap {
    pub(crate) fn of<T: Scalar>(op: &dyn crate::operator::MapOperator<T>) -> Option<&Self> {
        op.as_any()?.downcast_ref::<Self>()
    }

    /// The map's targets among the group's DOFs, in ascending order.
    pub(crate) fn writes_among(&self, group: &BTreeSet<usize>) -> Vec<usize> {
        let mut writes: Vec<_> = self
            .targets
            .iter()
            .flat_map(|range| group.range(range.clone()).copied())
            .collect();
        writes.sort_unstable();
        writes
    }

    /// Writes just the selected target values, all evaluated at the same
    /// pre-map state. A planned map has no decisions to record or replay.
    pub(crate) fn apply_among<T: Scalar>(
        &self,
        out: &mut Vec<T>,
        writes: &[usize],
        u: &[T],
        p: &[f64],
        t: f64,
    ) {
        out.resize(writes.len(), T::from_f64(f64::NAN));
        if writes.is_empty() {
            return;
        }
        let result = self.frozen.eval_by(
            |j| u[j].to_f64(),
            p,
            t,
            |du| {
                for (ds, slots) in self.targets.iter().zip(&self.frozen.fslots) {
                    let start = writes.partition_point(|&j| j < ds.start);
                    let end = writes.partition_point(|&j| j < ds.end);
                    for (dst, &j) in out[start..end].iter_mut().zip(&writes[start..end]) {
                        *dst = T::from_f64(du[slots[j - ds.start]]);
                    }
                }
            },
        );
        if result.is_err() {
            out.fill(T::from_f64(f64::NAN));
        }
    }
}

impl<T: Scalar> crate::operator::MapOperator<T> for PlannedMap {
    fn name(&self) -> &str {
        &self.name
    }
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
    fn forcing_refresh_times(&self) -> &[f64] {
        use crate::algebraic::FrozenEval;
        self.frozen.forcing_refresh_times()
    }
    fn fixed_parameters(&self) -> &[(usize, f64, String)] {
        use crate::algebraic::FrozenEval;
        self.frozen.fixed_parameters()
    }
    fn writes(&self) -> Vec<usize> {
        let mut w: Vec<usize> = self.targets.iter().cloned().flatten().collect();
        w.sort_unstable();
        w
    }
    fn param_writes(&self) -> Vec<usize> {
        self.params.iter().map(|&(_, i)| i).collect()
    }
    fn apply_params(&self, p_out: &mut [f64], u: &[T], p: &[f64], t: f64, _dt: f64) {
        use crate::algebraic::FrozenEval;
        if self.params.is_empty() {
            return;
        }
        let uf: Vec<f64> = u.iter().map(|x| x.to_f64()).collect();
        match self.frozen.values(&uf, p, t) {
            Ok(vals) => {
                for &(k, i) in &self.params {
                    p_out[i] = vals[k][0];
                }
            }
            Err(_) => {
                for &(_, i) in &self.params {
                    p_out[i] = f64::NAN;
                }
            }
        }
    }
    fn apply(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, _dt: f64, _mask: &mut Vec<u8>) {
        use crate::algebraic::FrozenEval;
        let owned: Vec<f64>;
        let uf: &[f64] = match as_f64s(u) {
            Some(u) => u,
            None => {
                owned = u.iter().map(|x| x.to_f64()).collect();
                &owned
            }
        };
        match self.frozen.values(uf, p, t) {
            Ok(vals) => {
                for (ds, v) in self.targets.iter().zip(vals) {
                    for (dst, x) in out[ds.clone()].iter_mut().zip(v) {
                        *dst = T::from_f64(x);
                    }
                }
            }
            // A failed evaluation makes the targets non-finite, which the
            // next step refuses.
            Err(_) => {
                for ds in &self.targets {
                    out[ds.clone()].fill(T::from_f64(f64::NAN));
                }
            }
        }
    }
    fn apply_frozen(&self, out: &mut [T], u: &[T], p: &[f64], t: f64, dt: f64, _mask: &[u8]) {
        let mut m = Vec::new();
        self.apply(out, u, p, t, dt, &mut m);
    }
    fn map_vjp(
        &self,
        _out_u: &mut [T],
        _out_p: &mut [f64],
        _u: &[T],
        _p: &[f64],
        _t: f64,
        _dt: f64,
        _mask: &[u8],
        _w: &[T],
    ) {
        panic!(
            "map {}: the adjoint of a planned map needs its map document's Jacobian, which plans do not yet hold (unsupported_map_adjoint)",
            self.name
        )
    }
    fn map_jvp(
        &self,
        _out: &mut [T],
        _u: &[T],
        _p: &[f64],
        _t: f64,
        _dt: f64,
        _mask: &[u8],
        _v_u: &[T],
        _v_p: &[f64],
    ) {
        panic!(
            "map {}: the tangent of a planned map needs its map document's Jacobian, which plans do not yet hold (unsupported_map_adjoint)",
            self.name
        )
    }
}

/// The cells one batch of an evaluation at cells holds (D190): a batch is
/// computed whole, so a few cells cost a batch.
const RELAX_CELL_CAPACITY: usize = 16;

#[cfg(test)]
thread_local! {
    static HANDED_MAP_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static RELAX_CELL_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A document evaluated at cells of its index sets (EarthSciAST's
/// `cell_program`, API_SPEC §5.8), with the buffers of its callers.
struct DocCells {
    doc: Document,
    cp: CellProgram,
    pool: Mutex<Vec<CellScratch>>,
    /// The cell sets of `cp`.
    sets: Vec<String>,
    /// The document's lane programs over `sets`, for a lane of a node round
    /// (D252), built on first use and shared with the other groups' solves
    /// (the source document's slot); `None` inside when it has none.
    lanes: LaneSlot,
    /// Per list of cells, where each cell's request takes the values of the
    /// handed and invariant states from ([`DocCells::handed_at`]).
    handed_at: Mutex<HashMap<Vec<i32>, HandedAt>>,
}

/// Where the requests of some cells take their handed values from.
struct HandedAt {
    /// Per source state of the document, the layout of its values.
    of: Vec<Arc<crate::handed::GroupElements>>,
    at: Arc<CellPlaces>,
}

/// Per cell and handed state, `(position in the column, place of the value)`.
type CellPlaces = Vec<Vec<Vec<(usize, usize)>>>;

impl DocCells {
    /// Per cell of `cells` and handed state, the positions in the column of
    /// the elements it holds and the places of their values in `keep`, found
    /// once; `None` where the values are not a group's or lack one.
    fn handed_at(
        &self,
        lanes: &crate::lanes::CellLanes,
        cells: &[i32],
        keep: &[Arc<crate::handed::Values>],
    ) -> Option<Arc<CellPlaces>> {
        use crate::handed::Buffers;

        let of = |v: &Arc<crate::handed::Values>| match &v.vals {
            Buffers::Cells(at, _) => Some(Arc::clone(at)),
            Buffers::Whole(_) => None,
        };
        let mut found = self.handed_at.lock().expect("handed places");
        if let Some(h) = found.get(cells) {
            let same = |(a, v): (&_, &Arc<crate::handed::Values>)| matches!(&v.vals, Buffers::Cells(b, _) if Arc::ptr_eq(a, b));
            if h.of.iter().zip(keep).all(same) {
                return Some(Arc::clone(&h.at));
            }
        }
        let of: Vec<_> = keep.iter().map(of).collect::<Option<_>>()?;
        let maps: Vec<_> = self
            .doc
            .handed
            .slots
            .iter()
            .zip(&of)
            .map(|(&(_, m, off, len), of)| {
                #[cfg(test)]
                HANDED_MAP_BUILDS.set(HANDED_MAP_BUILDS.get() + 1);
                let places: HashMap<usize, usize> = of.of[m].iter().copied().collect();
                (off, len, places)
            })
            .collect();
        let mut at = Vec::new();
        for cell in cells.chunks_exact(self.sets.len()) {
            let (held, _) = lanes.positions(cell);
            let mut states = Vec::new();
            for &(off, len, ref places) in &maps {
                let in_state = held.iter().filter(|(s, _)| (off..off + len).contains(s));
                let mut places: Vec<(usize, usize)> = in_state
                    .map(|(s, &k)| Some((k, *places.get(&(s - off))?)))
                    .collect::<Option<_>>()?;
                places.sort_unstable();
                states.push(places);
            }
            at.push(states);
        }
        let at = Arc::new(at);
        let h = HandedAt {
            of,
            at: Arc::clone(&at),
        };
        found.insert(cells.to_vec(), h);
        Some(at)
    }

    /// The document's lane programs over the cell sets (D252), built on
    /// first use, when every cell of `cells` lies in their range.
    fn lane_programs(&self, cells: &[i32]) -> Option<Arc<crate::lanes::CellLanes>> {
        let at = crate::profile::At::LaneBuild;
        let build = || crate::lanes::CellLanes::new(&self.doc, &self.sets);
        self.lanes
            .get_or_init(|| crate::profile::document(&self.doc.label, at, 0, build))
            .clone()
            .filter(|l| cells.chunks_exact(self.sets.len()).all(|c| l.holds(c)))
    }

    /// What [`eval`](Self::eval) evaluates at each of `cells`, as a lane of
    /// `lanes`.
    fn requests(
        &self,
        lanes: &Arc<crate::lanes::CellLanes>,
        read: impl Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        cells: &[i32],
    ) -> Result<Vec<crate::lanes::Request>, String> {
        let d = &self.doc;
        let pv = |i: usize| match d.p_index[i] {
            ParamSource::P(k) => p[k],
            ParamSource::Fixed(x) => x,
        };
        let fs = d.inputs::<f64>(None, p, t)?;
        let mut keep = Vec::new();
        d.handed.values(true, &mut keep)?;
        let extra = d.handed.extra(&[], &keep);
        let popped = self.pool.lock().expect("cell pool").pop();
        let mut s = popped.unwrap_or_else(|| d.prog.cell_scratch(&self.cp));
        // The handed values go straight into the requests where their places
        // are known, and by the document's whole state elsewhere.
        let handed = if keep.is_empty() {
            None
        } else {
            let at = self.handed_at(lanes, cells, &keep);
            if at.is_none() {
                d.handed.fill_cells(&keep, &mut s);
            }
            at
        };
        let mut out = Vec::with_capacity(cells.len() / self.sets.len());
        let r = d.prog.eval_cells_by(
            &mut s,
            read,
            pv,
            &extra,
            cells,
            |u, p, _| {
                let inputs = lanes.inputs(p, &fs);
                out.extend(
                    cells
                        .chunks_exact(self.sets.len())
                        .map(|c| lanes.request(u, &inputs, t, c)),
                );
                Ok(())
            },
            |_| (),
        );
        self.pool.lock().expect("cell pool").push(s);
        r?;
        let Some(handed) = handed else { return Ok(out) };
        for (r, states) in out.iter_mut().zip(handed.iter()) {
            for (v, at) in keep.iter().zip(states) {
                let crate::handed::Buffers::Cells(_, vals) = &v.vals else {
                    unreachable!("a group's values")
                };
                at.iter().for_each(|&(k, place)| r.set(k, vals[place]));
            }
        }
        Ok(out)
    }

    /// Evaluates at `cells` (`[D, n]`, 1-based), taking canonical state
    /// values from `read`. The program-layout result passed to `g` has
    /// unspecified values on other cells.
    fn eval<R>(
        &self,
        read: impl Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        cells: &[i32],
        g: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        crate::profile::document(
            &self.doc.label,
            crate::profile::At::Cells,
            cells.len() / self.sets.len(),
            || {
                let d = &self.doc;
                let pv = |i: usize| match d.p_index[i] {
                    ParamSource::P(k) => p[k],
                    ParamSource::Fixed(x) => x,
                };
                let fs = d.inputs::<f64>(None, p, t)?;
                // §6.13 (D269): its invariant states, at the cells.
                let mut keep = Vec::new();
                d.handed.values(true, &mut keep)?;
                let extra = d.handed.extra(&[], &keep);
                // D252: a lane's run of a node round takes its cells' columns served
                // with the other lanes' requests; a document with no lane programs
                // over the sets evaluates as alone.
                if let Some(stopped) = crate::lanes::node_stopped() {
                    if stopped {
                        return Err(crate::lanes::STOPPED.to_string());
                    }
                    if let Some(lanes) = self.lane_programs(cells) {
                        return node_eval_cells(
                            &d.prog,
                            &self.pool,
                            || d.prog.cell_scratch(&self.cp),
                            &lanes,
                            cells,
                            read,
                            pv,
                            t,
                            &fs,
                            &extra,
                            |s| d.handed.fill_cells(&keep, s),
                            g,
                        );
                    }
                }
                let popped = self.pool.lock().expect("cell pool").pop();
                let mut s = popped.unwrap_or_else(|| d.prog.cell_scratch(&self.cp));
                d.handed.fill_cells(&keep, &mut s);
                let r = d
                    .prog
                    .eval_cells_with_extra(&mut s, read, pv, t, &fs, &extra, cells, g);
                self.pool.lock().expect("cell pool").push(s);
                r
            },
        )
    }
}

/// The combined residual program's input slots by model DOF, shared by all groups.
type ReadSlotsByDof = Arc<std::sync::OnceLock<HashMap<usize, Vec<usize>>>>;

/// A `relax` node's residual and frozen observeds at cells (D190): the
/// residual operator's right-hand-side document and the frozen residual
/// document, each a cell program over the node's cell sets.
struct PlannedRelaxCells {
    resid: Arc<DocCells>,
    frozen: Arc<DocCells>,
    /// The combined document and its residual output offsets (D245).
    combined: Option<(Arc<DocCells>, Vec<usize>)>,
    /// The number of cell sets and each cell's 1-based indices on them.
    d: usize,
    cells: Vec<i32>,
    /// The cell of each unknown, by position, and its residual's offset in
    /// the residual document's output.
    cell_of: Vec<usize>,
    r_off: Vec<usize>,
    /// Per cell, the positions of the unknowns on it (D260).
    unknowns_at: Vec<Vec<usize>>,
    /// Per cell, each frozen observed's element on it: the observed, the
    /// element and its offset in the frozen residual document's output.
    frozen_at: Vec<Vec<(usize, usize, usize)>>,
    /// The frozen-to-model DOF map, shared with the other groups (D255).
    fromf: Arc<[usize]>,
    read_slots_by_dof: ReadSlotsByDof,
    /// The unknowns' DOFs, and where each cell's column of the combined
    /// document's lane programs holds what the solve sets and reads, found
    /// on first use; `None` inside when a column lacks some of it.
    dofs: Vec<usize>,
    columns: std::sync::OnceLock<Option<Arc<Vec<crate::algebraic::ColumnSlots>>>>,
}

impl Document {
    /// Binds the handed states `(span, value, name)` the plan lists for this
    /// document (spec/plan.md §6.14).
    fn bind_handed(&mut self, states: &[(usize, usize, String)]) -> Result<(), String> {
        for (key, idx, q) in states {
            let (off, len) = self.prog.block_range(q).ok_or_else(|| {
                format!("the plan's handed lists {q} for it, and it declares no state {q}")
            })?;
            self.handed
                .slots
                .push((crate::handed::Source::Span(*key), *idx, off, len));
        }
        Ok(())
    }

    /// A copy of this plain document (no shifts, no held inputs) sharing its
    /// program, for an evaluation at cells.
    fn plain_copy(&self) -> Option<Document> {
        if self.remap.is_some() || self.holds() || !self.shifts.is_empty() {
            return None;
        }
        Some(Document {
            prog: Arc::clone(&self.prog),
            sources: Default::default(),
            p_index: self.p_index.clone(),
            array_inputs: Arc::clone(&self.array_inputs),
            timeline: Arc::clone(&self.timeline),
            shifts: Vec::new(),
            remap: None,
            held: None,
            held_once: None,
            handed: self.handed.clone(),
            following: self.following.clone(),
            at_cells: Mutex::new(Vec::new()),
            relax_lanes: Mutex::new(Vec::new()),
            relax_cells: Mutex::new(Vec::new()),
            results: self.results.clone(),
            label: self.label.clone(),
        })
    }

    /// This plain document's relaxation cell program over `sets` (D190),
    /// built once and shared by the solves of every group; `None` when it
    /// is not a plain document or has no cell program over the sets.
    fn relax_cell_program(&self, sets: &[String]) -> Option<Arc<DocCells>> {
        let mut built = self.relax_cells.lock().expect("relax cell programs");
        if let Some((_, c)) = built.iter().find(|(s, _)| s[..] == sets[..]) {
            return c.clone();
        }
        let c = self.plain_copy().and_then(|doc| {
            let cp = doc.prog.cell_program(sets, RELAX_CELL_CAPACITY).ok()?;
            #[cfg(test)]
            RELAX_CELL_BUILDS.with(|count| count.set(count.get() + 1));
            Some(Arc::new(DocCells {
                doc,
                cp,
                pool: Mutex::new(Vec::new()),
                sets: sets.to_vec(),
                lanes: self.relax_lane_slot(sets),
                handed_at: Mutex::default(),
            }))
        });
        built.push((sets.to_vec(), c.clone()));
        c
    }

    /// The slot of its lane programs over `sets` for the relaxation's
    /// evaluations in node rounds (D252).
    fn relax_lane_slot(&self, sets: &[String]) -> LaneSlot {
        let mut slots = self.relax_lanes.lock().expect("lane programs");
        if let Some((_, slot)) = slots.iter().find(|(s, _)| s[..] == sets[..]) {
            return Arc::clone(slot);
        }
        let slot = LaneSlot::default();
        slots.push((sets.to_vec(), Arc::clone(&slot)));
        slot
    }
}

/// The cell of each element of the program block `name` over the cell
/// sets `sets`: per element (column-major), its 1-based indices on the sets.
/// `None` when the block lacks a set, or its offset in the program's layout
/// is not the state layout's.
fn block_cells(prog: &Program, name: &str, sets: &[String]) -> Option<Vec<Vec<i32>>> {
    let b = prog.program().layout().block(name)?;
    if prog.block_range(name).map(|r| r.0) != Some(b.base) {
        return None;
    }
    let dims: Vec<usize> = sets
        .iter()
        .map(|s| b.sets.iter().position(|x| x == s))
        .collect::<Option<_>>()?;
    let mut out = Vec::with_capacity(b.len());
    for e in 0..b.len() {
        let mut rem = e;
        let mut g = Vec::with_capacity(b.storage.len());
        for (lo, hi) in &b.storage {
            let n = (hi - lo + 1) as usize;
            g.push(lo + (rem % n) as i64);
            rem /= n;
        }
        out.push(dims.iter().map(|&d| g[d] as i32).collect());
    }
    Some(out)
}

impl PlannedRelaxCells {
    /// The evaluation at cells of `sets` of the residual operator `op` and
    /// the frozen documents `fz`, for the unknowns `dofs` named `names`,
    /// each its variable's element `elems`;
    /// `None` when a document is not a plain one, a document has no cell
    /// program over the sets (a rule reads another cell, or a state lacks a
    /// set), or an unknown or frozen observed does not carry every set.
    fn new(
        op: &PlannedOperator,
        fz: &PlannedFrozen,
        dofs: &[usize],
        names: &[String],
        elems: &[usize],
        sets: &[String],
    ) -> Result<Option<PlannedRelaxCells>, String> {
        if sets.is_empty() || op.held.is_some() || op.switching.is_some() {
            return Ok(None);
        }
        let build = |d: &Document| d.relax_cell_program(sets);
        let (Some(resid), Some(frozen)) = (
            build(&op.rhs),
            build(fz.observeds.as_ref().unwrap_or(&fz.resid)),
        ) else {
            return Ok(None);
        };
        let combined = match &fz.gslots {
            Some(g) => {
                let Some(doc) = build(&fz.resid) else {
                    return Ok(None);
                };
                Some((doc, dofs.iter().map(|&d| g[d]).collect()))
            }
            None => None,
        };
        // The cells, in order of first appearance over the unknowns.
        let mut index: HashMap<Vec<i32>, usize> = HashMap::new();
        let mut cells = Vec::new();
        let mut cell_of = Vec::with_capacity(dofs.len());
        let mut r_off = Vec::with_capacity(dofs.len());
        let mut by_var: BTreeMap<&str, Vec<Vec<i32>>> = BTreeMap::new();
        for (i, (z, &dof)) in names.iter().zip(dofs).enumerate() {
            let k = elems[i];
            if !by_var.contains_key(z.as_str()) {
                let Some(c) = block_cells(&resid.doc.prog, z, sets) else {
                    return Ok(None);
                };
                by_var.insert(z.as_str(), c);
            }
            let Some(coords) = by_var[z.as_str()].get(k) else {
                return Ok(None);
            };
            let n = index.len();
            let c = *index.entry(coords.clone()).or_insert_with(|| {
                cells.extend_from_slice(coords);
                n
            });
            cell_of.push(c);
            // The first written field ending after this DOF may contain it.
            let field = op
                .rhs_writes
                .partition_point(|&(start, _, len)| start + len <= dof);
            let Some(&(start, off, _)) = op.rhs_writes.get(field) else {
                return Ok(None);
            };
            let Some(within) = dof.checked_sub(start) else {
                return Ok(None);
            };
            r_off.push(off + within);
        }
        let mut unknowns_at = vec![Vec::new(); index.len()];
        for (i, &c) in cell_of.iter().enumerate() {
            unknowns_at[c].push(i);
        }
        let mut frozen_at = vec![Vec::new(); index.len()];
        for (m, slots) in fz.fslots.iter().enumerate() {
            let name = format!(
                "{}.frozen_{}",
                earthsci_integrator_planner::derived::FROZEN_COMPONENT,
                m + 1
            );
            let Some(coords) = block_cells(&frozen.doc.prog, &name, sets) else {
                return Ok(None);
            };
            if coords.len() != slots.len() {
                return Ok(None);
            }
            for (e, (&off, c)) in slots.iter().zip(&coords).enumerate() {
                if let Some(&c) = index.get(c) {
                    frozen_at[c].push((m, e, off));
                }
            }
        }
        Ok(Some(PlannedRelaxCells {
            resid,
            frozen,
            combined,
            d: sets.len(),
            cells,
            cell_of,
            r_off,
            unknowns_at,
            frozen_at,
            fromf: Arc::clone(&fz.fromf),
            read_slots_by_dof: Arc::clone(&fz.read_slots_by_dof),
            dofs: dofs.to_vec(),
            columns: std::sync::OnceLock::new(),
        }))
    }

    /// The 1-based indices of the cells `cells`, `[D, n]`.
    fn listed(&self, cells: &[usize]) -> Vec<i32> {
        let mut flat = Vec::with_capacity(cells.len() * self.d);
        for &c in cells {
            flat.extend_from_slice(&self.cells[c * self.d..(c + 1) * self.d]);
        }
        flat
    }

    /// The positions of the unknowns on the cells `cells`.
    fn unknowns_on<'a>(&'a self, cells: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
        cells
            .iter()
            .flat_map(|&c| self.unknowns_at[c].iter().copied())
    }
}

impl crate::algebraic::RelaxCells for PlannedRelaxCells {
    fn n_cells(&self) -> usize {
        self.cells.len() / self.d
    }

    fn cell_of(&self) -> &[usize] {
        &self.cell_of
    }

    fn residual(&self, x: &[f64], p: &[f64], t: f64, cells: &[usize], g: &mut [f64]) {
        self.residual_by(&|j| x[j], p, t, cells, g);
    }

    fn frozen(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        cells: &[usize],
        vals: &mut [Vec<f64>],
        held: Option<&crate::algebraic::HeldElements>,
    ) -> Result<(), String> {
        self.frozen_by(&|j| x[j], p, t, cells, vals, held)
    }

    fn eval_cells_by(
        &self,
        x: &dyn Fn(usize) -> f64,
        rounded: &dyn Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        cells: &[usize],
        g: Option<&mut [f64]>,
        vals: &mut [Vec<f64>],
        held: Option<&crate::algebraic::HeldElements>,
    ) -> Option<Result<(), String>> {
        Some(self.frozen_by(x, p, t, cells, vals, held).map(|()| {
            if let Some(g) = g {
                self.residual_by(rounded, p, t, cells, g);
            }
        }))
    }

    fn gives_residual(&self) -> bool {
        self.combined.is_some()
    }

    fn columns(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
    ) -> Result<Option<crate::algebraic::RelaxColumns>, String> {
        let Some((doc, offsets)) = &self.combined else {
            return Ok(None);
        };
        // The combined document also serves a snapped iterate, where the solve
        // alone evaluates the frozen observeds' own document when it has one.
        let Some(lanes) = doc.lane_programs(&self.cells) else {
            return Ok(None);
        };
        let slots = self
            .columns
            .get_or_init(|| self.column_slots(doc, &lanes, offsets).map(Arc::new));
        let Some(slots) = slots else {
            return Ok(None);
        };
        let read = |j| read_frozen_state(&self.fromf, j, |i| x[i]);
        Ok(Some(crate::algebraic::RelaxColumns {
            requests: doc.requests(&lanes, read, p, t, &self.cells)?,
            lanes,
            slots: Arc::clone(slots),
        }))
    }

    fn both(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        cells: &[usize],
        g: &mut [f64],
        vals: &mut [Vec<f64>],
        held: Option<&crate::algebraic::HeldElements>,
    ) -> Result<(), String> {
        if let Some((doc, offsets)) = &self.combined {
            let flat = self.listed(cells);
            let read = |j| read_frozen_state(&self.fromf, j, |i| x[i]);
            let done = doc.eval(read, p, t, &flat, |du| {
                self.write_frozen(du, cells, vals, held);
                for i in self.unknowns_on(cells) {
                    g[i] = 0.0 + du[offsets[i]];
                }
            });
            if done.is_ok() {
                return Ok(());
            }
        }
        // The standalone residual turns evaluation faults into NaNs so the
        // solve can recover. A fault in the observeds still propagates.
        self.frozen(x, p, t, cells, vals, held)?;
        self.residual(x, p, t, cells, g);
        Ok(())
    }
}

impl PlannedRelaxCells {
    /// Per cell, where its column holds what the solve sets and reads.
    fn column_slots(
        &self,
        doc: &DocCells,
        lanes: &crate::lanes::CellLanes,
        offsets: &[usize],
    ) -> Option<Vec<crate::algebraic::ColumnSlots>> {
        let read_at = self.read_slots_by_dof.get_or_init(|| {
            let mut slots = HashMap::<usize, Vec<usize>>::new();
            for (j, slot) in doc.doc.prog.read_slots() {
                if let Some(&d) = self.fromf.get(j) {
                    if d != usize::MAX {
                        slots.entry(d).or_default().push(slot);
                    }
                }
            }
            slots
        });
        self.cells
            .chunks_exact(self.d)
            .enumerate()
            .map(|(c, cell)| {
                let (inputs, outputs) = lanes.positions(cell);
                let mut s = crate::algebraic::ColumnSlots::default();
                for &i in &self.unknowns_at[c] {
                    for slot in read_at.get(&self.dofs[i]).into_iter().flatten() {
                        s.unknowns.push((*inputs.get(slot)?, i));
                    }
                    s.residual.push((i, *outputs.get(&offsets[i])?));
                }
                for &(m, e, off) in &self.frozen_at[c] {
                    s.frozen.push((m, e, *outputs.get(&off)?));
                }
                Some(s)
            })
            .collect()
    }

    fn residual_by(
        &self,
        x: &dyn Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        cells: &[usize],
        g: &mut [f64],
    ) {
        let flat = self.listed(cells);
        let done = self.resid.eval(x, p, t, &flat, |du| {
            for i in self.unknowns_on(cells) {
                // As the residual operator accumulates its rows.
                g[i] = 0.0 + du[self.r_off[i]];
            }
        });
        if done.is_err() {
            for i in self.unknowns_on(cells) {
                g[i] = f64::NAN;
            }
        }
    }

    fn frozen_by(
        &self,
        x: &dyn Fn(usize) -> f64,
        p: &[f64],
        t: f64,
        cells: &[usize],
        vals: &mut [Vec<f64>],
        held: Option<&crate::algebraic::HeldElements>,
    ) -> Result<(), String> {
        let flat = self.listed(cells);
        let read = |j| read_frozen_state(&self.fromf, j, x);
        self.frozen.eval(read, p, t, &flat, |du| {
            self.write_frozen(du, cells, vals, held)
        })
    }

    /// The frozen observeds from the frozen residual document's output
    /// `du`, into `vals`, held at `held`, at each element on the cells
    /// `cells`. An element not held is one no solve here reads.
    fn write_frozen(
        &self,
        du: &[f64],
        cells: &[usize],
        vals: &mut [Vec<f64>],
        held: Option<&crate::algebraic::HeldElements>,
    ) {
        for &c in cells {
            for &(m, e, off) in &self.frozen_at[c] {
                let at = held.map_or(Some(e), |h| h.position(m, e));
                if let (Some(v), Some(at)) = (vals.get_mut(m), at) {
                    v[at] = du[off];
                }
            }
        }
    }
}

impl crate::algebraic::FrozenEval for PlannedFrozen {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn document_threads(&self) -> Option<&DocumentThreads> {
        Some(self.resid.timeline.document_threads())
    }

    fn at_cells(&self) -> bool {
        self.observeds
            .as_ref()
            .unwrap_or(&self.resid)
            .plain_at_cells()
    }

    fn held_elements(&self) -> Option<Arc<crate::algebraic::HeldElements>> {
        if !crate::algebraic::FrozenEval::at_cells(self) || !self.resid.plain_at_cells() {
            return None;
        }
        self.elements_at_cells()
    }

    fn regime_elements(
        &self,
        reads: &[crate::algebraic::RegimeReads],
        of: &[usize],
    ) -> Option<(Arc<crate::algebraic::HeldElements>, bool)> {
        use crate::algebraic::RegimeReads;
        let (sets, cells) = cell_scope()?;
        let sizes: Vec<usize> = self.fslots.iter().map(Vec::len).collect();
        if sizes.len() != reads.len() + of.len() {
            return None;
        }
        let at = self.element_cells(&sets);
        let by = self.cell_elements(&sets);
        let mut needed: Vec<&[i32]> = Vec::new();
        let mut every = false;
        for (k, read) in reads.iter().enumerate() {
            match (read, &at[k]) {
                (RegimeReads::At(es), Some(at)) if es.iter().all(|&e| e < sizes[k]) => {
                    needed.extend(es.iter().map(|&e| &at[e][..]));
                }
                (RegimeReads::NotHeld, _) | (_, None) => {}
                _ => every = true,
            }
        }
        // The group's cells and those at which it reads a held regime.
        let cells = with_cells(&cells, sets.len(), needed);
        // The elements of the entry `m` at the cells `on`.
        let on_cells = |m: usize, on: &HashSet<&[i32]>| -> Vec<usize> {
            let mut es: Vec<usize> = match &at[m] {
                Some(_) => on
                    .iter()
                    .flat_map(|c| by.by_cell.get(*c).into_iter().flatten())
                    .filter(|x| x.0 == m)
                    .map(|x| x.1)
                    .collect(),
                None => (0..sizes[m]).collect(),
            };
            es.sort_unstable();
            es
        };
        let all: HashSet<&[i32]> = cells.chunks_exact(sets.len()).collect();
        let mut elements: Vec<Vec<usize>> = Vec::with_capacity(sizes.len());
        for (k, read) in reads.iter().enumerate() {
            elements.push(match read {
                RegimeReads::At(es) if es.iter().all(|&e| e < sizes[k]) => es.clone(),
                // What the held regimes' definitions read of it is at the
                // cells of the held regimes that the group reads.
                RegimeReads::NotHeld if !every => on_cells(k, &all),
                _ => (0..sizes[k]).collect(),
            });
        }
        for (j, &k) in of.iter().enumerate() {
            let m = reads.len() + j;
            elements.push(match &at[k] {
                Some(at) if elements[k].len() < sizes[k] => {
                    on_cells(m, &elements[k].iter().map(|&e| &at[e][..]).collect())
                }
                _ => (0..sizes[m]).collect(),
            });
        }
        // Only the document's own cell program gives values at cells.
        let at_cells = !every && crate::algebraic::FrozenEval::at_cells(self);
        let held = crate::algebraic::HeldElements {
            cells,
            sizes,
            elements,
        };
        Some((Arc::new(held), at_cells))
    }

    fn values_held(
        &self,
        held: &crate::algebraic::HeldElements,
        x: &dyn Fn(usize) -> f64,
        residual: Option<&[usize]>,
        p: &[f64],
        t: f64,
    ) -> Result<crate::algebraic::ValuesWithResidual, String> {
        let (mut vals, mut g) = (Vec::new(), Vec::new());
        let given = self.values_held_into(held, x, residual, p, t, &mut vals, &mut g)?;
        Ok((vals, given.then_some(g)))
    }

    fn values_held_into(
        &self,
        held: &crate::algebraic::HeldElements,
        x: &dyn Fn(usize) -> f64,
        residual: Option<&[usize]>,
        p: &[f64],
        t: f64,
        vals: &mut Vec<Vec<f64>>,
        g: &mut Vec<f64>,
    ) -> Result<bool, String> {
        let n = held.elements.len().min(self.fslots.len());
        // Lists no longer than those held before keep their buffers.
        vals.resize_with(n, Vec::new);
        let mut gather = |du: &[f64]| {
            for ((v, es), slots) in vals.iter_mut().zip(&held.elements).zip(&self.fslots) {
                v.clear();
                v.extend(es.iter().map(|&e| du[slots[e]]));
            }
        };
        if let (Some(dofs), Some(gs)) = (residual, &self.gslots) {
            let read = |j| read_frozen_state(&self.fromf, j, x);
            let out = self
                .resid
                .eval_by(read, self.nf, &self.scratch, p, t, |du| {
                    gather(du);
                    // As the residual operator accumulates its rows.
                    g.clear();
                    g.extend(dofs.iter().map(|&d| 0.0 + du[gs[d]]));
                });
            // As `values_with_residual`: the observeds alone may succeed.
            if out.is_ok() {
                return Ok(true);
            }
        }
        self.eval_by(x, p, t, gather)?;
        Ok(false)
    }

    fn fixed_parameters(&self) -> &[(usize, f64, String)] {
        self.resid.timeline.kept().map_or(&[], |kept| &kept.fixed)
    }

    fn forcing_refresh_times(&self) -> &[f64] {
        if self.resid.reads_data() {
            self.resid.timeline.refresh_times()
        } else {
            &[]
        }
    }

    fn values(&self, x: &[f64], p: &[f64], t: f64) -> Result<Vec<Vec<f64>>, String> {
        let mut uf = std::mem::take(&mut *self.scratch.lock().unwrap_or_else(|e| e.into_inner()));
        self.state_into(x, &mut uf);
        crate::profile::domain_copy(
            "whole frozen observeds",
            self.fslots.iter().map(Vec::len).sum(),
        );
        let doc = self.observeds.as_ref().unwrap_or(&self.resid);
        let out = doc.eval(&uf, p, t, |du| {
            self.fslots
                .iter()
                .map(|s| s.iter().map(|&k| du[k]).collect())
                .collect()
        });
        *self.scratch.lock().unwrap_or_else(|e| e.into_inner()) = uf;
        out
    }

    fn values_at(
        &self,
        columns: &crate::algebraic::Columns<'_>,
        t: f64,
        to: &mut [crate::algebraic::Taken<'_>],
    ) -> Result<(), crate::algebraic::PointFault> {
        use crate::algebraic::PointFault;
        let fault = match self.values_held(columns, t, to) {
            Some(Ok(())) => return Ok(()),
            Some(Err(fault)) => Some(fault),
            None => None,
        };
        let mut points = vec![Default::default(); columns.p.len()];
        let points: Vec<(&[f64], &[f64])> = (points.iter_mut().enumerate())
            .map(|(k, buf)| columns.at(k, buf))
            .collect();
        let params: Vec<_> = points
            .iter()
            .map(|x| ParamCache::new(x.1, columns.arrays, 1))
            .collect();
        let _scope = ParamScope::enter_columns(params.iter());
        let one = |k: usize| {
            let (x, p) = points[k];
            (self.values(x, p, t)).map_err(|e| PointFault::alone(k, e))
        };
        let label = &self.observeds.as_ref().unwrap_or(&self.resid).label;
        // A column is evaluated alone for its own message only: values alone
        // are never a result, but the fault that the two ways of evaluating
        // it disagree.
        let disagrees = |place: usize, text: &str| PointFault {
            place,
            text: crate::lanes::shared_columns_fault(label, text),
            disagrees: true,
        };
        if let Some(fault) = fault {
            for k in fault.place.map_or(0..points.len(), |k| k..k + 1) {
                one(k)?;
            }
            return Err(disagrees(fault.place.unwrap_or(0), &fault.text));
        }
        match self.values_together(&points, t) {
            Some(together) => {
                for (k, found) in together.into_iter().enumerate() {
                    match found {
                        Ok(values) => columns.put(k, &values, to),
                        Err(text) => {
                            one(k)?;
                            return Err(disagrees(k, &text));
                        }
                    }
                }
            }
            None => {
                for k in 0..points.len() {
                    columns.put(k, &one(k)?, to);
                }
            }
        }
        Ok(())
    }

    fn gives_residual(&self) -> bool {
        self.gslots.is_some()
    }

    fn values_with_residual(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        dofs: &[usize],
    ) -> Result<crate::algebraic::ValuesWithResidual, String> {
        let Some(gs) = &self.gslots else {
            return Ok((self.values(x, p, t)?, None));
        };
        let mut uf = std::mem::take(&mut *self.scratch.lock().unwrap_or_else(|e| e.into_inner()));
        self.state_into(x, &mut uf);
        crate::profile::domain_copy(
            "whole frozen observeds",
            self.fslots.iter().map(Vec::len).sum(),
        );
        let out = self.resid.eval(&uf, p, t, |du| {
            let vals = self
                .fslots
                .iter()
                .map(|s| s.iter().map(|&k| du[k]).collect())
                .collect();
            // As the residual operator accumulates its rows.
            let g = dofs.iter().map(|&d| 0.0 + du[gs[d]]).collect();
            (vals, Some(g))
        });
        *self.scratch.lock().unwrap_or_else(|e| e.into_inner()) = uf;
        // If the observeds succeed alone, the solve can evaluate G through
        // the standalone residual's usual failure handling when it needs G.
        out.or_else(|_| self.values(x, p, t).map(|vals| (vals, None)))
    }

    fn values_by(
        &self,
        x: &dyn Fn(usize) -> f64,
        _n: usize,
        p: &[f64],
        t: f64,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.eval_by(x, p, t, |du| {
            self.fslots
                .iter()
                .map(|s| s.iter().map(|&k| du[k]).collect())
                .collect()
        })
    }

    /// Gather only the requested elements of the first frozen value.
    fn selected_values(
        &self,
        x: &dyn Fn(usize) -> f64,
        _n: usize,
        p: &[f64],
        t: f64,
        elements: &[usize],
    ) -> Result<Vec<f64>, String> {
        self.eval_by(x, p, t, |du| {
            let slots = self.fslots.first().map(Vec::as_slice).unwrap_or_default();
            elements
                .iter()
                .map(|&e| {
                    slots
                        .get(e)
                        .map(|&k| du[k])
                        .ok_or_else(|| format!("missing frozen element {e}"))
                })
                .collect()
        })?
    }

    fn limit_value(
        &self,
        x: &dyn Fn(usize) -> f64,
        _n: usize,
        p: &[f64],
        t: f64,
        g: usize,
    ) -> Result<(usize, Option<f64>), String> {
        self.eval_by(x, p, t, |du| {
            let s = self.fslots.first().map(Vec::as_slice).unwrap_or_default();
            let v = match s {
                [k] => Some(du[*k]),
                _ => s.get(g).map(|&k| du[k]),
            };
            (s.len(), v)
        })
    }

    fn convergence_elements(&self, observed: usize) -> Option<Vec<bool>> {
        let (sets, cell) = cell_scope()?;
        let name = earthsci_integrator_planner::algebraic::frozen_state(observed + 1);
        let block = self.resid.prog.program().layout().block(&name)?;
        let mut stride = 1;
        let mut axes = Vec::new();
        for (set, &(lo, hi)) in block.sets.iter().zip(&block.storage) {
            let len = (hi - lo + 1) as usize;
            if let Some(i) = sets.iter().position(|s| s == set) {
                axes.push((stride, len, lo, i64::from(cell[i])));
            }
            stride *= len;
        }
        if axes.is_empty() {
            return None;
        }
        Some(
            (0..block.len())
                .map(|e| {
                    axes.iter()
                        .all(|&(s, n, lo, c)| lo + ((e / s) % n) as i64 == c)
                })
                .collect(),
        )
    }

    fn has_jacobian(&self) -> bool {
        self.jac.is_some()
    }

    fn names(&self) -> &[String] {
        &self.names
    }

    fn relax_cells(
        &self,
        residual: Option<&dyn std::any::Any>,
        dofs: &[usize],
        names: &[String],
        elems: &[usize],
        sets: &[String],
    ) -> Result<Option<Arc<dyn crate::algebraic::RelaxCells>>, String> {
        let Some(op) = residual.and_then(|r| r.downcast_ref::<PlannedOperator>()) else {
            return Ok(None);
        };
        Ok(PlannedRelaxCells::new(op, self, dofs, names, elems, sets)?
            .map(|c| Arc::new(c) as Arc<dyn crate::algebraic::RelaxCells>))
    }

    fn select_jacobian(
        &self,
        positions: &[usize],
        new_of: &[Option<usize>],
    ) -> Option<Vec<(usize, usize, usize)>> {
        self.jac.as_ref()?;
        Some(
            positions
                .iter()
                .enumerate()
                .flat_map(|(row, &old)| {
                    let start = self.points.partition_point(|&(_, r, _)| r < old);
                    self.points[start..]
                        .iter()
                        .take_while(move |&&(_, r, _)| r == old)
                        .filter_map(move |&(s, _, c)| Some((s, row, new_of[c]?)))
                })
                .collect(),
        )
    }

    fn jacobian_at_cells(&self) -> bool {
        self.jac.as_ref().is_some_and(Document::plain_at_cells)
    }

    fn jacobian_selected(
        &self,
        x: &dyn Fn(usize) -> f64,
        held: &crate::algebraic::HeldElements,
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
        points: &[(usize, usize, usize)],
    ) -> Result<crate::algebraic::Entries, String> {
        self.eval_jacobian_selected(x, held, frozen, p, t, |du| {
            let mut a = crate::algebraic::Entries::new();
            for &(s, r, c) in points {
                *a.entry((r, c)).or_insert(0.0) += du[s];
            }
            a
        })
    }

    fn jacobian(&self, x: &[f64], p: &[f64], t: f64) -> Result<crate::algebraic::Entries, String> {
        let o = self.values(x, p, t)?;
        self.jacobian_at(x, &o, p, t)
    }

    fn jacobian_at(
        &self,
        x: &[f64],
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
    ) -> Result<crate::algebraic::Entries, String> {
        self.eval_jacobian_at(x, frozen, p, t, |du| {
            let mut a = crate::algebraic::Entries::new();
            for &(s, r, c) in &self.points {
                *a.entry((r, c)).or_insert(0.0) += du[s];
            }
            a
        })
    }

    fn jacobian_into(
        &self,
        at: crate::algebraic::FrozenJacobian<'_>,
        p: &[f64],
        t: f64,
        out: &mut crate::algebraic::JacobianEntries,
    ) -> Result<(), String> {
        use crate::algebraic::FrozenJacobian;
        let FrozenJacobian::Full(x, frozen) = at else {
            return Err("the frozen Jacobian has no evaluation at the group's elements".into());
        };
        let values;
        let o = match frozen {
            Some(o) => o,
            None => {
                values = self.values(x, p, t)?;
                &values
            }
        };
        self.eval_jacobian_at(x, o, p, t, |du| out.points(&self.points, du))
    }

    #[allow(clippy::too_many_arguments)]
    fn jacobian_selected_into(
        &self,
        x: &dyn Fn(usize) -> f64,
        held: &crate::algebraic::HeldElements,
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
        points: &[(usize, usize, usize)],
        out: &mut crate::algebraic::JacobianEntries,
    ) -> Result<(), String> {
        self.eval_jacobian_selected(x, held, frozen, p, t, |du| out.points(points, du))
    }
}

impl PlannedFrozen {
    fn eval_jacobian_selected<R>(
        &self,
        x: &dyn Fn(usize) -> f64,
        held: &crate::algebraic::HeldElements,
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
        emit: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let jac = self.jac.as_ref().ok_or("no frozen Jacobian document")?;
        let held_dofs: HashMap<_, _> = held
            .elements
            .iter()
            .zip(&self.fdofs)
            .zip(frozen)
            .flat_map(|((es, ds), vals)| es.iter().zip(vals).map(|(&e, &v)| (ds[e], v)))
            .collect();
        let read = |j| match self.fromf[j] {
            usize::MAX => held_dofs.get(&j).copied().unwrap_or(0.0),
            i => x(i),
        };
        jac.eval_by(read, self.nf, &self.scratch, p, t, emit)
    }

    fn eval_jacobian_at<R>(
        &self,
        x: &[f64],
        frozen: &[Vec<f64>],
        p: &[f64],
        t: f64,
        emit: impl FnOnce(&[f64]) -> R,
    ) -> Result<R, String> {
        let jac = self.jac.as_ref().ok_or("no frozen Jacobian document")?;
        let mut uf = self.state(x);
        for (ds, v) in self.fdofs.iter().zip(frozen.iter().cloned()) {
            for (&d, y) in ds.iter().zip(v) {
                uf[d] = y;
            }
        }
        jac.eval(&uf, p, t, emit)
    }
}

/// A second-order product document (spec/plan.md §6.6, D130;
/// esm-jacobian-spec §9.4) bound to its own canonical layout.
pub(crate) struct PlannedHvp {
    doc: Document,
    /// The product's states by their first DOF.
    names: BTreeMap<usize, String>,
    n: usize,
    state_input: Mutex<Vec<f64>>,
    /// Each model DOF's DOF in the product's layout.
    src: Vec<usize>,
    /// Per stage pair: each model DOF's `μ` input DOF, when it has one.
    mu: Vec<Vec<Option<usize>>>,
    /// Per stage pair: each model DOF's `w` input DOF; on a time pair the
    /// one DOF of `t`'s weight.
    w: Vec<Vec<Option<usize>>>,
    time: bool,
    /// Each output: (model DOF or parameter index, its slot).
    out: Vec<(usize, usize)>,
    /// A forcing product's outputs (spec/plan.md §6.6, D286): each matched
    /// data-fed parameter's box of its buffer, record axis included, as
    /// `(name, offset, length, box)` in the program's output.
    pub(crate) fout: Vec<(
        String,
        usize,
        usize,
        Option<crate::forcing_adjoint::ForcingBox>,
    )>,
}

/// What a shifted product is built from (spec/methods.md §16.7, D254).
struct ShiftedProductSpec {
    name: String,
    kind: String,
    io: Value,
    dofs: Dofs,
    params: Vec<String>,
    forcing: BTreeMap<String, PlanForcing>,
    timeline: Arc<ForcingTimeline>,
    path: String,
    sites: Vec<(usize, crate::switching::Site)>,
    shifts: Vec<(String, usize, usize)>,
}

/// A product's plan-entry io as [`PlannedHvp`] reads it: a first-order
/// product (`vjp_u`, `vjp_forcing`; spec/plan.md §6.6) has its cotangent
/// input as the one stage pair's `μ`; any other product's io as it is.
fn hvp_io(kind: &str, io: &Value) -> Value {
    if kind == "vjp_forcing" || kind == "vjp_u" {
        serde_json::json!({"mu": [io["lam"]], "w": [{}], "hvp": io["vjp"], "boxes": io["boxes"]})
    } else {
        io.clone()
    }
}

/// The build of operator `spec.name`'s product `spec.kind` in its shifted
/// form. Keep the source at load time so the build can run after the plan
/// directory has changed or been removed.
#[allow(clippy::type_complexity)]
fn shifted_product_builder(
    files: &PlanDocs<'_>,
    tspan: (f64, f64),
    spec: ShiftedProductSpec,
) -> Result<Box<dyn Fn() -> Result<Option<ShiftedKind>, String> + Send + Sync>, Error> {
    let source = files
        .src
        .read(&spec.path)
        .map_err(|e| refuse(&spec.name, &spec.path, e))?;
    let (arrays, base, builds) = (
        files
            .slots_for_text(&spec.path, &source)
            .map_err(|e| refuse(&spec.name, &spec.path, e))?,
        files.src.base_path(&spec.path),
        files.builds.clone(),
    );
    Ok(Box::new(move || {
        let s = &spec;
        let doc: Value = serde_json::from_str(&source).map_err(|e| format!("{}: {e}", s.path))?;
        let Some(x) = crate::switching::product_with_shifts(&doc, &s.sites)? else {
            return Ok(None);
        };
        let (_, prog) = build_input(
            &s.path,
            ProblemInput::Json(&x),
            tspan,
            arrays.clone(),
            base.clone(),
            &builds,
        )
        .map_err(|e| format!("operator {}: {}: {e}", s.name, s.path))?;
        let err = |e: Error| e.to_string();
        let mut k = if s.kind == "vjp" {
            ShiftedKind::Vjp(
                PlannedProduct::from_program(
                    prog,
                    &s.name,
                    &s.io,
                    &s.dofs,
                    None,
                    &s.params,
                    &s.forcing,
                    &s.timeline,
                    &s.path,
                )
                .map_err(err)?,
            )
        } else {
            ShiftedKind::Hvp(
                PlannedHvp::from_program(
                    prog,
                    &s.name,
                    &s.io,
                    &s.dofs,
                    &s.params,
                    &s.forcing,
                    &s.timeline,
                    &s.path,
                )
                .map_err(err)?,
            )
        };
        let doc = match &mut k {
            ShiftedKind::Vjp(p) => &mut p.doc,
            ShiftedKind::Hvp(h) => &mut h.doc,
        };
        doc.set_shifts(&s.shifts)?;
        Ok(Some(k))
    }))
}

/// The `(parameter index, output slot)` pairs of parameter `pn`'s output
/// block `(offset, length)` in a product's program: a scalar's one, and a
/// gridded field's one per element, its parameters `pn[k]` in column-major
/// order (spec/adjoint.md §6.3, D279). An array parameter the run does not
/// differentiate is a constant of the run and has none.
fn parameter_outputs(
    params: &[String],
    pn: &str,
    (off, len): (usize, usize),
) -> Vec<(usize, usize)> {
    if let Some(k) = params.iter().position(|q| q == pn) {
        return vec![(k, off)];
    }
    match increment_range(params, pn, len) {
        Some(r) => r.enumerate().map(|(e, k)| (k, off + e)).collect(),
        None => vec![],
    }
}

impl PlannedHvp {
    #[allow(clippy::too_many_arguments)]
    fn load(
        files: &PlanDocs<'_>,
        tspan: (f64, f64),
        name: &str,
        io: &Value,
        dofs: &Dofs,
        params: &[String],
        forcing: &BTreeMap<String, PlanForcing>,
        timeline: &Arc<ForcingTimeline>,
        path: &str,
    ) -> Result<PlannedHvp, Error> {
        let (_, prog) = files
            .build_program(path, tspan)
            .map_err(|e| refuse(name, path, e))?;
        Self::from_program(prog, name, io, dofs, params, forcing, timeline, path)
    }

    /// The product of the program `prog` built from `path`'s document (or
    /// its shifted form, §16.2).
    #[allow(clippy::too_many_arguments)]
    fn from_program(
        prog: RhsProgram,
        name: &str,
        io: &Value,
        dofs: &Dofs,
        params: &[String],
        forcing: &BTreeMap<String, PlanForcing>,
        timeline: &Arc<ForcingTimeline>,
        path: &str,
    ) -> Result<PlannedHvp, Error> {
        let lv = program_dofs(&prog, |_| false);
        let mut doc = Document::new(prog, &lv, params, forcing, timeline.clone())
            .map_err(|e| refuse(name, path, e))?;
        doc.label = profile_name(path);
        let var = |v: &str| -> Result<String, Error> {
            let xs: Vec<&String> = lv
                .states
                .keys()
                .filter(|x| *x == v || x.ends_with(&format!(".{v}")))
                .collect();
            match xs.as_slice() {
                [x] => Ok((*x).clone()),
                _ => Err(refuse(
                    name,
                    path,
                    format!("it declares {} variables named {v}", xs.len()),
                )),
            }
        };
        let mut src = vec![0usize; dofs.n];
        for (st, (start, shape)) in &dofs.states {
            let r = lv
                .dofs_of(st)
                .ok_or_else(|| refuse(name, path, format!("it does not declare the state {st}")))?;
            if r.len() != shape.iter().product::<usize>() {
                return Err(refuse(name, path, format!("wrong length for state {st}")));
            }
            for (k, j) in r.enumerate() {
                src[start + k] = j;
            }
        }
        let mut time = false;
        let mut inputs = |m: &Value| -> Result<Vec<Option<usize>>, Error> {
            let mut idx = vec![None; dofs.n];
            for (s, v) in m.as_object().into_iter().flatten() {
                let x = var(v.as_str().unwrap_or_default())?;
                let r = lv.dofs_of(&x).expect("a state of the layout");
                if s == "t" {
                    time = true;
                    return Ok(r.map(Some).collect());
                }
                let Some(sr) = dofs.dofs_of(s) else {
                    return Err(refuse(
                        name,
                        path,
                        format!("an input for {s}, which is not a state"),
                    ));
                };
                if sr.len() != r.len() {
                    return Err(refuse(
                        name,
                        path,
                        format!("wrong length for input {x} of {s}"),
                    ));
                }
                for (a, b) in sr.zip(r) {
                    idx[a] = Some(b);
                }
            }
            Ok(idx)
        };
        let mut mu = Vec::new();
        for m in io["mu"].as_array().into_iter().flatten() {
            mu.push(inputs(m)?);
        }
        let mut w = Vec::new();
        for m in io["w"].as_array().into_iter().flatten() {
            w.push(inputs(m)?);
        }
        let mut out = vec![];
        let mut fout = vec![];
        for (c, v) in io["hvp"].as_object().into_iter().flatten() {
            let x = var(v.as_str().unwrap_or_default())?;
            let (off, len) = doc
                .prog
                .block_range(&x)
                .ok_or_else(|| refuse(name, path, format!("no block {x}")))?;
            if let Some(r) = dofs.dofs_of(c) {
                if r.len() != len {
                    return Err(refuse(
                        name,
                        path,
                        format!("wrong length for output {x} of {c}"),
                    ));
                }
                for (e, d) in r.enumerate() {
                    out.push((d, off + e));
                }
            } else if forcing.contains_key(c) {
                // Its layout in the buffer, checked once here (D286).
                let full = timeline.adjoint.shapes.get(c).ok_or_else(|| {
                    refuse(
                        name,
                        path,
                        format!("an output for {c}, which the plan's data does not read"),
                    )
                })?;
                let bx = crate::forcing_adjoint::ForcingBox::from_entry(&io["boxes"][c], full, len)
                    .map_err(|e| refuse(name, path, format!("its output for {c}: {e}")))?;
                fout.push((c.clone(), off, len, bx));
            } else {
                out.extend(parameter_outputs(params, c, (off, len)));
            }
        }
        Ok(PlannedHvp {
            doc,
            names: names_by_dof(&lv),
            n: lv.n,
            state_input: Mutex::default(),
            src,
            mu,
            w,
            time,
            out,
            fout,
        })
    }

    /// A state product always overwrites the same inputs. Unmapped slots
    /// stay zero across calls. Return the buffer after evaluation so concurrent
    /// calls can evaluate independently.
    fn add_state_product<T: Scalar>(
        &self,
        out: &mut [T],
        u: &[T],
        p: &[f64],
        t: f64,
        w: &[T],
    ) -> Result<(), String> {
        let mut input = std::mem::take(&mut *self.state_input.lock().unwrap());
        input.resize(self.n, 0.0);
        for (&j, v) in self.src.iter().zip(u) {
            input[j] = v.to_f64();
        }
        for (&slot, v) in self.mu[0].iter().zip(w) {
            if let Some(j) = slot {
                input[j] = v.to_f64();
            }
        }
        let result = self.doc.eval(&input, p, t, |du| {
            for &(k, j) in &self.out {
                if du[j] != 0.0 {
                    out[k] += T::from_f64(du[j]);
                }
            }
        });
        *self.state_input.lock().unwrap() = input;
        result
    }

    /// `out += ∇ Σᵢ μᵢᵀ J wᵢ` (on a time pair `∇ Σᵢ wᵢ μᵢᵀ f_t`, `wᵢ` the
    /// first element of each `w`) at the model state `x`; stages beyond
    /// `pairs` are zero.
    fn add(
        &self,
        out: &mut [f64],
        x: &[f64],
        p: &[f64],
        t: f64,
        pairs: &[(Vec<f64>, Vec<f64>)],
    ) -> Result<(), String> {
        self.eval_pairs(x, p, t, pairs, |du| {
            for &(k, s) in &self.out {
                out[k] += du[s];
            }
        })
    }

    /// Evaluates the product at the model state `x` with the stage pairs
    /// `pairs`, as [`add`](Self::add) does, handing its output to `f`.
    pub(crate) fn eval_pairs(
        &self,
        x: &[f64],
        p: &[f64],
        t: f64,
        pairs: &[(Vec<f64>, Vec<f64>)],
        f: impl FnOnce(&[f64]),
    ) -> Result<(), String> {
        if pairs.len() > self.mu.len() {
            return Err(format!(
                "{} stage pairs for a product of {}",
                pairs.len(),
                self.mu.len()
            ));
        }
        let mut u = vec![0.0; self.n];
        for (i, &j) in self.src.iter().enumerate() {
            u[j] = x[i];
        }
        for (i, (m, w)) in pairs.iter().enumerate() {
            for (k, v) in m.iter().enumerate() {
                if let Some(j) = self.mu[i][k] {
                    u[j] = *v;
                }
            }
            if self.time {
                if let Some(Some(j)) = self.w[i].first() {
                    u[*j] = w[0];
                }
            } else {
                for (k, v) in w.iter().enumerate() {
                    if let Some(j) = self.w[i][k] {
                        u[j] = *v;
                    }
                }
            }
        }
        self.doc.eval(&u, p, t, f)
    }
}

/// A parameter product document (spec/plan.md §6.6, D127) bound to its own
/// canonical layout: the source document's states, the cotangent inputs and
/// the outputs.
struct PlannedProduct {
    doc: Document,
    /// The product's states by their first DOF.
    names: BTreeMap<usize, String>,
    n: usize,
    /// Each model DOF's DOF in the product's layout.
    src: Vec<usize>,
    /// Each model DOF's cotangent input DOF, when it has one.
    lam: Vec<Option<usize>>,
    /// Per frozen state `FrozenEval.frozen_m`: its elements' cotangent input
    /// DOFs (a frozen residual's product).
    flam: Vec<Vec<usize>>,
    /// Each scalar parameter of the run with an output: (its index, the
    /// output's slot).
    out: Vec<(usize, usize)>,
}

impl PlannedProduct {
    #[allow(clippy::too_many_arguments)]
    fn load(
        files: &PlanDocs<'_>,
        tspan: (f64, f64),
        name: &str,
        io: &Value,
        dofs: &Dofs,
        frozen: Option<&Dofs>,
        params: &[String],
        forcing: &BTreeMap<String, PlanForcing>,
        timeline: &Arc<ForcingTimeline>,
        path: &str,
    ) -> Result<PlannedProduct, Error> {
        let (_, prog) = files
            .build_program(path, tspan)
            .map_err(|e| refuse(name, path, e))?;
        Self::from_program(
            prog, name, io, dofs, frozen, params, forcing, timeline, path,
        )
    }

    /// The product of the program `prog` built from `path`'s document (or
    /// its shifted form, §16.2).
    #[allow(clippy::too_many_arguments)]
    fn from_program(
        prog: RhsProgram,
        name: &str,
        io: &Value,
        dofs: &Dofs,
        frozen: Option<&Dofs>,
        params: &[String],
        forcing: &BTreeMap<String, PlanForcing>,
        timeline: &Arc<ForcingTimeline>,
        path: &str,
    ) -> Result<PlannedProduct, Error> {
        let lv = program_dofs(&prog, |_| false);
        let mut doc = Document::new(prog, &lv, params, forcing, timeline.clone())
            .map_err(|e| refuse(name, path, e))?;
        doc.label = profile_name(path);
        // An input or output variable, by its unscoped name (EarthSciASTDiff
        // declares it in the model `VjpEval`).
        let var = |v: &str| -> Result<String, Error> {
            let xs: Vec<&String> = lv
                .states
                .keys()
                .filter(|x| *x == v || x.ends_with(&format!(".{v}")))
                .collect();
            match xs.as_slice() {
                [x] => Ok((*x).clone()),
                _ => Err(refuse(
                    name,
                    path,
                    format!("it declares {} variables named {v}", xs.len()),
                )),
            }
        };
        let mut src = vec![0usize; dofs.n];
        for (st, (start, _)) in &dofs.states {
            let r = lv
                .dofs_of(st)
                .ok_or_else(|| refuse(name, path, format!("it does not declare the state {st}")))?;
            for (k, j) in r.enumerate() {
                src[start + k] = j;
            }
        }
        let mut lam = vec![None; dofs.n];
        let mut flam: Vec<Vec<usize>> = vec![];
        for (s, v) in io["lam"].as_object().into_iter().flatten() {
            let x = var(v.as_str().unwrap_or_default())?;
            let r = lv.dofs_of(&x).expect("a state of the layout");
            if let Some(m) = s
                .strip_prefix(&format!(
                    "{}.frozen_",
                    earthsci_integrator_planner::derived::FROZEN_COMPONENT
                ))
                .and_then(|k| k.parse::<usize>().ok())
            {
                if frozen.is_none() {
                    return Err(refuse(
                        name,
                        path,
                        format!("an input for {s} outside a frozen residual's product"),
                    ));
                }
                if flam.len() < m {
                    flam.resize(m, vec![]);
                }
                flam[m - 1] = r.collect();
                continue;
            }
            let Some(sr) = dofs.dofs_of(s) else {
                return Err(refuse(
                    name,
                    path,
                    format!("an input for {s}, which the model does not declare"),
                ));
            };
            if sr.len() != r.len() {
                return Err(refuse(
                    name,
                    path,
                    format!("its input {v} has another size than {s}"),
                ));
            }
            for (a, b) in sr.zip(r) {
                lam[a] = Some(b);
            }
        }
        let mut out = vec![];
        for (pn, v) in io["vjp"].as_object().into_iter().flatten() {
            let x = var(v.as_str().unwrap_or_default())?;
            let block = doc
                .prog
                .block_range(&x)
                .ok_or_else(|| refuse(name, path, format!("no block {x}")))?;
            out.extend(parameter_outputs(params, pn, block));
        }
        Ok(PlannedProduct {
            doc,
            names: names_by_dof(&lv),
            n: lv.n,
            src,
            lam,
            flam,
            out,
        })
    }
}

impl crate::algebraic::ProductEval for PlannedProduct {
    fn add(
        &self,
        pbar: &mut [f64],
        x: &[f64],
        p: &[f64],
        t: f64,
        w: &[f64],
        wf: &[(usize, usize, f64)],
    ) -> Result<(), String> {
        if self.out.is_empty() {
            return Ok(());
        }
        let mut u = vec![0.0; self.n];
        for (i, &j) in self.src.iter().enumerate() {
            u[j] = x[i];
        }
        for (i, &v) in w.iter().enumerate() {
            if let Some(j) = self.lam[i] {
                u[j] = v;
            }
        }
        for &(m, e, v) in wf {
            let ds = self.flam.get(m).ok_or("no input for that frozen state")?;
            let j = if ds.len() == 1 { ds[0] } else { ds[e] };
            u[j] += v;
        }
        self.doc.eval(&u, p, t, |du| {
            for &(k, s) in &self.out {
                pbar[k] += du[s];
            }
        })
    }
}

/// In a block_diagonal plan each block is at one index of the unknowns'
/// common shape, if they all have the same shape.
pub(crate) fn diagonal_block_axes(info: &crate::algebraic::AlgebraicInfo) -> Option<Vec<String>> {
    let doc = info.doc.as_ref()?;
    let mut names = info.extents.keys();
    let shape = declared_shape(doc, names.next()?).ok()?;
    (!shape.is_empty() && names.all(|z| declared_shape(doc, z).as_ref() == Ok(&shape)))
        .then_some(shape)
}

/// The index sets of variable `name` as declared in a derived document.
fn declared_shape(doc: &Value, name: &str) -> Result<Vec<String>, String> {
    let segs: Vec<&str> = name.split('.').collect();
    let mut node = &doc["models"][segs[0]];
    for s in &segs[1..segs.len() - 1] {
        node = &node["subsystems"][*s];
    }
    let v = &node["variables"][segs[segs.len() - 1]];
    if v.is_null() {
        return Err(format!("the residual document does not declare {name}"));
    }
    Ok(v["shape"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| x.as_str().map(str::to_string))
        .collect())
}

/// The blocks of an algebraic operator's unknowns (`names`, the unknown
/// variable of each position), from its structure's `block` (spec/plan.md
/// §5.4), else `None`: per cell, the positions among the unknowns of the
/// block's elements, in the block's order. A `cell_block` plan lists its
/// elements (a variable and its indices along the axes inside the cell)
/// and its cell axes; a `block_diagonal` plan has one element per
/// variable, in its `ordering` of `vars`, and every axis is a cell axis.
/// Elements of variables the operator only reads are left out. Blocks are
/// in column-major order of their cells.
fn solve_blocks(
    name: &str,
    entry: &Value,
    dofs: &Dofs,
    doc: &Value,
    names: &[String],
) -> Result<Option<SolveBlocks>, String> {
    let _ = name;
    let blk = &entry["structure"]["block"];
    if blk.is_null() {
        return Ok(None);
    }
    let strs = |v: &Value| -> Vec<String> {
        v.as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect()
    };
    let ints = |v: &Value| -> Vec<i64> {
        v.as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_i64)
            .collect()
    };
    type Elements = Vec<(String, Vec<i64>)>;
    let (cell_axes, elems): (Option<Vec<String>>, Elements) =
        if let Some(es) = blk["elements"].as_array() {
            (
                Some(strs(&blk["cell_axes"])),
                es.iter()
                    .map(|e| (e[0].as_str().unwrap_or_default().to_string(), ints(&e[1])))
                    .collect(),
            )
        } else {
            let vars = strs(&blk["vars"]);
            let ord = ints(&blk["ordering"]);
            (
                None,
                ord.iter()
                    .map(|&o| (vars[(o - 1) as usize].clone(), vec![]))
                    .collect(),
            )
        };
    // The block's elements also hold the variables the operator only reads;
    // the solve's blocks are its unknowns', in the block's order.
    let elems: Vec<(String, Vec<i64>)> =
        elems.into_iter().filter(|e| names.contains(&e.0)).collect();
    let at: BTreeMap<&(String, Vec<i64>), usize> =
        elems.iter().enumerate().map(|(i, e)| (e, i)).collect();
    let mut groups: BTreeMap<Vec<i64>, Vec<usize>> = BTreeMap::new();
    let mut k = 0usize;
    let mut seen: Vec<&String> = vec![];
    for z in names {
        if seen.contains(&z) {
            continue;
        }
        seen.push(z);
        let shape = declared_shape(doc, z)?;
        let cd: Vec<usize> = match &cell_axes {
            None => (0..shape.len()).collect(),
            Some(ax) => ax
                .iter()
                .map(|a| {
                    shape
                        .iter()
                        .position(|s| s == a)
                        .ok_or_else(|| format!("{z} does not span the cell axis {a}"))
                })
                .collect::<Result<_, _>>()?,
        };
        let inner: Vec<usize> = (0..shape.len()).filter(|d| !cd.contains(d)).collect();
        let ext = &dofs.states[z].1;
        let ranges: Vec<(i64, i64)> = ext.iter().map(|&n| (1, n as i64)).collect();
        for c in earthsci_integrator_planner::numeric::cells(&ranges) {
            let key: (String, Vec<i64>) = (z.clone(), inner.iter().map(|&d| c[d]).collect());
            let e = *at
                .get(&key)
                .ok_or_else(|| format!("{z}{c:?} is no element of a block"))?;
            // Keyed by the cell's indices reversed: column-major order.
            let cell: Vec<i64> = cd.iter().rev().map(|&d| c[d]).collect();
            let g = groups
                .entry(cell)
                .or_insert_with(|| vec![usize::MAX; elems.len()]);
            if g[e] != usize::MAX {
                return Err(format!("two unknowns are element {} of one block", e + 1));
            }
            g[e] = k;
            k += 1;
        }
    }
    if k != names.len() {
        return Err("the unknowns are not those of the plan entry".into());
    }
    // Each block's cell on the cell axes, in their order (D256).
    let cells = cell_axes.map(|ax| crate::algebraic::BlockCells {
        sets: Arc::from(ax),
        cells: groups
            .keys()
            .map(|k| k.iter().rev().map(|&i| i as i32).collect())
            .collect(),
        evaluable: false,
    });
    let out: Vec<Vec<usize>> = groups.into_values().collect();
    if out.iter().any(|g| g.contains(&usize::MAX)) {
        return Err("a cell lacks an element of its block".into());
    }
    Ok(Some((out, cells)))
}

/// A solve's blocks ([`solve_blocks`]) and, for a `cell_block` structure,
/// their cells.
type SolveBlocks = (Vec<Vec<usize>>, Option<crate::algebraic::BlockCells>);

/// One operator from its plan entry and documents (§8.2, §8.3). `ncells` is
/// the number of cells of the states' one shape, when they share one.
#[allow(clippy::too_many_arguments)]
fn build_operator(
    name: &str,
    entry: &Value,
    dofs: &Dofs,
    shapes: &BTreeMap<String, Vec<String>>,
    ncells: Option<usize>,
    rhs: Document,
    jacobian: Option<Document>,
    time_doc: Option<Document>,
    switching: Option<Switching>,
    band_ops: &OperatorRegistry,
    split_jacobian: bool,
    held: Option<Arc<HeldState>>,
    unlocated: bool,
    // The state of the documents that stands for the operator's one state.
    stand_in: Option<&str>,
) -> Result<PlannedOperator, Error> {
    let bad = |m: String| Error::Config(format!("operator {name}: {m}"));
    let st = &entry["structure"];
    let flag = |k: &str| {
        st[k]
            .as_bool()
            .ok_or_else(|| bad(format!("structure.{k} missing")))
    };
    let (depends_on_t, linear_in_u) = (flag("depends_on_t")?, flag("linear_in_u")?);

    // writes: every cell of every variable in the plan's list, each beside
    // its offset in the right-hand-side document's layout.
    let mut rhs_writes = Vec::new();
    for v in entry["writes"]
        .as_array()
        .ok_or_else(|| bad("no writes".into()))?
    {
        let w = v.as_str().ok_or_else(|| bad(format!("writes entry {v}")))?;
        let r = dofs
            .dofs_of(w)
            .ok_or_else(|| bad(format!("writes {w}, which is not a state")))?;
        let (off, _) = rhs
            .prog
            .block_range(stand_in.unwrap_or(w))
            .expect("every state is a block");
        if !r.is_empty() {
            rhs_writes.push((r.start, off, r.len()));
        }
    }
    rhs_writes.sort_unstable();
    rhs_writes.dedup();
    let writes: Vec<usize> = rhs_writes
        .iter()
        .flat_map(|&(start, _, len)| start..start + len)
        .collect();

    // The reads come from the structural bands, including when the schedule
    // evaluates only the RHS and the planner omits the derivative program.
    let mut points = Vec::new();
    let mut read = vec![false; dofs.n];
    let bands = st["bands"]
        .as_array()
        .ok_or_else(|| bad("no bands".into()))?;
    let mut field_index = 0;
    for (k, b) in bands.iter().enumerate() {
        let active = !split_jacobian
            || entry["writes"]
                .as_array()
                .expect("checked above")
                .contains(&b["col"]);
        let Some(jacobian) = jacobian.as_ref().filter(|_| active) else {
            // reads() is a may-read set. A band with no executable field can
            // conservatively cover its source variable without expanding its
            // stencil at every grid point.
            if let Some(cells) = b["col"].as_str().and_then(|v| dofs.dofs_of(v)) {
                read[cells].fill(true);
            }
            continue;
        };
        let mut with_coef = b.clone();
        with_coef["coef"] = json!(0);
        let en = earthsci_astdiff::parse_band(&with_coef)
            .map_err(|e| bad(format!("band {}: {e}", k + 1)))?;
        field_index += 1;
        let field = band_field(field_index);
        let (base, len) = jacobian
            .prog
            .block_range(&field)
            .ok_or_else(|| bad(format!("its Jacobian document has no {field}")))?;
        let scatter = band_scatter(dofs, &en, band_ops, len, &field)
            .map_err(|e| bad(format!("band {}: {e}", k + 1)))?;
        for (off, r, c) in scatter {
            read[c] = true;
            points.push((base + off, r, c));
        }
    }
    if let Some(jacobian) = jacobian.as_ref().filter(|_| split_jacobian) {
        let prefix = format!("{JACOBIAN_MODEL}.");
        let count = jacobian
            .prog
            .program()
            .writes()
            .iter()
            .filter(|field| field.starts_with(&prefix))
            .count();
        if count != field_index {
            return Err(bad(format!(
                "its split_jacobian document has {count} band fields, expected {field_index}"
            )));
        }
    }
    let reads = read
        .iter()
        .enumerate()
        .filter_map(|(c, &used)| used.then_some(c))
        .collect();

    // The time-derivative document's fields (spec/plan.md §6.7): field
    // `J_k`'s cell `f` adds into its row variable's cell `f`.
    let time = match time_doc {
        None => None,
        Some(doc) => {
            let mut places = Vec::new();
            for (k, b) in st["time_bands"]
                .as_array()
                .ok_or_else(
                    || bad("a time-derivative document but no structure.time_bands".into()),
                )?
                .iter()
                .enumerate()
            {
                let field = band_field(k + 1);
                let (base, len) = doc
                    .prog
                    .block_range(&field)
                    .ok_or_else(|| bad(format!("its time-derivative document has no {field}")))?;
                let row = b["row"]
                    .as_str()
                    .ok_or_else(|| bad(format!("time band {} has no row", k + 1)))?;
                let r = dofs
                    .dofs_of(row)
                    .ok_or_else(|| bad(format!("time band {}: {row} is not a state", k + 1)))?;
                if r.len() != len {
                    return Err(bad(format!(
                        "time band {}: {field} has {len} cells, {row} {}",
                        k + 1,
                        r.len()
                    )));
                }
                places.push((base, r.start, len));
            }
            Some((doc, places))
        }
    };

    // The structure over the model state: block_diagonal when the operator
    // is pointwise with structure.block and the model's states are all
    // arrays of one shape (ncells the cells of that shape) or all scalars
    // (ncells = 1), with n the number of states. A leaf's own structure
    // looks at its own states only (structure_over, §8.3).
    // A cell_block structure keeps elements along other axes inside a cell's
    // block, which this storage (one element per state per cell) cannot
    // hold; a solve takes its blocks from the plan instead (solve_blocks).
    // The plan gives `structure.block` to an operator whose coupling is
    // pointwise (spec/plan.md §5.4, D224), whatever its locality class: the
    // block itself says the Jacobian keeps every coupling inside a cell.
    let blockable = st.get("block").is_some() && st["class"].as_str() == Some("block_diagonal");
    let structure = match ncells {
        Some(ncells) if blockable => {
            if let Some((_, r, c)) = points.iter().find(|(_, r, c)| r % ncells != c % ncells) {
                return Err(bad(format!(
                    "structure.block, but its band entry ({r}, {c}) joins two cells"
                )));
            }
            Structure::BlockDiagonal {
                ncells,
                n: dofs.states.len(),
            }
        }
        _ => Structure::Dense,
    };
    // The block's elimination order (D246) is that of `vars`; `ordering` says
    // where each stands among the variables sorted by name (spec/plan.md §5.4).
    let block_order = if blockable {
        st["block"]["vars"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|v| {
                v.as_str()
                    .ok_or_else(|| bad(format!("structure.block.vars entry {v}")))
            })
            .filter_map(|name| name.map(|v| dofs.dofs_of(v)).transpose())
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    // A column operator's axis, its face sets and the other axes, which the
    // plan lists (D131, D153, D191).
    let names = |key: &str| -> Vec<String> {
        st["column"][key]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    };
    let column = st["column"]["axis"].as_str().map(|axis| ColumnSets {
        axis: axis.to_string(),
        vertical: std::iter::once(axis.to_string())
            .chain(names("faces"))
            .collect(),
        other: names("other"),
    });
    let rows = rhs_writes.iter().flat_map(|&(_, off, len)| off..off + len);
    let rhs = rhs.handing_back(rows);
    let jacobian = jacobian.map(|doc| doc.handing_back(points.iter().map(|&(k, _, _)| k)));
    Ok(PlannedOperator {
        name: name.to_string(),
        class: entry["locality"]["class"]
            .as_str()
            .unwrap_or("")
            .to_string(),
        column,
        structure,
        blockable,
        states: dofs.states.values().cloned().collect(),
        shapes: dofs
            .states
            .keys()
            .map(|x| shapes.get(x).cloned().unwrap_or_default())
            .collect(),
        cell_axes: st.get("block").is_some().then(|| {
            st["block"]["cell_axes"].as_array().map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
        }),
        block_order,
        depends_on_t,
        linear_in_u,
        writes,
        rhs_writes,
        split_jacobian,
        reads,
        rhs,
        jacobian,
        points,
        by_row: std::sync::OnceLock::new(),
        time,
        vjp: None,
        invariant: None,
        hvp: BTreeMap::new(),
        fprod: BTreeMap::new(),
        switching,
        held,
        held_scopes: Default::default(),
        unlocated,
        acc: Mutex::new(Vec::new()),
        fault: Arc::new(Mutex::new(None)),
        fixed: Vec::new(),
    })
}

/// The held inputs of an operator evaluated for the state `state`, from its
/// sampled documents: the ones that read the state differ between states. An
/// error names its document.
fn applied_held(
    entry: &Value,
    samples: &BTreeMap<String, (String, Document)>,
    once: bool,
    stand_in: &str,
    state: &str,
    dofs: &Dofs,
    new: impl FnOnce(Document, Vec<String>) -> Result<HeldState, String>,
) -> Result<Option<Arc<HeldState>>, (String, String)> {
    fn names_of_value(v: &Value) -> Vec<String> {
        let names = v.as_array().into_iter().flatten();
        names
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    }
    let names_of = |k: &str| names_of_value(&entry[k]);
    let shared = names_of_value(&entry["applied"]["held_once"]);
    let mine = |mut names: Vec<String>| {
        names.retain(|x| shared.contains(x) == once);
        names
    };
    let names = mine(names_of("held"));
    if names.is_empty() {
        return Ok(None);
    }
    let kind_of = |kind: &str| match once {
        true => format!("{kind}_once"),
        false => kind.to_string(),
    };
    let Some((held_path, held)) = samples.get(&kind_of("held")) else {
        return Err(("plan.json".into(), "the plan has no held document".into()));
    };
    let at = |path: &String| {
        let path = path.clone();
        move |e: String| (path, e)
    };
    if !names_of("lagged").is_empty() || !names_of("carried").is_empty() {
        return Err(at(held_path)("it lags or carries held inputs".into()));
    }
    let values = held
        .standing_for(stand_in, state, dofs)
        .map_err(at(held_path))?;
    let mut out = new(values, names).map_err(at(held_path))?;
    let sampled = ["averaged", "step_start"].map(|k| mine(names_of(k)));
    if sampled.iter().any(|s| !s.is_empty()) {
        let mut both: Vec<&String> = sampled.iter().flatten().collect();
        let mut all: Vec<&String> = out.names.iter().collect();
        both.sort();
        all.sort();
        if both != all {
            return Err(at(held_path)(format!(
                "its averaged and step-start inputs {both:?} are not its held ones {all:?} (D178, D181)"
            )));
        }
        let mut made = Vec::new();
        for (kind, names) in ["averaged", "step_start"].into_iter().zip(sampled) {
            if names.is_empty() {
                made.push(None);
                continue;
            }
            let own = samples.get(&kind_of(kind));
            let path = own.map_or(held_path, |(path, _)| path);
            let doc = own
                .map(|(_, d)| d.standing_for(stand_in, state, dofs))
                .transpose()
                .map_err(at(path))?;
            made.push(Some(HeldSample::new(&out, names, doc).map_err(at(path))?));
        }
        out.step_start = made.pop().expect("two kinds");
        out.averaged = made.pop().expect("two kinds");
    }
    Ok(Some(Arc::new(out)))
}

/// The schedule node with id `id` (spec/plan.md §7.1), searching every
/// object of the resolved schedule.
fn find_node<'v>(v: &'v Value, id: &str) -> Option<&'v Value> {
    match v {
        Value::Object(m) => {
            if m.get("id").and_then(Value::as_str) == Some(id) {
                return Some(v);
            }
            m.values().find_map(|x| find_node(x, id))
        }
        Value::Array(a) => a.iter().find_map(|x| find_node(x, id)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    /// The builds of a plan loaded with the default options.
    fn test_builds() -> Builds {
        Builds::new(&DataOptions::default())
    }

    use super::*;

    #[test]
    fn handed_values_only_store_the_active_cell() {
        use crate::handed::Buffers;

        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/toy_subcycle_groups/limits.golden");
        let lp = load_plan::<f64>(&dir).unwrap();
        let problem = lp.problem;
        let [span] = problem.handed.as_slice() else {
            panic!("expected one handed span");
        };
        let mut u = problem.u0;
        for (i, &dof) in lp.state_dofs["Box.z"].iter().enumerate() {
            u[dof] = (i + 1) as f64;
        }
        let values = |vals: &mut Buffers| {
            span.eval
                .handed_values_into(&|j| u[j], &problem.p, 0.0, vals)
                .unwrap()
        };
        let mut buffers = Buffers::default();
        assert!(!values(&mut buffers), "whole-domain values");
        let Buffers::Whole(full) = &buffers else {
            panic!("expected whole-domain buffers");
        };
        assert_eq!(full[0].len(), 2);
        let expected = full[0][1].to_bits();
        // Reuse a buffer from a different cell, as successive lanes do.
        let spare = vec![f64::NAN];
        let ptr = spare.as_ptr();
        let mut active = Buffers::Cells(Default::default(), spare);
        let _scope = CellScope::enter(Arc::from(["cell".into()]), Arc::from([2]));
        assert!(values(&mut active), "cell-scoped values");
        let Buffers::Cells(at, active) = active else {
            panic!("expected compact cell buffers");
        };
        assert_eq!(active.as_ptr(), ptr);
        assert_eq!(at.of, [[(1, 0)]]);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].to_bits(), expected);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn uncached_program_reads_its_file_once() {
        use std::io::Write;
        use std::os::fd::AsRawFd;

        // Reopening this file after reading the document yields EOF.
        let (reader, mut writer) = std::io::pipe().unwrap();
        let doc = json!({
            "esm": "2.4.0", "metadata": {"name": "single-read"},
            "index_sets": {"cell": {"kind": "interval", "size": 2}},
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "shape": ["cell"], "default": 0.0},
                    "a": {"type": "parameter", "shape": ["cell"], "default": [1, 2]}
                },
                "equations": [{"lhs": {"op": "D", "args": ["M.x"], "wrt": "t"}, "rhs": "M.a"}]
            }}
        });
        writer.write_all(doc.to_string().as_bytes()).unwrap();
        drop(writer);
        let files = PlanDocs::new(
            PlanFiles::Dir(Path::new("/proc/self/fd"), &NO_ARRAY_SLOTS),
            test_builds(),
            BTreeSet::new(),
        );
        files
            .build_program(&reader.as_raw_fd().to_string(), (0.0, 1.0))
            .unwrap();
        assert!(files.declared.borrow().contains("M.a"));
    }

    /// D265: the array parameters a document declares, read from its value
    /// or from its text, and the slots of a document.
    #[test]
    fn named_array_slots_take_what_a_document_declares() {
        let doc = json!({
            "esm": "2.4.0", "metadata": {"name": "declared"},
            "index_sets": {"cell": {"kind": "interval", "size": 2}},
            "models": {
                "M": {
                    "variables": {
                        "a": {"type": "parameter", "shape": ["cell"], "default": [1, 2]},
                        "b": {"type": "parameter", "shape": ["cell"], "default": 0.5},
                        "k": {"type": "parameter", "default": 1.0},
                        "f": {"type": "parameter", "shape": ["cell"], "default": 0.0,
                              "update": [{"from": "data"}]},
                        "n": {"type": "parameter", "shape": ["cell"]},
                        "x": {"type": "unknown", "shape": ["cell"], "default": 0.0}
                    },
                    "subsystems": {"S": {"variables": {
                        "c": {"type": "parameter", "shape": ["cell"], "default": [3, 4]}
                    }}}
                }
            }
        });
        let want: BTreeSet<String> = ["M.a", "M.b", "M.S.c"].map(String::from).into();
        assert_eq!(declared_array_parameters(&doc), want);
        assert_eq!(
            declared_array_parameters_of_text(&doc.to_string()).unwrap(),
            want
        );
        let named = named_slots(["M.a", "M.S.c", "Other.z"]);
        assert_eq!(
            named.for_declared(&want),
            RuntimeArrayParameters::named(["M.a", "M.S.c"])
        );
        // The integrator's own bindings join the host's names; without
        // names they are the only slots (D309).
        let incr: BTreeSet<String> = ["M.b".to_string()].into();
        assert_eq!(
            named.with(&incr, &[]).for_declared(&want),
            RuntimeArrayParameters::named(["M.a", "M.b", "M.S.c"])
        );
        assert_eq!(
            NO_ARRAY_SLOTS.with(&incr, &[]).for_declared(&want),
            RuntimeArrayParameters::named(["M.b"])
        );
        assert_eq!(
            NO_ARRAY_SLOTS
                .with(&BTreeSet::new(), &["M.S.*".to_string()])
                .for_declared(&want),
            RuntimeArrayParameters::named(["M.S.c"])
        );
        assert_eq!(
            NO_ARRAY_SLOTS.for_declared(&want),
            RuntimeArrayParameters::None
        );
    }

    thread_local! {
        pub(super) static SCANNED_SCOPED_ENTRIES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[test]
    fn single_cell_without_a_bucket_has_no_entries() {
        let index = Arc::new(crate::operator::CellEntries {
            extents: vec![2],
            cells: HashMap::from([(0, vec![(0, 0, 0)])]),
        });
        assert!(ScopedEntries::Cell(index, 1).is_empty());
    }

    #[test]
    fn entries_for_a_whole_part_borrow_the_cached_slice() {
        // Two bands over a part with DOFs at cells 2 and 4.
        let all = [(0, 0, 0), (1, 1, 1), (2, 0, 2), (3, 1, 3)];
        let index = crate::operator::CellEntries {
            extents: vec![4],
            cells: HashMap::from([(1, vec![all[0], all[2]]), (3, vec![all[1], all[3]])]),
        };
        let selected = entries_at_cells(&all, &index, &[2, 4]).unwrap();
        assert!(std::ptr::eq(selected.as_ref(), &all[..]));
    }

    #[test]
    fn broad_partial_scope_scans_diagonal_entries_in_point_order() {
        let all: Vec<_> = (0..128).map(|i| (i, i, i)).collect();
        let index = crate::operator::CellEntries {
            extents: vec![all.len()],
            cells: all.iter().map(|&entry| (entry.1, vec![entry])).collect(),
        };
        // One entry per cell. The scope covers only half the entries and
        // supplies its cells in reverse order, with one repeated cell.
        let mut cells: Vec<_> = (1..=64).rev().collect();
        cells.push(64);
        assert!(scan_scoped_entries(all.len(), 64, 64));
        let selected = entries_at_cells(&all, &index, &cells).unwrap();
        assert_eq!(selected.as_ref(), &all[..64]);
        assert!(!scan_scoped_entries(all.len(), 2, 2));
    }

    #[test]
    fn below_quarter_scope_scans_when_heap_work_exceeds_the_scan() {
        let all: Vec<_> = (0..320).map(|i| (i, i, i)).collect();
        let index = crate::operator::CellEntries {
            extents: vec![all.len()],
            cells: all.iter().map(|&entry| (entry.1, vec![entry])).collect(),
        };
        // 20% coverage, with an estimated 64 * 6 heap steps for 320 entries.
        let cells: Vec<_> = (1..=64).rev().collect();
        SCANNED_SCOPED_ENTRIES.set(false);
        let selected = entries_at_cells(&all, &index, &cells).unwrap();
        assert!(SCANNED_SCOPED_ENTRIES.get());
        assert_eq!(selected.as_ref(), &all[..64]);
    }

    /// `Operator::held_in_group` takes a document with an evaluation at the
    /// group's cells to read its states there only (D283): a rule that reads
    /// a state at another cell has none.
    #[test]
    fn a_rule_reading_another_cell_has_no_evaluation_at_cells() {
        let i = || json!("i");
        let next = json!({"op": "min", "args": [{"op": "+", "args": ["i", 1]}, 4]});
        let lag = json!({"op": "ifelse", "args": [{"op": ">", "args": ["i", 1]},
            {"op": "index", "args": ["h", {"op": "-", "args": ["i", 1]}]}, 0.0]});
        let h = |at: Value| json!({"op": "index", "args": ["h", at]});
        for (what, read, at_cells) in [
            ("its own", h(i()), true),
            ("the next", h(next), false),
            ("the one before", lag, false),
            ("a fixed one", h(json!(2)), false),
        ] {
            let source = json!({
                "esm": "2.4.0", "metadata": {"name": "other-cell"},
                "index_sets": {"cell": {"kind": "interval", "size": 4}},
                "models": {"Z": {
                    "variables": {
                        "x": {"type": "unknown", "shape": ["cell"], "default": 0.0},
                        "h": {"type": "unknown", "shape": ["cell"], "default": 1.0}
                    },
                    "equations": [
                        {"lhs": {"op": "D", "args": ["h"], "wrt": "t"}, "rhs": 0.0},
                        {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                         "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                                 "ranges": {"i": {"from": "cell"}}, "expr": read}}
                    ]
                }}
            });
            let (_, prog) = build_input(
                "other-cell.esm",
                ProblemInput::Json(&source),
                (0.0, 1.0),
                RuntimeArrayParameters::None,
                None,
                &test_builds(),
            )
            .unwrap();
            let doc = Document::new(
                prog,
                &Dofs::from_shapes([("Z.h".into(), vec![4]), ("Z.x".into(), vec![4])]),
                &[],
                &BTreeMap::new(),
                Arc::new(ForcingTimeline::empty(0.0)),
            )
            .unwrap();
            let _scope = CellScope::enter(Arc::from(["cell".into()]), Arc::from([1]));
            assert_eq!(doc.scope_cells().is_some(), at_cells, "{what}");
        }
    }

    #[test]
    fn document_evaluates_the_already_resolved_scope() {
        let source = json!({
            "esm": "2.4.0", "metadata": {"name": "resolved-scope"},
            "index_sets": {"cell": {"kind": "interval", "size": 2}},
            "models": {"Z": {
                "variables": {"x": {"type": "unknown", "shape": ["cell"], "default": 0.0}},
                "equations": [{"lhs": {"op": "D", "args": ["Z.x"], "wrt": "t"}, "rhs": "Z.x"}]
            }}
        });
        let (_, prog) = build_input(
            "resolved-scope.esm",
            ProblemInput::Json(&source),
            (0.0, 1.0),
            RuntimeArrayParameters::None,
            None,
            &test_builds(),
        )
        .unwrap();
        let doc = Document::new(
            prog,
            &Dofs::from_shapes([("Z.x".into(), vec![2])]),
            &[],
            &BTreeMap::new(),
            Arc::new(ForcingTimeline::empty(0.0)),
        )
        .unwrap();
        let sets: Arc<[String]> = Arc::from(["cell".into()]);
        let scope = CellScope::enter(sets.clone(), Arc::from([2]));
        let resolved = doc.scope_cells().expect("cell program");
        drop(scope);
        // The scope used for entry selection must also drive evaluation.
        let _other = CellScope::enter(sets, Arc::from([1]));
        let value = doc
            .eval_resolved_scope(&[2.0, 3.0], &[], 0.0, Some(resolved), |du| du[1])
            .unwrap();
        assert_eq!(value, 3.0);
    }

    /// A scope of several cells evaluates them together, each to the bits it
    /// has alone and over the whole domain (spec/partitioning.md §3.1 rule 4).
    #[test]
    fn a_scope_of_several_cells_evaluates_them_together() {
        let x = json!({"op": "index", "args": ["x", "i"]});
        let rhs =
            json!({"op": "*", "args": [{"op": "exp", "args": [x]}, {"op": "sin", "args": [x]}]});
        let source = json!({
            "esm": "2.4.0", "metadata": {"name": "several-cells"},
            "index_sets": {"cell": {"kind": "interval", "size": 40}},
            "models": {"Z": {
                "variables": {"x": {"type": "unknown", "shape": ["cell"], "default": 0.0}},
                "equations": [{"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                    "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                            "ranges": {"i": {"from": "cell"}}, "expr": rhs}}]
            }}
        });
        let (_, prog) = build_input(
            "several-cells.esm",
            ProblemInput::Json(&source),
            (0.0, 1.0),
            RuntimeArrayParameters::None,
            None,
            &test_builds(),
        )
        .unwrap();
        let doc = Document::new(
            prog,
            &Dofs::from_shapes([("Z.x".into(), vec![40])]),
            &[],
            &BTreeMap::new(),
            Arc::new(ForcingTimeline::empty(0.0)),
        )
        .unwrap();
        let u: Vec<f64> = (0..40).map(|i| 0.1 + 0.37 * f64::from(i)).collect();
        let whole = doc.eval(&u, &[], 0.0, |du| du.to_vec()).unwrap();
        let sets: Arc<[String]> = Arc::from(["cell".into()]);
        for n in [1, 2, 5, 17, 33] {
            let cells: Vec<i32> = (0..n).map(|k| (7 * k) % 40 + 1).collect();
            let _scope = CellScope::enter(sets.clone(), Arc::from(&cells[..]));
            let du = doc.eval(&u, &[], 0.0, |du| du.to_vec()).unwrap();
            for &c in &cells {
                let c = c as usize - 1;
                assert_eq!(du[c].to_bits(), whole[c].to_bits(), "{n} cells, cell {c}");
            }
            let programs = doc.cells_over(&sets).expect("cell programs");
            // Drain the returned workspace so each call proves which pool it used.
            let single = programs.pool.lock().unwrap().pop();
            assert_eq!(single.is_some(), n == 1, "{n} cells");
            if n == 1 {
                assert!(programs.several.get().is_none());
            } else {
                let (cp, pool) = programs.several.get().unwrap().as_ref().unwrap();
                assert_eq!(cp.capacity(), 32);
                assert!(pool.lock().unwrap().pop().is_some(), "{n} cells");
            }
        }
    }

    #[test]
    fn subcycle_groups_share_relax_cell_programs() {
        use crate::schedule::{RunSpec, SNode};
        use earthsci_integrator_planner::astdiff::AstDiffBands;
        use earthsci_integrator_planner::{plan_in_memory, Options};

        let mut config: Value = serde_json::from_str(include_str!(
            "../../../tests/conformance/plans/fixtures/box_relax_group/grouped.run.json"
        ))
        .unwrap();
        let solve = config["schedule"].take();
        config["schedule"] = json!({
            "subcycle": solve, "group": ["cell"],
            "limits": [{"name": "limit", "expr": 1.0}]
        });
        let plan = plan_in_memory(
            "grouped.run.json",
            &serde_json::to_vec(&config).unwrap(),
            include_bytes!("../../../tests/conformance/plans/fixtures/box_relax_group/model.esm"),
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        let loaded = load_plan_files::<f64>(&plan.files().unwrap()).unwrap();

        let before = RELAX_CELL_BUILDS.with(std::cell::Cell::get);
        let spec =
            RunSpec::with_problem(loaded.problem, &loaded.run_config, loaded.tspan, None).unwrap();
        let SNode::GroupedSubcycle { groups, .. } = &spec.schedule.root else {
            panic!("expected a grouped subcycle");
        };
        assert_eq!(groups.len(), 2);
        for group in groups {
            let SNode::Solve { idx, .. } = group.child else {
                panic!("expected a solve in each group");
            };
            let cells = spec.schedule.solves[idx].info.relax_cells.as_ref().unwrap();
            assert_eq!(cells.0.n_cells(), 1);
            assert!(cells.0.gives_residual());
        }
        // One program each for the residual, frozen observeds, and combined document.
        assert_eq!(RELAX_CELL_BUILDS.with(std::cell::Cell::get) - before, 3);

        // Each group's node resolves its slots once, for every run of it, and
        // resuming the kernel's completed passes does not resolve them again.
        use crate::algebraic::RELAX_SLOT_BUILDS;
        use crate::schedule::NodeRounds;
        spec.set_threads(1);
        spec.set_lanes(2);
        spec.set_min_lockstep_lanes(2);
        let builds = |mode| {
            spec.set_node_rounds(mode);
            RELAX_SLOT_BUILDS.set(0);
            spec.forward_with_history(&spec.u0(), &spec.problem.p)
                .unwrap();
            RELAX_SLOT_BUILDS.get()
        };
        let parts = 4 * groups.len();
        assert_eq!(builds(NodeRounds::Off), parts);
        assert_eq!(builds(NodeRounds::Off), 0);
        use std::sync::atomic::Ordering::Relaxed;
        let before = crate::lanes::RELAX_KERNEL_SOLVES.load(Relaxed);
        assert_eq!(builds(NodeRounds::Direct), 0);
        assert!(crate::lanes::RELAX_KERNEL_SOLVES.load(Relaxed) > before);
    }

    fn grouped_relax_fixture() -> (PlannedOperator, PlannedFrozen) {
        use earthsci_integrator_planner::derived::FROZEN_COMPONENT;

        let state = json!({"type": "unknown", "shape": ["cell"], "default": 0.0});
        let rate = |name: &str, rhs: Value| json!({"lhs": {"op": "D", "args": [name], "wrt": "t"}, "rhs": rhs});
        let model = json!({
            "esm": "2.4.0", "metadata": {"name": "grouped-relax"},
            "index_sets": {"cell": {"kind": "interval", "size": 4}},
            "models": {
                "Z": {"variables": {"x": state}, "equations": [rate("Z.x", json!("Z.x"))]}
            }
        });
        let mut frozen_doc = model.clone();
        let added = format!("{FROZEN_COMPONENT}.frozen_1");
        frozen_doc["models"][FROZEN_COMPONENT] = json!({
            "variables": {"frozen_1": state},
            "equations": [rate(&added, json!({"op": "+", "args": ["Z.x", added]}))]
        });
        let source = BTreeMap::from([
            ("residual.esm".into(), serde_json::to_vec(&model).unwrap()),
            (
                "frozen.esm".into(),
                serde_json::to_vec(&frozen_doc).unwrap(),
            ),
        ]);
        let files = PlanDocs::new(
            PlanFiles::Memory(&source, &NO_ARRAY_SLOTS),
            test_builds(),
            BTreeSet::new(),
        );
        let tspan = (0.0, 1.0);
        let timeline = Arc::new(ForcingTimeline::empty(0.0));
        let forcing = BTreeMap::new();
        let (_, prog) = files.build_program("residual.esm", tspan).unwrap();
        let layout = program_dofs(&prog, |_| false);
        let rhs = Document::new(prog, &layout, &[], &forcing, timeline.clone()).unwrap();
        let op = build_operator(
            "relax",
            &json!({"writes": ["Z.x"], "structure": {
                "bands": [], "depends_on_t": false, "linear_in_u": true
            }}),
            &layout,
            &BTreeMap::from([("Z.x".into(), vec!["cell".into()])]),
            Some(4),
            rhs,
            None,
            None,
            None,
            &OperatorRegistry::default(),
            false,
            None,
            false,
            None,
        )
        .unwrap();
        let frozen = PlannedFrozen::load(
            &files,
            tspan,
            "relax",
            &json!({"frozen": ["observed"], "frozen_gives_residual": true}),
            &layout,
            &[],
            &forcing,
            &timeline,
            &[0, 1, 2, 3],
            "frozen.esm",
            None,
            None,
            &[],
            None,
        )
        .unwrap();

        (op, frozen)
    }

    #[test]
    fn requests_build_one_map_per_handed_state_and_none_without_inputs() {
        use crate::handed::{Buffers, GroupElements, Store, StoreScope, Values};

        let (op, _) = grouped_relax_fixture();
        let sets = ["cell".into()];
        let cells = [1, 2, 3, 4];
        let request = |doc: &Document| {
            let cp = doc.relax_cell_program(&sets).unwrap();
            let lanes = cp.lane_programs(&cells).unwrap();
            cp.requests(&lanes, |_| 0.0, &[], 0.0, &cells).unwrap();
            cp
        };
        assert!(request(&op.rhs).handed_at.lock().unwrap().is_empty());

        let mut doc = op.rhs.plain_copy().unwrap();
        doc.bind_handed(&[(0, 0, "Z.x".into())]).unwrap();
        let mut store = Store::default();
        let _scope = StoreScope::enter(&mut store);
        let layout = GroupElements {
            of: vec![(0..4).map(|i| (i, i)).collect()],
            slots: (0..4).collect(),
            ..Default::default()
        };
        crate::handed::open(
            0,
            Values {
                vals: Buffers::Cells(Arc::new(layout), vec![1.0; 4]),
                at_cells: true,
            },
            false,
        );
        HANDED_MAP_BUILDS.set(0);
        request(&doc);
        assert_eq!(HANDED_MAP_BUILDS.get(), 1);
    }

    #[test]
    fn wide_resolves_each_handed_source_once() {
        use crate::handed::{Buffers, Store, StoreScope, Values};

        let (_, mut frozen) = grouped_relax_fixture();
        frozen.resid.bind_handed(&[(0, 0, "Z.x".into())]).unwrap();
        let mut store = Store::default();
        {
            let _scope = StoreScope::enter(&mut store);
            crate::handed::open(
                0,
                Values {
                    vals: Buffers::Whole(vec![vec![1.0; 4]]),
                    at_cells: false,
                },
                false,
            );
        }
        let point = wide::WidePoint {
            column: 0,
            group: 0,
            u: wide::WideState::Whole(&[0.0; 4]),
            cell: &[1],
            p: &[],
            t: 0.0,
            store: &store,
            invariants: None,
            own: &[],
            step: None,
        };
        for _ in 0..2 {
            wide::VALUE_LOOKUPS.set(0);
            let result = frozen
                .wide()
                .evaluate(&["cell".into()], std::slice::from_ref(&point), None, None)
                .unwrap();
            assert_eq!(result.failure(0), None);
            assert_eq!(wide::VALUE_LOOKUPS.get(), 1);
        }
    }

    #[test]
    fn grouped_relax_cells_share_frozen_layout_map() {
        use crate::algebraic::RelaxCells;
        let (op, frozen) = grouped_relax_fixture();
        // Cold cache, singleton batches. Doubling the groups must not
        // expand the full document's read blocks a second time.
        let store = crate::handed::Store::default();
        wide::SOURCE_VISITS.set(0);
        for group in 0..4 {
            let point = wide::WidePoint {
                column: 0,
                group,
                u: wide::WideState::Whole(&[0.0; 4]),
                cell: &[group as i32 + 1],
                p: &[],
                t: 0.0,
                store: &store,
                invariants: None,
                own: &[],
                step: None,
            };
            frozen
                .wide()
                .evaluate(&["cell".into()], &[point], None, None)
                .unwrap();
            assert_eq!(
                wide::SOURCE_VISITS.get(),
                frozen.resid.prog.read_slots().count()
            );
        }

        // A whole-column fallback spans a full batch and a singleton tail.
        use crate::algebraic::{Columns, FrozenEval, Taken};
        let params = [[1.0]; 65];
        let columns = Columns {
            of: params.len(),
            first: 0,
            u: (0..params.len())
                .map(|i| vec![i as f64; 4].into())
                .collect(),
            p: params.iter().map(|p| &p[..]).collect(),
            given_u: &[],
            given_p: &[],
            own_p: &[],
            arrays: false,
            capacity: 1, // Decline the held program.
        };
        let mut values = vec![f64::NAN; 4 * columns.of];
        let mut to = [Taken {
            observed: 0,
            to: &mut values,
        }];
        crate::lanes::take_max_cells_together();
        frozen
            .values_at(&columns, 0.0, &mut to)
            .map_err(|e| e.text)
            .unwrap();
        assert_eq!(crate::lanes::take_max_cells_together(), 64);
        for (i, p) in params.iter().enumerate() {
            assert!(!ParamScope::has_binding_buffers(p));
            for row in values.chunks_exact(columns.of) {
                assert_eq!(row[i], i as f64);
            }
        }

        for dofs in [[0, 1], [2, 3]] {
            let group = PlannedRelaxCells::new(
                &op,
                &frozen,
                &dofs,
                &["Z.x".into(), "Z.x".into()],
                &dofs,
                &["cell".into()],
            )
            .unwrap()
            .unwrap();
            assert!(Arc::ptr_eq(&group.fromf, &frozen.fromf));
            assert!(Arc::ptr_eq(
                &group.read_slots_by_dof,
                &frozen.read_slots_by_dof
            ));
            let columns = group.columns(&[0.0; 4], &[], 0.0).unwrap().unwrap();
            for (i, slots) in columns.slots.iter().enumerate() {
                assert_eq!(slots.unknowns.len(), 1);
                assert_eq!(slots.unknowns[0].1, i);
            }
            assert!(group.gives_residual());

            let x = [2.0, 3.0, 5.0, 7.0];
            let mut vals = [vec![-1.0; 4]];
            let mut g = [-1.0; 2];
            group
                .both(&x, &[], 0.0, &[1], &mut g, &mut vals, None)
                .unwrap();
            assert_eq!(g, [-1.0, x[dofs[1]]]);
            group.frozen(&x, &[], 0.0, &[0], &mut vals, None).unwrap();
            let mut expected = vec![-1.0; 4];
            for j in dofs {
                expected[j] = x[j];
            }
            assert_eq!(vals[0], expected);
        }
    }

    #[test]
    fn step_size_bindings_reuse_the_parameter_buffer_across_groups() {
        let mut p = vec![3.0; 4097];
        p[0] = -1.0;
        let _scope = ParamScope::enter_with_binding_buffers(&p, true);
        let binds = [0];
        let mut first = BoundParamBuffer::new(&p, binds.into_iter());
        let address = first.as_slice().as_ptr() as usize;
        first.as_mut_slice()[0] = 0.25;
        drop(first);

        let context = ParamScope::context();
        std::thread::scope(|s| {
            s.spawn(|| {
                let _scope = context.enter();
                let mut second = BoundParamBuffer::new(&p, binds.into_iter());
                assert_eq!(second.as_slice().as_ptr() as usize, address);
                assert_eq!(second.as_slice(), p);
                second.as_mut_slice()[0] = 0.5;
                assert_eq!(second.as_slice()[0], 0.5);
            })
            .join()
            .unwrap();
        });
        assert_eq!(p[0], -1.0);
    }

    #[test]
    #[cfg(not(debug_assertions))]
    fn release_parameter_scopes_have_no_liveness_storage() {
        use std::mem::size_of;

        assert_eq!(
            size_of::<LiveParams>(),
            size_of::<((usize, usize), u64, usize, Option<Arc<ScopeShared>>)>()
        );
        assert_eq!(size_of::<ParamScope<'_>>(), size_of::<Vec<LiveParams>>());
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "outlived the scope it copies")]
    fn a_parameter_context_entered_after_its_scope_ended_is_caught() {
        let p = vec![1.0, 2.0];
        let scope = ParamScope::enter(&p);
        let context = ParamScope::context();
        drop(scope);
        // As on a thread that outlived the scope: the copy is still there.
        let _entered = context.enter();
        PARAMS.with(|c| live_params(&c.borrow(), &p).map(|e| e.id));
    }

    #[test]
    fn shared_buffers_keep_live_matches_across_sweeps() {
        let buffers = SharedBuffers::default();
        let _scope = ParamCache::new(&[], true, 128).enter();
        let first = buffers.shared(0, Arc::from([0.0]));
        for i in 1..128 {
            buffers.shared(0, Arc::from([i as f64]));
        }
        assert!(Arc::ptr_eq(&first, &buffers.shared(0, Arc::from([0.0]))));
        assert_eq!(
            buffers.shared(0, Arc::from([-0.0]))[0].to_bits(),
            (-0.0f64).to_bits()
        );
    }

    #[test]
    fn shared_buffers_keep_the_room_of_the_first_step() {
        for n in [1, 2, 3, 5, 16, 37, 64, 128] {
            let _scope = ParamCache::new(&[], true, n).enter();
            let buffers = SharedBuffers::default();
            let step = |step: usize| -> Vec<_> {
                let value = |i: usize| Arc::from([(1000 * step + i) as f64]);
                (0..n).map(|i| buffers.shared(0, value(i))).collect()
            };
            // What a removed entry leaves behind lowers the capacity, and
            // only new memory raises it.
            let room = || buffers.0.lock().unwrap()[0].by_hash.capacity();
            let mut in_use = step(0);
            let first = room();
            assert!(first <= 32 * n, "{n} in use: room for {first}");
            for k in 1..200 {
                // All new values are there before the old ones go.
                in_use = step(k);
                assert!(room() <= first, "{n} in use, step {k}");
            }
            drop(in_use);
        }
    }

    #[test]
    fn buffers_made_by_columns_alone_are_shared_while_one_is_in_use() {
        let buffers = SharedBuffers::default();
        let made = |x: f64| buffers.shared(0, Arc::from([x]));
        let alone = [made(1.0), made(1.0), made(1.0)];
        assert!(!Arc::ptr_eq(&alone[0], &alone[1]));
        let _scope = ParamCache::new(&[], true, 2).enter();
        let [first, second, third] = alone;
        assert!(Arc::ptr_eq(&first, &made(1.0)));
        drop((first, second));
        assert!(Arc::ptr_eq(&third, &made(1.0)));
    }

    #[test]
    fn column_scopes_restore_shadowed_parameters_and_width() {
        let p = [[1.0]; 128];
        let outer = ParamCache::new(&p[0], true, 2);
        let _scope = outer.enter();
        let id = || PARAMS.with(|c| live_params(&c.borrow(), &p[0]).unwrap().id);
        let first = id();
        let columns = p.each_ref().map(|x| ParamCache::new(x, true, p.len()));
        let batch = ParamScope::enter_columns(columns.iter());
        assert_ne!(id(), first);
        assert_eq!(columns_open(), p.len());
        for x in &p {
            assert!(ParamScope::has_binding_buffers(x));
        }
        drop(batch);
        assert_eq!(id(), first);
        assert_eq!(columns_open(), 2);
        assert!(!ParamScope::has_binding_buffers(&p[1]));
    }

    #[test]
    fn parameter_scopes_name_a_vector_only_while_held() {
        let id = |x: &[f64]| PARAMS.with(|c| live_params(&c.borrow(), x).map(|e| e.id));
        let p = vec![1.0, 2.0];
        let q = p.clone();
        assert_eq!(id(&p), None);
        {
            let _scope = ParamScope::enter(&p);
            let a = id(&p).expect("a scope of p");
            assert_eq!(id(&q), None, "equal values in another vector");
            assert_eq!(id(&p[..1]), None, "a part of p");
            let context = ParamScope::context();
            std::thread::scope(|threads| {
                threads.spawn(|| {
                    assert_eq!(id(&p), None);
                    let _entered = context.enter();
                    assert_eq!(id(&p), Some(a));
                });
            });
            {
                let _inner = ParamScope::enter(&q);
                assert_eq!(id(&p), Some(a));
                assert!(id(&q).is_some_and(|b| b != a));
            }
            assert_eq!(id(&q), None);
            assert_eq!(id(&p), Some(a));
        }
        assert_eq!(id(&p), None);
    }

    fn array_forcing_program(
        runtime_array_parameters: impl Into<earthsci_ast::RuntimeArrayParameters>,
    ) -> Arc<Program> {
        let doc = json!({
            "esm": "2.4.0", "metadata": {"name": "array-forcing"},
            "index_sets": {"cell": {"kind": "interval", "size": 2}},
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "shape": ["cell"], "default": 0.0},
                    "a": {"type": "parameter", "shape": ["cell"], "default": [1.0, 2.0]}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "a"}
                ]
            }}
        });
        let (_, prog) = build_input(
            "array-forcing.esm",
            ProblemInput::Json(&doc),
            (0.0, 1.0),
            runtime_array_parameters.into(),
            None,
            &test_builds(),
        )
        .unwrap();
        let dofs = Dofs::from_shapes([("M.x".into(), vec![2])]);
        Arc::new(Program::from_program(prog, &dofs).unwrap())
    }

    #[test]
    fn scoped_forcing_sets_reuse_invalidate_and_clear() {
        let prog = array_forcing_program(true);
        let timeline = ForcingTimeline::empty(0.0);
        timeline.register(&prog);
        let inputs = ArrayInputs::new(prog.program(), &[], None, timeline.array_versions());
        let p = [1.0];
        let base = timeline.at(0.0);

        {
            let _scope = ParamScope::enter(&p);
            let initial = inputs.forcing_set(&prog, base, &p).unwrap();
            assert_eq!(initial.buffer(0), [1.0, 2.0]);

            assert_eq!(timeline.set_array_parameter("M.a", &[3.0, 4.0]), Ok(1));
            let updated = inputs.forcing_set(&prog, base, &p).unwrap();
            assert_eq!(updated.buffer(0), [3.0, 4.0]);
            assert_ne!(updated.epoch(), initial.epoch());

            // Setting the same values clears Program's recent sets without
            // changing the array epoch, so reuse must come from the scope.
            assert_eq!(timeline.set_array_parameter("M.a", &[3.0, 4.0]), Ok(1));
            let reused = inputs.forcing_set(&prog, base, &p).unwrap();
            assert_eq!(reused.epoch(), updated.epoch());

            let other_base = Forcing::new(BTreeMap::new());
            let switched = inputs.forcing_set(&prog, &other_base, &p).unwrap();
            assert_ne!(switched.epoch(), reused.epoch());
            assert_eq!(switched.buffer(0), [3.0, 4.0]);
            PARAMS.with(|c| {
                let c = c.borrow();
                let sets = c.sets[inputs.reader].as_ref().unwrap();
                let (_, cached) = sets.peek_mru().unwrap();
                assert_eq!(cached.epoch(), switched.epoch());
            });
        }
        assert!(PARAMS.with(|c| c.borrow().sets.is_empty()));
    }

    #[test]
    fn unchanged_fields_reuse_the_forcing_epoch_across_scopes() {
        let prog = array_forcing_program(true);
        let timeline = ForcingTimeline::empty(0.0);
        let names = ["M.a[1]".into(), "M.a[2]".into()];
        let inputs = ArrayInputs::new(prog.program(), &names, None, timeline.array_versions());
        let base = timeline.at(0.0);
        let set = |p: &[f64]| {
            let _scope = ParamScope::enter(p);
            inputs.forcing_set(&prog, base, p).unwrap()
        };
        let initial = set(&[3.0, 4.0]);
        assert_eq!(set(&[3.0, 4.0]).epoch(), initial.epoch());
        let changed = set(&[3.0, 5.0]);
        assert_ne!(changed.epoch(), initial.epoch());
        assert_eq!(changed.buffer(0), [3.0, 5.0]);
    }

    #[test]
    fn scalar_step_bindings_share_the_scoped_field_forcing_set() {
        let prog = array_forcing_program(true);
        let timeline = ForcingTimeline::empty(0.0);
        timeline.register(&prog);
        let names = ["M.dt".into(), "M.a[1]".into(), "M.a[2]".into()];
        let inputs = ArrayInputs::new(prog.program(), &names, None, timeline.array_versions());
        let p = [-1.0, 3.0, 4.0];
        let base = timeline.at(0.0);
        let _scope = ParamScope::enter_with_binding_buffers(&p, true);
        let mut first = BoundParamBuffer::new(&p, [0].into_iter());
        first.as_mut_slice()[0] = 0.25;
        let initial = inputs.forcing_set(&prog, base, first.as_slice()).unwrap();
        assert_eq!(initial.buffer(0), [3.0, 4.0]);
        // Discard the value-comparing cache so a hit must come from the scope.
        inputs.cache.lock().unwrap().take();
        let mut second = BoundParamBuffer::new(&p, [0].into_iter());
        second.as_mut_slice()[0] = 0.5;
        assert_eq!(second.as_slice()[0], 0.5);
        let reused = inputs.forcing_set(&prog, base, second.as_slice()).unwrap();
        assert_eq!(reused.epoch(), initial.epoch());

        let mut field = BoundParamBuffer::new(&p, [1].into_iter());
        field.as_mut_slice()[1] = 0.5;
        let changed = inputs.forcing_set(&prog, base, field.as_slice()).unwrap();
        assert_eq!(changed.buffer(0), [0.5, 4.0]);
        assert_eq!(
            inputs.forcing_set(&prog, base, &p).unwrap().epoch(),
            initial.epoch()
        );
    }

    /// A host that names its run-time array parameters sets them through
    /// the server's validate-then-apply path (D265): new values set while a
    /// parameter scope holds a forcing set built before must reach the next
    /// evaluation in that scope (D260's epoch is raised by the apply).
    #[test]
    fn named_array_values_set_in_a_warm_scope_are_read() {
        let prog = array_forcing_program(earthsci_ast::RuntimeArrayParameters::named(["M.a"]));
        let timeline = ForcingTimeline::empty(0.0);
        timeline.register(&prog);
        timeline.name_array_inputs(
            BTreeSet::from(["M.a".to_string()]),
            BTreeSet::from(["M.a".to_string()]),
        );
        let inputs = ArrayInputs::new(prog.program(), &[], None, timeline.array_versions());
        let p = [1.0];
        let base = timeline.at(0.0);
        let _scope = ParamScope::enter(&p);
        let set = |values: &[f64]| {
            let update = timeline
                .prepare_array_parameter("M.a", values)
                .unwrap()
                .unwrap();
            timeline.apply_array_parameters([update]);
        };
        assert_eq!(
            inputs.forcing_set(&prog, base, &p).unwrap().buffer(0),
            [1.0, 2.0]
        );
        set(&[3.0, 4.0]);
        assert_eq!(
            inputs.forcing_set(&prog, base, &p).unwrap().buffer(0),
            [3.0, 4.0]
        );
        set(&[5.0, 6.0]);
        assert_eq!(
            inputs.forcing_set(&prog, base, &p).unwrap().buffer(0),
            [5.0, 6.0]
        );
        set(&[3.0, 4.0]);
        assert_eq!(
            inputs.forcing_set(&prog, base, &p).unwrap().buffer(0),
            [3.0, 4.0]
        );
    }

    /// D269: each invocation's invariant values reach the reader as its
    /// states, evaluated again at each invocation; outside one the reader
    /// is refused.
    #[test]
    fn invariant_values_are_the_readers_states() {
        use earthsci_integrator_planner::astdiff::AstDiffBands;
        use earthsci_integrator_planner::{plan_in_memory, Options};

        let plan = plan_in_memory(
            "state_bound.run.json",
            include_bytes!(
                "../../../tests/conformance/plans/fixtures/box_state_bound/state_bound.run.json"
            ),
            include_bytes!("../../../tests/conformance/plans/fixtures/box_state_bound/model.esm"),
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        let loaded = load_plan_files::<f64>(&plan.files().unwrap()).unwrap();
        let problem = &loaded.problem;
        let inv = problem
            .operators
            .iter()
            .filter_map(|op| op.as_any()?.downcast_ref::<PlannedOperator>())
            .find_map(|op| op.invariant.as_ref())
            .unwrap();
        let reader = &problem.algebraic["box"].frozen.as_ref().unwrap().0;
        let p = &problem.p;
        let _params = ParamScope::enter(p);
        let mut x = problem.u0.clone();
        let eval = |x: &[f64], expected: &[f64]| {
            let _solve = enter_invariant_docs::<f64>(&[inv], &|j| x[j], p, 0.0)
                .unwrap()
                .unwrap();
            assert_eq!(reader.values(x, p, 0.0).unwrap(), [expected.to_vec()]);
        };
        eval(&x, &[0.5, 20.0]);
        x[loaded.state_dofs["Box.x"][0]] = 0.0;
        eval(&x, &[0.25, 10.0]);
        // The f64 residual and frozen reader share one result, which the
        // invocation must return to the pool when both readers are done.
        INVARIANT_SPARE.with(|s| {
            assert!(s.borrow().contains_key(&(inv.id(), false)));
        });
        // Outside an invocation the reader is refused.
        assert!(reader.values(&x, p, 0.0).is_err());

        // Read through the solve's scalar type for the residual and retain
        // the original precision in the frozen document.
        x[loaded.state_dofs["Box.x"][0]] = 1.0 + f64::from(f32::EPSILON) / 2.0;
        let _solve = enter_invariant_docs::<f32>(&[inv], &|j| x[j], p, 0.0)
            .unwrap()
            .unwrap();
        let values = |f64_state| {
            let result = invariant_values(inv.id(), f64_state).unwrap();
            let crate::handed::Buffers::Whole(full) = &result.vals else {
                panic!("expected whole-domain invariant values");
            };
            full[0][0]
        };
        assert_eq!(values(false), 0.5);
        assert!(values(true) > 0.5);
    }

    #[test]
    fn gridded_field_used_only_by_invariant_reads_from_p() {
        use earthsci_integrator_planner::astdiff::AstDiffBands;
        use earthsci_integrator_planner::{plan_in_memory, Options};

        let plan = plan_in_memory(
            "state_bound.run.json",
            include_bytes!(
                "../../../tests/conformance/plans/fixtures/box_state_bound/state_bound.run.json"
            ),
            include_bytes!("../../../tests/conformance/plans/fixtures/box_state_bound/model.esm"),
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        let data = DataOptions {
            fields: vec!["Box.zmax".into()],
            ..Default::default()
        };
        let files = plan.files().unwrap();
        let loaded = load_plan_files_with::<f64>(&files, &data).unwrap();
        let named =
            load_plan_files_with_array_inputs_and_options::<f64, _>(&files, &data, ["Box.b"])
                .unwrap();
        for timeline in [&loaded.timeline, &named.timeline] {
            let err = timeline
                .set_array_parameter("Box.zmax", &[0.125, 20.0])
                .unwrap_err();
            assert!(err.contains("update its parameter range in p"), "{err}");
        }
        let problem = &loaded.problem;
        let range = increment_range(&problem.param_names, "Box.zmax", 2).unwrap();
        let mut p = problem.p.clone();
        assert_eq!(p[range.clone()], [0.25, 10.0]);
        p[range].copy_from_slice(&[0.125, 20.0]);
        let spec = crate::schedule::RunSpec::with_problem(
            loaded.problem,
            &loaded.run_config,
            loaded.tspan,
            None,
        )
        .unwrap();
        let run = spec.forward(&spec.u0(), &p).unwrap();
        let z = loaded.state_dofs["Box.z"][0];
        assert_eq!(run.outputs.last().unwrap().1[z], 0.125);
    }

    #[test]
    fn forcing_free_program_skips_the_scope_cache() {
        let prog = array_forcing_program(false);
        let timeline = ForcingTimeline::empty(0.0);
        let inputs = ArrayInputs::new(prog.program(), &[], None, timeline.array_versions());
        let p = [1.0];
        let _scope = ParamScope::enter(&p);
        let base = timeline.at(0.0);
        let set = inputs.forcing_set(&prog, base, &p).unwrap();
        assert!(set.slots().is_empty());
        assert_eq!(set.epoch(), prog.forcing_set(base).unwrap().epoch());
        assert!(PARAMS.with(|c| c.borrow().sets.is_empty()));
    }

    fn limit_fixture(n: usize, scalar: bool) -> PlannedFrozen {
        use earthsci_integrator_planner::derived::FROZEN_COMPONENT;

        let state = json!({"type": "unknown", "shape": ["cell"], "default": 0.0});
        let rate = |name: &str, rhs: Value| json!({"lhs": {"op": "D", "args": [name], "wrt": "t"}, "rhs": rhs});
        let mut doc = json!({
            "esm": "2.4.0", "metadata": {"name": "limit-scratch"},
            "index_sets": {"cell": {"kind": "interval", "size": n}},
            "models": {
                "Z": {"variables": {"x": state}, "equations": [rate("Z.x", json!(0.0))]},
                (FROZEN_COMPONENT): {
                    "variables": {"frozen_1": state},
                    "equations": [rate(&format!("{FROZEN_COMPONENT}.frozen_1"), json!("Z.x"))]
                }
            }
        });
        let mut names = vec!["limit"];
        if scalar {
            let model = &mut doc["models"][FROZEN_COMPONENT];
            model["variables"]["frozen_2"] = json!({"type":"unknown","default":0.0});
            model["equations"]
                .as_array_mut()
                .unwrap()
                .push(rate(&format!("{FROZEN_COMPONENT}.frozen_2"), json!(1.0)));
            names.push("scalar");
            model["variables"]["frozen_3"] = state.clone();
            let each = model["equations"][0]["rhs"].clone();
            model["equations"]
                .as_array_mut()
                .unwrap()
                .push(rate(&format!("{FROZEN_COMPONENT}.frozen_3"), each));
            names.push("switch");
        }
        let source = BTreeMap::from([("limit.esm".into(), serde_json::to_vec(&doc).unwrap())]);
        let files = PlanDocs::new(
            PlanFiles::Memory(&source, &NO_ARRAY_SLOTS),
            test_builds(),
            BTreeSet::new(),
        );
        let layout = Dofs::from_shapes([("Z.x".into(), vec![n])]);
        PlannedFrozen::load(
            &files,
            (0.0, 1.0),
            "limit",
            &json!({"frozen": names}),
            &layout,
            &[],
            &BTreeMap::new(),
            &Arc::new(ForcingTimeline::empty(0.0)),
            &[],
            "limit.esm",
            None,
            None,
            &[],
            None,
        )
        .unwrap()
    }

    #[test]
    fn mixed_switching_reuses_cell_index_for_singleton_groups() {
        use crate::algebraic::{FrozenEval, RegimeReads};
        let n = 128;
        let frozen = limit_fixture(n, true);
        let sets: Arc<[String]> = Arc::from(["cell".into()]);
        let index = frozen.cell_elements(&sets);
        assert_eq!(index.whole, [1]);
        assert_eq!(index.by_cell.len(), n);
        for i in 0..n {
            let _scope = CellScope::enter(sets.clone(), Arc::from([i as i32 + 1]));
            let (held, _) = frozen
                .regime_elements(&[RegimeReads::NotHeld, RegimeReads::NotHeld], &[0])
                .unwrap();
            assert_eq!(held.elements, [vec![i], vec![0], vec![i]]);
            let other = (i + 1) % n;
            let (held, _) = frozen
                .regime_elements(&[RegimeReads::At(vec![other]), RegimeReads::NotHeld], &[0])
                .unwrap();
            assert_eq!(held.elements, [vec![other], vec![0], vec![other]]);
            assert!(Arc::ptr_eq(&index, &frozen.cell_elements(&sets)));
        }
    }

    #[test]
    fn unscoped_limit_reuses_frozen_layout_scratch() {
        use crate::algebraic::FrozenEval;
        let frozen = limit_fixture(2, false);
        *frozen.scratch.lock().unwrap() = vec![f64::NAN; frozen.nf];
        let ptr = frozen.scratch.lock().unwrap().as_ptr();
        for x in [[2.0, 3.0], [5.0, 7.0]] {
            assert_eq!(
                frozen.limit_value(&|j| x[j], x.len(), &[], 0.0, 1),
                Ok((2, Some(x[1])))
            );
            let scratch = frozen.scratch.lock().unwrap();
            assert_eq!(scratch.as_ptr(), ptr);
            assert_eq!(*scratch, frozen.state(&x));
        }
        let _cell = CellScope::enter(Arc::from(["cell".into()]), Arc::from([2]));
        assert_eq!(
            frozen.limit_value(
                &|j| {
                    assert_eq!(j, 1);
                    11.0
                },
                2,
                &[],
                0.0,
                1
            ),
            Ok((2, Some(11.0)))
        );
        assert_eq!(*frozen.scratch.lock().unwrap(), frozen.state(&[5.0, 7.0]));
    }

    #[test]
    fn points_among_matches_a_scan_of_every_point() {
        // Duplicates, rows out of order, columns outside the DOFs.
        let points = [
            (0, 5, 5),
            (1, 2, 3),
            (2, 3, 2),
            (3, 5, 5),
            (4, 9, 2),
            (5, 2, 9),
            (6, 2, 2),
            (7, 0, 0),
            (8, 3, 3),
        ];
        let by_row = points_by_row(&points);
        for dofs in [
            vec![],
            vec![2],
            vec![2, 3],
            vec![0, 2, 3, 5],
            vec![0, 2, 3, 5, 9],
        ] {
            let scan: Vec<(usize, usize, usize)> = points
                .iter()
                .enumerate()
                .filter_map(|(i, &(_, r, c))| {
                    Some((
                        i,
                        dofs.binary_search(&r).ok()?,
                        dofs.binary_search(&c).ok()?,
                    ))
                })
                .collect();
            assert_eq!(points_among(&points, &by_row, &dofs), scan, "{dofs:?}");
        }
    }

    #[test]
    fn a_shared_call_hands_back_only_what_the_reader_takes() {
        let doc = serde_json::json!({
            "esm": "2.4.0", "metadata": {"name": "results"},
            "index_sets": {"lev": {"kind": "interval", "size": 3}},
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "shape": ["lev"], "default": 1.0},
                    "y": {"type": "unknown", "shape": ["lev"], "default": 2.0}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "y"},
                    {"lhs": {"op": "D", "args": ["y"], "wrt": "t"}, "rhs": 0.0}
                ]
            }}
        });
        let dofs = Dofs::from_shapes([("M.x".into(), vec![3]), ("M.y".into(), vec![3])]);
        let prog = Program::new(&doc, (0.0, 1.0), &dofs).unwrap();
        let (off, len) = prog.block_range("M.x").unwrap();
        let make = || {
            let prog = RhsProgram::clone(prog.program());
            let timeline = Arc::new(ForcingTimeline::empty(0.0));
            Document::new(prog, &dofs, &[], &BTreeMap::new(), timeline).unwrap()
        };
        let lanes = crate::lanes::CellLanes::new(&make(), &["lev".to_string()]).unwrap();
        let mut node = crate::lanes::NodeLane::default();
        let fs = prog.program().default_forcing();
        node.run(|| lanes.node_eval(&[0.0; 6], &[], 0.0, &fs, &[1, 2], &mut [0.0; 6]))
            .unwrap()
            .unwrap_err();
        node.assert_shared_inputs();

        let handed = |doc: Document| {
            let lanes = crate::lanes::CellLanes::new(&doc, &["lev".to_string()]).unwrap();
            let mut places: Vec<usize> = lanes.written(&[2]).into_keys().collect();
            places.sort_unstable();
            places
        };
        let (y, _) = prog.block_range("M.y").unwrap();
        let mut both = vec![off + 1, y + 1];
        both.sort_unstable();
        let selected = make().handing_back([y, off, y]);
        assert_eq!(selected.results.as_ref().unwrap().len(), 1);
        assert_eq!(handed(selected), both);
        assert_eq!(handed(make()), both);
        assert_eq!(handed(make().handing_back(off..off + len)), [off + 1]);
    }

    #[test]
    fn column_scatter_reuses_only_the_same_layout() {
        use earthsci_integrator_solvers::linalg::ColumnLayout;
        use std::cell::Cell;
        fn check<T: Scalar>() {
            let points = [(2, 0, 0), (1, 1, 1), (2, 0, 0), (0, 2, 2), (1, 3, 3)];
            let visits = Cell::new(0);
            let mut column = None;
            let mut indexed = JacOverScratch::<T>::default();
            let mut run = |matrix: &mut MatrixStorage<T>| {
                let find = || {
                    visits.set(visits.get() + 1);
                    points.into_iter()
                };
                let mut scatter = match matrix {
                    MatrixStorage::Banded { layout, data } => {
                        JacScatter::column(layout, data, &mut column, find)
                    }
                    _ => JacScatter::Indexed(
                        matrix,
                        indexed.points.get_or_insert_with(|| find().collect()),
                    ),
                };
                scatter.add(|i| T::from_f64([0.25, -2.0, 3.5][i]));
                for i in 0..4 {
                    assert_eq!(matrix.get(i, i), T::from_f64([7., -2., 0.25, -2.][i]));
                }
            };
            let first = Arc::new(ColumnLayout::uniform(2, 1, 2, 2, 1, 1));
            run(&mut MatrixStorage::banded(first.clone()));
            run(&mut MatrixStorage::banded(first));
            assert_eq!(visits.get(), 1);
            let other = Arc::new(ColumnLayout::uniform(2, 1, 2, 1, 0, 0));
            run(&mut MatrixStorage::banded(other));
            assert_eq!(visits.get(), 2);
            run(&mut MatrixStorage::zeros(Structure::Dense, 4));
            run(&mut MatrixStorage::zeros(Structure::Dense, 4));
            assert_eq!(visits.get(), 3);
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn schedule_operators_in_tree_order() {
        let sched = json!({"sequence": [
            {"frozen": [{"every": "advection"}, "physics"], "leaf": "kinetics"},
            {"map": "clip"},
            {"solve": "balance", "unknowns": ["x"]},
            {"leaf": "advection", "frozen": ["kinetics"]}
        ]});
        let mut out = Vec::new();
        schedule_operators(&sched, &mut out);
        assert_eq!(
            out,
            [
                ("kinetics".to_string(), Role::Term),
                ("advection".to_string(), Role::Term),
                ("physics".to_string(), Role::Frozen),
                ("clip".to_string(), Role::Map),
                ("balance".to_string(), Role::Algebraic),
            ]
        );
    }

    #[test]
    fn shifted_document_at_group_cells() {
        let doc = json!({
            "esm": "2.4.0", "metadata": {"name": "shifted-group"},
            "index_sets": {"cell": {"kind": "interval", "size": 2},
                           "level": {"kind": "interval", "size": 2}},
            "models": {"Z": {
                "variables": {"x": {"type": "unknown", "shape": ["cell", "level"], "default": 0.0}},
                "equations": [{"lhs": {"op": "D", "args": ["Z.x"], "wrt": "t"},
                    "rhs": {"op": "ifelse", "args": [{"op": "<", "args": ["Z.x", 0.5]}, 1.0,
                        {"op": "ifelse", "args": [{"op": "<", "args": ["Z.x", 1.5]}, 2.0, 3.0]}]}}]
            }}
        });
        let sites = crate::switching::discover(&doc);
        assert_eq!(sites.len(), 2);
        // These plan-wide IDs put g_10 before g_2 in the program layout.
        let ids = [1, 9];
        let sites: Vec<_> = ids.into_iter().zip(sites).collect();
        let raw = |source: &Value| {
            build_input(
                "test.esm",
                ProblemInput::Json(source),
                (0.0, 1.0),
                RuntimeArrayParameters::None,
                None,
                &test_builds(),
            )
            .unwrap()
            .1
        };
        let dofs = Dofs::from_shapes([("Z.x".into(), vec![2, 2])]);
        let timeline = Arc::new(ForcingTimeline::empty(0.0));
        let bind =
            |prog| Document::new(prog, &dofs, &[], &BTreeMap::new(), timeline.clone()).unwrap();
        let shifted = crate::switching::with_shifts(&doc, &sites)
            .unwrap()
            .unwrap();
        let shifts: Vec<_> = ids
            .into_iter()
            .enumerate()
            .map(|(i, k)| (crate::switching::shift_name(k), 4 * i, 4))
            .collect();
        let shifted = bind(raw(&shifted)).shifted_of(&raw(&doc), &shifts).unwrap();
        let g = raw(&crate::switching::switching_document(&doc, &sites).unwrap());
        let sw = Switching {
            sites: Switching::bind_sites(&g, &[(ids[0], 0, 4), (ids[1], 4, 4)]).unwrap(),
            g: bind(g),
            zero: vec![1, 1],
            state_free: vec![false, true],
            n_params: 0,
            rhs: Some(shifted),
            jac: None,
            time: None,
            products: BTreeMap::new(),
        };
        assert!(sw.sites[0].block > sw.sites[1].block);
        let shifted = sw.rhs.as_ref().unwrap();
        let u = [0.0, 1.0, 0.25, -1.0];
        let p = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY];
        let full = shifted.eval(&u, &p, 0.0, |du| du.to_vec()).unwrap();
        assert_eq!(full, [1.0, 1.0, 2.0, 1.0]);
        let full_g = sw.g.eval(&u, &p, 0.0, |du| du.to_vec()).unwrap();
        for (cell, want) in [(2, [1, 3]), (1, [0, 2])] {
            let _scope = CellScope::enter(Arc::from(["cell".into()]), Arc::from([cell]));
            let du = shifted.eval(&u, &p, 0.0, |du| du.to_vec()).unwrap();
            assert_eq!(
                want.map(|i| du[i].to_bits()),
                want.map(|i| full[i].to_bits())
            );
            // Even older EarthSciAST builds that fall back must try a cell program.
            assert_eq!(shifted.at_cells.lock().unwrap().len(), 1);
            if shifted.scope_cells().is_some() && cell == 2 {
                assert_eq!(du[0], 0.0);
                assert_eq!(du[2], 0.0);
            }
            let first = u.map(|x| x - 0.5);
            let second = u.map(|x| x - 1.5);
            let wanted_slots = [want[0], want[1], 4 + want[0], 4 + want[1]];
            let mut bound = Vec::new();
            sw.for_each_point(cell_scope().as_ref(), |slot, off, _| {
                bound.push(slot);
                let expected = if slot < 4 {
                    first[slot]
                } else {
                    second[slot - 4]
                };
                assert_eq!(full_g[off], expected);
            });
            assert_eq!(bound, wanted_slots);
            let mut reported = Vec::new();
            let scope = sw.scoped_cells();
            sw.g.eval_with_scope(&u, &p, 0.0, scope.is_some(), |du| {
                sw.for_each_point(scope.as_ref(), |slot, off, _| {
                    reported.push(slot);
                    assert_eq!(du[off].to_bits(), full_g[off].to_bits());
                });
            })
            .unwrap();
            if scope.is_some() {
                assert_eq!(reported, wanted_slots);
            } else {
                assert_eq!(reported, [0, 1, 2, 3, 4, 5, 6, 7]);
            }
            assert_eq!(
                sw.state_free_points(),
                reported
                    .into_iter()
                    .map(|slot| (slot, slot >= 4))
                    .collect::<Vec<_>>()
            );
        }
        // If a shifted document cannot use a cell program, it may still
        // read shifts at other cells, so keep monitoring every surface.
        shifted.at_cells.lock().unwrap()[0].1 = Err("none here".into());
        let _scope = CellScope::enter(Arc::from(["cell".into()]), Arc::from([2]));
        assert!(sw.scoped_cells().is_none());
    }

    #[test]
    fn shifted_document_with_repeated_group_axis_falls_back() {
        let doc = json!({
            "esm": "2.4.0", "metadata": {"name": "repeated-group-axis"},
            "index_sets": {"cell": {"kind": "interval", "size": 2}},
            "models": {"Z": {
                "variables": {
                    "a": {"type": "unknown", "shape": ["cell", "cell"], "default": 0.0},
                    "r": {"type": "unknown", "shape": ["cell", "cell"]},
                    "x": {"type": "unknown", "shape": ["cell"], "default": 0.0}
                },
                "equations": [
                    {"lhs": {"op": "D", "args": ["Z.a"], "wrt": "t"},
                     "rhs": {"op": "makearray", "args": [], "regions": [[[1, 2], [1, 2]]], "values": [0.0]}},
                    {"lhs": "Z.r", "rhs": {"op": "ifelse", "args": [
                        {"op": ">", "args": ["Z.a", 0.0]}, 2.0, 1.0
                    ]}},
                    {"lhs": {"op": "D", "args": ["Z.x"], "wrt": "t"},
                     "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                             "ranges": {"i": [1, 2]}, "expr": {"op": "index", "args": ["Z.r", "i", "i"]}}}
                ]
            }}
        });
        let sites: Vec<_> = crate::switching::discover(&doc)
            .into_iter()
            .enumerate()
            .collect();
        assert_eq!(sites.len(), 1);
        let raw = |source: &Value| {
            build_input(
                "test.esm",
                ProblemInput::Json(source),
                (0.0, 1.0),
                RuntimeArrayParameters::None,
                None,
                &test_builds(),
            )
            .unwrap()
            .1
        };
        let plan = raw(&doc);
        let dofs = Dofs::from_shapes([("Z.a".into(), vec![2, 2]), ("Z.x".into(), vec![2])]);
        let plain = Document::new(
            plan.clone(),
            &dofs,
            &[],
            &BTreeMap::new(),
            Arc::new(ForcingTimeline::empty(0.0)),
        )
        .unwrap();
        let shifted = crate::switching::with_shifts(&doc, &sites)
            .unwrap()
            .unwrap();
        let shifted = Document::new(
            raw(&shifted),
            &dofs,
            &[],
            &BTreeMap::new(),
            Arc::new(ForcingTimeline::empty(0.0)),
        )
        .unwrap()
        .shifted_of(&plan, &[(crate::switching::shift_name(0), 0, 4)])
        .unwrap();
        // a[2, 2] is negative, whereas a[1, 2] is positive.
        let u = [-1.0, -1.0, 1.0, -1.0, 0.0, 0.0];
        let p = [0.0; 4];
        let x = plan
            .state_layout()
            .iter()
            .find(|b| b.name == "Z.x")
            .unwrap()
            .flat_offset;
        let full = shifted.eval(&u, &p, 0.0, |du| du[x + 1]).unwrap();
        assert_eq!(full, 1.0);
        let _scope = CellScope::enter(Arc::from(["cell".into()]), Arc::from([2]));
        for (doc, p) in [(&plain, &[][..]), (&shifted, &p[..])] {
            assert!(doc.scope_cells().is_none());
            assert_eq!(doc.eval(&u, p, 0.0, |du| du[x + 1]).unwrap(), full);
            let mut by_pass = Vec::new();
            crate::lanes::round(&[0], |_| {
                by_pass.push(doc.eval(&u, p, 0.0, |du| du[x + 1]).unwrap());
            });
            assert_eq!(by_pass, [0.0, full]);
        }
    }

    fn split_held_model() -> (Vec<u8>, &'static str) {
        let state = json!({"type":"unknown","shape":["x"],"default":1.0});
        let dt = |name| json!({"op":"D","args":[name],"wrt":"t"});
        let ix = |name| json!({"op":"index","args":[name,"i"]});
        let faq = |expr| json!({"op":"faq","args":[],"output_idx":["i"],"ranges":{"i":[1,2]},"expr":expr});
        let held = "Coefficients.A.B.h";
        let model = json!({
            "esm":"1.3.0","metadata":{"name":"split-hold-policies"},
            "solver":{"time_span":{"start":0,"end":0.2}},
            "index_sets":{"x":{"kind":"interval","size":2}},
            "models":{
                "Fast":{"variables":{"u":state},"equations":[
                    {"lhs":dt("u"),"rhs":faq(json!({"op":"-","args":[
                        ix("Slow.q"), {"op":"*","args":[ix(held),ix("u")]}
                    ]}))}
                ]},
                "Slow":{"variables":{"q":state},"equations":[
                    {"lhs":dt("q"),"rhs":faq(json!({"op":"*","args":[-0.2,ix("q")]}))}
                ]},
                "Coefficients":{"variables":{},"equations":[],"subsystems":{
                    "A":{"variables":{},"equations":[],"subsystems":{
                        "B":{"variables":{"h":{"type":"unknown","shape":["x"]}},
                            "equations":[{"lhs":"h","rhs":faq(ix("Fast.u"))}]}
                    }}
                }}
            }
        });
        (serde_json::to_vec(&model).unwrap(), held)
    }

    #[test]
    fn split_jacobian_promotes_stage_held_nested_arrays() {
        use crate::schedule::RunSpec;
        use earthsci_integrator_planner::astdiff::AstDiffBands;
        use earthsci_integrator_planner::{plan_in_memory, Options};

        let (model, held) = split_held_model();
        for policy in ["hold", "lag", "carry"] {
            let mut config = json!({
                "esm_integrator":"0.1.0","model":"model.esm","axes":{"horizontal":["x"]},
                "operators":{"fast":{"select":{"components":"Fast"}},
                             "slow":{"select":{"components":"Slow"}}},
                "schedule":{"split_explicit":{"slow":"slow","fast":"fast","alg":"WRF_RK3",
                    "substeps":4,"fast_alg":{"forward_backward":{"vertical":"implicit"}}}},
                "step":{"dt":0.1}
            });
            config["schedule"]["split_explicit"][policy] = json!([held]);
            let planned = plan_in_memory(
                "case.run.json",
                &serde_json::to_vec(&config).unwrap(),
                &model,
                &Options::default(),
                &AstDiffBands,
            )
            .unwrap_or_else(|e| panic!("plan with {policy}: {e}"));
            let files = planned.files().unwrap();
            assert!(files.contains_key("derived/fast.split_jacobian.esm"));
            let loaded = load_plan_files::<f64>(&files).unwrap();
            let fast = loaded.problem.operator("fast").unwrap();
            let fast = fast
                .as_any()
                .unwrap()
                .downcast_ref::<PlannedOperator>()
                .unwrap();
            let (_, binding) = fast.jacobian.as_ref().unwrap().held.as_ref().unwrap();
            assert_eq!(
                matches!(binding, HeldBinding::Array(_)),
                policy == "hold",
                "{policy}"
            );
            if policy != "hold" {
                continue;
            }
            // D277 leaves this whole-domain case on #182's slots, and the run
            // with them is the same at one thread and at three (D270).
            let mut ends = Vec::new();
            for threads in [1, 3] {
                let loaded = load_plan_files::<f64>(&files).unwrap();
                let spec =
                    RunSpec::with_problem(loaded.problem, &loaded.run_config, loaded.tspan, None)
                        .unwrap();
                spec.set_threads(threads);
                let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
                let fast = spec.problem.operator("fast").unwrap();
                let fast = fast
                    .as_any()
                    .unwrap()
                    .downcast_ref::<PlannedOperator>()
                    .unwrap();
                let jac = fast.jacobian.as_ref().unwrap();
                assert!(jac.prog.pooled_workspace_threads().contains(&threads));
                let end = &run.outputs.last().unwrap().1;
                ends.push(end.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            }
            assert_eq!(ends[0], ends[1], "the held slots at three threads");
        }
    }

    #[test]
    fn grouped_held_split_jacobian_keeps_prebuilt_cells() {
        use crate::schedule::RunSpec;
        use earthsci_integrator_planner::astdiff::AstDiffBands;
        use earthsci_integrator_planner::{plan_in_memory, Options};

        let (model, held) = split_held_model();
        let config = json!({
            "esm_integrator":"0.1.0","model":"model.esm","axes":{"horizontal":["x"]},
            "operators":{"fast":{"select":{"components":"Fast"}},
                         "slow":{"select":{"components":"Slow"}}},
            "schedule":{"sequence":[
                {"subcycle":{"leaf":"fast","alg":"ROS2","dt":"step","linsolve":"dense_lu"},
                 "group":["x"],"tolerance":{"reltol":1e-4,"abstol":1e-8,"hold":[held]}},
                {"leaf":"slow","alg":"ForwardEuler","dt":"step"}
            ]},
            "step":{"dt":0.1}
        });
        let planned = plan_in_memory(
            "case.run.json",
            &serde_json::to_vec(&config).unwrap(),
            &model,
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        let files = planned.files().unwrap();
        assert!(files.contains_key("derived/fast.split_jacobian.esm"));
        let loaded = load_plan_files::<f64>(&files).unwrap();
        let fast = loaded.problem.operator("fast").unwrap();
        let fast = fast
            .as_any()
            .unwrap()
            .downcast_ref::<PlannedOperator>()
            .unwrap();
        let jac = fast.jacobian.as_ref().unwrap();
        assert!(matches!(jac.held, Some((_, HeldBinding::State(_)))));
        let cells = {
            let built = jac.at_cells.lock().unwrap();
            let [(sets, Ok(cells))] = built.as_slice() else {
                panic!("expected a prebuilt Jacobian cell program");
            };
            assert_eq!(sets.as_ref(), ["x"]);
            cells.clone()
        };
        let spec =
            RunSpec::with_problem(loaded.problem, &loaded.run_config, loaded.tspan, None).unwrap();
        let fast = spec.problem.operator("fast").unwrap();
        let fast: &PlannedOperator = fast.as_any().unwrap().downcast_ref().unwrap();
        {
            let scopes = fast.held_scopes.read().unwrap();
            let [scope] = scopes.as_slice() else {
                panic!("expected one held scope, resolved before the run");
            };
            assert_eq!(
                (&scope.sets[..], scope.calls),
                (&["x".to_string()][..], (true, false))
            );
            assert!(!scope.whole && scope.values.is_some());
        }
        let run = spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        let (u, q) = run.final_state().split_at(2);
        let want_u = 0.98 + 0.02 * (-0.1_f64).exp();
        assert!(u.iter().all(|&u| (u - want_u).abs() < 1e-4), "{u:?}");
        assert!(q.iter().all(|&q| (q - 0.9604).abs() < 1e-14), "{q:?}");
        assert!(
            !cells.pool.lock().unwrap().is_empty()
                || cells.lanes.get().is_some_and(Option::is_some)
        );
    }

    /// The Jacobian of an operator that only explicit leaves advance is no
    /// reader of its held inputs, and no cell program of it is built.
    #[test]
    fn grouped_explicit_leaf_leaves_its_jacobian_alone() {
        use crate::schedule::RunSpec;
        use earthsci_integrator_planner::astdiff::AstDiffBands;
        use earthsci_integrator_planner::{plan_in_memory, Options};

        for leaf in [
            json!({"leaf":"fast","alg":"Theta","theta":0.0}),
            json!({"coupled":["fast","slow"],"alg":"IMEXEuler","imex":{"implicit":"slow"}}),
        ] {
            let grouped =
                schedule_operators(&json!({"subcycle":leaf,"group":["x"]}), &mut Vec::new());
            assert!(!grouped.contains_key("fast"));
            assert_eq!(grouped.contains_key("slow"), leaf["alg"] == "IMEXEuler");
        }
        let (model, held) = split_held_model();
        let config = json!({
            "esm_integrator":"0.1.0","model":"model.esm","axes":{"horizontal":["x"]},
            "operators":{"fast":{"select":{"components":"Fast"}},
                         "slow":{"select":{"components":"Slow"}}},
            "schedule":{"sequence":[
                {"subcycle":{"leaf":"fast","alg":"ForwardEuler","dt":"step","freeze":[held]},
                 "group":["x"],"limits":[{"max":0.05}],"resolution":"none"},
                {"leaf":"slow","alg":"ForwardEuler","dt":"step"}
            ]},
            "step":{"dt":0.1}
        });
        let planned = plan_in_memory(
            "case.run.json",
            &serde_json::to_vec(&config).unwrap(),
            &model,
            &Options::default(),
            &AstDiffBands,
        )
        .unwrap();
        let loaded = load_plan_files::<f64>(&planned.files().unwrap()).unwrap();
        let spec =
            RunSpec::with_problem(loaded.problem, &loaded.run_config, loaded.tspan, None).unwrap();
        spec.forward(&spec.u0(), &spec.problem.p).unwrap();
        let fast = spec.problem.operator("fast").unwrap();
        let fast: &PlannedOperator = fast.as_any().unwrap().downcast_ref().unwrap();
        let scopes = fast.held_scopes.read().unwrap();
        let calls: Vec<_> = scopes.iter().map(|s| (s.calls, s.whole)).collect();
        assert_eq!(calls, [((false, false), false)]);
        let jac = fast.jacobian.as_ref().expect("a Jacobian document");
        assert!(jac.at_cells.lock().unwrap().is_empty());
    }

    /// D277: a split Jacobian advanced inside a grouped subcycle, whose
    /// document has a cell program over the group's sets, keeps its held
    /// states as states; one advanced over the whole domain gets them as
    /// run-time array slots (pull request #182).
    #[test]
    fn held_split_jacobian_representation_follows_evaluation() {
        let a = json!({"type":"unknown","shape":["x"],"default":0.0});
        let zero = json!({"op":"makearray","args":[],"regions":[[[1,2]]],"values":[0.0]});
        let dt = |name| json!({"op":"D","wrt":"t","args":[name]});
        let ix = |name| json!({"op":"index","args":[name,"i"]});
        let faq = |expr| json!({"op":"faq","args":[],"output_idx":["i"],"ranges":{"i":[1,2]},"expr":expr});
        let doc = json!({
            "esm":"1.1.0","metadata":{"name":"split-jacobian"},
            "index_sets":{"x":{"kind":"interval","size":2}},
            "models":{"M":{
                "variables":{"h":a,"u":a,"j":a,
                    "k":{"type":"parameter","default":1.0}},
                "equations":[
                    {"lhs":dt("M.h"),"rhs":zero},{"lhs":dt("M.u"),"rhs":zero},
                    {"lhs":dt("M.j"),"rhs":faq(json!({"op":"*","args":[ix("h"),ix("u"),"k"]}))}
                ]}}
        });
        let files = BTreeMap::from([("jac.esm".into(), serde_json::to_vec(&doc).unwrap())]);
        let files = PlanDocs::new(
            PlanFiles::Memory(&files, &NO_ARRAY_SLOTS),
            test_builds(),
            BTreeSet::new(),
        );
        let names = vec!["M.h".to_owned()];
        let (_, whole, _) = files
            .build_split_jacobian("jac.esm", (0.0, 4.0), &names, &[])
            .unwrap();
        assert!(whole, "over the whole domain the held state is a slot");
        let (prog, promoted, cells) = files
            .build_split_jacobian("jac.esm", (0.0, 4.0), &names, &[vec!["x".to_owned()]])
            .unwrap();
        assert!(!promoted, "at a group's cells the held state stays a state");
        // The cell program built to decide is handed on, not built again.
        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].0, ["x"]);
        assert!(prog.state_layout().iter().any(|b| b.name == "M.h"));
        // A group over sets the document has no cell program over leaves it
        // evaluated over the whole domain inside the scope: the slot again.
        let (_, other, none) = files
            .build_split_jacobian("jac.esm", (0.0, 4.0), &names, &[vec!["y".to_owned()]])
            .unwrap();
        assert!(other && none.is_empty());
    }

    #[test]
    fn grouped_split_jacobian_with_scalar_hold_builds_once() {
        let doc = json!({
            "esm":"1.1.0","metadata":{"name":"scalar-held-jacobian"},
            "index_sets":{"x":{"kind":"interval","size":2}},
            "models":{"M":{
                "variables":{
                    "h":{"type":"unknown","default":0.0},
                    "j":{"type":"unknown","shape":["x"],"default":0.0}
                },
                "equations":[
                    {"lhs":{"op":"D","wrt":"t","args":["M.h"]},"rhs":0.0},
                    {"lhs":{"op":"D","wrt":"t","args":["M.j"]},
                     "rhs":{"op":"faq","args":[],"output_idx":["i"],"ranges":{"i":[1,2]},"expr":"M.h"}}
                ]
            }}
        });
        let files = BTreeMap::from([("jac.esm".into(), serde_json::to_vec(&doc).unwrap())]);
        let builds = test_builds();
        let files = PlanDocs::new(
            PlanFiles::Memory(&files, &NO_ARRAY_SLOTS),
            builds.clone(),
            BTreeSet::new(),
        );
        let (program, promoted, _) = files
            .build_split_jacobian("jac.esm", (0.0, 1.0), &["M.h".into()], &[vec!["y".into()]])
            .unwrap();
        assert!(!promoted);
        assert!(program.state_layout().iter().any(|b| b.name == "M.h"));
        assert_eq!(builds.tally().builds().len(), 1);
    }

    /// The sets of the grouped subcycles that may evaluate its Jacobian.
    #[test]
    fn grouped_sets_of_all_operators() {
        let sched = json!({"sequence": [
            {"leaf": "a"},
            {"subcycle": {"sequence": [
                {"leaf": ["b", "c"], "frozen": ["a", "b", {"every": "f"}]},
                {"subcycle": {"map": "d"}, "group": ["lon", "lat"]}
             ]},
             "group": ["lev"], "id": "s"},
            {"subcycle": {"leaf": "b", "alg": "ROS2"}, "group": ["lev"]},
            {"subcycle": {"leaf": "e", "alg": "ForwardEuler"}, "group": ["lev"]},
            {"subcycle": {"leaf": "a"}, "n": 2}
        ]});
        let grouped = schedule_operators(&sched, &mut Vec::new());
        assert_eq!(grouped.len(), 3);
        assert_eq!(grouped["b"], [vec!["lev"]]);
        assert_eq!(grouped["c"], [vec!["lev"]]);
        assert_eq!(grouped["d"], [vec!["lev"], vec!["lon", "lat"]]);
    }

    /// D277: the two representations of a held state give the same bits at
    /// the cells of a cell scope, so where each applies can move.
    #[test]
    fn held_split_jacobian_representations_agree_at_cells() {
        use crate::forcing::StepHolds;
        let a = json!({"type":"unknown","shape":["x"],"default":0.0});
        let zero = json!({"op":"makearray","args":[],"regions":[[[1,3]]],"values":[0.0]});
        let dt = |name| json!({"op":"D","wrt":"t","args":[name]});
        let ix = |name| json!({"op":"index","args":[name,"i"]});
        let faq = |expr| json!({"op":"faq","args":[],"output_idx":["i"],"ranges":{"i":[1,3]},"expr":expr});
        // The held state is read twice per cell, inside a select and in a
        // product, as the mass-transfer Jacobian reads its regime flags.
        let doc = json!({
            "esm":"1.1.0","metadata":{"name":"split-jacobian"},
            "index_sets":{"x":{"kind":"interval","size":3}},
            "models":{"M":{
                "variables":{"h":a,"u":a,"j":a,
                    "k":{"type":"parameter","default":1.5}},
                "equations":[
                    {"lhs":dt("M.h"),"rhs":zero},{"lhs":dt("M.u"),"rhs":zero},
                    {"lhs":dt("M.j"),"rhs":faq(json!({"op":"ifelse","args":[
                        {"op":">","args":[ix("h"),0.5]},
                        {"op":"*","args":[ix("h"),ix("u"),"k"]},
                        {"op":"/","args":[ix("u"),{"op":"+","args":[ix("h"),3.0]}]}]}))}
                ]}}
        });
        let files = BTreeMap::from([("jac.esm".into(), serde_json::to_vec(&doc).unwrap())]);
        let files = PlanDocs::new(
            PlanFiles::Memory(&files, &NO_ARRAY_SLOTS),
            test_builds(),
            BTreeSet::new(),
        );
        let names = vec!["M.h".to_owned()];
        let (array, promoted, _) = files
            .build_split_jacobian("jac.esm", (0.0, 4.0), &names, &[])
            .unwrap();
        assert!(promoted);
        let (state, kept, _) = files
            .build_split_jacobian("jac.esm", (0.0, 4.0), &names, &[vec!["x".to_owned()]])
            .unwrap();
        assert!(!kept);
        let dofs = Dofs::from_shapes([("M.u".to_owned(), vec![3])]);
        let params = vec!["M.k".into()];
        let make_doc = |prog| {
            Document::new(
                prog,
                &dofs,
                &params,
                &BTreeMap::new(),
                Arc::new(ForcingTimeline::empty(0.0)),
            )
            .unwrap()
        };
        let mut slot_doc = make_doc(array);
        let mut state_doc = make_doc(state.clone());
        let held = [0.25, 0.75, 2.0];
        let h = Arc::new(HeldState {
            names,
            values: make_doc(state),
            slots: vec![(0, 3)],
            initial: vec![held.to_vec()],
            pool: Arc::default(),
            lag: None,
            averaged: None,
            step_start: None,
        });
        let slot = slot_doc
            .prog
            .program()
            .forcing_slots()
            .iter()
            .position(|s| s.name == "M.h")
            .unwrap();
        slot_doc.held = Some((h.clone(), HeldBinding::Array(vec![slot])));
        state_doc.held = Some((
            h.clone(),
            HeldBinding::State(h.offsets_in(&state_doc.prog).unwrap()),
        ));
        let holds = StepHolds::default();
        let _step = StepScope::enter(None, Some(&holds));
        holds.set(Arc::as_ptr(&h) as usize, Some(vec![held.to_vec()].into()));
        let (s0, _) = state_doc.prog.block_range("M.j").unwrap();
        let (a0, _) = slot_doc.prog.block_range("M.j").unwrap();
        let sets: Arc<[String]> = Arc::from(["x".to_owned()]);
        assert!(state_doc.has_cells_over(&sets) && slot_doc.has_cells_over(&sets));
        for u in [[1.0, -2.0, 3.5], [0.1, 7.0, -0.3]] {
            for cell in 1..=3_i32 {
                let _scope = CellScope::enter(sets.clone(), Arc::from([cell]));
                let k = cell as usize - 1;
                let at_state: f64 = state_doc.eval(&u, &[1.5], 0.5, |v| v[s0 + k]).unwrap();
                let at_slot: f64 = slot_doc.eval(&u, &[1.5], 0.5, |v| v[a0 + k]).unwrap();
                assert_eq!(at_state.to_bits(), at_slot.to_bits(), "cell {cell}");
                let want = if held[k] > 0.5 {
                    held[k] * u[k] * 1.5
                } else {
                    u[k] / (held[k] + 3.0)
                };
                assert_eq!(at_state.to_bits(), want.to_bits(), "cell {cell}");
            }
        }
    }

    #[test]
    fn held_split_jacobian_array_epochs() {
        use crate::forcing::StepHolds;
        let a = json!({"type":"unknown","shape":["x"],"default":0.0});
        let zero = json!({"op":"makearray","args":[],"regions":[[[1,2]]],"values":[0.0]});
        let dt = |name| json!({"op":"D","wrt":"t","args":[name]});
        let ix = |name| json!({"op":"index","args":[name,"i"]});
        let faq = |expr| json!({"op":"faq","args":[],"output_idx":["i"],"ranges":{"i":[1,2]},"expr":expr});
        let doc = json!({
            "esm":"1.1.0","metadata":{"name":"split-jacobian"},
            "index_sets":{"x":{"kind":"interval","size":2}},
            "models":{"M":{
                "variables":{"h":a,"u":a,"j":a,"v":a,
                    "k":{"type":"parameter","default":1.0},
                    "scale":{"type":"parameter","shape":["x"],"default":1.0}},
                "equations":[
                    {"lhs":dt("M.h"),"rhs":zero},{"lhs":dt("M.u"),"rhs":zero},
                    {"lhs":dt("M.j"),"rhs":faq(json!({"op":"*","args":[ix("h"),ix("scale"),"k"]}))},
                    {"lhs":dt("M.v"),"rhs":faq(json!({"op":"+","args":[ix("u"),ix("h"),"t"]}))}
                ]}}
        });
        let files = BTreeMap::from([("jac.esm".into(), serde_json::to_vec(&doc).unwrap())]);
        let slots = named_slots(["M.scale"]);
        let files = PlanDocs::new(
            PlanFiles::Memory(&files, &slots),
            test_builds(),
            BTreeSet::new(),
        );
        let names = vec!["M.h".to_owned()];
        let (array, promoted, _) = files
            .build_split_jacobian("jac.esm", (0.0, 4.0), &names, &[])
            .unwrap();
        assert!(promoted);
        let dofs = Dofs::from_shapes([("M.u".to_owned(), vec![2])]);
        let params = vec!["M.k".into(), "M.scale[1]".into(), "M.scale[2]".into()];
        let make_doc = |prog| {
            Document::new(
                prog,
                &dofs,
                &params,
                &BTreeMap::new(),
                Arc::new(ForcingTimeline::empty(0.0)),
            )
            .unwrap()
        };
        let mut j = make_doc(array);
        let original = files.build_program("jac.esm", (0.0, 4.0)).unwrap().1;
        let mut reference = make_doc(original.clone());
        let init = vec![vec![3.0, 5.0]];
        let h = Arc::new(HeldState {
            names,
            values: make_doc(original),
            slots: vec![(0, 2)],
            initial: init.clone(),
            pool: Arc::default(),
            lag: None,
            averaged: None,
            step_start: None,
        });
        let slot = j
            .prog
            .program()
            .forcing_slots()
            .iter()
            .position(|s| s.name == "M.h")
            .unwrap();
        j.held = Some((h.clone(), HeldBinding::Array(vec![slot])));
        reference.held = Some((
            h.clone(),
            HeldBinding::State(h.offsets_in(&reference.prog).unwrap()),
        ));
        let id = Arc::as_ptr(&h) as usize;
        fn values<T: Scalar>(doc: &Document, u: &[T], p: &[f64], t: f64) -> [f64; 4] {
            let (s, _) = doc.prog.block_range("M.j").unwrap();
            let (d, _) = doc.prog.block_range("M.v").unwrap();
            doc.eval(u, p, t, |v| [v[s], v[s + 1], v[d], v[d + 1]])
                .unwrap()
        }
        let check = |u: [f64; 2], p: [f64; 3], t: f64, held: [f64; 2]| {
            let want = [
                held[0] * p[1] * p[0],
                held[1] * p[2] * p[0],
                u[0] + held[0] + t,
                u[1] + held[1] + t,
            ];
            let f32_state = u.map(|v| v as f32);
            for doc in [&j, &reference] {
                assert_eq!(values(doc, &u, &p, t), want);
                assert_eq!(values(doc, &f32_state, &p, t), want);
            }
        };
        let p = [2., 4., 6.];
        let u = [1., 2.];
        check(u, p, 0., [3., 5.]); // Before the first stage.
        let holds = StepHolds::default();
        let _scope = StepScope::enter(None, Some(&holds));
        holds.set(id, Some(init.into()));
        check(u, p, 0., [3., 5.]);
        check([9., 7.], p, 1., [3., 5.]); // Same stage, new implicit iterate and time.
        check(u, [7., 4., 6.], 1., [3., 5.]); // Scalar parameter refresh.
        check(u, [7., 2., 8.], 1., [3., 5.]); // Array parameter refresh.
        holds.set(id, Some(vec![vec![8., 3.]].into()));
        check(u, [7., 2., 8.], 1., [8., 3.]); // Resample at the same time.
        {
            let retry = StepHolds::default();
            let _retry = StepScope::enter(None, Some(&retry));
            retry.set(id, Some(vec![vec![9., 4.]].into()));
            check(u, [7., 2., 8.], 1., [9., 4.]);
        }
        check(u, [7., 2., 8.], 1., [8., 3.]); // Resume the parent scope.
        std::thread::scope(|threads| {
            for v in [3., 9.] {
                let check = &check;
                threads.spawn(move || {
                    let stage = StepHolds::default();
                    let _scope = StepScope::enter(None, Some(&stage));
                    stage.set(id, Some(vec![vec![v, 2.]].into()));
                    check(u, p, 0., [v, 2.]);
                });
            }
        });
    }
}

/// The whole-step XLA backend's view of plan documents ([`crate::xla_step`]):
/// each document as an emission fragment with a [`StateBinding`] that
/// places its states in three slots, the model state (slot 0), the held
/// values of one operator (slot 1, in [`held_offsets`] order) and a zero
/// vector (slot 2, for a map's frozen states).
///
/// [`StateBinding`]: earthsci_ast::simulate_array::tape::xla_emit::StateBinding
#[cfg(feature = "xla")]
mod xla_lowering {
    use super::*;
    use crate::xla_step::{
        ForcingSlice, HeldLowering, LagLowering, MapLowering, OpLowering, SampleLowering,
    };
    use earthsci_ast::simulate_array::tape::xla_emit::{ForcingBlock, StateBinding};

    /// Each held observed's offset in the operator's held-values vector,
    /// which concatenates them in their order, and the vector's length.
    pub(crate) fn held_offsets(lens: &[usize]) -> (Vec<usize>, usize) {
        let mut at = 0usize;
        let offs = lens
            .iter()
            .map(|&l| {
                let o = at;
                at += l;
                o
            })
            .collect();
        (offs, at)
    }

    impl Document {
        /// This document as a fragment. Its model states are bound to slot
        /// 0 at their canonical starts; a held document's held states to
        /// slot 1 (as state or, for a Jacobian document built with held
        /// arrays, as its forcing input); every other state to slot 2, a
        /// zero vector, as the host's evaluation leaves every state it does
        /// not pack at zero.
        pub(super) fn lowering(&self, name: &str) -> Result<OpLowering, String> {
            let held_at = match &self.held {
                Some((h, HeldBinding::State(offs))) => {
                    let (hoffs, _) = held_offsets(&h.slots.iter().map(|s| s.1).collect::<Vec<_>>());
                    offs.iter().copied().zip(hoffs).collect()
                }
                _ => Vec::new(),
            };
            self.lowering_with(name, None, &held_at)
        }

        /// [`Self::lowering`] with `model(program block)` placing its model
        /// states instead of its own state map (a frozen-layout document's,
        /// whose map is over the frozen layout), and the held values bound
        /// at `held_at`: `(program offset, offset in the held values)`.
        pub(super) fn lowering_with(
            &self,
            name: &str,
            model: Option<&dyn Fn(&earthsci_ast::StateBlock) -> Option<usize>>,
            held_at: &[(usize, usize)],
        ) -> Result<OpLowering, String> {
            if self.remap.is_some() || !self.shifts.is_empty() {
                return Err("a shifted document (switching surfaces)".into());
            }
            if !self.array_inputs.slots.is_empty() {
                return Err("array parameters fed from p".into());
            }
            let prog = self.prog.program();
            if prog.compiler() != earthsci_ast::Compiler::Xla {
                return Err(
                    "its document was not built by the xla compiler (DataOptions::compiler)".into(),
                );
            }
            let frag = prog.xla_fragment().map_err(|e| e.to_string())?;
            let (held, binding_kind) = match &self.held {
                Some((h, b)) => (Some(&**h), Some(b)),
                None => (None, None),
            };
            let (hoffs, _) = held.map_or((Vec::new(), 0), |h| {
                held_offsets(&h.slots.iter().map(|s| s.1).collect::<Vec<_>>())
            });
            // The forcing it loads: held arrays, placed in the program, and
            // forcing that is constant over the run (an array parameter's
            // value, or data with one epoch), packed here into the base of
            // its forcing input as the host's xla program packs it.
            let mut forcing = Vec::new();
            let mut forcing_base = Vec::new();
            let mut kept_pieces = Vec::new();
            let kept = self.array_inputs.kept.as_ref();
            if let Some(flen) = frag.forcing_len() {
                forcing_base = vec![0.0f64; flen];
                let arrays = matches!(binding_kind, Some(HeldBinding::Array(_)));
                let slots = prog.forcing_slots();
                let mut constant: Option<ForcingSet> = None;
                for ForcingBlock {
                    name: f,
                    offset: off,
                    ..
                } in frag.forcing_layout()
                {
                    let k = slots.iter().position(|s| s.name == f).ok_or_else(|| {
                        format!("its document loads forcing ({f}) that no slot serves")
                    })?;
                    let shape = &slots[k].shape;
                    // The program reads each forcing in its slot's
                    // (column-major) order unless it is row-major and the
                    // box has two or more non-unit axes.
                    let ordered = frag.col_major() || shape.iter().filter(|&&n| n > 1).count() <= 1;
                    let row_major_shape =
                        || (!ordered).then(|| shape.iter().map(|&n| n as i64).collect());
                    // A kept observed (spec/plan.md §6.12): from the kept
                    // document, evaluated in the step program.
                    if let Some(i) = kept.and_then(|k| k.names.iter().position(|n| *n == f)) {
                        let (src, len) = kept.expect("found above").blocks[i];
                        kept_pieces.push(ForcingSlice {
                            src,
                            len,
                            dst: off,
                            row_major_shape: row_major_shape(),
                        });
                        continue;
                    }
                    let h = held.filter(|_| arrays);
                    if let Some(i) = h.and_then(|h| h.names.iter().position(|n| *n == f)) {
                        let len = h.expect("a held document").slots[i].1;
                        forcing.push(ForcingSlice {
                            src: hoffs[i],
                            len,
                            dst: off,
                            row_major_shape: row_major_shape(),
                        });
                        continue;
                    }
                    if slots[k].kind != SlotKind::ArrayParameter
                        && !self.timeline.refresh_times().is_empty()
                    {
                        return Err(format!(
                            "its document loads forcing ({f}) that changes over the run"
                        ));
                    }
                    if constant.is_none() {
                        let epoch = self.timeline.epoch(0);
                        // The step program supplies the kept pieces. Their
                        // slots need placeholders in the set used to pack
                        // the constant pieces.
                        let with_placeholders = kept.map(|kept| {
                            let mut bufs = epoch.bufs().clone();
                            for slot in slots.iter().filter(|s| kept.has(&s.name)) {
                                bufs.entry(slot.name.clone())
                                    .or_insert_with(|| Arc::from(vec![0.0; slot.len()]));
                            }
                            Forcing::new(bufs)
                        });
                        constant = Some(
                            self.prog
                                .forcing_set(with_placeholders.as_ref().unwrap_or(epoch))
                                .map_err(|e| format!("its forcing: {e}"))?,
                        );
                    }
                    let src = constant.as_ref().expect("built above").buffer(k);
                    if src.iter().any(|x| !x.is_finite()) {
                        return Err(format!(
                            "its document loads forcing ({f}) that is not finite"
                        ));
                    }
                    let dst = &mut forcing_base[off..off + src.len()];
                    if ordered {
                        dst.copy_from_slice(src);
                    } else {
                        let n = shape.len();
                        let mut idx = vec![0usize; n];
                        for (c, &x) in src.iter().enumerate() {
                            let mut rem = c;
                            for d in 0..n {
                                idx[d] = rem % shape[d];
                                rem /= shape[d];
                            }
                            let r = idx.iter().zip(shape).fold(0, |a, (&i, &s)| a * s + i);
                            dst[r] = x;
                        }
                    }
                }
            }
            let mut binding = StateBinding::new();
            let map = self.prog.state_map();
            let mut zero_len = 1usize;
            for blk in prog.state_layout() {
                let start = match model {
                    Some(m) => m(blk),
                    None => map
                        .iter()
                        .find(|m| m.1 == blk.flat_offset)
                        .map(|&(start, _, _)| start),
                };
                if let Some(start) = start {
                    binding.bind(blk.name.clone(), 0, start);
                    continue;
                }
                if let Some(&(_, ho)) = held_at.iter().find(|h| h.0 == blk.flat_offset) {
                    binding.bind(blk.name.clone(), 1, ho);
                    continue;
                }
                zero_len = zero_len.max(blk.shape.iter().product::<usize>().max(1));
                binding.bind(blk.name.clone(), 2, 0);
            }
            for r in frag.reads() {
                if binding.get(&r).is_none() {
                    return Err(format!("it reads {r}, which is not a model state"));
                }
            }
            let params = self
                .p_index
                .iter()
                .map(|s| match s {
                    ParamSource::P(k) => Ok(*k),
                    ParamSource::Fixed(x) => Err(*x),
                })
                .collect();
            Ok(OpLowering {
                name: name.to_string(),
                prog: self.prog.clone(),
                binding,
                params,
                writes: Vec::new(),
                forcing,
                forcing_base,
                zero_len,
                kept_doc: match kept {
                    Some(k) if !kept_pieces.is_empty() => Some(k.lowering()?),
                    _ => None,
                },
                kept: kept_pieces,
            })
        }
    }

    impl Kept {
        /// The kept document as a fragment (spec/operator-interface.md
        /// §8.7): it reads no state, so every state is bound to the zero
        /// slot, and no forcing (an array parameter fed at run time is not
        /// lowered).
        pub(super) fn lowering(&self) -> Result<Arc<OpLowering>, String> {
            let what = |m: String| format!("the kept document: {m}");
            if let Some(l) = self.lowered.get() {
                return Ok(Arc::clone(l));
            }
            let prog = self.prog.program();
            if prog.compiler() != earthsci_ast::Compiler::Xla {
                return Err(what(
                    "it was not built by the xla compiler (DataOptions::compiler)".into(),
                ));
            }
            let frag = prog.xla_fragment().map_err(|e| what(e.to_string()))?;
            if frag.forcing_len().is_some() {
                return Err(what("it loads array parameters".into()));
            }
            let mut binding = StateBinding::new();
            let mut zero_len = 1usize;
            for blk in prog.state_layout() {
                zero_len = zero_len.max(blk.shape.iter().product::<usize>().max(1));
                binding.bind(blk.name.clone(), 2, 0);
            }
            let params = self
                .p_index
                .iter()
                .map(|s| match s {
                    ParamSource::P(k) => Ok(*k),
                    ParamSource::Fixed(x) => Err(*x),
                })
                .collect();
            let l = Arc::new(OpLowering {
                name: "kept".into(),
                prog: self.prog.clone(),
                binding,
                params,
                writes: Vec::new(),
                forcing: Vec::new(),
                forcing_base: Vec::new(),
                zero_len,
                kept: Vec::new(),
                kept_doc: None,
            });
            Ok(Arc::clone(self.lowered.get_or_init(|| l)))
        }
    }

    impl HeldState {
        pub(super) fn lowering(&self, name: &str) -> Result<HeldLowering, String> {
            let lens: Vec<usize> = self.slots.iter().map(|s| s.1).collect();
            let mut values = self.values.lowering(name)?;
            values.name = format!("{name}/held");
            let lag = match &self.lag {
                None => None,
                Some(l) => {
                    // The other held observeds it reads, from the held values
                    // (slot 1).
                    let (hoffs, _) = held_offsets(&lens);
                    let at: Vec<(usize, usize)> =
                        l.rest.iter().map(|&(i, off)| (off, hoffs[i])).collect();
                    let mut doc = l.doc.lowering_with(name, None, &at)?;
                    doc.name = format!("{name}/lagged");
                    Some(LagLowering {
                        doc,
                        entries: l.lagged.clone(),
                    })
                }
            };
            let sample = |s: &HeldSample, what: &str| -> Result<SampleLowering, String> {
                let mut doc = s.doc.as_ref().unwrap_or(&self.values).lowering(name)?;
                doc.name = format!("{name}/{what}");
                Ok(SampleLowering {
                    doc,
                    entries: s.entries.clone(),
                })
            };
            Ok(HeldLowering {
                names: self.names.clone(),
                lens,
                values,
                value_slots: self.slots.clone(),
                lag,
                averaged: self
                    .averaged
                    .as_ref()
                    .map(|s| sample(s, "averaged"))
                    .transpose()?,
                started: self.step_start.is_some(),
            })
        }
    }

    impl PlannedMap {
        pub(crate) fn map_lowering(&self) -> Result<MapLowering, String> {
            if !self.params.is_empty() {
                return Err("parameter targets (D146)".into());
            }
            let f = &self.frozen;
            // Frozen-layout DOF → model DOF.
            let mut inv = vec![usize::MAX; f.nf];
            for (j, &k) in f.tolf.iter().enumerate() {
                inv[k] = j;
            }
            let map = f.resid.prog.state_map().to_vec();
            let model = |blk: &earthsci_ast::StateBlock| {
                let &(fs, _, len) = map.iter().find(|m| m.1 == blk.flat_offset)?;
                let j = inv[fs];
                ((0..len).all(|q| inv[fs + q] == j.wrapping_add(q)) && j != usize::MAX).then_some(j)
            };
            // Model states placed through the frozen layout; the frozen
            // states (and any state no model DOF maps to) read zero.
            let mut doc = f.resid.lowering_with(&self.name, Some(&model), &[])?;
            doc.name = format!("{}/map", self.name);
            let mut targets = Vec::new();
            for (r, slots) in self.targets.iter().zip(&f.fslots) {
                if r.is_empty() {
                    continue;
                }
                let off = slots[0];
                if slots.len() != r.len() || slots.iter().enumerate().any(|(q, &k)| k != off + q) {
                    return Err("a target whose output slots are not contiguous".into());
                }
                targets.push((r.start, off, r.len()));
            }
            Ok(MapLowering { doc, targets })
        }
    }

    /// The map operator `op`'s lowering, when it is a plan's.
    pub(crate) fn map_lowering<T: Scalar>(
        op: &dyn crate::operator::MapOperator<T>,
    ) -> Result<MapLowering, String> {
        op.as_any()
            .and_then(|a| a.downcast_ref::<PlannedMap>())
            .ok_or("it is not built from a plan")?
            .map_lowering()
    }
}

#[cfg(feature = "xla")]
pub(crate) use xla_lowering::{held_offsets, map_lowering};

#[cfg(test)]
mod bound_params {
    use super::*;

    /// A leaf's bound entries never reach the scope's vector or the next
    /// leaf's copy, and two leaves at once have a copy each.
    #[test]
    fn a_bound_copy_is_put_back_before_it_is_taken_again() {
        let p = [1.0, 2.0, 3.0];
        let scope = ParamScope::enter(&p);
        let mut a = BoundParamBuffer::new(&p, [1].into_iter());
        let mut b = BoundParamBuffer::new(&p, [2].into_iter());
        a.as_mut_slice()[1] = 20.0;
        b.as_mut_slice()[2] = 30.0;
        assert_eq!(
            (a.as_slice(), b.as_slice()),
            (&[1.0, 20.0, 3.0][..], &[1.0, 2.0, 30.0][..])
        );
        let at = a.as_slice().as_ptr();
        drop(a);
        let c = BoundParamBuffer::new(&p, [0].into_iter());
        assert_eq!(c.as_slice().as_ptr(), at, "the copy is taken again");
        assert_eq!(c.as_slice(), p);
        drop((b, c));
        // Another scope's vector never takes this one's copies.
        let q = [4.0, 5.0, 6.0];
        let inner = ParamScope::enter(&q);
        assert_eq!(BoundParamBuffer::new(&q, [0].into_iter()).as_slice(), q);
        drop(inner);
        drop(scope);
        PARAMS.with(|c| {
            let c = c.borrow();
            assert!(c.live.is_empty() && c.copies.is_empty());
        });
        assert_eq!(BoundParamBuffer::new(&p, [1].into_iter()).as_slice(), p);
        assert!(BoundParamBuffer::new(&p, [].into_iter())
            .as_slice()
            .is_empty());
    }

    /// The copy is known as the scope's parameters, with the entries bound.
    #[test]
    fn a_bound_copy_is_found_by_its_scope() {
        let p = [1.0, 2.0];
        let _scope = ParamScope::enter(&p);
        let a = BoundParamBuffer::new(&p, [1].into_iter());
        PARAMS.with(|c| {
            let c = c.borrow();
            let own = live_params(&c, &p).unwrap();
            let values = a.as_slice();
            let copy = &c.bound[&(values.as_ptr() as usize, values.len())];
            assert_eq!(own.id, copy.source);
            assert_eq!(copy.restore, [(1, 2.0)]);
        });
    }
}
