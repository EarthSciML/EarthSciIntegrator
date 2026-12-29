//! The run configuration (spec/run-config.md), the parts M1 runs.
//!
//! Unknown keys are errors at every level (§1). Keys the schema allows but
//! this implementation does not run yet parse, and are refused with a
//! message when the schedule is built.

use crate::Error;
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// A run configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    pub esm_integrator: String,
    #[serde(default)]
    pub description: Option<String>,
    pub model: String,
    #[serde(default)]
    pub operators: Option<Value>,
    pub schedule: Value,
    #[serde(default)]
    pub step: Option<Step>,
    #[serde(default)]
    pub partition: Option<Value>,
    #[serde(default)]
    pub precision: Option<Value>,
    #[serde(default)]
    pub adjoint: Option<Adjoint>,
    #[serde(default)]
    pub output: Option<Value>,
    #[serde(default)]
    pub restart: Option<Value>,
    /// The stepper (§7.5, D202): `host` (the default) or `xla_step`.
    #[serde(default)]
    pub backend: crate::xla_step::StepBackend,
    /// The compiler selected by the plan loader for its documents.
    #[serde(skip)]
    pub compiler: earthsci_ast::Compiler,
}

impl RunConfig {
    /// Parses a run config and checks its spec version (spec/README.md).
    pub fn from_value(v: &Value) -> Result<RunConfig, Error> {
        let rc: RunConfig =
            serde_json::from_value(v.clone()).map_err(|e| Error::Config(e.to_string()))?;
        if rc.esm_integrator != crate::SPEC_VERSION {
            return Err(Error::Config(format!(
                "esm_integrator {} is not the version this implementation implements ({})",
                rc.esm_integrator,
                crate::SPEC_VERSION
            )));
        }
        Ok(rc)
    }

    /// The schedule as a node tree. Use [`crate::schedule::Schedule::from_value`]
    /// to build a schedule that uses `hold_first`.
    pub fn schedule_node(&self) -> Result<Node, Error> {
        if self.schedule.as_str() == Some("auto") {
            return Err(Error::Unimplemented(
                "schedule \"auto\" needs the planner (M2)".into(),
            ));
        }
        Node::from_value(&self.schedule)
    }
}

/// Macro-step control (§5).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    #[serde(default)]
    pub dt: Option<Value>,
    #[serde(default)]
    pub limits: Option<Value>,
    #[serde(default)]
    pub hit: Option<Vec<String>>,
    #[serde(default)]
    pub hit_multiples: Option<Value>,
    #[serde(default)]
    pub resolution: Option<Value>,
    /// The root sequence child after which `limits` are evaluated (D138).
    #[serde(default)]
    pub after: Option<String>,
}

/// The `adjoint` key (§7.2).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adjoint {
    pub functional: Functional,
    pub wrt: Vec<String>,
    #[serde(default)]
    pub checkpoint: Option<Value>,
}

/// The adjoint functional: one reduction of one quantity.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Functional {
    #[serde(default)]
    pub mean: Option<String>,
    #[serde(default)]
    pub sum: Option<String>,
    #[serde(default, rename = "where")]
    pub where_: Option<BTreeMap<String, Value>>,
    pub over: String,
    #[serde(default)]
    pub integrate_in: Option<String>,
}

/// Read state changes made by one earlier sibling of this sequence.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IncrementBinding {
    pub from: String,
    /// Parameter name to state name.
    pub states: BTreeMap<String, String>,
}

/// `leaf` and `coupled` options (§4.2).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeafNode {
    #[serde(default)]
    pub leaf: Option<OperatorRefs>,
    #[serde(default)]
    pub coupled: Option<OperatorRefs>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub alg: Option<String>,
    #[serde(default)]
    pub theta: Option<f64>,
    #[serde(default)]
    pub implicit_solve: Option<String>,
    #[serde(default)]
    pub dt: Option<Value>,
    #[serde(default)]
    pub control: Option<Control>,
    #[serde(default)]
    pub jacobian: Option<String>,
    #[serde(default)]
    pub linsolve: Option<Value>,
    #[serde(default)]
    pub imex: Option<Value>,
    #[serde(default)]
    pub domain: Option<Domain>,
    #[serde(default)]
    pub frozen: Option<Value>,
    /// Observeds held at the start of each of its steps (spec/run-config.md
    /// §4.2, D189); the plan keeps it for a grouped subcycle's controller
    /// order (D210).
    #[serde(default)]
    pub freeze: Option<Vec<String>>,
    #[serde(default)]
    pub partition: Option<Value>,
    #[serde(default)]
    pub bind_dt: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub uses_increment: Option<Vec<IncrementBinding>>,
    /// A DAE's consistent-initialization method (spec/run-config.md §4.3).
    #[serde(default)]
    pub initialize: Option<Value>,
}

/// One operator name or a list.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OperatorRefs {
    One(String),
    Many(Vec<String>),
}

impl OperatorRefs {
    pub fn names(&self) -> Vec<String> {
        match self {
            OperatorRefs::One(s) => vec![s.clone()],
            OperatorRefs::Many(v) => v.clone(),
        }
    }
}

/// `control` (§4.2).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Control {
    #[serde(default)]
    pub reltol: Option<f64>,
    #[serde(default)]
    pub abstol: Option<Value>,
    /// Written by the planner (spec/plan.md §7.1): each state whose
    /// `abstol` is a named model value to the 1-based dimensions of its
    /// shape that hold the value's index sets.
    #[serde(default)]
    pub abstol_dims: Option<std::collections::BTreeMap<String, Vec<usize>>>,
    #[serde(default)]
    pub dt0: Option<Value>,
    #[serde(default)]
    pub dtmin: Option<Value>,
    #[serde(default)]
    pub dtmax: Option<Value>,
    #[serde(default)]
    pub controller: Option<String>,
    #[serde(default)]
    pub dt_scope: Option<String>,
    #[serde(default)]
    pub maxiters: Option<u64>,
    /// The run config's opt-in to keep the run's pure outputs in the
    /// leaf's error norm (D213); the planner reads it, a runtime does not.
    #[serde(default)]
    pub error_outputs: Option<bool>,
    /// Written by the planner (spec/plan.md §7.1, D213): the leaf's states
    /// left out of its error norm, the run's pure outputs.
    #[serde(default)]
    pub uncontrolled: Option<Vec<String>>,
}

/// `domain` (§4.2, spec/methods.md §11).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Domain {
    #[serde(default)]
    pub nonnegative: Option<Value>,
    #[serde(default)]
    pub on_violation: Option<String>,
    #[serde(default)]
    pub check_stages: Option<bool>,
}

/// A subcycle's `group` index sets and the planner's `group_dims` (D196).
pub type SubcycleGroup = (Vec<String>, BTreeMap<String, Vec<usize>>);

/// A schedule node (§4).
#[derive(Debug, Clone)]
pub enum Node {
    Leaf(Box<LeafNode>),
    Sequence {
        id: Option<String>,
        children: Vec<Node>,
    },
    Strang {
        id: Option<String>,
        children: Vec<Node>,
    },
    Subcycle {
        id: Option<String>,
        child: Box<Node>,
        n: Option<usize>,
        limits: Option<Value>,
        /// Its own resolution under limits, a duration or "none" (D142).
        resolution: Option<Value>,
        /// Under limits, the id of a child of its sequence after whose
        /// leading solves the limits are evaluated (D182).
        after: Option<String>,
        /// Its `group` index sets and the planner's `group_dims` (D196).
        group: Option<SubcycleGroup>,
        /// Its `tolerance` (D196), as resolved.
        tolerance: Option<Value>,
    },
    /// `every` (spec/run-config.md §4.9), `hold` none.
    Every {
        id: Option<String>,
        child: Box<Node>,
        period: Value,
        phase: Option<Value>,
    },
    Map {
        id: Option<String>,
        op: String,
        /// Model parameter ← step kind (spec/run-config.md §4.4, D132).
        bind_dt: Option<BTreeMap<String, String>>,
        uses_increment: Option<Vec<IncrementBinding>>,
    },
    /// A `solve` node (spec/run-config.md §4.10), as written.
    Solve {
        id: Option<String>,
        spec: Value,
        uses_increment: Option<Vec<IncrementBinding>>,
    },
    /// A `split_explicit` node (spec/run-config.md §4.11, D175).
    SplitExplicit(Box<SplitExplicitNode>),
}

/// A `split_explicit` node (spec/run-config.md §4.11, D175): WRF's RK3 on
/// `slow`, with `fast` advanced by forward–backward substeps inside each
/// stage.
#[derive(Debug, Clone)]
pub struct SplitExplicitNode {
    pub id: Option<String>,
    pub slow: Vec<String>,
    /// The fast operators, in the order each substep advances them.
    pub fast: Vec<String>,
    /// The substeps of the full step, `ns`: the stages take 1, `ns/2`, `ns`.
    pub substeps: usize,
    /// Whether a fast operator coupled to its own states takes a
    /// θ-step (`implicit`) or a forward step (`explicit`).
    pub vertical_implicit: bool,
    /// The off-centring: θ = (1 + epssm)/2.
    pub epssm: f64,
    /// Whether the θ-steps are linearized (`implicit_solve: "linearized"`,
    /// D199) rather than converged.
    pub linearized: bool,
    /// Whether a linearized θ-step's Jacobian is formed and factored once
    /// per stage (`jacobian: "stage"`, D199) rather than at every substep.
    pub stage_jacobian: bool,
    pub frozen: Option<Value>,
    /// The observeds `hold` names (D176).
    pub hold: Vec<String>,
    /// The observeds `lag` names (D177).
    pub lag: Vec<String>,
    /// The observeds `carry` names (D177).
    pub carry: Vec<String>,
    /// The scalar operators (D178): evaluated once per stage, after the
    /// substeps, at the stage's predictor.
    pub scalar: Vec<String>,
    /// The observeds `average` names (D178). The runtime checks that they
    /// are exactly the scalar operators' averaged inputs.
    pub average: Vec<String>,
    /// The scalar operators evaluated in place of `scalar` on the step's
    /// last stage (D181).
    pub scalar_last: Vec<String>,
    /// The observeds `step_start` names (D181).
    pub step_start: Vec<String>,
    /// The operators whose increment is added once, after the last
    /// stage's substeps, from the last stage's predictor (D183).
    pub finish_last: Vec<String>,
    /// The map operators applied to each stage's result, in order, after
    /// its scalar update and finishing operators (D184).
    pub stage_map: Vec<String>,
    /// The operators evaluated once at the step's start state and added to
    /// the first stage's slow tendency only (D186).
    pub frozen_first: Vec<String>,
    /// The operators applied by backward Euler inside a fast operator's
    /// substep, after its step (D185).
    pub implicit_after: Vec<ImplicitAfter>,
    /// Default scalar bindings, overridden by each operator's own bindings.
    pub bind_dt: Option<BTreeMap<String, String>>,
    /// The individual bindings from the planned scalar operators.
    pub scalar_bind_dt: BTreeMap<String, BTreeMap<String, String>>,
    /// The individual bindings from the planned finishing operators.
    pub finish_bind_dt: BTreeMap<String, BTreeMap<String, String>>,
    /// The individual bindings from the planned stage maps (D184).
    pub stage_map_bind_dt: BTreeMap<String, BTreeMap<String, String>>,
    /// The individual bindings from the planned implicit_after operators.
    pub implicit_after_bind_dt: BTreeMap<String, BTreeMap<String, String>>,
}

/// One `implicit_after` entry of a `split_explicit` node (D185): the
/// operator `op` takes one backward-Euler step of the substep over the
/// states it writes, right after the fast operator `after` has taken its
/// step, and then the `reform` states of `after` are formed again from
/// `after`'s step at the state that left (WRF's `damp_opt = 3`: the
/// implicit Rayleigh damping of W'' after the vertically implicit solve,
/// and φ'' back-substituted from the damped W'').
#[derive(Debug, Clone, PartialEq, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct ImplicitAfter {
    pub op: String,
    pub after: String,
    #[serde(default)]
    pub reform: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitCfg {
    #[serde(default)]
    id: Option<String>,
    split_explicit: SplitBody,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitBody {
    slow: OperatorRefs,
    fast: OperatorRefs,
    alg: String,
    substeps: usize,
    #[serde(default)]
    fast_alg: Option<FastAlg>,
    #[serde(default)]
    frozen: Option<Value>,
    /// The observeds the fast operators hold at each stage's predictor
    /// (D176). The planner turns them into the operators' held inputs; the
    /// runtime reads those from the plan.
    #[serde(default)]
    hold: Vec<String>,
    /// The `hold` entries the fast operators read in the first stage only
    /// (D197): zero in the later stages.
    #[serde(default)]
    hold_first: Vec<String>,
    /// The observeds the fast operators take a substep late (D177). The
    /// planner turns them into the operators' lagged inputs; the runtime
    /// reads those from the plan.
    #[serde(default)]
    lag: Vec<String>,
    /// The observeds the fast operators take from the end of the step's
    /// previous substep (D177).
    #[serde(default)]
    carry: Vec<String>,
    /// The operators evaluated once per stage after the substeps, at the
    /// stage's predictor, with the `average` observeds at their substep
    /// mean (D178).
    #[serde(default)]
    scalar: Option<OperatorRefs>,
    /// The observeds the scalar operators take at their mean over the
    /// stage's substeps (D178). The planner turns them into the operators'
    /// averaged inputs; the runtime reads those from the plan and checks
    /// that they are these.
    #[serde(default)]
    average: Vec<String>,
    /// The operators evaluated in place of the scalar ones on the step's
    /// last stage (D181).
    #[serde(default)]
    scalar_last: Option<OperatorRefs>,
    /// The observeds the scalar operators take at the step's start state
    /// (D181). The planner turns them into the operators' held inputs.
    #[serde(default)]
    step_start: Vec<String>,
    /// The operators evaluated once at the last stage's predictor, their
    /// increment over the stage added after its substeps (D183).
    #[serde(default)]
    finish_last: Option<OperatorRefs>,
    /// The map operators applied to each stage's result (D184).
    #[serde(default)]
    stage_map: Option<OperatorRefs>,
    /// The operators frozen at the step's start state and added to the
    /// first stage only (D186).
    #[serde(default)]
    frozen_first: Option<OperatorRefs>,
    /// The operators applied by backward Euler inside a fast operator's
    /// substep, after its step (D185).
    #[serde(default)]
    implicit_after: Vec<ImplicitAfter>,
    /// Default scalar bindings.
    #[serde(default)]
    bind_dt: Option<BTreeMap<String, String>>,
    /// The individual bindings from the planned scalar operators.
    #[serde(default)]
    scalar_bind_dt: BTreeMap<String, BTreeMap<String, String>>,
    /// The individual bindings from the planned finishing operators.
    #[serde(default)]
    finish_bind_dt: BTreeMap<String, BTreeMap<String, String>>,
    /// The individual bindings from the planned stage maps (D184).
    #[serde(default)]
    stage_map_bind_dt: BTreeMap<String, BTreeMap<String, String>>,
    /// The individual bindings from the planned implicit_after operators.
    #[serde(default)]
    implicit_after_bind_dt: BTreeMap<String, BTreeMap<String, String>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FastAlg {
    forward_backward: ForwardBackward,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ForwardBackward {
    #[serde(default)]
    vertical: Option<String>,
    #[serde(default)]
    epssm: Option<f64>,
    #[serde(default)]
    implicit_solve: Option<String>,
    #[serde(default)]
    jacobian: Option<String>,
}

/// WRF's default off-centring of the vertically implicit acoustic step
/// (`epssm`, Registry.EM_COMMON).
pub const DEFAULT_EPSSM: f64 = 0.1;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeqNode {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    sequence: Option<Vec<Value>>,
    #[serde(default)]
    strang: Option<Vec<Value>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SubNode {
    #[serde(default)]
    id: Option<String>,
    subcycle: Value,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    limits: Option<Value>,
    #[serde(default)]
    resolution: Option<Value>,
    #[serde(default)]
    after: Option<String>,
    #[serde(default)]
    group: Option<Vec<String>>,
    #[serde(default)]
    group_dims: Option<BTreeMap<String, Vec<usize>>>,
    #[serde(default)]
    tolerance: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EveryCfg {
    #[serde(default)]
    id: Option<String>,
    every: Value,
    period: Value,
    #[serde(default)]
    phase: Option<Value>,
    #[serde(default)]
    hold: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MapNode {
    #[serde(default)]
    id: Option<String>,
    map: String,
    /// Written by the planner from the map operator's `bind_dt` (D132).
    #[serde(default)]
    bind_dt: Option<BTreeMap<String, String>>,
    #[serde(default)]
    uses_increment: Option<Vec<IncrementBinding>>,
}

pub(crate) struct ParsedSchedule {
    pub root: Node,
    /// Nonempty `hold_first` lists by structural path, before id validation.
    pub hold_first: BTreeMap<String, Vec<String>>,
}

impl Node {
    /// Parses a node; exactly one combinator key identifies its kind.
    /// Use [`crate::schedule::Schedule::from_value`] for `hold_first`.
    pub fn from_value(v: &Value) -> Result<Node, Error> {
        let parsed = Self::parse_schedule(v)?;
        if !parsed.hold_first.is_empty() {
            return Err(Error::Config(
                "hold_first requires Schedule::from_value or RunSpec::with_problem".into(),
            ));
        }
        Ok(parsed.root)
    }

    pub(crate) fn parse_schedule(v: &Value) -> Result<ParsedSchedule, Error> {
        let mut hold_first = BTreeMap::new();
        let root = Self::parse_at(v, "root", &mut hold_first)?;
        Ok(ParsedSchedule { root, hold_first })
    }

    fn parse_at(
        v: &Value,
        path: &str,
        hold_first: &mut BTreeMap<String, Vec<String>>,
    ) -> Result<Node, Error> {
        let obj = v
            .as_object()
            .ok_or_else(|| Error::Config(format!("schedule node is not an object: {v}")))?;
        let kinds = [
            "leaf",
            "coupled",
            "sequence",
            "strang",
            "subcycle",
            "every",
            "split_explicit",
            "map",
            "solve",
        ];
        let present: Vec<&str> = kinds
            .iter()
            .copied()
            .filter(|k| obj.contains_key(*k))
            .collect();
        if present.len() != 1 {
            return Err(Error::Config(format!(
                "a schedule node needs exactly one combinator key, found {present:?}"
            )));
        }
        let de = |e: serde_json::Error| Error::Config(format!("{}: {e}", present[0]));
        if obj.contains_key("uses_increment")
            && !matches!(present[0], "leaf" | "coupled" | "map" | "solve")
        {
            return Err(Error::Config(
                "uses_increment needs a leaf, coupled, map or solve node".into(),
            ));
        }
        match present[0] {
            "leaf" => {
                let l: LeafNode = serde_json::from_value(v.clone()).map_err(de)?;
                Ok(Node::Leaf(Box::new(l)))
            }
            "coupled" => {
                let l: LeafNode = serde_json::from_value(v.clone()).map_err(de)?;
                Ok(Node::Leaf(Box::new(l)))
            }
            "solve" => Ok(Node::Solve {
                id: obj.get("id").and_then(Value::as_str).map(str::to_string),
                spec: v.clone(),
                uses_increment: obj
                    .get("uses_increment")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()
                    .map_err(de)?,
            }),
            "sequence" | "strang" => {
                let s: SeqNode = serde_json::from_value(v.clone()).map_err(de)?;
                let is_seq = s.sequence.is_some();
                let kids = s.sequence.or(s.strang).unwrap_or_default();
                let children = kids
                    .iter()
                    .enumerate()
                    .map(|(i, child)| Self::parse_at(child, &format!("{path}.{i}"), hold_first))
                    .collect::<Result<Vec<_>, _>>()?;
                if is_seq {
                    Ok(Node::Sequence { id: s.id, children })
                } else {
                    if children.len() < 2 {
                        return Err(Error::Config("strang needs at least two children".into()));
                    }
                    Ok(Node::Strang { id: s.id, children })
                }
            }
            "subcycle" => {
                let s: SubNode = serde_json::from_value(v.clone()).map_err(de)?;
                // D196: tolerance sizes the substeps with or without limits.
                let adaptive = s.limits.is_some() || s.tolerance.is_some();
                if s.n.is_some() == adaptive {
                    return Err(Error::Config(
                        "subcycle needs exactly one of n and limits or tolerance".into(),
                    ));
                }
                if s.group.is_some() != s.group_dims.is_some() {
                    return Err(Error::Config(
                        "subcycle group needs the planner's group_dims (spec/plan.md §7.1, D196)"
                            .into(),
                    ));
                }
                if s.after.is_some() && s.limits.is_none() {
                    return Err(Error::Config(
                        "subcycle after needs limits (spec/run-config.md §4.8, D182)".into(),
                    ));
                }
                Ok(Node::Subcycle {
                    id: s.id,
                    child: Box::new(Self::parse_at(
                        &s.subcycle,
                        &format!("{path}.subcycle"),
                        hold_first,
                    )?),
                    n: s.n,
                    limits: s.limits,
                    resolution: s.resolution,
                    after: s.after,
                    group: s.group.zip(s.group_dims),
                    tolerance: s.tolerance,
                })
            }
            "map" => {
                let m: MapNode = serde_json::from_value(v.clone()).map_err(de)?;
                Ok(Node::Map {
                    id: m.id,
                    op: m.map,
                    bind_dt: m.bind_dt,
                    uses_increment: m.uses_increment,
                })
            }
            "every" => {
                let e: EveryCfg = serde_json::from_value(v.clone()).map_err(de)?;
                if e.hold.as_deref().unwrap_or("none") != "none" {
                    return Err(Error::Unimplemented(
                        "every: hold \"tendency\" is not implemented".into(),
                    ));
                }
                Ok(Node::Every {
                    id: e.id,
                    child: Box::new(Self::parse_at(
                        &e.every,
                        &format!("{path}.every"),
                        hold_first,
                    )?),
                    period: e.period,
                    phase: e.phase,
                })
            }
            "split_explicit" => {
                let c: SplitCfg = serde_json::from_value(v.clone()).map_err(de)?;
                let b = c.split_explicit;
                if b.alg != "WRF_RK3" {
                    return Err(Error::Config(format!(
                        "split_explicit: alg {:?} (WRF_RK3 only)",
                        b.alg
                    )));
                }
                let fb = b.fast_alg.map(|f| f.forward_backward).unwrap_or_default();
                let vertical_implicit = match fb.vertical.as_deref() {
                    None | Some("implicit") => true,
                    Some("explicit") => false,
                    Some(o) => {
                        return Err(Error::Config(format!(
                            "split_explicit: vertical {o:?} (implicit or explicit)"
                        )))
                    }
                };
                let linearized = match fb.implicit_solve.as_deref() {
                    None | Some("converged") => false,
                    Some("linearized") => true,
                    Some(o) => {
                        return Err(Error::Config(format!(
                            "split_explicit: implicit_solve {o:?} (converged or linearized)"
                        )))
                    }
                };
                if linearized && !vertical_implicit {
                    return Err(Error::Config(
                        "split_explicit: implicit_solve applies to vertical \"implicit\" only"
                            .into(),
                    ));
                }
                let stage_jacobian = match fb.jacobian.as_deref() {
                    None | Some("substep") => false,
                    Some("stage") => true,
                    Some(o) => {
                        return Err(Error::Config(format!(
                            "split_explicit: jacobian {o:?} (substep or stage)"
                        )))
                    }
                };
                if stage_jacobian && !linearized {
                    return Err(Error::Config(
                        "split_explicit: jacobian \"stage\" needs implicit_solve \"linearized\""
                            .into(),
                    ));
                }
                let epssm = fb.epssm.unwrap_or(DEFAULT_EPSSM);
                if !(0.0..=1.0).contains(&epssm) {
                    return Err(Error::Config(format!(
                        "split_explicit: epssm = {epssm} is outside [0, 1]"
                    )));
                }
                if !b.hold_first.is_empty() {
                    let id = c.id.as_deref().unwrap_or(path);
                    if let Some(o) = b.hold_first.iter().find(|o| !b.hold.contains(o)) {
                        return Err(Error::Config(format!(
                            "split_explicit {id}: hold_first names {o:?}, which hold does not name"
                        )));
                    }
                    hold_first.insert(path.to_string(), b.hold_first);
                }
                Ok(Node::SplitExplicit(Box::new(SplitExplicitNode {
                    id: c.id,
                    slow: b.slow.names(),
                    fast: b.fast.names(),
                    substeps: b.substeps,
                    vertical_implicit,
                    epssm,
                    linearized,
                    stage_jacobian,
                    frozen: b.frozen,
                    hold: b.hold,
                    lag: b.lag,
                    carry: b.carry,
                    scalar: b.scalar.map(|s| s.names()).unwrap_or_default(),
                    average: b.average,
                    scalar_last: b.scalar_last.map(|s| s.names()).unwrap_or_default(),
                    step_start: b.step_start,
                    finish_last: b.finish_last.map(|s| s.names()).unwrap_or_default(),
                    stage_map: b.stage_map.map(|s| s.names()).unwrap_or_default(),
                    frozen_first: b.frozen_first.map(|s| s.names()).unwrap_or_default(),
                    implicit_after: b.implicit_after,
                    bind_dt: b.bind_dt,
                    scalar_bind_dt: b.scalar_bind_dt,
                    finish_bind_dt: b.finish_bind_dt,
                    stage_map_bind_dt: b.stage_map_bind_dt,
                    implicit_after_bind_dt: b.implicit_after_bind_dt,
                })))
            }
            other => Err(Error::Unimplemented(format!(
                "schedule node {other:?} is not implemented"
            ))),
        }
    }
}

impl Node {
    pub(crate) fn uses_increment(&self) -> Option<&[IncrementBinding]> {
        match self {
            Node::Leaf(leaf) => leaf.uses_increment.as_deref(),
            Node::Map { uses_increment, .. } | Node::Solve { uses_increment, .. } => {
                uses_increment.as_deref()
            }
            _ => None,
        }
    }

    pub(crate) fn increment_parameters(&self, out: &mut std::collections::BTreeSet<String>) {
        if let Some(bindings) = self.uses_increment() {
            out.extend(bindings.iter().flat_map(|b| b.states.keys().cloned()));
        }
        match self {
            Self::Sequence { children, .. } | Self::Strang { children, .. } => {
                for child in children {
                    child.increment_parameters(out);
                }
            }
            Self::Every { child, .. } | Self::Subcycle { child, .. } => {
                child.increment_parameters(out)
            }
            _ => {}
        }
    }
}

/// An array parameter's elements in the runtime parameter vector.
pub(crate) fn increment_element(name: &str, i: usize) -> String {
    format!("{name}[{}]", i + 1)
}

/// The contiguous runtime slots of an increment-bound array.
pub(crate) fn increment_range(
    names: &[String],
    name: &str,
    len: usize,
) -> Option<std::ops::Range<usize>> {
    let first = increment_element(name, 0);
    let start = names.iter().position(|n| n == &first)?;
    increment_range_at(names, name, len, start)
}

pub(crate) fn increment_range_at(
    names: &[String],
    name: &str,
    len: usize,
    start: usize,
) -> Option<std::ops::Range<usize>> {
    let end = start + len;
    let last = increment_element(name, len.checked_sub(1)?);
    let next = increment_element(name, len);
    (names.get(end - 1) == Some(&last) && names.get(end) != Some(&next)).then_some(start..end)
}

/// Parses a duration (§2.2): positive seconds, or `"<number> <unit>"`.
/// Parameter names are refused (the toy problems have none in seconds).
pub fn parse_duration(v: &Value) -> Result<f64, Error> {
    let bad = || Error::Config(format!("invalid duration {v}"));
    let x = if let Some(x) = v.as_f64() {
        x
    } else if let Some(s) = v.as_str() {
        let s = s.trim();
        let split = s
            .find(|c: char| c.is_ascii_alphabetic() && c != 'e' && c != 'E')
            .ok_or_else(bad)?;
        let (num, unit) = s.split_at(split);
        let factor = match unit {
            "s" => 1.0,
            "min" => 60.0,
            "h" => 3600.0,
            "day" => 86400.0,
            _ => {
                return Err(Error::Config(format!(
                    "duration {s:?}: parameter-valued durations are not supported for toy problems"
                )))
            }
        };
        num.trim().parse::<f64>().map_err(|_| bad())? * factor
    } else {
        return Err(bad());
    };
    if x > 0.0 && x.is_finite() {
        Ok(x)
    } else {
        Err(bad())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn durations() {
        assert_eq!(parse_duration(&json!(2.5)).unwrap(), 2.5);
        assert_eq!(parse_duration(&json!("2 h")).unwrap(), 7200.0);
        assert_eq!(parse_duration(&json!("1.5min")).unwrap(), 90.0);
        assert_eq!(parse_duration(&json!("1e2 s")).unwrap(), 100.0);
        assert!(parse_duration(&json!("0 s")).is_err());
        assert!(parse_duration(&json!(-1)).is_err());
    }

    #[test]
    fn unknown_keys_are_refused() {
        let v = json!({"leaf": "decay", "alg": "Tsit5", "bogus": 1});
        assert!(Node::from_value(&v).is_err());
        let v = json!({"sequence": [{"leaf": "a", "alg": "Heun", "dt": 1}, {"map": "m"}]});
        assert!(matches!(
            Node::from_value(&v).unwrap(),
            Node::Sequence { .. }
        ));
        let v = json!({"leaf": "a", "map": "m"});
        assert!(Node::from_value(&v).is_err());
    }
}
