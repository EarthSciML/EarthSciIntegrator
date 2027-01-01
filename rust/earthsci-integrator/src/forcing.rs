//! The runtime's data layer (spec/operator-interface.md §8.4, D87).
//!
//! A plan's operators read data-fed parameters (spec/plan.md §4.1) through
//! forcing sets. The runtime writes no data layer of its own: it loads the
//! plan's model with EarthSciAST, builds one provider per data-fed parameter
//! some operator reads with EarthSciAST's `providers_from_document` (on
//! EarthSciIO), samples them with EarthSciAST's refresh executor and turns
//! each sample into a slot's buffer with `forcing_from_sample` (§8.4.2).
//!
//! The forcing epochs (§8.4.3) start at `t0` and at every refresh time of a
//! discrete provider inside `(t0, t_f]`. Every epoch is sampled when the
//! plan is loaded, in order on the calling thread, which is before the first
//! call whose `t` reaches it; EarthSciIO's prefetch may replace this without
//! changing a result. A call takes the set of the epoch its step starts in
//! (§8.4.1), which the leaf names for every call it makes, forward, in
//! replay and in the adjoint alike ([`StepSpan`]); the stage at the right
//! end of a step that ends on a boundary reads the new epoch for a
//! two-record parameter and the old one for a one-record parameter, and a
//! step that ends on a boundary does not lend its last stage to the next
//! (the leaf's `no_reuse`).

use crate::Error;
#[cfg(feature = "esio")]
use earthsci_ast::esio_provider::{providers_from_document_with, DocumentProviderOptions};
use earthsci_ast::provider::{DataProvider, ForcingBuffer, RefreshExecutor};
use earthsci_ast::{forcing_from_sample, ForcingSet, ForcingSlot};
use earthsci_integrator_planner::numeric::{DocumentThreads, Forcing, Program};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

/// The step a call belongs to (§8.4.1): it starts at `start` and is `h`
/// long. The leaf that takes the step says which it is
/// ([`crate::leaf::Bound::set_step`]), in its forward step, in replay, in
/// the adjoint of the step and in the initial step-size estimate, and the
/// forcing a call takes is chosen from it ([`ForcingTimeline::select`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepSpan {
    pub start: f64,
    pub h: f64,
}

thread_local! {
    /// The step of the leaf call the calling thread is making, for the
    /// duration of that call only ([`StepScope`]); `None` outside one.
    static STEP: Cell<Option<StepSpan>> = const { Cell::new(None) };
    static HOLDS: RefCell<Option<StepHolds>> = const { RefCell::new(None) };
    /// The held inputs an enclosing `split_explicit` node evaluated at the
    /// current RK stage's predictor (D176), for the duration of the stage's
    /// substeps only ([`StageHoldScope`]); `None` outside one.
    static STAGE_HOLDS: RefCell<Option<StepHolds>> = const { RefCell::new(None) };
    /// The carried inputs an enclosing `split_explicit` node's step has
    /// kept from its last substep (D177), for the duration of the step
    /// ([`CarryScope`]); `None` outside one.
    static CARRIED: RefCell<Option<StepHolds>> = const { RefCell::new(None) };
    /// The sums of the averaged inputs an enclosing `split_explicit` node's
    /// stage has accumulated over its substeps so far (D178), for the
    /// duration of the stage ([`AverageScope`]); `None` outside one.
    static AVERAGED: RefCell<Option<StepHolds>> = const { RefCell::new(None) };
    /// The step-start inputs an enclosing `split_explicit` node's scalar
    /// operators took at the step's start state (D181), for the duration of
    /// the step ([`StartScope`]); `None` outside one.
    static STARTED: RefCell<Option<StepHolds>> = const { RefCell::new(None) };
    /// The trial-held inputs of the step-doubling trial the calling thread
    /// is running (D209), for the duration of the trial only
    /// ([`TrialHoldScope`]); `None` outside one.
    static TRIAL: RefCell<Option<TrialHolds>> = const { RefCell::new(None) };
}

/// One step-doubling trial's held inputs (spec/methods.md §18.3, D209): the
/// observeds the subcycle's `tolerance.hold` names and, per held operator,
/// the values it first took in the trial.
pub(crate) struct TrialHolds {
    masks: Arc<HoldMasks>,
    /// The located regimes' values at the trial's start (D212), in
    /// `tolerance.locate` order (empty without any): held in place of a
    /// leaf's own first sample.
    preset: Arc<Preset>,
    values: HashMap<usize, HeldValues>,
}

/// Which of each held operator's held inputs a subcycle's `tolerance.hold`
/// names, by the operator's held-state id: worked out at its first trial
/// and kept for the subcycle's life, so a trial compares no names.
pub(crate) struct HoldMasks {
    names: Arc<[String]>,
    /// The located regimes (`tolerance.locate`, D212), when there are some.
    located: Option<Arc<[String]>>,
    by_id: std::sync::RwLock<HashMap<usize, HoldMask>>,
}

impl std::fmt::Debug for HoldMasks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HoldMasks")
            .field("names", &self.names)
            .finish_non_exhaustive()
    }
}

/// Per held input whether the hold names it and which located regime it
/// is, and whether the hold names any or all of them.
#[derive(Clone)]
struct HoldMask {
    held: Arc<[bool]>,
    located: Arc<[Option<usize>]>,
    any: bool,
    all: bool,
}

impl HoldMasks {
    pub(crate) fn new(names: Arc<[String]>, located: Option<Arc<[String]>>) -> HoldMasks {
        HoldMasks {
            names,
            located,
            by_id: std::sync::RwLock::new(HashMap::new()),
        }
    }

    fn of(&self, id: usize, inputs: &[String]) -> HoldMask {
        if let Some(m) = self.by_id.read().expect("hold masks").get(&id) {
            return m.clone();
        }
        let held: Arc<[bool]> = inputs.iter().map(|n| self.names.contains(n)).collect();
        let located: Arc<[Option<usize>]> = inputs
            .iter()
            .map(|n| self.located.as_ref()?.iter().position(|l| l == n))
            .collect();
        let m = HoldMask {
            any: held.contains(&true),
            all: held.iter().all(|&h| h),
            held,
            located,
        };
        self.by_id
            .write()
            .expect("hold masks")
            .insert(id, m.clone());
        m
    }
}

/// Marks the calling thread as running one step-doubling trial of a
/// subcycle with `tolerance.hold` (spec/methods.md §18.3, D209) until it is
/// dropped: the first time a held operator takes its held inputs in the
/// trial, those the hold names are kept, and every later time in the trial
/// (the steps of the half substeps) takes the kept ones instead.
pub(crate) struct TrialHoldScope {
    prev: Option<TrialHolds>,
}

/// Whether the thread is where an operator's held inputs may be other than
/// their document's values at the step's start: in a step-doubling trial or a
/// `split_explicit` stage.
pub(crate) fn holds_pinned() -> bool {
    TRIAL.with(|c| c.borrow().is_some()) || StageHoldScope::current().is_some()
}

impl TrialHoldScope {
    /// Enters the scope holding the names of `masks`, the entries of
    /// `preset` (spec/methods.md §18.6, D212) held at the values given there
    /// instead of their first samples.
    pub(crate) fn enter_with(masks: Arc<HoldMasks>, preset: Arc<Preset>) -> TrialHoldScope {
        TrialHoldScope {
            prev: TRIAL.with(|c| {
                c.replace(Some(TrialHolds {
                    masks,
                    preset,
                    values: HashMap::new(),
                }))
            }),
        }
    }

    /// The held inputs `names` of the held operator `id`, `sample` evaluating
    /// them at the current state: outside a trial, or when the hold names
    /// none of them, `sample()`. Inside one, the held entries take the values
    /// of the operator's first evaluation in the trial; `sample` is not
    /// called when every entry is held and kept.
    pub(crate) fn take(
        id: usize,
        names: &[String],
        sample: impl FnOnce() -> Result<HeldSampled, String>,
    ) -> Result<HeldValues, String> {
        let pinned = TRIAL.with(|c| {
            c.borrow()
                .as_ref()
                .map(|tr| (tr.masks.of(id, names), tr.values.get(&id).cloned()))
        });
        let Some((mask, kept)) = pinned.filter(|(mask, _)| mask.any) else {
            return sample().map(HeldSampled::into);
        };
        match kept {
            Some(kept) if mask.all => Ok(kept),
            Some(kept) => {
                let mut v = sample()?;
                for (i, (k, &m)) in kept.iter().zip(mask.held.iter()).enumerate() {
                    if m {
                        v.pin(i, k);
                    }
                }
                Ok(v.into())
            }
            None => {
                let mut v = sample()?;
                // D212: the located regimes take the subcycle's values.
                let preset = TRIAL.with(|c| c.borrow().as_ref().map(|tr| tr.preset.clone()));
                if let Some(preset) = preset.filter(|p| !p.values.is_empty()) {
                    for (i, (n, at)) in names.iter().zip(mask.located.iter()).enumerate() {
                        let Some(k) = *at else { continue };
                        let (size, len) = (preset.size(k), v.buf.vals[i].len());
                        if size != len {
                            return Err(format!(
                                "the located regime {n} has {size} values in the switching document and {len} as a held input"
                            ));
                        }
                        match &preset.held {
                            None => v.pin(i, &preset.values[k]),
                            Some(h) => {
                                for (&e, &x) in h.elements[k].iter().zip(&preset.values[k]) {
                                    v.buf.vals[i][e] = x;
                                }
                            }
                        }
                    }
                }
                let v = HeldValues::from(v);
                // D232: a round's first pass has no values yet.
                if crate::lanes::round_collecting() {
                    return Ok(v);
                }
                TRIAL.with(|c| {
                    if let Some(tr) = c.borrow_mut().as_mut() {
                        tr.values.insert(id, v.clone());
                    }
                });
                Ok(v)
            }
        }
    }
}

/// The located regimes' values at a trial's start (D212), in
/// `tolerance.locate` order: every element, or those `held` lists.
#[derive(Default)]
pub(crate) struct Preset {
    pub(crate) values: Vec<Vec<f64>>,
    pub(crate) held: Option<Arc<crate::algebraic::HeldElements>>,
}

impl Preset {
    /// The number of elements of the regime `k` over the whole domain.
    fn size(&self, k: usize) -> usize {
        self.held
            .as_ref()
            .map_or(self.values[k].len(), |h| h.sizes[k])
    }
}

/// A group's elements of each held input; `None` for an input held whole.
pub(crate) type GroupElements = Arc<Vec<Option<Vec<usize>>>>;

/// A held operator's sample before it is shared, with the elements it is
/// defined at: a group's, or every one.
pub(crate) struct HeldSampled {
    pub(crate) buf: HeldBuffer,
    pub(crate) at: Option<GroupElements>,
}

impl HeldSampled {
    /// Sets the input `i` to `from`, where the sample is defined.
    fn pin(&mut self, i: usize, from: &[f64]) {
        let to = &mut self.buf.vals[i];
        match self.at.as_ref().and_then(|at| at[i].as_ref()) {
            Some(es) => es.iter().for_each(|&e| to[e] = from[e]),
            None => {
                crate::profile::domain_copy("held inputs pinned", from.len());
                to.copy_from_slice(from);
            }
        }
    }
}

impl From<HeldSampled> for HeldValues {
    fn from(s: HeldSampled) -> Self {
        HeldValues(Rc::new(s.buf))
    }
}

/// Exchanges the calling thread's trial holds with `parked`, those of a lane
/// that is not running: a batch does so before and after a lane's code.
pub(crate) fn swap_trial_holds(parked: &mut Option<TrialHolds>) {
    TRIAL.with(|c| std::mem::swap(&mut *c.borrow_mut(), parked));
}

impl Drop for TrialHoldScope {
    fn drop(&mut self) {
        TRIAL.with(|c| c.replace(self.prev.take()));
    }
}

/// Marks the calling thread as running a `split_explicit` step whose scalar
/// operators take some inputs at the step's start state (D181), until it is
/// dropped: the operators keep those values here when the step starts and
/// read them in every stage.
pub(crate) struct StartScope {
    prev: Option<StepHolds>,
}

impl StartScope {
    pub(crate) fn enter() -> StartScope {
        StartScope {
            prev: STARTED.with(|c| c.replace(Some(StepHolds::default()))),
        }
    }

    /// The step's step-start values, if the thread is inside a step.
    pub(crate) fn current() -> Option<StepHolds> {
        STARTED.with(|c| c.borrow().clone())
    }
}

impl Drop for StartScope {
    fn drop(&mut self) {
        STARTED.with(|c| c.replace(self.prev.take()));
    }
}

/// Marks the calling thread as running the substeps of a `split_explicit`
/// stage whose scalar operators average some of their inputs (D178), until
/// it is dropped: the scalar operators add their averaged inputs' values at
/// the end of each substep here, and the node divides the sums by the
/// stage's substep count once the substeps are done.
pub(crate) struct AverageScope {
    prev: Option<StepHolds>,
}

impl AverageScope {
    pub(crate) fn enter() -> AverageScope {
        AverageScope {
            prev: AVERAGED.with(|c| c.replace(Some(StepHolds::default()))),
        }
    }

    /// The stage's sums so far, if the thread is inside a stage.
    pub(crate) fn current() -> Option<StepHolds> {
        AVERAGED.with(|c| c.borrow().clone())
    }
}

impl Drop for AverageScope {
    fn drop(&mut self) {
        AVERAGED.with(|c| c.replace(self.prev.take()));
    }
}

/// Marks the calling thread as running a `split_explicit` step (D177)
/// until it is dropped: the fast operators keep their carried inputs here
/// at the end of each substep, across the step's stages, and read them at
/// the start of the next.
pub(crate) struct CarryScope {
    prev: Option<StepHolds>,
}

impl CarryScope {
    pub(crate) fn enter() -> CarryScope {
        CarryScope {
            prev: CARRIED.with(|c| c.replace(Some(StepHolds::default()))),
        }
    }

    /// The step's carried values, if the thread is inside a step.
    pub(crate) fn current() -> Option<StepHolds> {
        CARRIED.with(|c| c.borrow().clone())
    }
}

impl Drop for CarryScope {
    fn drop(&mut self) {
        CARRIED.with(|c| c.replace(self.prev.take()));
    }
}

/// Marks the calling thread as running the substeps of a `split_explicit`
/// stage (spec/methods.md §17.3, D176) until it is dropped: every leaf
/// bound meanwhile reads its operators' held inputs from `holds`, which the
/// node evaluated once at the stage's predictor, and does not evaluate
/// them again at the start of its own steps.
pub(crate) struct StageHoldScope {
    prev: Option<StepHolds>,
}

impl StageHoldScope {
    pub(crate) fn enter(holds: StepHolds) -> StageHoldScope {
        StageHoldScope {
            prev: STAGE_HOLDS.with(|c| c.replace(Some(holds))),
        }
    }

    /// The current stage's held inputs, if the thread is inside a stage.
    pub(crate) fn current() -> Option<StepHolds> {
        STAGE_HOLDS.with(|c| c.borrow().clone())
    }
}

impl Drop for StageHoldScope {
    fn drop(&mut self) {
        STAGE_HOLDS.with(|c| c.replace(self.prev.take()));
    }
}

/// A held operator's sampled inputs, each over the whole domain.
///
/// Inside a group, a held sample is defined at every element that the leaf
/// holding it reads (spec/methods.md §18.5, D283). A group's sample is so
/// written into a buffer lent by its operator and given back when the
/// last holder drops it, and costs nothing the length of the domain.
#[derive(Clone)]
pub(crate) struct HeldValues(Rc<HeldBuffer>);

pub(crate) struct HeldBuffer {
    pub(crate) vals: Vec<Vec<f64>>,
    pool: Option<Arc<HeldPool>>,
}

/// The buffers a held operator lends its groups' samples: as many as were
/// ever held at once.
#[derive(Default)]
pub(crate) struct HeldPool(std::sync::Mutex<Vec<Vec<Vec<f64>>>>);

impl HeldPool {
    /// A buffer for inputs of the lengths `lens`, its values unspecified.
    pub(crate) fn take(self: &Arc<Self>, lens: impl Iterator<Item = usize>) -> HeldBuffer {
        let kept = self.0.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let mut vals = kept.unwrap_or_else(|| lens.map(|n| vec![0.0; n]).collect());
        if let Some(left) = crate::planned::unspecified() {
            vals.iter_mut().for_each(|v| v.fill(left));
        }
        HeldBuffer {
            vals,
            pool: Some(Arc::clone(self)),
        }
    }
}

impl Drop for HeldBuffer {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.take() {
            let vals = std::mem::take(&mut self.vals);
            pool.0.lock().unwrap_or_else(|e| e.into_inner()).push(vals);
        }
    }
}

impl HeldValues {
    /// The values to write to, copied first when another holder has them.
    pub(crate) fn unshared(&mut self) -> &mut [Vec<f64>] {
        if Rc::get_mut(&mut self.0).is_none() {
            *self = self.to_vec().into();
        }
        &mut Rc::get_mut(&mut self.0).expect("unshared").vals
    }
}

impl std::ops::Deref for HeldValues {
    type Target = [Vec<f64>];
    fn deref(&self) -> &[Vec<f64>] {
        &self.0.vals
    }
}

impl From<Vec<Vec<f64>>> for HeldValues {
    fn from(vals: Vec<Vec<f64>>) -> Self {
        HeldValues(Rc::new(HeldBuffer { vals, pool: None }))
    }
}

/// One bound leaf invocation's held inputs, keyed by its held operators;
/// and, inside a `split_explicit` stage, each lagged operator's lagged
/// values at the start of the last substep (D177).
#[derive(Clone, Default)]
pub(crate) struct StepHolds(Rc<RefCell<HeldBuffers>>);

#[derive(Default)]
struct HeldBuffers {
    values: HashMap<usize, HeldValues>,
    last: HashMap<usize, HeldValues>,
    /// Per held operator, the base forcing epoch and its set with sampled
    /// inputs. A native program's base set has a process-unique epoch.
    sets: HashMap<usize, (u64, ForcingSet)>,
}

impl StepHolds {
    pub(crate) fn get(&self, id: usize) -> Option<HeldValues> {
        self.0.borrow().values.get(&id).cloned()
    }

    /// The lagged values sampled at the start of the last substep (D177).
    pub(crate) fn last(&self, id: usize) -> Option<HeldValues> {
        self.0.borrow().last.get(&id).cloned()
    }

    pub(crate) fn set_last(&self, id: usize, values: HeldValues) {
        self.0.borrow_mut().last.insert(id, values);
    }

    /// The native forcing set carrying these held values over this base
    /// forcing epoch. A fresh sample invalidates the set even at equal time.
    pub(crate) fn forcing_set(
        &self,
        id: usize,
        epoch: u64,
        fill: impl FnOnce() -> Result<ForcingSet, String>,
    ) -> Result<ForcingSet, String> {
        let mut held = self.0.borrow_mut();
        if let Some((e, fs)) = held.sets.get(&id) {
            if *e == epoch {
                return Ok(fs.clone());
            }
        }
        let fs = fill()?;
        held.sets.insert(id, (epoch, fs.clone()));
        Ok(fs)
    }

    pub(crate) fn set(&self, id: usize, values: Option<HeldValues>) {
        let mut held = self.0.borrow_mut();
        held.sets.remove(&id);
        match values {
            Some(v) => {
                held.values.insert(id, v);
            }
            None => {
                held.values.remove(&id);
            }
        }
    }
}

/// Marks the calling thread as making a leaf's call inside the step `span`
/// until it is dropped. A leaf enters one around each call it passes to
/// its operators, on the thread that makes the call, so the operators,
/// which take only `t`, find the step it belongs to.
pub(crate) struct StepScope {
    prev: Option<StepSpan>,
    prev_holds: Option<StepHolds>,
}

impl StepScope {
    pub(crate) fn enter(span: Option<StepSpan>, holds: Option<&StepHolds>) -> StepScope {
        StepScope {
            prev: STEP.with(|c| c.replace(span)),
            prev_holds: HOLDS.with(|c| c.replace(holds.cloned())),
        }
    }

    pub(crate) fn holds() -> Option<StepHolds> {
        HOLDS.with(|c| c.borrow().clone())
    }
}

impl Drop for StepScope {
    fn drop(&mut self) {
        STEP.with(|c| c.set(self.prev));
        HOLDS.with(|c| c.replace(self.prev_holds.take()));
    }
}

/// The run-time options of the data layer (spec/operator-interface.md
/// §8.4.2 item 1): in neither the run config nor the plan, since none
/// changes what is computed. EarthSciIO's offline mode is its own
/// `EARTHSCI_OFFLINE` environment variable.
#[derive(Debug, Clone, Default)]
pub struct DataOptions {
    /// The plan's model (`inputs.model`), which the plan names relative to
    /// its run config's directory. Needed when the plan has `forcing`; its
    /// hash must be the plan's.
    pub model: Option<PathBuf>,
    /// EarthSciIO's cache directory; default its data directory.
    pub cache_dir: Option<PathBuf>,
    /// Source name to replacement URL template (EarthSciAST's
    /// `url_overrides`).
    pub url_overrides: HashMap<String, String>,
    /// The EarthSciAST compiler that builds each operator's right-hand side
    /// (spec/operator-interface.md §8.1); `None` is `native`. Under `xla`
    /// every document is still built and checked as a `native` problem, and
    /// its whole-domain program is then lowered to XLA
    /// (`earthsci_ast::rhs_program_compiled`). Like the rest of these
    /// options it is in neither the run config nor the plan: it changes how
    /// the right-hand sides are evaluated, not what they are (results agree
    /// with `native` to the XLA emitter's tolerance, not bit for bit).
    pub compiler: Option<earthsci_ast::Compiler>,
    /// EarthSciAST's optimization-pass switches (its `PassSwitches`;
    /// esm-libraries-spec §2.5.14), set on every Problem the runtime builds
    /// from the plan: each derived document, the documents built for an
    /// initial state, and so every program built from them (D249). The
    /// default runs every pass at EarthSciAST's default, which is what a
    /// plan's results are defined with. A backend pass changes no result; a
    /// document pass that may change the last bits makes the run a
    /// measuring run ([`crate::passes::PassSummary::measuring`]). Names are
    /// this binding's (`PassSwitches::parse` refuses another's); a load
    /// refuses a switched pass of a backend `compiler` does not use
    /// ([`crate::passes::check`]). Not the planner's passes, which the run
    /// config switches (spec/run-config.md §7.6).
    pub passes: earthsci_ast::PassSwitches,
    /// The sizes, in lanes, of the calls that serve the evaluations of a
    /// grouped subcycle's groups together. It changes no result.
    pub call_sizes: crate::lanes::CallSizes,
    /// The gridded fields a run of the plan differentiates (spec/adjoint.md
    /// §6.3, D279): array parameters, each a name or a pattern (`*` matches
    /// any characters) as `fields:` in `adjoint.wrt` writes it. The plan's
    /// own adjoint's `fields:` are added. Each is read from a run-time slot
    /// and held in the problem's parameter vector, one parameter `x[k]` per
    /// element in column-major order, so that `fields:` in a run's `wrt`
    /// finds it. A name that no document reads as an array parameter, or
    /// that is data-fed, is refused.
    pub fields: Vec<String>,
}

/// One data-fed parameter of the plan's `forcing` (spec/plan.md §3).
#[derive(Debug, Clone, PartialEq)]
pub struct PlanForcing {
    pub shape: Vec<String>,
    pub source: String,
    pub file_variable: String,
    pub cadence: String,
    pub records_per_sample: u64,
}

/// The plan's `forcing`, by flattened name; empty when it has none.
pub fn plan_forcing(plan: &serde_json::Value) -> Result<BTreeMap<String, PlanForcing>, String> {
    let mut out = BTreeMap::new();
    for (name, f) in plan["forcing"].as_object().into_iter().flatten() {
        let s = |k: &str| {
            f[k].as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("plan.json: forcing.{name} has no {k}"))
        };
        out.insert(
            name.clone(),
            PlanForcing {
                shape: f["shape"]
                    .as_array()
                    .ok_or_else(|| format!("plan.json: forcing.{name} has no shape"))?
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect(),
                source: s("source")?,
                file_variable: s("file_variable")?,
                cadence: s("cadence")?,
                records_per_sample: f["records_per_sample"].as_u64().unwrap_or(1),
            },
        );
    }
    Ok(out)
}

/// The forcing epochs of a run (§8.4.3) and each epoch's buffers.
#[derive(Debug, Clone)]
pub struct ForcingTimeline {
    /// `B_0 = t0`, then the refresh times inside `(t0, t_f]`, ascending.
    boundaries: Vec<f64>,
    /// Epoch `k`'s buffers, for every data-fed parameter some operator
    /// reads.
    epochs: Vec<Forcing>,
    /// For `k >= 1`, the buffers a stage at exactly `B_k` takes (§8.4.1):
    /// epoch `k`'s for a parameter with two records per sample, whose
    /// time blend is continuous there only with the new bracket, and epoch
    /// `k - 1`'s for one with one record, the limit from the left of its
    /// piecewise-constant values. Entry 0 is epoch 0's.
    at_boundary: Vec<Forcing>,
    /// The run's array parameters: the programs of the plan's documents,
    /// whose run-time slots take values set between runs (D218).
    inputs: Arc<ArrayInputsRegistry>,
    /// The plan's kept document (spec/plan.md §6.12, D250), once built.
    kept: Arc<std::sync::OnceLock<Arc<crate::planned::Kept>>>,
    /// The lifted values that follow the state of the plan's own components
    /// (spec/plan.md §7.8).
    following: Arc<std::sync::OnceLock<Arc<crate::planned::Following>>>,
    /// The thread budget of the whole-domain evaluations of the plan's
    /// documents, shared by their programs (spec/partitioning.md §4,
    /// D270); the run's executor thread count sets it
    /// ([`crate::schedule::RunSpec::set_threads`]).
    threads: DocumentThreads,
    /// The forcing gradient state (D286).
    pub(crate) adjoint: Arc<crate::forcing_adjoint::ForcingAdjointRegistry>,
    /// The sizes of the calls that serve the groups of a grouped subcycle
    /// together ([`DataOptions::call_sizes`]).
    call_sizes: crate::lanes::CallSizes,
    /// The plan's documents that a group evaluates over the whole domain
    /// because they have no evaluation at its cells.
    pub(crate) whole_in_groups: crate::passes::WholeInGroups,
}

/// The programs of a plan's documents, and the array parameters a solve
/// reads at load (a bound or scale), which therefore cannot be set.
#[derive(Debug, Default)]
struct ArrayInputsRegistry {
    programs: std::sync::Mutex<Vec<std::sync::Weak<Program>>>,
    fixed: std::sync::Mutex<BTreeMap<String, String>>,
    /// Fields whose values are supplied through ranges in `p`.
    fields: std::sync::OnceLock<BTreeSet<String>>,
    /// Each array parameter set so far: a version that changes when its
    /// values change, bit for bit, and the values (D250: the kept values
    /// are evaluated again only when what they read changes).
    versions: std::sync::Mutex<BTreeMap<String, ArrayVersion>>,
    /// For a plan loaded with named array slots (D265): the names the host
    /// can set, and every array parameter its documents declare.
    named: std::sync::OnceLock<(BTreeSet<String>, BTreeSet<String>)>,
    /// Raised each time a set changes some array parameter's values: the
    /// event after which a forcing set built before is built again (D260).
    epoch: std::sync::atomic::AtomicU64,
    /// The number of the plan's documents' array inputs, each the index of
    /// its forcing set in a thread's sets (D260).
    readers: std::sync::atomic::AtomicUsize,
}

/// One array parameter update, validated against every program that reads it.
pub(crate) struct ArrayParameterUpdate<'a> {
    name: &'a str,
    values: Arc<[f64]>,
    readers: Vec<Arc<Program>>,
}

/// An array parameter's version and the values it was set to.
pub(crate) type ArrayVersion = (u64, Arc<[f64]>);

/// The versions of a run's array parameters' values.
#[derive(Debug, Clone)]
pub(crate) struct ArrayVersions(Arc<ArrayInputsRegistry>);

impl ArrayVersions {
    /// Hold while taking a snapshot of the programs' array parameter buffers.
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, ArrayVersion>> {
        self.0.versions.lock().expect("array inputs")
    }

    /// The number of times a set changed some array parameter's values.
    pub(crate) fn epoch(&self) -> u64 {
        self.0.epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The index of a new reader of the array parameters, among the plan's.
    pub(crate) fn next_reader(&self) -> usize {
        self.0
            .readers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
}

impl ForcingTimeline {
    /// No data: one empty epoch.
    pub fn empty(t0: f64) -> ForcingTimeline {
        ForcingTimeline {
            boundaries: vec![t0],
            epochs: vec![Forcing::empty()],
            at_boundary: vec![Forcing::empty()],
            inputs: Arc::default(),
            kept: Arc::default(),
            following: Arc::default(),
            threads: DocumentThreads::default(),
            adjoint: Arc::default(),
            call_sizes: Default::default(),
            whole_in_groups: Default::default(),
        }
    }

    /// The timeline with the call sizes `sizes`.
    pub(crate) fn with_call_sizes(mut self, sizes: crate::lanes::CallSizes) -> ForcingTimeline {
        self.call_sizes = sizes;
        self
    }

    /// The sizes of the calls that serve the groups of a grouped subcycle
    /// together, for every document of the plan.
    pub(crate) fn call_sizes(&self) -> crate::lanes::CallSizes {
        self.call_sizes.clone()
    }

    /// The thread budget of the whole-domain evaluations of the plan's
    /// documents (D270), which every program of the plan's documents
    /// shares.
    pub fn document_threads(&self) -> &DocumentThreads {
        &self.threads
    }

    /// Tests only: the programs of the plan's documents still alive.
    #[doc(hidden)]
    pub fn document_programs(&self) -> Vec<Arc<Program>> {
        self.inputs
            .programs
            .lock()
            .expect("array inputs")
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .collect()
    }

    /// The plan's kept document (spec/plan.md §6.12), once it is built.
    pub(crate) fn kept(&self) -> Option<&Arc<crate::planned::Kept>> {
        self.kept.get()
    }

    /// Sets the plan's kept document, before any document that reads it
    /// is built.
    pub(crate) fn set_kept(&self, kept: Arc<crate::planned::Kept>) {
        let _ = self.kept.set(kept);
    }

    /// The lifted values that follow the state, once they are set.
    pub(crate) fn following(&self) -> Option<&Arc<crate::planned::Following>> {
        self.following.get()
    }

    /// Sets them, before any document that reads one is built.
    pub(crate) fn set_following(&self, following: Arc<crate::planned::Following>) {
        let _ = self.following.set(following);
    }

    /// The versions of the array parameters' values.
    pub(crate) fn array_versions(&self) -> ArrayVersions {
        ArrayVersions(Arc::clone(&self.inputs))
    }

    /// How many times the plan's kept document has been evaluated
    /// (spec/operator-interface.md §8.7); `None` without one.
    #[doc(hidden)]
    pub fn kept_evaluations(&self) -> Option<usize> {
        self.kept().map(|k| k.evaluations())
    }

    /// Takes `prog`, a program of one of the plan's documents, among those
    /// [`set_array_parameter`](Self::set_array_parameter) sets.
    pub(crate) fn register(&self, prog: &Arc<Program>) {
        self.inputs
            .programs
            .lock()
            .expect("array inputs")
            .push(Arc::downgrade(prog));
    }

    /// Marks the array parameter `name` as read when the plan was loaded,
    /// for the reason `why`: it cannot be set.
    pub(crate) fn fix(&self, name: &str, why: String) {
        self.inputs
            .fixed
            .lock()
            .expect("array inputs")
            .entry(name.to_string())
            .or_insert(why);
    }

    /// Why the array parameter `name` was read when the plan was loaded, if
    /// it was.
    pub(crate) fn fixed(&self, name: &str) -> Option<String> {
        let fixed = self.inputs.fixed.lock().expect("array inputs");
        fixed.get(name).cloned()
    }

    /// Records the host's allowed array inputs and the declared array
    /// parameters, for reporting attempts to set one the host did not name.
    pub(crate) fn name_array_inputs(&self, names: BTreeSet<String>, declared: BTreeSet<String>) {
        let _ = self.inputs.named.set((names, declared));
    }

    /// Refuses names that no document of the loaded plan declares as an
    /// array parameter.
    pub(crate) fn check_array_inputs<'n>(
        &self,
        names: impl IntoIterator<Item = &'n String>,
    ) -> Result<(), Error> {
        let declared = self.inputs.named.get().map(|(_, declared)| declared);
        let missing: BTreeSet<&str> = (names.into_iter())
            .filter(|n| !declared.is_some_and(|d| d.contains(*n)))
            .map(String::as_str)
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let missing: Vec<&str> = missing.into_iter().collect();
        Err(Error::Config(format!(
            "the array parameters {} are named as set at run time, and no document of the plan declares one as a shaped parameter with a value and no `update`",
            missing.join(", ")
        )))
    }

    pub(crate) fn register_parameter_fields(&self, fields: BTreeSet<String>) {
        let _ = self.inputs.fields.set(fields);
    }

    /// Sets the values of the array parameter `name`, column-major, for
    /// every later evaluation of the plan's documents, in place of its
    /// `default` (D218): the run-time option to run a loaded plan again
    /// with other array parameters, as [`crate::schedule::RunSpec::forward`]
    /// takes other scalar parameters and initial states. To set a declared
    /// array parameter here, the host must name it when loading the plan
    /// with [`crate::planned::load_plan_with_array_inputs`] (D265, D309).
    /// The integrator also uses slots for increment bindings and gradient
    /// fields, even without host names. Returns the number
    /// of the documents' programs that read it; setting one that a solve
    /// read when the plan was loaded (a bound or a scale) is an error, as is
    /// a value of the wrong length. Update a field held in `p` through its
    /// parameter range instead.
    pub fn set_array_parameter(&self, name: &str, values: &[f64]) -> Result<usize, String> {
        let Some(update) = self.prepare_array_parameter(name, values)? else {
            return Ok(0);
        };
        let count = update.readers.len();
        self.apply_array_parameters([update]);
        Ok(count)
    }

    pub(crate) fn prepare_array_parameter<'a>(
        &self,
        name: &'a str,
        values: &[f64],
    ) -> Result<Option<ArrayParameterUpdate<'a>>, String> {
        if self
            .inputs
            .fields
            .get()
            .is_some_and(|fields| fields.contains(name))
        {
            return Err(format!(
                "field {name} is held in p: update its parameter range in p instead of using set_array_parameter"
            ));
        }
        if let Some((names, declared)) = self.inputs.named.get() {
            if !names.contains(name) && declared.contains(name) {
                return Err(format!(
                    "the array parameter {name} was not named as set at run time when the plan was loaded: to set it, name it when loading the plan (run_plan --serve --array-parameters, or the names given to load_plan_with_array_inputs)"
                ));
            }
        }
        if let Some(why) = self.inputs.fixed.lock().expect("array inputs").get(name) {
            return Err(format!(
                "the array parameter {name} cannot be set: {why} reads it when the plan is loaded"
            ));
        }
        let mut programs = self.inputs.programs.lock().expect("array inputs");
        programs.retain(|p| p.strong_count() > 0);
        let mut readers = Vec::new();
        for p in programs.iter().filter_map(std::sync::Weak::upgrade) {
            if p.validate_array_parameter(name, values.len())? {
                readers.push(p);
            }
        }
        if readers.is_empty() {
            return Ok(None);
        }
        Ok(Some(ArrayParameterUpdate {
            name,
            values: Arc::from(values),
            readers,
        }))
    }

    pub(crate) fn apply_array_parameters<'a>(
        &self,
        updates: impl IntoIterator<Item = ArrayParameterUpdate<'a>>,
    ) {
        // Readers of the kept document take its versions and buffers under
        // this same lock.
        let mut versions = self.inputs.versions.lock().expect("array inputs");
        for ArrayParameterUpdate {
            name,
            values,
            readers,
        } in updates
        {
            for p in readers {
                p.set_array_parameter(name, &values)
                    .expect("validated against immutable program slots");
            }
            let same = versions.get(name).is_some_and(|(_, old)| {
                old.len() == values.len()
                    && old
                        .iter()
                        .zip(values.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            });
            if !same {
                let v = versions.get(name).map_or(1, |(v, _)| v + 1);
                versions.insert(name.to_string(), (v, values));
                self.inputs
                    .epoch
                    .fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// The forcing a call at `t` takes (§8.4.1), inside the step of the
    /// calling thread's leaf call ([`StepScope`]) if it is making one; see
    /// [`select`](Self::select).
    pub fn at(&self, t: f64) -> &Forcing {
        self.select(STEP.with(|c| c.get()), t)
    }

    /// The index of the epoch `t` falls in: `k` with `B_k <= t < B_{k+1}`,
    /// the last for `t` at or after its start and the first for `t` before
    /// `t0`.
    fn epoch_of(&self, t: f64) -> usize {
        self.boundaries
            .partition_point(|&b| b <= t)
            .saturating_sub(1)
    }

    /// The forcing a call at `t` inside the step `span` takes (§8.4.1).
    /// The epoch is the one the step's start falls in, `k`, so a step that
    /// starts at a boundary takes the new epoch at every stage, its first
    /// included. A stage at the right end of a step that ends at the next
    /// boundary `B_{k+1}` takes each parameter's limit from the left there
    /// (the boundary set): its time is the step's end, and it is recognized
    /// as within the landing tolerance of `B_{k+1}` (spec/methods.md §10),
    /// so a stage time `t_n + c h` with `c = 1` that rounds above or below
    /// the boundary takes the same buffers. A step never crosses a boundary
    /// (§8.4.3); a call past one anyway takes the epoch of its `t`. With no
    /// step (a call outside any leaf's step, such as the check of a
    /// document at the initial state) the epoch is the one `t` falls in.
    pub fn select(&self, span: Option<StepSpan>, t: f64) -> &Forcing {
        let Some(span) = span else {
            return &self.epochs[self.epoch_of(t)];
        };
        let k = self.epoch_of(span.start);
        let Some(&b) = self.boundaries.get(k + 1) else {
            return &self.epochs[k];
        };
        let tol = crate::leaf::landing_tol(b, b);
        if t < b - tol || span.start + span.h < b - tol {
            &self.epochs[k]
        } else if t <= b + tol {
            &self.at_boundary[k + 1]
        } else {
            &self.epochs[self.epoch_of(t)]
        }
    }

    /// The epoch whose buffer of a parameter a call at `t` takes, as
    /// [`select`](Self::select) chooses it: `two` for a parameter with two
    /// records per sample, which takes the new epoch's buffer at a step's
    /// right end on a boundary.
    pub(crate) fn epoch_taken(&self, two: bool, t: f64) -> usize {
        let Some(span) = STEP.with(|c| c.get()) else {
            return self.epoch_of(t);
        };
        let k = self.epoch_of(span.start);
        let Some(&b) = self.boundaries.get(k + 1) else {
            return k;
        };
        let tol = crate::leaf::landing_tol(b, b);
        if t < b - tol || span.start + span.h < b - tol {
            k
        } else if t <= b + tol {
            if two {
                k + 1
            } else {
                k
            }
        } else {
            self.epoch_of(t)
        }
    }

    /// Builds the boundary sets from the epochs: a parameter in `two` (two
    /// records per sample) takes the new epoch's buffer, any other the old
    /// one's.
    fn with_boundaries(
        boundaries: Vec<f64>,
        epochs: Vec<Forcing>,
        two: &BTreeSet<String>,
    ) -> ForcingTimeline {
        let mut at_boundary = vec![epochs[0].clone()];
        for k in 1..epochs.len() {
            let bufs = epochs[k]
                .bufs()
                .iter()
                .map(|(name, new)| {
                    let b = if two.contains(name) {
                        new.clone()
                    } else {
                        epochs[k - 1].bufs()[name].clone()
                    };
                    (name.clone(), b)
                })
                .collect();
            at_boundary.push(Forcing::new(bufs));
        }
        ForcingTimeline {
            boundaries,
            epochs,
            at_boundary,
            inputs: Arc::default(),
            kept: Arc::default(),
            following: Arc::default(),
            threads: DocumentThreads::default(),
            adjoint: Arc::default(),
            call_sizes: Default::default(),
            whole_in_groups: Default::default(),
        }
    }

    /// The epoch starts after `t0`: the `forcing_refresh` tstops
    /// (spec/run-config.md §5).
    pub fn refresh_times(&self) -> &[f64] {
        &self.boundaries[1..]
    }

    /// Every epoch's start, `t0` first.
    pub fn boundaries(&self) -> &[f64] {
        &self.boundaries
    }

    /// Epoch `k`'s buffers.
    pub fn epoch(&self, k: usize) -> &Forcing {
        &self.epochs[k]
    }
}

/// The times of the records `p`'s sample at `t` holds (EarthSciAST's
/// `DataProvider::sample_times`, on the provider's clock); empty for a
/// `const` provider.
fn sample_times(p: &dyn DataProvider, t: f64) -> Result<Vec<f64>, String> {
    p.sample_times(t).map_err(|e| e.to_string())
}

/// The plan's model loaded for its data (§8.4.2 item 1).
pub struct ModelData {
    pub path: PathBuf,
    pub file: earthsci_ast::EsmFile,
    /// The loaded document as JSON, which `providers_from_document` reads.
    doc: serde_json::Value,
    /// The model's time origin, in Unix seconds (D74).
    pub origin: f64,
    /// Whether its lifts are recorded ([`load_recording_lifts`](Self::load_recording_lifts)).
    recorded: bool,
}

impl ModelData {
    /// Loads the model at `path` with EarthSciAST.
    pub fn load(path: &Path) -> Result<ModelData, String> {
        Self::load_with(path, false)
    }

    /// [`load`](Self::load) for a plan with a recorded lift: the lifts stay
    /// recorded, as the planner read them (spec/run-config.md §7.7). A lifted
    /// component may hold what the written form cannot express, and its data
    /// needs nothing of the written form.
    pub(crate) fn load_recording_lifts(path: &Path) -> Result<ModelData, String> {
        Self::load_with(path, true)
    }

    fn load_with(path: &Path, recorded: bool) -> Result<ModelData, String> {
        let file = if recorded {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            earthsci_integrator_planner::model::load_recording(&text, path)
        } else {
            earthsci_ast::load_path(path)
        };
        let file = file.map_err(|e| format!("EarthSciAST load of {}: {e}", path.display()))?;
        let file = match earthsci_integrator_planner::model::resolve_parameter_chains(&file)
            .map_err(|e| e.to_string())?
        {
            std::borrow::Cow::Borrowed(_) => file,
            std::borrow::Cow::Owned(normalized) => normalized,
        };
        // The providers are built from the document's data sources and
        // parameters, which a lift does not change: a recorded one is left
        // out of what they read, not written into the equations.
        let doc = if file.lifted_mounts.is_empty() {
            serde_json::to_value(&file)
        } else {
            let mut plain = file.clone();
            plain.lifted_mounts.clear();
            serde_json::to_value(&plain)
        };
        let doc = doc.map_err(|e| format!("serializing the loaded model: {e}"))?;
        let origin = earthsci_ast::time_origin(&file)
            .map_err(|e| format!("the model's time origin: {e}"))?;
        Ok(ModelData {
            path: path.to_path_buf(),
            file,
            doc,
            origin,
            recorded,
        })
    }

    /// The run window `tspan` (model seconds) as the instants EarthSciIO
    /// bounds a provider's anchors by (§8.4.2 item 2): `[origin + t0,
    /// origin + t_f + 1 s)`. EarthSciIO's window is half-open and read to
    /// the millisecond, so a refresh time at exactly `t_f`, which §8.4.3
    /// counts (the last epoch is `[t_f, t_f]`), is kept by moving the stop
    /// one second past `t_f`; refresh times after `t_f` are dropped by
    /// [`timeline`](Self::timeline).
    fn window(
        &self,
        tspan: (f64, f64),
    ) -> Result<(time::OffsetDateTime, time::OffsetDateTime), String> {
        let at = |s: f64| {
            let ns = ((self.origin + s) * 1e9).round() as i128;
            time::OffsetDateTime::from_unix_timestamp_nanos(ns)
                .map_err(|e| format!("run window bound {s} s: {e}"))
        };
        Ok((at(tspan.0)?, at(tspan.1 + 1.0)?))
    }

    /// The origin of the providers' clock, in Unix seconds, for the run
    /// window `tspan` (§8.4.2 item 2). `providers_from_document` counts
    /// time from the model's `domain.temporal.reference_time`, else its
    /// `start`, else the start of the window it is given, so it agrees with
    /// the model's time origin (D74) only when the model declares one: a
    /// model without `domain.temporal` counts from the Unix epoch, its
    /// providers from `origin + t0`. This is EarthSciAST's rule, followed
    /// here so that every time passed to or read from a provider can be
    /// converted.
    pub fn provider_origin(&self, tspan: (f64, f64)) -> Result<f64, String> {
        if let Some(temporal) = self
            .doc
            .pointer("/domain/temporal")
            .and_then(serde_json::Value::as_object)
        {
            for key in ["reference_time", "start"] {
                match temporal.get(key) {
                    None => {}
                    Some(serde_json::Value::String(s)) if s.is_empty() => {}
                    Some(v) => {
                        let domain = serde_json::json!({ "temporal": { key: v } });
                        return earthsci_ast::time_origin(&domain)
                            .map_err(|e| format!("the providers' time origin: {e}"));
                    }
                }
            }
        }
        let (start, _) = self.window(tspan)?;
        Ok(start.unix_timestamp() as f64 + f64::from(start.nanosecond()) * 1e-9)
    }

    /// One provider per parameter of `names`, keyed by its flattened name,
    /// built by EarthSciAST's `providers_from_document` from the model's own
    /// declarations, restricted to the sources `names` read, over the run
    /// window `tspan` (model seconds). A parameter it gives no provider for
    /// is an error. The providers count time from
    /// [`provider_origin`](Self::provider_origin), not from the model's
    /// origin.
    pub fn providers(
        &self,
        names: &BTreeMap<String, PlanForcing>,
        tspan: (f64, f64),
        opts: &DataOptions,
    ) -> Result<HashMap<String, Box<dyn DataProvider>>, String> {
        if names.is_empty() {
            return Ok(HashMap::new());
        }
        #[cfg(not(feature = "esio"))]
        {
            let _ = (tspan, opts);
            let (name, f) = names.iter().next().expect("not empty");
            Err(format!(
                "the data-fed parameter {name} reads the data source {}, and this build of \
                 earthsci-integrator cannot read data: build it with the `esio` feature",
                f.source
            ))
        }
        #[cfg(feature = "esio")]
        self.providers_esio(names, tspan, opts)
    }

    /// [`providers`](Self::providers), through EarthSciIO.
    #[cfg(feature = "esio")]
    fn providers_esio(
        &self,
        names: &BTreeMap<String, PlanForcing>,
        tspan: (f64, f64),
        opts: &DataOptions,
    ) -> Result<HashMap<String, Box<dyn DataProvider>>, String> {
        let sources: BTreeSet<String> = names.values().map(|f| f.source.clone()).collect();
        let cache = opts.cache_dir.clone().unwrap_or_else(earthsciio::data_dir);
        let built = providers_from_document_with(
            &self.doc,
            &cache,
            &DocumentProviderOptions {
                loaders: Some(sources.into_iter().collect()),
                url_overrides: opts.url_overrides.clone(),
                window: Some(self.window(tspan)?),
                ..Default::default()
            },
        )
        .map_err(|e| format!("EarthSciAST providers_from_document: {}", e.0))?;
        let mut out: HashMap<String, Box<dyn DataProvider>> = HashMap::new();
        for (key, p) in built {
            if names.contains_key(&key) {
                out.insert(key, Box::new(p));
            }
        }
        if let Some(missing) = names.keys().find(|n| !out.contains_key(*n)) {
            return Err(format!(
                "providers_from_document built no provider for the data-fed parameter {missing} (source {})",
                names[missing].source
            ));
        }
        Ok(out)
    }

    /// The forcing epochs of a run over `tspan` for the parameters `read`
    /// (those some operator reads), each turned into its slot's buffer
    /// (§8.4.2 item 3, §8.4.3).
    pub fn timeline(
        &self,
        read: &BTreeMap<String, PlanForcing>,
        slots: &BTreeMap<String, ForcingSlot>,
        tspan: (f64, f64),
        opts: &DataOptions,
    ) -> Result<ForcingTimeline, String> {
        if read.is_empty() {
            return Ok(ForcingTimeline::empty(tspan.0));
        }
        let mut exec = RefreshExecutor::from_providers(self.providers(read, tspan, opts)?);
        let buf: ForcingBuffer = Rc::new(RefCell::new(HashMap::new()));
        let bufs = |buf: &ForcingBuffer, t: f64| -> Result<Forcing, String> {
            let held = buf.borrow();
            let mut out = BTreeMap::new();
            for name in read.keys() {
                let slot = slots
                    .get(name)
                    .ok_or_else(|| format!("no operator program has a forcing slot {name}"))?;
                let a = held.get(name).ok_or_else(|| {
                    format!(
                        "the data-fed parameter {name} (source {}) has no record in effect at t = {t}",
                        read[name].source
                    )
                })?;
                let b: Arc<[f64]> = forcing_from_sample(a, slot)
                    .map_err(|e| format!("the data-fed parameter {name} at t = {t}: {e}"))?;
                out.insert(name.clone(), b);
            }
            Ok(Forcing::new(out))
        };
        exec.materialize_const(&buf)
            .map_err(|e| format!("reading const data: {e}"))?;
        // A model time t is the providers' t + shift (§8.4.2 item 2).
        let shift = self.provider_origin(tspan)? - self.origin;
        exec.sample_at(tspan.0 - shift, &buf)
            .map_err(|e| format!("sampling the data at t0 = {}: {e}", tspan.0))?;
        let mut boundaries = vec![tspan.0];
        let mut epochs = vec![bufs(&buf, tspan.0)?];
        for tp in exec.refresh_times() {
            let t = tp + shift;
            if t <= tspan.0 || t > tspan.1 {
                continue;
            }
            // The provider's own refresh time, so it is recognized as one.
            exec.refresh_at(tp, &buf)
                .map_err(|e| format!("refreshing the data at t = {t}: {e}"))?;
            boundaries.push(t);
            epochs.push(bufs(&buf, t)?);
        }
        let two: BTreeSet<String> = read
            .iter()
            .filter(|(_, f)| f.records_per_sample == 2)
            .map(|(n, _)| n.clone())
            .collect();
        let mut tl = ForcingTimeline::with_boundaries(boundaries, epochs, &two);
        tl.adjoint = Arc::new(crate::forcing_adjoint::ForcingAdjointRegistry {
            records: read
                .iter()
                .map(|(n, f)| (n.clone(), f.records_per_sample as usize))
                .collect(),
            shapes: read
                .keys()
                .filter_map(|n| slots.get(n).map(|s| (n.clone(), s.shape.clone())))
                .collect(),
            info: Some(self.record_info(read, tspan, opts, shift)),
            ..Default::default()
        });
        Ok(tl)
    }

    /// Reads, when a forcing gradient starts (D286), the record times of
    /// each matched parameter's buffer at each epoch start, from a fresh
    /// set of its providers, and its declared index sets and units.
    fn record_info(
        &self,
        read: &BTreeMap<String, PlanForcing>,
        tspan: (f64, f64),
        opts: &DataOptions,
        shift: f64,
    ) -> Arc<crate::forcing_adjoint::RecordInfoFn> {
        let (path, recorded) = (self.path.clone(), self.recorded);
        let read = read.clone();
        let opts = opts.clone();
        Arc::new(move |names: &[String], bounds: &[f64]| {
            let md = ModelData::load_with(&path, recorded)?;
            let flat = earthsci_ast::flatten(&md.file)
                .map_err(|e| format!("EarthSciAST flatten of the model: {e}"))?;
            let want: BTreeMap<String, PlanForcing> = names
                .iter()
                .filter_map(|n| read.get(n).map(|f| (n.clone(), f.clone())))
                .collect();
            let providers = md.providers(&want, tspan, &opts)?;
            let mut anchors = BTreeMap::new();
            let mut meta = BTreeMap::new();
            for n in names {
                let p = providers
                    .get(n)
                    .ok_or_else(|| format!("no provider for the data-fed parameter {n}"))?;
                let mut per = Vec::with_capacity(bounds.len());
                for &b in bounds {
                    let ts = sample_times(p.as_ref(), b - shift)
                        .map_err(|e| format!("data-fed parameter {n}: reading its record times at model time {b} s: {e}"))?;
                    per.push(if ts.is_empty() {
                        vec![crate::forcing_adjoint::CONST_RECORD]
                    } else {
                        ts.into_iter().map(|a| a + shift).collect()
                    });
                }
                anchors.insert(n.clone(), per);
                let units = flat
                    .parameters
                    .get(n)
                    .and_then(|v| v.units.clone())
                    .unwrap_or_default();
                meta.insert(n.clone(), (want[n].shape.clone(), units));
            }
            Ok(crate::forcing_adjoint::RecordInfo { anchors, meta })
        })
    }

    /// The options EarthSciAST builds the model's and the derived documents'
    /// Problems with: the native compiler and the providers of `names`. On
    /// wasm32 EarthSciAST takes no providers, so there any provider is
    /// refused.
    fn problem_options(
        &self,
        names: &BTreeMap<String, PlanForcing>,
        tspan: (f64, f64),
        opts: &DataOptions,
    ) -> Result<earthsci_ast::ProblemOptions, String> {
        let providers = self.providers(names, tspan, opts)?;
        // EarthSciAST takes no providers on wasm32: a model built without
        // the data it reads would run wrong, so it is refused.
        #[cfg(target_arch = "wasm32")]
        if let Some(name) = providers.keys().min() {
            return Err(format!(
                "the data-fed parameter {name} needs a data provider, which EarthSciAST does not have on wasm32 (D149)"
            ));
        }
        Ok(earthsci_ast::ProblemOptions {
            base_path: self.path.parent().map(Path::to_path_buf),
            #[cfg(not(target_arch = "wasm32"))]
            providers,
            compiler: Some(earthsci_ast::Compiler::Native),
            ..Default::default()
        })
    }

    /// EarthSciAST's Problem of the model over `tspan` with the providers of
    /// `names` (§8.4.2 item 3, §8.4.5), as EarthSciAST's own solve of the
    /// model builds it, with the pass switches of `opts` (D249).
    pub fn problem(
        &self,
        names: &BTreeMap<String, PlanForcing>,
        tspan: (f64, f64),
        opts: &DataOptions,
    ) -> Result<earthsci_ast::EsmProblem, String> {
        crate::passes::Builds::new(opts)
            .problem(
                "model data",
                earthsci_ast::ProblemInput::File(&self.file),
                tspan,
                || self.problem_options(names, tspan, opts),
                None,
            )
            .map_err(|e| format!("EarthSciAST esm_problem of the model: {e}"))
    }

    /// EarthSciAST's problem of a derived document of the plan (`doc`, at
    /// `path`) with the model's providers: the initial state with data
    /// (§8.4.5). Every derived document holds the model's `ic` equations
    /// (spec/plan.md §6.1.2) and builds, where the model may not (an
    /// implicit equation a native compile refuses, D140). Built by the
    /// plan's `builds`, with its pass switches (D249).
    pub(crate) fn derived_problem(
        &self,
        path: &Path,
        names: &BTreeMap<String, PlanForcing>,
        tspan: (f64, f64),
        opts: &DataOptions,
        builds: &crate::passes::Builds,
    ) -> Result<earthsci_ast::EsmProblem, String> {
        builds
            .problem(
                "initial state",
                earthsci_ast::ProblemInput::Path(path),
                tspan,
                || self.problem_options(names, tspan, opts),
                Some(f64::NAN),
            )
            .map_err(|e| format!("EarthSciAST esm_problem of {}: {e}", path.display()))
    }

    /// Whether an `ic` equation of the model reads one of `names`, directly
    /// or through observed definitions (§8.4.5).
    pub fn ic_reads(&self, names: &BTreeMap<String, PlanForcing>) -> Result<bool, String> {
        let flat = earthsci_ast::flatten(&self.file)
            .map_err(|e| format!("EarthSciAST flatten of the model: {e}"))?;
        let reads = earthsci_integrator_planner::model::ic_reads(&flat);
        Ok(names.keys().any(|n| reads.contains(n)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// §8.4.1: a call takes the epoch its `t` falls in; a stage at exactly
    /// a later boundary takes the new epoch for a two-record parameter and
    /// the old one for a one-record parameter; `t_f`'s epoch is the last.
    #[test]
    fn epoch_selection() {
        let f = |x: f64| {
            Forcing::new(BTreeMap::from([
                ("P".to_string(), Arc::from(vec![x])),
                ("Q".to_string(), Arc::from(vec![-x])),
            ]))
        };
        let tl = ForcingTimeline::with_boundaries(
            vec![0.0, 10.0, 20.0],
            vec![f(0.0), f(1.0), f(2.0)],
            &BTreeSet::from(["P".to_string()]),
        );
        let at = |t: f64| (tl.at(t).bufs()["P"][0], tl.at(t).bufs()["Q"][0]);
        assert_eq!(at(-1.0), (0.0, 0.0));
        assert_eq!(at(0.0), (0.0, 0.0));
        assert_eq!(at(9.999), (0.0, 0.0));
        assert_eq!(at(10.0), (1.0, -1.0));
        assert_eq!(at(10.001), (1.0, -1.0));
        assert_eq!(at(19.0), (1.0, -1.0));
        assert_eq!(at(20.0), (2.0, -2.0));
        // Inside a step: the epoch of the step's start, and at the right end
        // of a step that ends on a boundary the boundary set, however the
        // stage time rounds; the first stage of a step that starts on a
        // boundary takes the new epoch.
        let span = |start: f64, h: f64| Some(StepSpan { start, h });
        let sel = |s, t: f64| {
            (
                tl.select(s, t).bufs()["P"][0],
                tl.select(s, t).bufs()["Q"][0],
            )
        };
        assert_eq!(sel(span(10.0, 5.0), 10.0), (1.0, -1.0));
        assert_eq!(sel(span(10.0, 10.0), 10.0), (1.0, -1.0));
        assert_eq!(sel(span(10.0, 10.0), 15.0), (1.0, -1.0));
        assert_eq!(sel(span(5.0, 5.0), 9.0), (0.0, 0.0));
        let above = f64::from_bits(10.0f64.to_bits() + 1);
        let below = f64::from_bits(10.0f64.to_bits() - 1);
        for end in [10.0, above, below] {
            assert_eq!(sel(span(5.0, end - 5.0), end), (1.0, 0.0), "{end}");
        }
        // A step that does not end on the boundary reads its own epoch.
        assert_eq!(sel(span(5.0, 4.0), 9.0), (0.0, 0.0));
        assert_eq!(sel(span(10.0, 10.0), 20.0), (2.0, -1.0));
        {
            let _s = StepScope::enter(span(10.0, 2.0), None);
            assert_eq!(at(10.0), (1.0, -1.0));
        }
        assert_eq!(at(10.0), (1.0, -1.0));
        assert_eq!(tl.refresh_times(), [10.0, 20.0]);
        assert_eq!(ForcingTimeline::empty(3.0).refresh_times(), [] as [f64; 0]);
    }
}
