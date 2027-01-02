//! Gradients with respect to forcing data (spec/adjoint.md §6.3, D286;
//! spec/operator-interface.md §8.4.6): the per-record accumulators of a
//! reverse pass, the records' completion, and the in-memory and Zarr
//! results.
//!
//! Each call of an operator's forcing product adds its output, one buffer
//! per matched data-fed parameter with its record axis, into the records of
//! the epoch whose buffer the call took. A record is complete once the
//! reverse pass is past the earliest epoch that holds it; it is then kept
//! for the in-memory result or written to its store, and dropped.

use crate::tape::EpochRecord;
use crate::Error;
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// The time a `const` parameter's one record is kept under (reported as
/// NaN).
pub(crate) const CONST_RECORD: f64 = f64::NEG_INFINITY;

/// A record time as a map key, ordered by `total_cmp`.
#[derive(Debug, Clone, Copy)]
struct Key(f64);

impl PartialEq for Key {
    fn eq(&self, o: &Self) -> bool {
        self.0.total_cmp(&o.0).is_eq()
    }
}
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// What the data's providers say about the matched parameters' records,
/// read when a forcing gradient starts.
pub(crate) struct RecordInfo {
    /// Per parameter, per epoch, the times (model seconds) of the records
    /// its buffer holds, in record-axis order: EarthSciAST's
    /// `DataProvider::sample_times` at the epoch's start; `[CONST_RECORD]`
    /// for a `const` parameter.
    pub(crate) anchors: BTreeMap<String, Vec<Vec<f64>>>,
    /// Per parameter, its declared index sets (record axis included) and
    /// its units.
    pub(crate) meta: BTreeMap<String, (Vec<String>, String)>,
}

/// Reads the [`RecordInfo`] of the parameters named, for the epochs
/// starting at the times given.
pub(crate) type RecordInfoFn =
    dyn Fn(&[String], &[f64]) -> Result<RecordInfo, String> + Send + Sync;

/// A plan's forcing gradient state (D286): what the run's data layer knows
/// of each data-fed parameter, the plan's `gradient_output`, and the
/// gradient being taken, if one is.
#[derive(Default)]
pub(crate) struct ForcingAdjointRegistry {
    /// Records per sample, by parameter.
    pub(crate) records: BTreeMap<String, usize>,
    /// Each parameter's buffer shape, record axis included.
    pub(crate) shapes: BTreeMap<String, Vec<usize>>,
    pub(crate) info: Option<Arc<RecordInfoFn>>,
    /// The plan's `gradient_output` (spec/plan.md §7.6), when it has one.
    pub(crate) gradient_output: OnceLock<Value>,
    pub(crate) active: RwLock<Option<Arc<ForcingAdjoint>>>,
}

impl std::fmt::Debug for ForcingAdjointRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForcingAdjointRegistry")
            .field("records", &self.records)
            .field("gradient_output", &self.gradient_output.get())
            .finish_non_exhaustive()
    }
}

impl ForcingAdjointRegistry {
    fn info(&self, names: &[String], bounds: &[f64]) -> Result<RecordInfo, Error> {
        let info = self.info.as_ref().ok_or_else(|| {
            Error::Config("the run's wrt has forcing: entries, but no operator reads data".into())
        })?;
        info(names, bounds).map_err(Error::Config)
    }

    /// The tape's epochs (spec/tape.md §2): per epoch its start and the
    /// records of the discrete parameters among `names`.
    fn tape_epochs(info: &RecordInfo, names: &[String], bounds: &[f64]) -> Vec<EpochRecord> {
        bounds
            .iter()
            .enumerate()
            .map(|(k, &t)| EpochRecord {
                t,
                records: names
                    .iter()
                    .filter(|n| info.anchors[*n][k] != [CONST_RECORD])
                    .map(|n| (n.clone(), info.anchors[n][k].clone()))
                    .collect(),
            })
            .collect()
    }

    /// The epochs a forward run records for a forcing gradient over
    /// `names` (spec/tape.md §2).
    pub(crate) fn epochs(
        &self,
        names: &[String],
        bounds: &[f64],
    ) -> Result<Vec<EpochRecord>, Error> {
        let info = self.info(names, bounds)?;
        Ok(Self::tape_epochs(&info, names, bounds))
    }

    /// The forcing gradient being taken, if any.
    pub(crate) fn current(&self) -> Option<Arc<ForcingAdjoint>> {
        self.active.read().expect("forcing adjoint").clone()
    }

    /// Starts a forcing gradient over `names` for the epochs starting at
    /// `bounds`: its accumulators, and its stores when the plan writes
    /// them. The gradient is taken until the guard is dropped.
    pub(crate) fn start(
        self: &Arc<Self>,
        names: &[String],
        bounds: &[f64],
        recorded: &[EpochRecord],
    ) -> Result<ForcingAdjointGuard, Error> {
        let info = self.info(names, bounds)?;
        // The reverse pass takes the records the forward run recorded
        // (spec/tape.md §2): the providers must still give them.
        if Self::tape_epochs(&info, names, bounds) != recorded {
            return Err(Error::Run(
                "forcing gradient: the tape's forcing epochs are not the records the data gives now (spec/tape.md §2)".into(),
            ));
        }
        let mut first: BTreeMap<String, BTreeMap<Key, f64>> = BTreeMap::new();
        for n in names {
            let r = self.records[n];
            let f = first.entry(n.clone()).or_default();
            for (k, ts) in info.anchors[n].iter().enumerate() {
                if ts.len() != r {
                    return Err(Error::Config(format!(
                        "data-fed parameter {n}: its sample at model time {} s holds {} records, not {r}",
                        bounds[k],
                        ts.len()
                    )));
                }
                for &a in ts {
                    let e = f.entry(Key(a)).or_insert(f64::INFINITY);
                    *e = e.min(bounds[k]);
                }
            }
        }
        // The order in which the reverse pass completes them: by the start
        // of the earliest epoch that holds each, then by time, consumed
        // from the end.
        let pending = first
            .iter()
            .map(|(n, f)| {
                let mut v: Vec<(f64, Key)> = f.iter().map(|(&a, &b)| (b, a)).collect();
                v.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
                (n.clone(), v)
            })
            .collect();
        let a = ForcingAdjoint {
            names: names.to_vec(),
            records: names.iter().map(|n| (n.clone(), self.records[n])).collect(),
            shapes: names
                .iter()
                .map(|n| (n.clone(), self.shapes[n].clone()))
                .collect(),
            anchors: info.anchors,
            state: Mutex::new(State {
                acc: names.iter().map(|n| (n.clone(), BTreeMap::new())).collect(),
                pending,
                done: names.iter().map(|n| (n.clone(), Vec::new())).collect(),
                error: None,
                sink: None,
            }),
        };
        if let Some(go) = self.gradient_output.get() {
            let sink = open_sink(go, &a, &info.meta)?;
            a.state.lock().expect("forcing adjoint").sink = Some(sink);
        }
        let mut active = self.active.write().expect("forcing adjoint");
        if active.is_some() {
            return Err(Error::Run(
                "a forcing gradient is already being taken on this plan's data".into(),
            ));
        }
        let a = Arc::new(a);
        *active = Some(a.clone());
        Ok(ForcingAdjointGuard {
            registry: self.clone(),
            adjoint: a,
        })
    }
}

/// The forcing gradient being taken; dropping it ends it.
pub(crate) struct ForcingAdjointGuard {
    registry: Arc<ForcingAdjointRegistry>,
    pub(crate) adjoint: Arc<ForcingAdjoint>,
}

impl Drop for ForcingAdjointGuard {
    fn drop(&mut self) {
        *self.registry.active.write().expect("forcing adjoint") = None;
    }
}

/// A forcing product output's box in its parameter's buffer (spec/plan.md
/// §6.6, D286), laid out when its product is bound
/// ([`ForcingBox::from_entry`]), so a call adds its output without checking
/// the box again: `base` is the buffer element (0-based, column-major over
/// the declared shape, record axis included) of the box's first element,
/// and `jumps` the `(period, skip)` of each dimension the box does not
/// span, first dimension first: after each `period` box elements the next
/// buffer element is `skip` further on.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ForcingBox {
    base: usize,
    jumps: Vec<(usize, usize)>,
}

impl ForcingBox {
    /// The layout of a product's output of `len` elements for a parameter
    /// whose buffer has the declared shape `full` (record axis included):
    /// the box of the plan entry's `boxes` member `v`, checked to lie inside
    /// the buffer and to have `len` elements; `None` for the whole buffer
    /// (no box, or a box that spans it), checked to have `len` elements.
    pub(crate) fn from_entry(
        v: &Value,
        full: &[usize],
        len: usize,
    ) -> Result<Option<ForcingBox>, String> {
        crate::planned::field_work::count(&crate::planned::field_work::FORCING_BOX_CHECKS);
        if v.is_null() {
            let total = full.iter().product::<usize>();
            if len != total {
                return Err(format!("{len} elements, not its buffer's {total}"));
            }
            return Ok(None);
        }
        let list = |k: &str| -> Result<Vec<usize>, String> {
            v[k].as_array()
                .ok_or_else(|| format!("no {k}"))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| format!("{k} {x}"))
                })
                .collect()
        };
        let (offset, shape) = (list("offset")?, list("shape")?);
        if offset.len() != full.len()
            || shape.len() != full.len()
            || offset
                .iter()
                .zip(&shape)
                .zip(full)
                .any(|((&o, &n), &f)| o > f || n > f - o)
        {
            return Err(format!(
                "its box (offset {offset:?}, shape {shape:?}) is not inside its buffer's shape {full:?}"
            ));
        }
        let (mut base, mut stride, mut volume) = (0, 1, 1);
        let mut jumps = Vec::new();
        for ((o, n), &f) in offset.into_iter().zip(shape).zip(full) {
            base += o * stride;
            volume *= n;
            if n != f {
                jumps.push((volume, (f - n) * stride));
            }
            stride *= f;
        }
        if len != volume {
            return Err(format!("{len} elements, not its box's {volume}"));
        }
        Ok((!jumps.is_empty()).then_some(ForcingBox { base, jumps }))
    }

    /// The buffer element of the box's element `l`.
    pub(crate) fn element(&self, l: usize) -> usize {
        let skipped = self.jumps.iter().map(|&(period, skip)| l / period * skip);
        self.base + l + skipped.sum::<usize>()
    }
}

/// What one shard of a leaf adds to the gradients of gridded parameters and of
/// forcing (spec/partitioning.md §11): the elements that it contributes to, of
/// the parameter vector and of each record. Shards run on any thread, so each
/// keeps its own, and they are added in shard order.
#[derive(Default)]
pub(crate) struct ShardShare {
    fields: HashMap<usize, f64>,
    records: Vec<(String, Key, HashMap<usize, f64>)>,
    /// A call's outputs: each parameter's number of records and where its
    /// records are in `records`; `None` for one the gradient does not want.
    slots: Vec<Option<(usize, [usize; 2])>>,
}

thread_local! {
    static SHARE: RefCell<Option<ShardShare>> = const { RefCell::new(None) };
}

impl ShardShare {
    /// Runs `f` with this thread's contributions kept apart, and returns them.
    pub(crate) fn collect<R>(f: impl FnOnce() -> R) -> (R, ShardShare) {
        struct Reset(Option<ShardShare>);
        impl Drop for Reset {
            fn drop(&mut self) {
                SHARE.set(self.0.take());
            }
        }
        let _reset = Reset(SHARE.replace(Some(ShardShare::default())));
        let r = f();
        let share = SHARE.take().expect("a shard's share");
        (r, share)
    }

    /// Adds totals to `out`, which holds the scalar parameters, and those of
    /// array elements, which follow them in the parameter vector, to this
    /// thread's share: `f` hands `add(q, v)` each contribution to parameter `q`.
    pub(crate) fn totals<R>(out: &mut [f64], f: impl FnOnce(&mut dyn FnMut(usize, f64)) -> R) -> R {
        SHARE.with_borrow_mut(|share| {
            f(&mut |q, v| match out.get_mut(q) {
                Some(x) => *x += v,
                None if v == 0.0 => {}
                None => {
                    let share = share.as_mut().expect("a shard's share");
                    *share.fields.entry(q).or_insert(0.0) += v;
                }
            })
        })
    }

    /// Adds the array elements' totals to `pbar`, except for the parameters
    /// `bound` by the step, which get no cotangent.
    pub(crate) fn merge_fields(&self, pbar: &mut [f64], bound: &[bool]) {
        crate::planned::field_work::add(
            &crate::planned::field_work::SHARD_ELEMENTS,
            self.fields.len(),
        );
        for (&q, &v) in &self.fields {
            if !bound[q] {
                pbar[q] += v;
            }
        }
    }

    fn record(&mut self, name: &str, a: Key) -> usize {
        let at = self
            .records
            .iter()
            .position(|(n, k, _)| n == name && *k == a);
        at.unwrap_or_else(|| {
            self.records.push((name.to_string(), a, HashMap::new()));
            self.records.len() - 1
        })
    }
}

/// The forcing gradient of one reverse pass (spec/adjoint.md §6.3).
pub struct ForcingAdjoint {
    /// The matched parameters, ascending.
    names: Vec<String>,
    records: BTreeMap<String, usize>,
    shapes: BTreeMap<String, Vec<usize>>,
    anchors: BTreeMap<String, Vec<Vec<f64>>>,
    state: Mutex<State>,
}

struct State {
    /// Per parameter, the open records' accumulators.
    acc: BTreeMap<String, BTreeMap<Key, Vec<f64>>>,
    /// Per parameter, the records not yet complete as `(earliest epoch
    /// start, time)`, ascending: the reverse pass completes them from the
    /// end, so a completion looks at the records it completes and at most
    /// one more.
    pending: BTreeMap<String, Vec<(f64, Key)>>,
    /// Per parameter, the records completed and not yet written.
    done: BTreeMap<String, Vec<(f64, Vec<f64>)>>,
    /// The first error of a call (an operator's product failed).
    error: Option<String>,
    sink: Option<Sink>,
}

impl ForcingAdjoint {
    /// Whether `name` is a matched parameter.
    pub(crate) fn wants(&self, name: &str) -> bool {
        self.names
            .binary_search_by(|n| n.as_str().cmp(name))
            .is_ok()
    }

    /// The buffer length of parameter `name`, record axis included.
    pub(crate) fn buffer_len(&self, name: &str) -> usize {
        self.shapes[name].iter().product()
    }

    /// Adds the slot cotangent `du` of parameter `name` of a call that took
    /// epoch `k`'s buffer into that epoch's records
    /// (spec/operator-interface.md §8.4.6): `du` is the output over `bx`, a
    /// box of the buffer (record axis included, spec/plan.md §6.6) checked
    /// when its product was bound, or over the whole buffer when `bx` is
    /// `None`. The buffer's elements outside the box are not touched.
    pub(crate) fn add(&self, name: &str, k: usize, du: &[f64], bx: Option<&ForcingBox>) {
        let r = self.records[name];
        let m = self.buffer_len(name) / r;
        crate::planned::field_work::add(&crate::planned::field_work::FORCING_OUTPUTS, 1);
        crate::planned::field_work::add(&crate::planned::field_work::FORCING_ELEMENTS, du.len());
        let ts = &self.anchors[name][k];
        let shared = SHARE.with_borrow_mut(|share| {
            let Some(share) = share else { return false };
            for (j, &a) in ts.iter().enumerate() {
                let at = share.record(name, Key(a));
                let record = &mut share.records[at].2;
                for (l, &x) in du.iter().enumerate() {
                    let e = bx.map_or(l, |b| b.element(l));
                    if x != 0.0 && e % r == j {
                        *record.entry(e / r).or_insert(0.0) += x;
                    }
                }
            }
            true
        });
        if shared {
            return;
        }
        let mut st = self.state.lock().expect("forcing adjoint");
        let accs = st.acc.get_mut(name).expect("a matched parameter");
        for (j, &a) in ts.iter().enumerate() {
            let acc = accs.entry(Key(a)).or_insert_with(|| vec![0.0; m]);
            match bx {
                None => {
                    for (s, x) in acc.iter_mut().enumerate() {
                        *x += du[s * r + j];
                    }
                }
                Some(b) => {
                    // Walk the box column-major, its first dimension
                    // innermost; `e` is the buffer element of box element `l`.
                    let mut e = b.base;
                    for (l, &x) in du.iter().enumerate() {
                        if e % r == j {
                            acc[e / r] += x;
                        }
                        e += 1;
                        for &(period, skip) in &b.jumps {
                            if (l + 1) % period != 0 {
                                break;
                            }
                            e += skip;
                        }
                    }
                }
            }
        }
    }

    /// Adds a product's contributions to the thread's [`ShardShare`]:
    /// `outputs` lists its parameters and whether each has two records,
    /// `epoch` the epoch whose buffer the call took for either kind, and
    /// `product` hands `add(f, e, v)` each contribution `v` to element `e` of
    /// the buffer of output `f` (spec/operator-interface.md §8.4.6).
    pub(crate) fn add_contributions<R>(
        &self,
        outputs: &[(String, bool)],
        epoch: impl Fn(bool) -> usize,
        product: impl FnOnce(&mut dyn FnMut(usize, usize, f64)) -> R,
    ) -> R {
        SHARE.with_borrow_mut(|share| {
            let share = share.as_mut().expect("a shard's forcing share");
            share.slots.clear();
            for (name, two) in outputs {
                let slot = self.wants(name).then(|| {
                    let ts = &self.anchors[name][epoch(*two)];
                    let mut at = [0; 2];
                    for (i, &a) in at.iter_mut().zip(ts) {
                        *i = share.record(name, Key(a));
                    }
                    (self.records[name], at)
                });
                share.slots.push(slot);
            }
            let ShardShare { records, slots, .. } = share;
            let mut n = 0;
            let out = product(&mut |f, e, v| {
                if let Some((r, at)) = slots[f] {
                    n += 1;
                    if v != 0.0 {
                        *records[at[e % r]].2.entry(e / r).or_insert(0.0) += v;
                    }
                }
            });
            use crate::planned::field_work as work;
            work::add(&work::FORCING_OUTPUTS, slots.iter().flatten().count());
            work::add(&work::FORCING_ELEMENTS, n);
            out
        })
    }

    /// Adds a shard's contributions to the gradient's records.
    pub(crate) fn merge(&self, share: ShardShare) {
        let mut st = self.state.lock().expect("forcing adjoint");
        for (name, a, values) in share.records {
            let m = self.buffer_len(&name) / self.records[&name];
            let accs = st.acc.get_mut(&name).expect("a matched parameter");
            let acc = accs.entry(a).or_insert_with(|| vec![0.0; m]);
            for (e, v) in values {
                acc[e] += v;
            }
        }
    }

    /// Records the first failure of a call; the gradient then fails.
    pub(crate) fn fail(&self, msg: String) {
        let mut st = self.state.lock().expect("forcing adjoint");
        if st.error.is_none() {
            st.error = Some(msg);
        }
    }

    /// Completes the records whose earliest epoch starts after `t` (the
    /// reverse pass is past it, spec/adjoint.md §6.3), each parameter's in
    /// descending time: written to the stores, or kept for the result. A
    /// record given to the run that no call reached is zero. `t = -∞`
    /// completes every record.
    pub(crate) fn complete(&self, t: f64) -> Result<(), Error> {
        let mut st = self.state.lock().expect("forcing adjoint");
        if let Some(e) = st.error.take() {
            return Err(Error::Run(format!("forcing gradient: {e}")));
        }
        let st = &mut *st;
        crate::planned::field_work::count(&crate::planned::field_work::FORCING_COMPLETIONS);
        for n in &self.names {
            let m = self.buffer_len(n) / self.records[n];
            let q = st.pending.get_mut(n).expect("a matched parameter");
            let mut ready: Vec<Key> = Vec::new();
            while let Some(&(b, a)) = q.last() {
                crate::planned::field_work::count(
                    &crate::planned::field_work::FORCING_RECORD_CHECKS,
                );
                if !(t == f64::NEG_INFINITY || b > t) {
                    break;
                }
                q.pop();
                ready.push(a);
            }
            // Each parameter's in descending time.
            ready.sort_by(|x, y| y.cmp(x));
            for a in ready {
                let v = st
                    .acc
                    .get_mut(n)
                    .and_then(|acc| acc.remove(&a))
                    .unwrap_or_else(|| vec![0.0; m]);
                st.done
                    .get_mut(n)
                    .expect("a matched parameter")
                    .push((a.0, v));
            }
        }
        if let Some(sink) = st.sink.as_mut() {
            sink.write(&mut st.done)?;
        }
        Ok(())
    }

    /// Ends the gradient: closes its stores, and returns the in-memory
    /// result, per matched parameter its records ascending, each `(time,
    /// values)` (a `const` parameter's one record with time NaN); empty
    /// when the records were written to stores.
    pub(crate) fn finish(&self) -> Result<ForcingGradient, Error> {
        let mut st = self.state.lock().expect("forcing adjoint");
        if let Some(sink) = st.sink.take() {
            sink.close()?;
            return Ok(BTreeMap::new());
        }
        let mut out = BTreeMap::new();
        for n in &self.names {
            let mut recs = std::mem::take(st.done.get_mut(n).expect("a matched parameter"));
            recs.sort_by(|a, b| a.0.total_cmp(&b.0));
            for r in &mut recs {
                if r.0 == CONST_RECORD {
                    r.0 = f64::NAN;
                }
            }
            out.insert(n.clone(), recs);
        }
        Ok(out)
    }
}

/// A forcing gradient held in memory: per matched parameter, its records
/// ascending, each `(time in model seconds, values over the declared shape
/// without the record axis, column-major)`; a `const` parameter's one
/// record has time NaN.
pub type ForcingGradient = BTreeMap<String, Vec<(f64, Vec<f64>)>>;

// ---------------------------------------------------------------------------
// Zarr stores (spec/run-config.md §7.2)

#[cfg(all(feature = "zarr-output", not(target_arch = "wasm32")))]
use zarr_sink::{open_sink, Sink};

#[cfg(not(all(feature = "zarr-output", not(target_arch = "wasm32"))))]
struct Sink;

#[cfg(not(all(feature = "zarr-output", not(target_arch = "wasm32"))))]
impl Sink {
    fn write(&mut self, _: &mut BTreeMap<String, Vec<(f64, Vec<f64>)>>) -> Result<(), Error> {
        Ok(())
    }
    fn close(self) -> Result<(), Error> {
        Ok(())
    }
}

#[cfg(not(all(feature = "zarr-output", not(target_arch = "wasm32"))))]
fn open_sink(
    _: &Value,
    _: &ForcingAdjoint,
    _: &BTreeMap<String, (Vec<String>, String)>,
) -> Result<Sink, Error> {
    Err(Error::Unimplemented(
        "adjoint.output writes forcing gradients to Zarr stores, and this build of earthsci-integrator has no Zarr output: build it with the `zarr-output` feature".into(),
    ))
}

#[cfg(all(feature = "zarr-output", not(target_arch = "wasm32")))]
mod zarr_sink {
    use super::*;
    use earthsci_integrator_planner::output::node_name;
    use earthsciio::{
        RecordArrays, Region, Role, StreamDType, StreamSchema, StreamVar, TimeMode, TypedArray,
        WriteCoord, ZarrStreamWriter,
    };
    use ndarray::{ArrayViewD, IxDyn, ShapeBuilder};
    use serde_json::{json, Map};
    use std::collections::{BTreeSet, HashMap};
    use zarrs::filesystem::FilesystemStore;

    /// One store: a data source's matched parameters, its time axis (the
    /// records some parameter is given), and the records completed so far
    /// but not yet written. A record is written once every parameter given
    /// it has completed it; the others are NaN.
    struct Store {
        path: std::path::PathBuf,
        params: Vec<String>,
        times: Vec<f64>,
        given: BTreeMap<String, BTreeSet<Key>>,
        nodes: BTreeMap<String, String>,
        /// Each parameter's record shape (its buffer's without the record
        /// axis).
        shapes: BTreeMap<String, Vec<usize>>,
        statics: BTreeSet<String>,
        pending: BTreeMap<Key, BTreeMap<String, Vec<f64>>>,
        writer: ZarrStreamWriter<FilesystemStore>,
    }

    pub(crate) struct Sink {
        stores: Vec<Store>,
        /// The store of each parameter, by index in `stores`.
        of: HashMap<String, usize>,
    }

    fn io(path: &std::path::Path, e: impl std::fmt::Display) -> Error {
        Error::Run(format!("forcing gradient store {}: {e}", path.display()))
    }

    /// Column-major `v` of shape `shape` in row-major order, as EarthSciIO
    /// takes it.
    fn row_major(v: &[f64], shape: &[usize]) -> Vec<f64> {
        ArrayViewD::from_shape(IxDyn(shape).f(), v)
            .expect("a record's shape")
            .as_standard_layout()
            .iter()
            .copied()
            .collect()
    }

    pub(crate) fn open_sink(
        go: &Value,
        a: &ForcingAdjoint,
        meta: &BTreeMap<String, (Vec<String>, String)>,
    ) -> Result<Sink, Error> {
        let root = std::path::PathBuf::from(go["path"].as_str().unwrap_or_default());
        let time_units = go["time_units"].as_str().unwrap_or_default().to_string();
        let pending = &a.state.lock().expect("forcing adjoint").pending;
        let mut stores = Vec::new();
        let mut of = HashMap::new();
        let mut srcs: Vec<(&String, &Value)> =
            go["stores"].as_object().into_iter().flatten().collect();
        srcs.sort_by(|x, y| x.0.cmp(y.0));
        for (_, st) in srcs {
            let path = root.join(st["path"].as_str().unwrap_or_default());
            if path.exists() {
                return Err(Error::Config(format!(
                    "forcing gradient store {} exists (spec/run-config.md §7.2)",
                    path.display()
                )));
            }
            let mut params: Vec<String> = st["parameters"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter(|n| a.wants(n))
                .map(str::to_string)
                .collect();
            params.sort();
            if params.is_empty() {
                continue;
            }
            let given: BTreeMap<String, BTreeSet<Key>> = params
                .iter()
                .map(|n| {
                    let g = pending[n]
                        .iter()
                        .map(|&(_, a)| a)
                        .filter(|k| k.0 != CONST_RECORD)
                        .collect();
                    (n.clone(), g)
                })
                .collect();
            let times: Vec<f64> = given
                .values()
                .flatten()
                .copied()
                .collect::<BTreeSet<Key>>()
                .into_iter()
                .map(|k| k.0)
                .collect();
            let statics: BTreeSet<String> = params
                .iter()
                .filter(|n| {
                    a.anchors[*n]
                        .first()
                        .is_some_and(|ts| ts == &[CONST_RECORD])
                })
                .cloned()
                .collect();
            let nodes: BTreeMap<String, String> =
                params.iter().map(|n| (n.clone(), node_name(n))).collect();
            let drop_record = |n: &String| usize::from(a.records[n] == 2);
            let shapes: BTreeMap<String, Vec<usize>> = params
                .iter()
                .map(|n| (n.clone(), a.shapes[n][drop_record(n)..].to_vec()))
                .collect();
            let dimnames: BTreeMap<String, Vec<String>> = params
                .iter()
                .map(|n| {
                    let d = &meta[n].0;
                    (n.clone(), d[drop_record(n).min(d.len())..].to_vec())
                })
                .collect();
            let mut dimlen: BTreeMap<String, usize> = BTreeMap::new();
            for n in &params {
                for (d, &l) in dimnames[n].iter().zip(&shapes[n]) {
                    if *dimlen.entry(node_name(d)).or_insert(l) != l {
                        return Err(Error::Config(format!(
                            "forcing gradient store {}: dimension {d} has two lengths among its parameters",
                            path.display()
                        )));
                    }
                }
            }
            let dims: Vec<(String, usize)> = std::iter::once(("time".to_string(), times.len()))
                .chain(dimlen.iter().map(|(d, &l)| (d.clone(), l)))
                .collect();
            let chunks: BTreeMap<String, usize> = dims
                .iter()
                .map(|(d, l)| (d.clone(), if d == "time" { 1 } else { (*l).clamp(1, 64) }))
                .collect();
            let var = |n: &String| {
                let mut attrs = Map::new();
                attrs.insert("model_variable".into(), json!(n));
                attrs.insert("per_unit_of".into(), json!(meta[n].1));
                attrs.insert("records_per_sample".into(), json!(a.records[n]));
                attrs.insert("absent_record_fill".into(), json!("NaN"));
                let space = dimnames[n].iter().map(|d| node_name(d));
                StreamVar {
                    name: nodes[n].clone(),
                    dims: if statics.contains(n) {
                        space.collect()
                    } else {
                        std::iter::once("time".to_string()).chain(space).collect()
                    },
                    dtype: StreamDType::F64,
                    attrs,
                }
            };
            let schema = StreamSchema {
                dims,
                time_dim: "time".into(),
                chunk_shape: chunks.clone(),
                shard_shape: chunks,
                coords: vec![WriteCoord {
                    name: "time".into(),
                    values: vec![],
                    attrs: Map::from_iter([("units".to_string(), json!(time_units))]),
                }],
                vars: params
                    .iter()
                    .filter(|n| !statics.contains(*n))
                    .map(var)
                    .collect(),
                statics: params
                    .iter()
                    .filter(|n| statics.contains(*n))
                    .map(var)
                    .collect(),
                time_mode: TimeMode::Indexed {
                    n_records: times.len(),
                    times: times.clone(),
                },
                group_attrs: Map::new(),
                profile: "diagnostic".into(),
            };
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| io(&path, e))?;
            }
            std::fs::create_dir_all(&path).map_err(|e| io(&path, e))?;
            let store = Arc::new(FilesystemStore::new(&path).map_err(|e| io(&path, e))?);
            let base = path.to_string_lossy().to_string();
            let writer =
                ZarrStreamWriter::create(store, &base, schema, Role::Single, Region::default())
                    .map_err(|e| io(&path, e))?;
            for n in &params {
                of.insert(n.clone(), stores.len());
            }
            stores.push(Store {
                path,
                params,
                times,
                given,
                nodes,
                shapes,
                statics,
                pending: BTreeMap::new(),
                writer,
            });
        }
        Ok(Sink { stores, of })
    }

    impl Sink {
        /// Writes the records completed since the last call, each once
        /// every parameter given it has it, and drops them.
        pub(crate) fn write(
            &mut self,
            done: &mut BTreeMap<String, Vec<(f64, Vec<f64>)>>,
        ) -> Result<(), Error> {
            for (n, recs) in done.iter_mut() {
                let Some(&i) = self.of.get(n) else {
                    continue;
                };
                let s = &mut self.stores[i];
                for (a, v) in recs.drain(..) {
                    if s.statics.contains(n) {
                        let data = row_major(&v, &s.shapes[n]);
                        s.writer
                            .write_static(&s.nodes[n], TypedArray::F64(&data))
                            .map_err(|e| io(&s.path, e))?;
                    } else {
                        s.pending.entry(Key(a)).or_default().insert(n.clone(), v);
                    }
                }
            }
            for s in &mut self.stores {
                let keys: Vec<Key> = s.pending.keys().rev().copied().collect();
                for a in keys {
                    let parts = &s.pending[&a];
                    let ready = s
                        .params
                        .iter()
                        .all(|n| !s.given[n].contains(&a) || parts.contains_key(n));
                    if !ready {
                        continue;
                    }
                    let parts = s.pending.remove(&a).expect("a pending record");
                    let data: Vec<(String, Vec<f64>)> = s
                        .params
                        .iter()
                        .filter(|n| !s.statics.contains(*n))
                        .map(|n| {
                            let shape = &s.shapes[n];
                            let v = match parts.get(n) {
                                Some(v) => row_major(v, shape),
                                None => vec![f64::NAN; shape.iter().product()],
                            };
                            (s.nodes[n].clone(), v)
                        })
                        .collect();
                    let arrays: RecordArrays<'_> = data
                        .iter()
                        .map(|(node, v)| (node.clone(), TypedArray::F64(v)))
                        .collect();
                    let i = s.times.partition_point(|&x| x < a.0);
                    s.writer
                        .write_record_at(i as u64, a.0, &arrays)
                        .map_err(|e| io(&s.path, e))?;
                    s.writer.flush().map_err(|e| io(&s.path, e))?;
                }
            }
            Ok(())
        }

        pub(crate) fn close(self) -> Result<(), Error> {
            for s in self.stores {
                if !s.pending.is_empty() {
                    let ts: Vec<f64> = s.pending.keys().map(|k| k.0).collect();
                    return Err(Error::Run(format!(
                        "forcing gradient store {}: records {ts:?} were never complete",
                        s.path.display()
                    )));
                }
                let path = s.path.clone();
                s.writer.close(&[]).map_err(|e| io(&path, e))?;
            }
            Ok(())
        }
    }
}

#[test]
fn forcing_accumulators_are_initialized_before_add() {
    let registry = Arc::new(ForcingAdjointRegistry {
        records: BTreeMap::from([("temp".into(), 1)]),
        shapes: BTreeMap::from([("temp".into(), vec![1])]),
        info: Some(Arc::new(|_, _| {
            Ok(RecordInfo {
                anchors: BTreeMap::from([("temp".into(), vec![vec![0.0]])]),
                meta: BTreeMap::new(),
            })
        })),
        ..Default::default()
    });
    let names = ["temp".into()];
    let epochs = registry.epochs(&names, &[0.0]).unwrap();
    let guard = registry.start(&names, &[0.0], &epochs).unwrap();
    let adj = &guard.adjoint;
    assert!(adj.state.lock().unwrap().acc["temp"].is_empty());
    adj.add("temp", 0, &[2.0], None);
    adj.add("temp", 0, &[3.0], None);
    assert_eq!(adj.state.lock().unwrap().acc["temp"][&Key(0.0)], [5.0]);
}
