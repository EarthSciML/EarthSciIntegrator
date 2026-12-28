//! The tape, checkpoints and the JSON Lines form (spec/tape.md).

use crate::{Error, Scalar};
use earthsci_integrator_solvers::controller::ControllerState;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// A leaf's return code (spec/methods.md §12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Retcode {
    Success,
    MaxIters,
    DtLessThanMin,
    Unstable,
    DtNaN,
    ConvergenceFailure,
    DomainViolation,
}

/// One record of the tape: one invocation of one schedule node, or a macro
/// step (spec/tape.md §2, §5).
///
/// Records are in execution order; a composite node's record (`subcycle`,
/// the macro step) follows the records of the invocations it contains.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "node", rename_all = "lowercase", deny_unknown_fields)]
pub enum TapeRecord {
    Leaf {
        path: String,
        #[serde(with = "num")]
        t: f64,
        #[serde(with = "num")]
        dt: f64,
        /// The accepted steps `(t_n, h_n)`.
        #[serde(with = "num_pairs")]
        steps: Vec<[f64; 2]>,
        accepted: u64,
        rejected: u64,
        retcode: Retcode,
        /// Clips under `domain.on_violation: "clip"` (spec/tape.md §2):
        /// `[k, [i, ...]]` with `k` the 0-based index of the accepted step in
        /// `steps` and the `i` the ascending 0-based indices, into the leaf's
        /// state vector, of the DOFs that step clipped. Steps that clipped
        /// nothing are omitted, and the key when nothing clipped.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        clips: Vec<(usize, Vec<usize>)>,
        /// Under `dt_scope: cell`, each cell's accepted and rejected counts,
        /// in canonical cell order, in place of `steps`; under `shard`, each
        /// shard's steps and counts, and its cells when §11 lists them
        /// (spec/partitioning.md §11).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cells: Option<UnitCounts>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shards: Option<Vec<ShardRecord>>,
    },
    Subcycle {
        path: String,
        #[serde(with = "num")]
        t: f64,
        #[serde(with = "num")]
        dt: f64,
        /// Number of substeps.
        n: usize,
        /// With `group` or `tolerance` (D196), each group's number of
        /// substeps, in group order; `n` is their sum.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        groups: Option<Vec<usize>>,
    },
    Map {
        path: String,
        #[serde(with = "num")]
        t: f64,
        #[serde(with = "num")]
        dt: f64,
        /// The map's recorded discrete decisions.
        mask: Vec<u8>,
        /// Evaluation time when it differs from the interval start `t`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        eval_time: Option<f64>,
    },
    Macro {
        path: String,
        #[serde(with = "num")]
        t: f64,
        #[serde(with = "num")]
        dt: f64,
        /// The reason for the macro step's size (spec/run-config.md §5).
        reason: String,
    },
    /// A `solve` invocation (spec/tape.md §2, §5): the converged unknowns in
    /// the plan's DOF order, the iterations of the attempt that converged,
    /// the `recover` actions taken, and the active set per bounded unknown.
    Solve {
        path: String,
        #[serde(with = "num")]
        t: f64,
        #[serde(with = "num")]
        dt: f64,
        z: Vec<f64>,
        iterations: usize,
        recover: Vec<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        active: BTreeMap<String, ActiveSet>,
        /// A relax method's `last_pass` observeds (D221): each target's
        /// observed at the elements the node sets (in a subcycle's group
        /// the group's, else all), in the targets' code-point order.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        last_pass: Vec<f64>,
    },
}

/// One bounded unknown's active set (spec/tape.md §2): element indices,
/// 0-based within the unknown, at the lower and the upper bound, and the
/// degenerate ones among them; an empty list is omitted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActiveSet {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lower: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub upper: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degenerate: Vec<usize>,
}

impl TapeRecord {
    /// The invocation path (spec/tape.md §1).
    pub fn path(&self) -> &str {
        match self {
            TapeRecord::Leaf { path, .. }
            | TapeRecord::Subcycle { path, .. }
            | TapeRecord::Map { path, .. }
            | TapeRecord::Macro { path, .. }
            | TapeRecord::Solve { path, .. } => path,
        }
    }

    /// Bitwise equality: like `==`, but numbers compare by their bits, so
    /// `0.0` and `-0.0` differ and NaNs with equal bits are equal.
    pub fn bitwise_eq(&self, other: &TapeRecord) -> bool {
        use TapeRecord as R;
        let b = |x: &f64, y: &f64| x.to_bits() == y.to_bits();
        match (self, other) {
            (
                R::Leaf {
                    path,
                    t,
                    dt,
                    steps,
                    accepted,
                    rejected,
                    retcode,
                    clips,
                    cells,
                    shards,
                },
                R::Leaf {
                    path: path2,
                    t: t2,
                    dt: dt2,
                    steps: steps2,
                    accepted: accepted2,
                    rejected: rejected2,
                    retcode: retcode2,
                    clips: clips2,
                    cells: cells2,
                    shards: shards2,
                },
            ) => {
                path == path2
                    && b(t, t2)
                    && b(dt, dt2)
                    && steps.len() == steps2.len()
                    && steps
                        .iter()
                        .zip(steps2)
                        .all(|(x, y)| b(&x[0], &y[0]) && b(&x[1], &y[1]))
                    && accepted == accepted2
                    && rejected == rejected2
                    && retcode == retcode2
                    && clips == clips2
                    && cells == cells2
                    && shards.as_ref().map(|v| {
                        v.iter()
                            .map(|r| {
                                (
                                    &r.cells,
                                    r.steps
                                        .iter()
                                        .map(|s| [s[0].to_bits(), s[1].to_bits()])
                                        .collect::<Vec<_>>(),
                                    r.accepted,
                                    r.rejected,
                                )
                            })
                            .collect::<Vec<_>>()
                    }) == shards2.as_ref().map(|v| {
                        v.iter()
                            .map(|r| {
                                (
                                    &r.cells,
                                    r.steps
                                        .iter()
                                        .map(|s| [s[0].to_bits(), s[1].to_bits()])
                                        .collect::<Vec<_>>(),
                                    r.accepted,
                                    r.rejected,
                                )
                            })
                            .collect::<Vec<_>>()
                    })
            }
            (
                R::Subcycle {
                    path,
                    t,
                    dt,
                    n,
                    groups,
                },
                R::Subcycle {
                    path: path2,
                    t: t2,
                    dt: dt2,
                    n: n2,
                    groups: groups2,
                },
            ) => path == path2 && b(t, t2) && b(dt, dt2) && n == n2 && groups == groups2,
            (
                R::Map {
                    path,
                    t,
                    dt,
                    mask,
                    eval_time,
                },
                R::Map {
                    path: path2,
                    t: t2,
                    dt: dt2,
                    mask: mask2,
                    eval_time: eval_time2,
                },
            ) => {
                path == path2
                    && b(t, t2)
                    && b(dt, dt2)
                    && mask == mask2
                    && eval_time.map(f64::to_bits) == eval_time2.map(f64::to_bits)
            }
            (
                R::Macro {
                    path,
                    t,
                    dt,
                    reason,
                },
                R::Macro {
                    path: path2,
                    t: t2,
                    dt: dt2,
                    reason: reason2,
                },
            ) => path == path2 && b(t, t2) && b(dt, dt2) && reason == reason2,
            (
                R::Solve {
                    path,
                    t,
                    dt,
                    z,
                    iterations,
                    recover,
                    active,
                    last_pass,
                },
                R::Solve {
                    path: path2,
                    t: t2,
                    dt: dt2,
                    z: z2,
                    iterations: iterations2,
                    recover: recover2,
                    active: active2,
                    last_pass: last_pass2,
                },
            ) => {
                path == path2
                    && b(t, t2)
                    && b(dt, dt2)
                    && z.len() == z2.len()
                    && z.iter().zip(z2).all(|(x, y)| b(x, y))
                    && iterations == iterations2
                    && recover == recover2
                    && active == active2
                    && last_pass.len() == last_pass2.len()
                    && last_pass.iter().zip(last_pass2).all(|(x, y)| b(x, y))
            }
            _ => false,
        }
    }
}

/// Numbers in the JSON Lines form (spec/tape.md §5): finite ones in shortest
/// round-trip form, non-finite ones as the strings `"NaN"`, `"Infinity"` and
/// `"-Infinity"`, which JSON numbers cannot hold.
mod num {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
        if x.is_finite() {
            s.serialize_f64(*x)
        } else if x.is_nan() {
            s.serialize_str("NaN")
        } else if *x > 0.0 {
            s.serialize_str("Infinity")
        } else {
            s.serialize_str("-Infinity")
        }
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    pub enum Num {
        F(f64),
        S(String),
    }

    impl Num {
        pub fn value<E: serde::de::Error>(self) -> Result<f64, E> {
            match self {
                Num::F(x) => Ok(x),
                Num::S(s) => match s.as_str() {
                    "NaN" => Ok(f64::NAN),
                    "Infinity" => Ok(f64::INFINITY),
                    "-Infinity" => Ok(f64::NEG_INFINITY),
                    o => Err(E::custom(format!("{o:?} is not a number"))),
                },
            }
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Num::deserialize(d)?.value()
    }
}

/// `steps` with the number form of [`num`].
mod num_pairs {
    use super::num::Num;
    use serde::ser::SerializeSeq;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    struct N(f64);

    impl Serialize for N {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            super::num::serialize(&self.0, s)
        }
    }

    pub fn serialize<S: Serializer>(v: &[[f64; 2]], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(v.len()))?;
        for x in v {
            seq.serialize_element(&[N(x[0]), N(x[1])])?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[f64; 2]>, D::Error> {
        Vec::<[Num; 2]>::deserialize(d)?
            .into_iter()
            .map(|[a, b]| Ok([a.value()?, b.value()?]))
            .collect()
    }
}

/// The tape of a run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tape {
    pub records: Vec<TapeRecord>,
    /// The forcing epochs of a run whose gradient is taken with respect to
    /// forcing data (spec/tape.md §2, D286), ascending; empty otherwise.
    pub epochs: Vec<EpochRecord>,
}

/// One forcing epoch on the tape (spec/tape.md §2, D286): its start and,
/// per matched discrete data-fed parameter, the times (model seconds) of
/// the records its buffer holds, in record-axis order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpochRecord {
    #[serde(with = "num")]
    pub t: f64,
    pub records: BTreeMap<String, Vec<f64>>,
}

/// The serialized epochs line (spec/tape.md §5).
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EpochsLine {
    path: String,
    node: String,
    epochs: Vec<EpochRecord>,
}

impl Tape {
    /// The JSON Lines form, one record per line (spec/tape.md §5).
    pub fn to_jsonl(&self) -> String {
        let mut s = String::new();
        if !self.epochs.is_empty() {
            let line = EpochsLine {
                path: "epochs".into(),
                node: "epochs".into(),
                epochs: self.epochs.clone(),
            };
            s.push_str(&serde_json::to_string(&line).expect("tape epochs serialize"));
            s.push('\n');
        }
        for r in &self.records {
            s.push_str(&serde_json::to_string(r).expect("tape record serializes"));
            s.push('\n');
        }
        s
    }

    /// Reads the JSON Lines form back.
    pub fn from_jsonl(text: &str) -> Result<Tape, String> {
        let mut records = Vec::new();
        let mut epochs = Vec::new();
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            if i == 0 && line.contains("\"epochs\"") {
                let v: serde_json::Value =
                    serde_json::from_str(line).map_err(|e| format!("tape line 1: {e}"))?;
                if v["node"] == "epochs" {
                    let e: EpochsLine =
                        serde_json::from_value(v).map_err(|e| format!("tape line 1: {e}"))?;
                    epochs = e.epochs;
                    continue;
                }
            }
            records
                .push(serde_json::from_str(line).map_err(|e| format!("tape line {}: {e}", i + 1))?);
        }
        Ok(Tape { records, epochs })
    }

    /// Records by path.
    pub fn index(&self) -> HashMap<&str, &TapeRecord> {
        self.records.iter().map(|r| (r.path(), r)).collect()
    }

    /// The records of macro step `k`, the macro record last.
    pub fn macro_segment(&self, k: usize) -> &[TapeRecord] {
        let prefix = format!("{k}/");
        let key = k.to_string();
        let start = self
            .records
            .iter()
            .position(|r| r.path().starts_with(&prefix) || r.path() == key)
            .unwrap_or(self.records.len());
        let end = self.records[start..]
            .iter()
            .position(|r| r.path() == key)
            .map(|i| start + i + 1)
            .unwrap_or(self.records.len());
        &self.records[start..end]
    }

    /// Accepted and rejected step counts over all leaf invocations.
    pub fn step_counts(&self) -> (u64, u64) {
        step_counts(&self.records)
    }
}

/// [`Tape::step_counts`] of the records of one macro step.
pub(crate) fn step_counts(records: &[TapeRecord]) -> (u64, u64) {
    let mut a = 0;
    let mut r = 0;
    for rec in records {
        if let TapeRecord::Leaf {
            accepted, rejected, ..
        } = rec
        {
            a += accepted;
            r += rejected;
        }
    }
    (a, r)
}

/// Per-cell counts of a `dt_scope: cell` leaf invocation
/// (spec/partitioning.md §11), in canonical cell order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitCounts {
    pub accepted: Vec<u64>,
    pub rejected: Vec<u64>,
}

/// One shard of a `dt_scope: shard` leaf invocation (spec/partitioning.md
/// §11): its cells when the composition changed, its steps and counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cells: Option<Vec<usize>>,
    #[serde(with = "num_pairs")]
    pub steps: Vec<[f64; 2]>,
    pub accepted: u64,
    pub rejected: u64,
}

/// A leaf's persistent state (spec/methods.md §8.6), part of checkpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeafPersist {
    /// The proposed next step; `None` before the leaf's first step.
    pub proposal: Option<f64>,
    /// The controller's history, for adaptive leaves.
    pub ctrl: Option<ControllerState>,
    /// Under `dt_scope: cell`, each cell's own persistent state, by
    /// canonical cell; under `shard`, each shard's, in the order of the
    /// leaf's current composition, which `shards` holds (cells ascending).
    /// Empty under `global` and before a scoped leaf's first invocation
    /// (spec/partitioning.md §2.3, §2.4, §11).
    pub units: Vec<LeafPersist>,
    /// Under `dt_scope: shard`, the current composition.
    pub shards: Vec<Vec<usize>>,
    /// Under `dt_scope: shard`, the re-sharding signal `R_c` of each cell
    /// (spec/partitioning.md §6.2), summed over the step attempts of the
    /// macro step `signal_step`, in attempt order; empty before the leaf's
    /// first invocation.
    pub signal: Vec<f64>,
    /// The macro step `signal` sums over.
    pub signal_step: Option<usize>,
    /// Under `dt_scope: shard`, each shard's cells at its last tape record,
    /// by shard: a record lists a shard's cells only on its first record or
    /// when they changed since (spec/partitioning.md §11).
    pub recorded: Vec<Vec<usize>>,
    /// Each held frozen entry's tendency over the leaf's DOFs (spec/run-config.md
    /// §4.6, D145), by entry; `None` before its first firing.
    pub held: Vec<Option<Vec<f64>>>,
}

impl LeafPersist {
    /// The state of a fresh run.
    pub fn new(ctrl: Option<ControllerState>) -> Self {
        LeafPersist {
            proposal: None,
            ctrl,
            units: Vec::new(),
            shards: Vec::new(),
            signal: Vec::new(),
            signal_step: None,
            recorded: Vec::new(),
            held: Vec::new(),
        }
    }

    /// Bitwise equality of the persistent state.
    pub fn bitwise_eq(&self, o: &LeafPersist) -> bool {
        let b = |x: f64| x.to_bits();
        let ob = |x: Option<f64>| x.map(f64::to_bits);
        let cs = |c: &Option<ControllerState>| {
            c.map(|c| {
                (
                    (b(c.eold), b(c.pid_eps[0]), b(c.pid_eps[1])),
                    (c.accepted_any, c.reject_last, c.reject_more),
                )
            })
        };
        ob(self.proposal) == ob(o.proposal)
            && cs(&self.ctrl) == cs(&o.ctrl)
            && self.units.len() == o.units.len()
            && self
                .units
                .iter()
                .zip(&o.units)
                .all(|(a, b)| a.bitwise_eq(b))
            && self.shards == o.shards
            && self.signal.len() == o.signal.len()
            && self
                .signal
                .iter()
                .zip(&o.signal)
                .all(|(x, y)| b(*x) == b(*y))
            && self.signal_step == o.signal_step
            && self.recorded == o.recorded
            && self.held.len() == o.held.len()
            && self.held.iter().zip(&o.held).all(|(x, y)| match (x, y) {
                (Some(x), Some(y)) => {
                    x.len() == y.len() && x.iter().zip(y).all(|(a, c)| b(*a) == b(*c))
                }
                (None, None) => true,
                _ => false,
            })
    }
}

/// A checkpoint at a macro-step boundary (spec/tape.md §4).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint<T> {
    /// Index of the macro step that starts here.
    pub macro_index: usize,
    pub t: f64,
    pub u: Vec<T>,
    /// Per ordinary leaf in schedule order, followed by the slow leaf of
    /// each split-explicit node.
    pub leaves: Vec<LeafPersist>,
    /// The parameters the macro step that starts here runs with: the
    /// declared ones, as maps with parameter targets have left them (D146).
    pub p: Vec<f64>,
    /// Per `every` node id, the end of its last firing before this
    /// boundary (an `every` node that has not fired is absent: its window
    /// starts at the run's start). Serialized in id order, so that a
    /// checkpoint written twice is the same bytes (restart files, §6).
    #[serde(serialize_with = "sorted_every")]
    pub every: HashMap<String, f64>,
}

fn sorted_every<S: serde::Serializer>(m: &HashMap<String, f64>, s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(m.iter().collect::<BTreeMap<_, _>>())
}

impl<T: Scalar> Checkpoint<T> {
    /// Bitwise equality of state and leaf states.
    pub fn bitwise_eq(&self, o: &Checkpoint<T>) -> bool {
        self.macro_index == o.macro_index
            && self.t.to_bits() == o.t.to_bits()
            && self.u.len() == o.u.len()
            && self
                .u
                .iter()
                .zip(&o.u)
                .all(|(a, b)| a.to_bits_u64() == b.to_bits_u64())
            && self.leaves.len() == o.leaves.len()
            && self
                .leaves
                .iter()
                .zip(&o.leaves)
                .all(|(a, b)| a.bitwise_eq(b))
            && self.p.len() == o.p.len()
            && self
                .p
                .iter()
                .zip(&o.p)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && self.every.len() == o.every.len()
            && self
                .every
                .iter()
                .all(|(id, t)| o.every.get(id).is_some_and(|s| s.to_bits() == t.to_bits()))
    }
}

/// Run-local scratch storage with one (time, byte offset) entry per boundary.
#[derive(Debug, Clone)]
pub(crate) struct FileCheckpoints {
    file: Arc<Mutex<File>>,
    pub(crate) boundaries: Vec<(f64, u64)>,
}

impl FileCheckpoints {
    pub(crate) fn open(dir: &Path) -> Result<Self, Error> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let file = tempfile::tempfile_in(dir).map_err(|e| {
                Error::Run(format!(
                    "cannot create checkpoints in {}: {e}",
                    dir.display()
                ))
            })?;
            Ok(Self {
                file: Arc::new(Mutex::new(file)),
                boundaries: Vec::new(),
            })
        }
        #[cfg(target_arch = "wasm32")]
        Err(Error::Unimplemented(format!(
            "disk checkpoints are unavailable on wasm32 ({})",
            dir.display()
        )))
    }

    pub(crate) fn push<T: Scalar>(&mut self, cp: &Checkpoint<T>) -> Result<(), Error> {
        let error = |e: &dyn std::fmt::Display| {
            Error::Run(format!("writing checkpoint {}: {e}", cp.macro_index))
        };
        let mut file = self.file.lock().map_err(|e| error(&e))?;
        let offset = file.stream_position().map_err(|e| error(&e))?;
        let mut writer = BufWriter::new(&mut *file);
        rmp_serde::encode::write(&mut writer, cp).map_err(|e| error(&e))?;
        writer.flush().map_err(|e| error(&e))?;
        self.boundaries.push((cp.t, offset));
        Ok(())
    }

    pub(crate) fn read<T: Scalar>(&self, index: usize) -> Result<Checkpoint<T>, Error> {
        let error =
            |e: &dyn std::fmt::Display| Error::Run(format!("reading checkpoint {index}: {e}"));
        let &(_, offset) = self
            .boundaries
            .get(index)
            .ok_or_else(|| error(&"index out of bounds"))?;
        let mut file = self.file.lock().map_err(|e| error(&e))?;
        file.seek(SeekFrom::Start(offset)).map_err(|e| error(&e))?;
        rmp_serde::from_read(BufReader::new(&mut *file)).map_err(|e| error(&e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jsonl_round_trip_is_bitwise() {
        let tape = Tape {
            records: vec![
                TapeRecord::Leaf {
                    path: "0/root.0".into(),
                    t: 0.0,
                    dt: 0.1,
                    steps: vec![[0.0, 0.1 / 3.0], [0.1 / 3.0, 0.1 - 0.1 / 3.0]],
                    accepted: 2,
                    rejected: 1,
                    retcode: Retcode::Success,
                    clips: vec![(1, vec![0, 3])],
                    cells: None,
                    shards: None,
                },
                TapeRecord::Map {
                    path: "0/root.1".into(),
                    t: 0.0,
                    dt: 0.1,
                    mask: vec![],
                    eval_time: Some(0.1 / 3.0),
                },
                TapeRecord::Subcycle {
                    path: "0/root.2".into(),
                    t: 0.0,
                    dt: 0.1,
                    n: 4,
                    groups: None,
                },
                TapeRecord::Macro {
                    path: "0".into(),
                    t: 0.0,
                    dt: 0.1,
                    reason: "step.dt".into(),
                },
            ],
            epochs: Vec::new(),
        };
        let s = tape.to_jsonl();
        assert!(s.starts_with("{\"node\":\"leaf\",\"path\":\"0/root.0\""));
        // spec/tape.md §2: [[k, [i, ...]], ...], omitted when nothing clipped.
        assert!(s.lines().next().unwrap().contains("\"clips\":[[1,[0,3]]]"));
        let no_clip = TapeRecord::Leaf {
            path: "0/root".into(),
            t: 0.0,
            dt: 1.0,
            steps: vec![[0.0, 1.0]],
            accepted: 1,
            rejected: 0,
            retcode: Retcode::Success,
            clips: vec![],
            cells: None,
            shards: None,
        };
        assert!(!serde_json::to_string(&no_clip).unwrap().contains("clips"));
        let back = Tape::from_jsonl(&s).unwrap();
        assert_eq!(back, tape);
        for (a, b) in back.records.iter().zip(&tape.records) {
            assert!(a.bitwise_eq(b));
        }
        assert_eq!(tape.macro_segment(0).len(), 4);
        assert_eq!(tape.step_counts(), (2, 1));
    }

    #[test]
    fn non_finite_numbers_round_trip() {
        let tape = Tape {
            records: vec![
                TapeRecord::Leaf {
                    path: "0/root".into(),
                    t: 0.0,
                    dt: f64::INFINITY,
                    steps: vec![[0.0, f64::NAN], [-0.0, f64::NEG_INFINITY]],
                    accepted: 2,
                    rejected: 0,
                    retcode: Retcode::DtNaN,
                    clips: vec![],
                    cells: None,
                    shards: None,
                },
                TapeRecord::Macro {
                    path: "0".into(),
                    t: f64::NAN,
                    dt: f64::NEG_INFINITY,
                    reason: "step.dt".into(),
                },
            ],
            epochs: Vec::new(),
        };
        let s = tape.to_jsonl();
        assert!(
            s.contains(r#""steps":[[0.0,"NaN"],[-0.0,"-Infinity"]]"#),
            "{s}"
        );
        assert!(s.contains(r#""dt":"Infinity""#), "{s}");
        let back = Tape::from_jsonl(&s).unwrap();
        for (a, b) in back.records.iter().zip(&tape.records) {
            assert!(a.bitwise_eq(b), "{a:?} {b:?}");
            assert!(a.bitwise_eq(a));
        }
        // Bits, not values: 0.0 and -0.0 differ.
        let mut other = tape.records[0].clone();
        if let TapeRecord::Leaf { steps, .. } = &mut other {
            steps[1][0] = 0.0;
        }
        assert!(!other.bitwise_eq(&tape.records[0]));
        assert!(
            Tape::from_jsonl(r#"{"node":"map","path":"0/m","t":"nan","dt":1,"mask":[]}"#).is_err()
        );
    }
}
