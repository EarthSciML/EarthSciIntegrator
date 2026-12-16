//! Restart files: a forward run split across processes (spec/tape.md §6,
//! spec/run-config.md §7.3, D198).
//!
//! A restart file is a checkpoint (spec/tape.md §4) written to disk at a
//! restart time, with what a resumed run needs besides it: the step counts
//! so far, each output stream's record count, and enough of the run's
//! identity to refuse a file written by another run. A run resumed from it
//! continues bitwise as the uninterrupted run (D10).

use crate::tape::Checkpoint;
use crate::{Error, Scalar};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The `format` of a restart file.
pub const FORMAT: &str = "earthsci-integrator-restart";
/// The version of the restart-file layout this implementation writes and reads.
pub const VERSION: u32 = 1;

/// A run's restarts, from the plan's resolved `restart` (spec/plan.md §7.3).
#[derive(Debug, Clone, PartialEq)]
pub struct RestartSpec {
    /// The directory the restart files are written to.
    pub path: PathBuf,
    /// The restart times, ascending: the macro-step boundaries at which a
    /// restart file is written.
    pub times: Vec<f64>,
    /// Where the run starts, when it resumes.
    pub from: Option<RestartFrom>,
    /// The plan's identity (see [`plan_sha256`]), set by the runtime when
    /// it loads a plan; `None` for a run config built without one.
    pub plan_sha256: Option<String>,
}

/// Where a resumed run starts.
#[derive(Debug, Clone, PartialEq)]
pub enum RestartFrom {
    /// The restart file of the latest macro step in the restart directory;
    /// the run starts at `t0` when the directory holds none.
    Latest,
    /// One restart file.
    File(PathBuf),
}

impl RestartSpec {
    /// Reads the plan's `restart` object: `path` (absolute), `times`
    /// (ascending) and an optional `from` (`"latest"` or an absolute path),
    /// with the `plan_sha256` the runtime adds when it loads the plan.
    pub fn from_plan(v: &Value) -> Result<Self, Error> {
        let bad = |m: &str| Error::Config(format!("plan restart: {m}"));
        let obj = v.as_object().ok_or_else(|| bad("expected an object"))?;
        if let Some(k) = obj
            .keys()
            .find(|k| !["path", "times", "from", "plan_sha256"].contains(&k.as_str()))
        {
            return Err(bad(&format!("unknown key {k:?}")));
        }
        let path = PathBuf::from(
            obj.get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("expected a path"))?,
        );
        if !path.is_absolute() {
            return Err(bad("expected an absolute path (the planner resolves it)"));
        }
        let times = obj
            .get("times")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("expected times"))?
            .iter()
            .map(|t| t.as_f64().ok_or_else(|| bad("a time is not a number")))
            .collect::<Result<Vec<f64>, _>>()?;
        if times.is_empty() || times.windows(2).any(|w| w[0] >= w[1]) {
            return Err(bad("expected ascending times"));
        }
        let from = match obj.get("from") {
            None => None,
            Some(Value::String(s)) if s == "latest" => Some(RestartFrom::Latest),
            Some(Value::String(s)) if Path::new(s).is_absolute() => {
                Some(RestartFrom::File(PathBuf::from(s)))
            }
            Some(other) => return Err(bad(&format!("from {other}"))),
        };
        let plan_sha256 = match obj.get("plan_sha256") {
            None => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(other) => return Err(bad(&format!("plan_sha256 {other}"))),
        };
        Ok(RestartSpec {
            path,
            times,
            from,
            plan_sha256,
        })
    }

    /// Whether `t` is a restart time, bit for bit.
    pub fn is_restart_time(&self, t: f64) -> bool {
        self.times.binary_search_by(|x| x.total_cmp(&t)).is_ok()
    }

    /// The restart file the run starts from, if any: `from`'s file, or
    /// the latest in the directory for `from: "latest"` (none when the
    /// directory holds none, or does not exist yet).
    pub fn start_file(&self) -> Result<Option<PathBuf>, Error> {
        match &self.from {
            None => Ok(None),
            Some(RestartFrom::File(f)) => Ok(Some(f.clone())),
            Some(RestartFrom::Latest) => Ok(list(&self.path)?.pop().map(|(_, p)| p)),
        }
    }
}

/// The identity of a plan for restart files (spec/tape.md §6): the hex
/// SHA-256 of `plan.json`'s content without what may differ between the
/// jobs of one run, `restart.from` and the run config's file hash
/// (`inputs.run_config.sha256`, which changes with `from`). The rest is
/// kept: the model's hash, the resolved schedule with its methods and
/// tolerances, the step, the outputs, the restart directory and times, and
/// each derived document's hash.
pub fn plan_sha256(plan: &Value) -> String {
    let mut plan = plan.clone();
    if let Some(r) = plan.get_mut("restart").and_then(Value::as_object_mut) {
        r.remove("from");
        r.remove("plan_sha256");
    }
    if let Some(r) = plan
        .pointer_mut("/inputs/run_config")
        .and_then(Value::as_object_mut)
    {
        r.remove("sha256");
    }
    let bytes = serde_json::to_vec(&plan).expect("a JSON value serializes");
    sha256_hex(&bytes)
}

/// The identity of a run's start (spec/tape.md §6): the hex SHA-256 of the
/// bits of its initial state and parameters, which a caller gives the run.
pub fn start_sha256<T: Scalar>(u0: &[T], p: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(16 + 8 * (u0.len() + p.len()));
    bytes.extend((u0.len() as u64).to_le_bytes());
    for x in u0 {
        bytes.extend(x.to_bits_u64().to_le_bytes());
    }
    bytes.extend((p.len() as u64).to_le_bytes());
    for x in p {
        bytes.extend(x.to_bits().to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// How many records an output stream holds after its sample at `t`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SinkPosition {
    /// The store's path.
    pub path: PathBuf,
    /// The group within it (`""` for the root).
    pub group: String,
    /// Committed records, the initial one included.
    pub records: u64,
}

/// A restart file's contents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestartFile<T> {
    /// [`FORMAT`].
    pub format: String,
    /// [`VERSION`].
    pub version: u32,
    /// The spec version of the run that wrote it.
    pub esm_integrator: String,
    /// The state's element type (`"f32"`, `"f64"`).
    pub element_type: String,
    /// The run's interval, which must be the resuming run's bit for bit.
    pub tspan: (f64, f64),
    /// The fixed macro step (NaN under `step.limits`).
    pub macro_dt: f64,
    /// Each leaf's node id and method, in schedule order.
    pub algs: Vec<(String, String)>,
    /// The restart times of the run that wrote it.
    pub times: Vec<f64>,
    /// The plan's identity ([`plan_sha256`]), `None` for a run without a plan.
    pub plan_sha256: Option<String>,
    /// The compiler used for plan documents. Older files imply `native`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiler: Option<String>,
    /// The initial state's and parameters' identity ([`start_sha256`]).
    pub start_sha256: String,
    /// The checkpoint at the restart time (spec/tape.md §4).
    pub checkpoint: Checkpoint<T>,
    /// Accepted and rejected steps and right-hand-side calls before it.
    pub accepted: u64,
    pub rejected: u64,
    pub rhs_calls: u64,
    /// Each output stream's record count at the restart time.
    pub sinks: Vec<SinkPosition>,
}

/// The file name of the restart taken at the start of macro step `k`.
pub fn file_name(k: usize) -> String {
    format!("restart_{k:010}.msgpack")
}

fn index_of(name: &str) -> Option<usize> {
    let digits = name.strip_prefix("restart_")?.strip_suffix(".msgpack")?;
    (digits.len() == 10 && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| digits.parse().ok())
        .flatten()
}

/// The restart files in `dir`, by macro step ascending; empty when `dir`
/// does not exist.
pub fn list(dir: &Path) -> Result<Vec<(usize, PathBuf)>, Error> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(Error::Run(format!(
                "restart directory {}: {e}",
                dir.display()
            )))
        }
    };
    let mut out = Vec::new();
    for e in entries {
        let e = e.map_err(|e| Error::Run(format!("restart directory {}: {e}", dir.display())))?;
        if let Some(k) = e.file_name().to_str().and_then(index_of) {
            out.push((k, e.path()));
        }
    }
    out.sort();
    Ok(out)
}

/// Writes `file` into `dir` as [`file_name`] of its macro step: to a
/// temporary file first, synced, then renamed, so a process killed while
/// writing leaves the earlier restarts intact and no partial file under a
/// restart name.
pub fn write<T: Scalar>(dir: &Path, file: &RestartFile<T>) -> Result<PathBuf, Error> {
    let k = file.checkpoint.macro_index;
    let err = |e: &dyn std::fmt::Display| {
        Error::Run(format!("writing restart {k} in {}: {e}", dir.display()))
    };
    std::fs::create_dir_all(dir).map_err(|e| err(&e))?;
    let bytes = rmp_serde::to_vec_named(file).map_err(|e| err(&e))?;
    let target = dir.join(file_name(k));
    let tmp = dir.join(format!(".{}.tmp", file_name(k)));
    {
        let mut f = std::fs::File::create(&tmp).map_err(|e| err(&e))?;
        f.write_all(&bytes).map_err(|e| err(&e))?;
        f.sync_all().map_err(|e| err(&e))?;
    }
    std::fs::rename(&tmp, &target).map_err(|e| err(&e))?;
    #[cfg(unix)]
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(target)
}

/// Reads a restart file and checks its format, version, spec version and
/// element type.
pub fn read<T: Scalar>(path: &Path) -> Result<RestartFile<T>, Error> {
    let err =
        |e: &dyn std::fmt::Display| Error::Config(format!("restart file {}: {e}", path.display()));
    let bytes = std::fs::read(path).map_err(|e| err(&e))?;
    let file: RestartFile<T> = rmp_serde::from_slice(&bytes).map_err(|e| err(&e))?;
    if file.format != FORMAT || file.version != VERSION {
        return Err(err(&format!(
            "format {} version {}; this implementation reads {FORMAT} version {VERSION}",
            file.format, file.version
        )));
    }
    if file.esm_integrator != crate::SPEC_VERSION {
        return Err(err(&format!(
            "written under esm_integrator {}; this implementation is {}",
            file.esm_integrator,
            crate::SPEC_VERSION
        )));
    }
    if file.element_type != T::NAME {
        return Err(err(&format!(
            "its state is {}, this run's {}",
            file.element_type,
            T::NAME
        )));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::LeafPersist;
    use std::collections::HashMap;

    #[test]
    fn round_trip_is_bitwise_and_latest_is_the_largest_step() {
        let dir = std::env::temp_dir().join(format!("esi-restart-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(list(&dir).unwrap().is_empty());
        let cp = |k: usize| Checkpoint {
            macro_index: k,
            t: 0.1 * k as f64,
            u: vec![1.0 / 3.0, -0.0, f64::MIN_POSITIVE],
            leaves: vec![LeafPersist::new(None)],
            p: vec![2.0_f64.sqrt()],
            every: HashMap::from([("rad".to_string(), 0.1 + 0.2)]),
        };
        let file = |k| RestartFile {
            format: FORMAT.into(),
            version: VERSION,
            esm_integrator: crate::SPEC_VERSION.into(),
            element_type: "f64".into(),
            tspan: (0.0, 1.0),
            macro_dt: 0.1,
            algs: vec![("root".into(), "Euler".into())],
            times: vec![0.5, 1.0],
            plan_sha256: Some("ab".into()),
            compiler: Some("native".into()),
            start_sha256: start_sha256(&[1.0_f64], &[2.0]),
            checkpoint: cp(k),
            accepted: 7,
            rejected: 1,
            rhs_calls: 99,
            sinks: vec![SinkPosition {
                path: "/x.zarr".into(),
                group: "a".into(),
                records: 3,
            }],
        };
        for k in [9, 10, 2] {
            write(&dir, &file(k)).unwrap();
        }
        std::fs::write(dir.join("restart_12.msgpack"), b"not a restart").unwrap();
        let ks: Vec<_> = list(&dir).unwrap().into_iter().map(|x| x.0).collect();
        assert_eq!(ks, [2, 9, 10]);
        let spec = RestartSpec {
            path: dir.clone(),
            times: vec![1.0],
            from: Some(RestartFrom::Latest),
            plan_sha256: None,
        };
        let latest = spec.start_file().unwrap().unwrap();
        let back: RestartFile<f64> = read(&latest).unwrap();
        assert!(back.checkpoint.bitwise_eq(&cp(10)));
        assert_eq!(back.sinks, file(10).sinks);
        assert_eq!((back.accepted, back.rejected, back.rhs_calls), (7, 1, 99));
        assert!(read::<f32>(&latest).is_err());
        // Another spec version is refused.
        let mut other = file(11);
        other.esm_integrator = "0.0.0".into();
        let path = write(&dir, &other).unwrap();
        let err = read::<f64>(&path).unwrap_err().to_string();
        assert!(err.contains("esm_integrator 0.0.0"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A restart file of a run past its first steps: adaptive leaves'
    /// controller histories, a shard-scoped leaf's units, composition and
    /// signal, a leaf's held tendencies and two `every` nodes. It reads
    /// back bitwise, and two files of the same checkpoint are the same
    /// bytes whatever order its `every` map holds its nodes in.
    #[test]
    fn a_filled_checkpoint_round_trips_on_disk_byte_for_byte() {
        use earthsci_integrator_solvers::controller::ControllerState;
        let dir = std::env::temp_dir().join(format!("esi-restart-filled-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ctrl = |e: f64| ControllerState {
            eold: e,
            pid_eps: [e / 3.0, -e / 7.0],
            accepted_any: true,
            reject_last: false,
            reject_more: false,
        };
        let unit = |c: f64| LeafPersist {
            proposal: Some(c * 1e-3),
            ..LeafPersist::new(Some(ctrl(c)))
        };
        let shard_leaf = LeafPersist {
            proposal: Some(0.0125),
            ctrl: Some(ctrl(0.7)),
            units: vec![unit(0.1), unit(0.3)],
            shards: vec![vec![0, 2], vec![1, 3]],
            signal: vec![0.5, f64::EPSILON, -0.0, 1.0 / 3.0],
            signal_step: Some(4),
            recorded: vec![vec![0, 2], vec![1, 3]],
            held: vec![],
        };
        let held_leaf = LeafPersist {
            proposal: Some(1.0 / 7.0),
            held: vec![Some(vec![-1.5e-300, 2.0_f64.sqrt()]), None],
            ..LeafPersist::new(Some(ctrl(0.9)))
        };
        let every = |order: &[(&str, f64)]| {
            let mut m = HashMap::new();
            for (k, v) in order {
                m.insert(k.to_string(), *v);
            }
            m
        };
        let cp = |every: HashMap<String, f64>| Checkpoint {
            macro_index: 4,
            t: 0.4,
            u: vec![0.1_f64 + 0.2, -1e-310, 7.0],
            leaves: vec![
                shard_leaf.clone(),
                held_leaf.clone(),
                LeafPersist::new(None),
            ],
            p: vec![0.25, -3.0],
            every,
        };
        let file = |cp: Checkpoint<f64>| RestartFile {
            format: FORMAT.into(),
            version: VERSION,
            esm_integrator: crate::SPEC_VERSION.into(),
            element_type: "f64".into(),
            tspan: (0.0, 1.0),
            macro_dt: 0.1,
            algs: vec![
                ("chem".into(), "Rodas4".into()),
                ("adv".into(), "SSPRK33".into()),
            ],
            times: vec![0.2, 0.4],
            plan_sha256: Some("0123".into()),
            compiler: Some("native".into()),
            start_sha256: "4567".into(),
            checkpoint: cp,
            accepted: 12,
            rejected: 2,
            rhs_calls: 140,
            sinks: vec![],
        };
        let a = cp(every(&[("rad", 0.3), ("photolysis", 0.2)]));
        let b = cp(every(&[("photolysis", 0.2), ("rad", 0.3)]));
        let pa = write(&dir.join("a"), &file(a.clone())).unwrap();
        let pb = write(&dir.join("b"), &file(b)).unwrap();
        let bytes = std::fs::read(&pa).unwrap();
        assert_eq!(bytes, std::fs::read(&pb).unwrap());
        let at = |needle: &[u8]| bytes.windows(needle.len()).position(|w| w == needle);
        assert!(at(b"photolysis").unwrap() < at(b"rad").unwrap());
        let back: RestartFile<f64> = read(&pa).unwrap();
        assert!(back.checkpoint.bitwise_eq(&a));
        assert_eq!(back.checkpoint.leaves, a.leaves);
        assert_eq!(back.algs, file(a.clone()).algs);
        assert_eq!((back.accepted, back.rejected, back.rhs_calls), (12, 2, 140));
        assert_eq!(rmp_serde::to_vec_named(&back).unwrap(), bytes);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn plan_identity_ignores_from_and_the_run_config_hash_only() {
        let plan = serde_json::json!({
            "inputs": {"run_config": {"path": "r.json", "sha256": "aa"}, "model": {"sha256": "bb"}},
            "restart": {"path": "/r", "times": [1.0], "from": "latest"},
            "schedule": {"leaf": "x", "reltol": 1e-3},
        });
        let mut same = plan.clone();
        same["inputs"]["run_config"]["sha256"] = "cc".into();
        same["restart"]["from"] = "/r/restart_0000000001.msgpack".into();
        assert_eq!(plan_sha256(&plan), plan_sha256(&same));
        let mut other = plan.clone();
        other["schedule"]["reltol"] = 1e-4.into();
        assert_ne!(plan_sha256(&plan), plan_sha256(&other));
        let mut other = plan.clone();
        other["inputs"]["model"]["sha256"] = "cc".into();
        assert_ne!(plan_sha256(&plan), plan_sha256(&other));
        assert_ne!(
            start_sha256(&[1.0_f64], &[2.0]),
            start_sha256(&[1.0_f64], &[2.5])
        );
    }
}
