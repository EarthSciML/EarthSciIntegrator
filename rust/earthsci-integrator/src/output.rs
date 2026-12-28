//! Planned output sampling and the optional native filesystem adapter.

use crate::{Error, Scalar};
use earthsci_integrator_planner::output::{check_destinations, node_name, valid_group, Output};
use std::collections::{BTreeMap, BTreeSet};

/// Where a state's elements are in the vector a run hands to
/// [`Streams::sample`].
pub(crate) type Places<'a> = dyn Fn(&str) -> std::ops::Range<usize> + 'a;

/// The places of the states whose elements have the sorted names `names`.
pub(crate) fn places(names: &[String]) -> impl Fn(&str) -> std::ops::Range<usize> + '_ {
    |name| {
        names.partition_point(|n| n.as_str() < name)..names.partition_point(|n| n.as_str() <= name)
    }
}

/// Why the output streams could not be reopened at a restart (D198).
pub(crate) enum ResumeError {
    /// A store holds fewer records than the restart needs: records a
    /// crashed machine never wrote to disk. An older restart may do.
    /// Only the filesystem streams construct it.
    #[cfg_attr(
        not(all(feature = "zarr-output", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    Behind(Error),
    /// Any other failure.
    Failed(Error),
}

impl From<Error> for ResumeError {
    fn from(e: Error) -> Self {
        Self::Failed(e)
    }
}

impl From<ResumeError> for Error {
    fn from(e: ResumeError) -> Self {
        match e {
            ResumeError::Behind(e) | ResumeError::Failed(e) => e,
        }
    }
}

pub(crate) fn lands(a: f64, b: f64) -> bool {
    (a - b).abs() <= 100.0 * earthsci_integrator_solvers::scalar::eps_f64(a.abs().max(b.abs()))
}

/// Assign each sink record to an existing stop when it lands within tolerance.
pub(crate) fn merge_stops(
    stops: &mut Vec<f64>,
    output: &mut Output,
    allow_interior: bool,
) -> Result<(), Error> {
    for sink in &mut output.sinks {
        let mut previous = None;
        for time in &mut sink.times {
            let i = stops.partition_point(|&t| t < *time);
            let nearby = &stops[i.saturating_sub(1)..(i + 1).min(stops.len())];
            if let Some(&stop) = nearby
                .iter()
                .filter(|&&t| lands(t, *time))
                .min_by(|&&a, &&b| (a - *time).abs().total_cmp(&(b - *time).abs()))
            {
                *time = stop;
            } else if allow_interior {
                stops.insert(i, *time);
            } else {
                return Err(Error::Config(format!(
                    "sink {} group {:?}: t={time} cannot land on a fixed macro-step boundary",
                    sink.path.display(),
                    sink.group
                )));
            }
            if previous.is_some_and(|p| p >= *time) {
                return Err(Error::Config(format!(
                    "sink {} group {:?}: successive records share a stop at t={time}",
                    sink.path.display(),
                    sink.group
                )));
            }
            previous = Some(*time);
        }
    }
    Ok(())
}

pub(crate) fn validate(
    output: &Output,
    tspan: (f64, f64),
    shapes: &BTreeMap<String, Vec<String>>,
    lengths: &BTreeMap<String, usize>,
) -> Result<(), Error> {
    let bad = |msg: &str| Error::Config(format!("plan output: {msg}"));
    let valid_times = |times: &[f64]| {
        times.iter().all(|t| *t > tspan.0 && *t <= tspan.1) && times.windows(2).all(|w| w[0] < w[1])
    };
    if output.sinks.is_empty() || !valid_times(&output.times) {
        return Err(bad("expected sinks and ascending in-window output times"));
    }
    for s in &output.sinks {
        if !s.path.is_absolute()
            || !valid_group(&s.group)
            || !valid_times(&s.times)
            || s.variables.is_empty()
        {
            return Err(bad(
                "expected an absolute local path, a valid group, times and variables",
            ));
        }
        if s.times.windows(2).any(|w| lands(w[0], w[1])) {
            return Err(bad(
                "successive sink times fall within the same landing tolerance",
            ));
        }
        let mut nodes = BTreeSet::from(["time".to_string()]);
        for (name, axis) in &s.axes {
            if lengths.get(name) != Some(&axis.length)
                || axis.length == 0
                || axis.node != node_name(name)
                || !nodes.insert(axis.node.clone())
                || axis.values.as_ref().is_some_and(|v| v.len() != axis.length)
            {
                return Err(bad(&format!("invalid coordinate axis {name:?}")));
            }
        }
        for (name, var) in &s.variables {
            if shapes.get(name) != Some(&var.axes)
                || var.axes.iter().any(|a| !s.axes.contains_key(a))
                || var.node != node_name(name)
                || !nodes.insert(var.node.clone())
            {
                return Err(bad(&format!("invalid Zarr state layout for {name:?}")));
            }
        }
    }
    check_destinations(&output.sinks).map_err(|e| bad(&e))
}

#[cfg(all(feature = "zarr-output", not(target_arch = "wasm32")))]
mod filesystem {
    use super::*;
    use earthsci_integrator_planner::output::Sink;
    use earthsciio::{
        read_output_manifest, RecordArrays, Region, Role, StreamDType, StreamSchema, StreamVar,
        TimeMode, TypedArray, WriteCoord, ZarrGroupStore, ZarrStreamWriter,
    };
    use ndarray::{ArrayViewD, IxDyn, ShapeBuilder};
    use serde_json::{json, Map, Value};
    use std::fs;
    use std::ops::Range;
    use std::sync::Arc;
    use zarrs::filesystem::FilesystemStore;

    enum Writer {
        Root(ZarrStreamWriter<FilesystemStore>),
        Group(ZarrStreamWriter<ZarrGroupStore<FilesystemStore>>),
    }

    impl Writer {
        fn append(&mut self, t: f64, arrays: &RecordArrays<'_>) -> earthsciio::Result<()> {
            match self {
                Self::Root(w) => {
                    w.write_record(t, arrays)?;
                    w.flush()?;
                }
                Self::Group(w) => {
                    w.write_record(t, arrays)?;
                    w.flush()?;
                }
            }
            Ok(())
        }

        fn close(self) -> earthsciio::Result<()> {
            match self {
                Self::Root(w) => {
                    w.close(&[])?;
                }
                Self::Group(w) => {
                    w.close(&[])?;
                }
            }
            Ok(())
        }
    }
    const CLAIM: &str = ".earthsci-integrator-writer";

    struct Field {
        node: String,
        dofs: Range<usize>,
        shape: Vec<usize>,
    }

    struct Stream<'a> {
        sink: &'a Sink,
        writer: Writer,
        fields: Vec<Field>,
        committed: usize,
    }

    pub(crate) struct Streams<'a> {
        active: Vec<Stream<'a>>,
    }

    fn attrs(key: &str, name: &str) -> Map<String, Value> {
        Map::from_iter([(key.to_string(), json!(name))])
    }

    fn schema(s: &Sink, time_units: &str) -> StreamSchema {
        let time = "time".to_string();
        let dims: Vec<_> = std::iter::once((time.clone(), 0))
            .chain(s.axes.values().map(|a| (a.node.clone(), a.length)))
            .collect();
        let chunks: BTreeMap<_, _> = dims
            .iter()
            .map(|(n, l)| (n.clone(), (*l).clamp(1, 64)))
            .collect();
        let coords = std::iter::once(WriteCoord {
            name: time.clone(),
            values: vec![],
            attrs: attrs("units", time_units),
        })
        .chain(s.axes.iter().filter_map(|(name, a)| {
            let values = a.values.clone()?;
            let mut attrs = a.attrs.clone();
            attrs.insert("model_axis".into(), json!(name));
            Some(WriteCoord {
                name: a.node.clone(),
                values,
                attrs,
            })
        }))
        .collect();
        let vars = s
            .variables
            .iter()
            .map(|(name, v)| {
                let mut attrs = attrs("model_variable", name);
                if let Some(units) = &v.units {
                    attrs.insert("units".into(), json!(units));
                }
                StreamVar {
                    name: v.node.clone(),
                    dims: std::iter::once(time.clone())
                        .chain(v.axes.iter().map(|a| s.axes[a].node.clone()))
                        .collect(),
                    dtype: StreamDType::F64,
                    attrs,
                }
            })
            .collect();
        StreamSchema {
            dims,
            time_dim: time,
            chunk_shape: chunks.clone(),
            shard_shape: chunks,
            coords,
            vars,
            statics: vec![],
            time_mode: TimeMode::Append,
            group_attrs: Map::new(),
            profile: "diagnostic".to_string(),
        }
    }

    fn describe(s: &Sink) -> String {
        format!("{} group {:?}", s.path.display(), s.group)
    }

    fn failure(s: &Sink, time: f64, err: impl std::fmt::Display, prefix: &str) -> Error {
        Error::Run(format!(
            "Zarr output {} at t={time}: {err}; committed records [{prefix}]",
            describe(s)
        ))
    }

    fn preflight(s: &Sink) -> std::io::Result<()> {
        let dest = s.destination();
        for parent in dest.ancestors().take_while(|p| p.starts_with(&s.path)) {
            let meta = parent.join("zarr.json");
            match fs::read(&meta) {
                Ok(bytes) => {
                    let value: Value = serde_json::from_slice(&bytes)?;
                    if value["node_type"] != "group" || value["zarr_format"] != 3 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("{} is not a Zarr v3 group", meta.display()),
                        ));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        for name in s.nodes().filter(|&n| n != "zarr.json").chain([CLAIM]) {
            match fs::symlink_metadata(dest.join(name)) {
                Ok(_) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        format!("existing output stream or node {name:?}"),
                    ))
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Removes the stream this integrator wrote at `s`'s destination, if
    /// any: its arrays and manifest, then its claim. The group's own
    /// `zarr.json`, which the writer rewrites, and any other node stay.
    fn discard(s: &Sink) -> std::io::Result<()> {
        let dest = s.destination();
        if !dest.join(CLAIM).exists() {
            return Ok(());
        }
        for name in s.nodes().filter(|&n| n != "zarr.json") {
            let p = dest.join(name);
            match fs::symlink_metadata(&p) {
                Ok(m) if m.is_dir() => fs::remove_dir_all(&p)?,
                Ok(_) => fs::remove_file(&p)?,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        fs::remove_file(dest.join(CLAIM))
    }

    /// Syncs every file and directory under `dir` to disk.
    fn sync_tree(dir: &std::path::Path) -> std::io::Result<()> {
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in fs::read_dir(&d)? {
                let e = e?;
                let p = e.path();
                if e.file_type()?.is_dir() {
                    stack.push(p);
                } else {
                    fs::File::open(&p)?.sync_all()?;
                }
            }
            fs::File::open(&d)?.sync_all()?;
        }
        Ok(())
    }

    fn fields(s: &Sink, places: &Places<'_>) -> Vec<Field> {
        s.variables
            .iter()
            .map(|(name, v)| Field {
                node: v.node.clone(),
                dofs: places(name),
                shape: v.axes.iter().map(|a| s.axes[a].length).collect(),
            })
            .collect()
    }

    impl<'a> Streams<'a> {
        /// Creates the streams of a run that starts at `time`. With
        /// `overwrite`, a stream this integrator already wrote at a
        /// destination (one with its claim) is removed first: a run under
        /// `restart.from: "latest"` that finds no restart file starts over
        /// (D198), and a job killed before its first restart left its
        /// records there. A destination it did not claim is still refused.
        pub(crate) fn open(
            output: Option<&'a Output>,
            places: &Places<'_>,
            time: f64,
            overwrite: bool,
        ) -> Result<Self, Error> {
            let mut active = vec![];
            let Some(output) = output else {
                return Ok(Self { active });
            };
            check_destinations(&output.sinks).map_err(Error::Config)?;
            if overwrite {
                for s in &output.sinks {
                    discard(s).map_err(|e| failure(s, time, e, ""))?;
                }
            }
            for s in &output.sinks {
                preflight(s).map_err(|e| failure(s, time, e, ""))?;
            }
            for s in &output.sinks {
                let dest = s.destination();
                let open = || -> Result<Writer, Box<dyn std::error::Error>> {
                    fs::create_dir_all(&dest)?;
                    // Claim the stream before creating any writer metadata, including
                    // the root group, whose writer can otherwise reopen it.
                    fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(dest.join(CLAIM))?;
                    let store = Arc::new(FilesystemStore::new(&s.path)?);
                    let base = dest.to_string_lossy();
                    let schema = schema(s, &output.time_units);
                    if s.group.is_empty() {
                        Ok(Writer::Root(ZarrStreamWriter::create(
                            store,
                            &base,
                            schema,
                            Role::Single,
                            Region::default(),
                        )?))
                    } else {
                        let group = ZarrGroupStore::create(store, &s.group)?;
                        Ok(Writer::Group(ZarrStreamWriter::create(
                            group,
                            &base,
                            schema,
                            Role::Single,
                            Region::default(),
                        )?))
                    }
                };
                let writer = open().map_err(|e| failure(s, time, e, ""))?;
                active.push(Stream {
                    sink: s,
                    writer,
                    fields: fields(s, places),
                    committed: 0,
                });
            }
            Ok(Self { active })
        }

        /// Reopens the streams of a run resumed at `time` (D198): each keeps
        /// its records up to `time` (its own initial record and its sink
        /// times at or before `time`), truncating any a killed run wrote
        /// after it, and appends from there. `recorded`, a restart file's
        /// positions, must agree.
        pub(crate) fn resume(
            output: Option<&'a Output>,
            places: &Places<'_>,
            time: f64,
            recorded: Option<&[crate::restart::SinkPosition]>,
        ) -> Result<Self, ResumeError> {
            let mut active = vec![];
            let Some(output) = output else {
                return Ok(Self { active });
            };
            check_destinations(&output.sinks).map_err(Error::Config)?;
            for s in &output.sinks {
                let committed = 1 + s.times.iter().filter(|&&t| t <= time).count();
                if let Some(rec) = recorded {
                    let found = rec
                        .iter()
                        .find(|r| r.path == s.path && r.group == s.group)
                        .map(|r| r.records);
                    if found != Some(committed as u64) {
                        return Err(failure(
                            s,
                            time,
                            format!(
                                "the restart file records {found:?} records for this stream, the run {committed}"
                            ),
                            "",
                        )
                        .into());
                    }
                }
                let dest = s.destination();
                let open = || -> Result<(Writer, u64), Box<dyn std::error::Error>> {
                    if !dest.join(CLAIM).exists() {
                        return Err(format!(
                            "no output stream of this integrator at {} to resume",
                            dest.display()
                        )
                        .into());
                    }
                    let store = Arc::new(FilesystemStore::new(&s.path)?);
                    let base = dest.to_string_lossy();
                    if s.group.is_empty() {
                        let w = ZarrStreamWriter::resume(
                            store.clone(),
                            &base,
                            Role::Single,
                            Region::default(),
                            Some(time),
                        )?;
                        let n = read_output_manifest(store.as_ref())?["n_records"]
                            .as_u64()
                            .unwrap_or(0);
                        Ok((Writer::Root(w), n))
                    } else {
                        let group = ZarrGroupStore::open(store, &s.group)?;
                        let w = ZarrStreamWriter::resume(
                            group.clone(),
                            &base,
                            Role::Single,
                            Region::default(),
                            Some(time),
                        )?;
                        let n = read_output_manifest(group.as_ref())?["n_records"]
                            .as_u64()
                            .unwrap_or(0);
                        Ok((Writer::Group(w), n))
                    }
                };
                let (writer, n) = open().map_err(|e| failure(s, time, e, ""))?;
                if n != committed as u64 {
                    let e = failure(
                        s,
                        time,
                        format!(
                            "the store holds {n} records up to the restart, the run {committed}"
                        ),
                        "",
                    );
                    return Err(if n < committed as u64 {
                        ResumeError::Behind(e)
                    } else {
                        ResumeError::Failed(e)
                    });
                }
                active.push(Stream {
                    sink: s,
                    writer,
                    fields: fields(s, places),
                    committed,
                });
            }
            Ok(Self { active })
        }

        /// Syncs each stream's files to disk, so that the records a restart
        /// file counts survive a crash of the machine, not only of the
        /// process (D198). EarthSciIO's writer flushes to the file system
        /// but does not sync.
        pub(crate) fn sync(&self) -> Result<(), Error> {
            for s in &self.active {
                sync_tree(&s.sink.destination())
                    .map_err(|e| failure(s.sink, f64::NAN, e, &self.prefix()))?;
            }
            Ok(())
        }

        /// Each stream's record count (D198).
        pub(crate) fn positions(&self) -> Vec<crate::restart::SinkPosition> {
            self.active
                .iter()
                .map(|s| crate::restart::SinkPosition {
                    path: s.sink.path.clone(),
                    group: s.sink.group.clone(),
                    records: s.committed as u64,
                })
                .collect()
        }

        fn prefix(&self) -> String {
            self.active
                .iter()
                .map(|s| format!("{}: {}", describe(s.sink), s.committed))
                .collect::<Vec<_>>()
                .join(", ")
        }

        pub(crate) fn sample<T: Scalar>(&mut self, time: f64, u: &[T]) -> Result<(), Error> {
            for i in 0..self.active.len() {
                let s = &mut self.active[i];
                if s.committed > 0
                    && !s
                        .sink
                        .times
                        .get(s.committed - 1)
                        .is_some_and(|&t| time == t)
                {
                    continue;
                }
                let fields: Vec<Vec<f64>> = s
                    .fields
                    .iter()
                    .map(|f| {
                        let data: Vec<_> = u[f.dofs.clone()].iter().map(|&x| x.to_f64()).collect();
                        ArrayViewD::from_shape(IxDyn(&f.shape).f(), &data)
                            .expect("validated stream layout")
                            .as_standard_layout()
                            .iter()
                            .copied()
                            .collect()
                    })
                    .collect();
                let arrays: RecordArrays<'_> = s
                    .fields
                    .iter()
                    .zip(&fields)
                    .map(|(field, data)| (field.node.clone(), TypedArray::F64(data)))
                    .collect();
                match s.writer.append(time, &arrays) {
                    Ok(_) => s.committed += 1,
                    Err(e) => return Err(failure(s.sink, time, e, &self.prefix())),
                }
            }
            Ok(())
        }

        /// Whether a stream takes a record at `time`, after its first one.
        pub(crate) fn takes(&self, time: f64) -> bool {
            self.active.iter().any(|s| {
                let times = &s.sink.times[s.committed.saturating_sub(1)..];
                // Boundaries can only match the next record. Interior stops
                // are collected before any of them are committed.
                match times.first() {
                    Some(&next) if next < time => {
                        times.get(times.partition_point(|&t| t < time)) == Some(&time)
                    }
                    next => next == Some(&time),
                }
            })
        }

        pub(crate) fn close(self, time: f64) -> Result<(), Error> {
            let prefix = self.prefix();
            for s in self.active {
                if s.committed != s.sink.times.len() + 1 {
                    return Err(failure(s.sink, time, "missed a scheduled record", &prefix));
                }
                s.writer
                    .close()
                    .map_err(|e| failure(s.sink, time, e, &prefix))?;
            }
            Ok(())
        }
    }
}

#[cfg(all(feature = "zarr-output", not(target_arch = "wasm32")))]
pub(crate) use filesystem::Streams;

#[cfg(not(all(feature = "zarr-output", not(target_arch = "wasm32"))))]
pub(crate) struct Streams;

#[cfg(not(all(feature = "zarr-output", not(target_arch = "wasm32"))))]
impl Streams {
    pub(crate) fn open(
        output: Option<&Output>,
        _: &Places<'_>,
        _: f64,
        _: bool,
    ) -> Result<Self, Error> {
        if output.is_some() {
            return Err(Error::Unimplemented(
                "planned Zarr sinks require the native zarr-output feature".into(),
            ));
        }
        Ok(Self)
    }
    pub(crate) fn resume(
        output: Option<&Output>,
        places: &Places<'_>,
        time: f64,
        _: Option<&[crate::restart::SinkPosition]>,
    ) -> Result<Self, ResumeError> {
        Ok(Self::open(output, places, time, false)?)
    }
    pub(crate) fn sync(&self) -> Result<(), Error> {
        Ok(())
    }
    pub(crate) fn positions(&self) -> Vec<crate::restart::SinkPosition> {
        Vec::new()
    }
    pub(crate) fn sample<T: Scalar>(&mut self, _: f64, _: &[T]) -> Result<(), Error> {
        Ok(())
    }
    pub(crate) fn takes(&self, _: f64) -> bool {
        false
    }
    pub(crate) fn close(self, _: f64) -> Result<(), Error> {
        Ok(())
    }
}
