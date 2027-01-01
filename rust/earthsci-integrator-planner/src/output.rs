//! Resolve the local Zarr streams recorded in a plan.

use crate::error::{codes, refuse, Result};
use crate::model::ModelInfo;
use crate::runconfig::RunConfig;
use crate::schedule::{duration, multiples};
use crate::time::Interval;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub times: Vec<f64>,
    pub stream_only: bool,
    pub time_units: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adjoint: Option<Value>,
    pub sinks: Vec<Sink>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sink {
    pub path: PathBuf,
    pub group: String,
    pub times: Vec<f64>,
    pub axes: BTreeMap<String, Axis>,
    pub variables: BTreeMap<String, Variable>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Axis {
    pub node: String,
    pub length: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub values: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub attrs: Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Variable {
    pub node: String,
    pub axes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<String>,
}

/// The resolved `restart` of a run config (spec/run-config.md §7.3,
/// spec/plan.md §7.3, D198): the directory restart files are written to,
/// the restart times, and the run's start, when it resumes.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Restart {
    pub path: PathBuf,
    pub times: Vec<f64>,
    /// `"latest"`, or the absolute path of one restart file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
}

/// An injective encoding that keeps ordinary ESM names readable.
pub fn node_name(name: &str) -> String {
    let mut node = String::new();
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') {
            node.push(char::from(b));
        } else {
            use std::fmt::Write;
            write!(node, "%{b:02X}").expect("writing a String cannot fail");
        }
    }
    if reserved(&node) || node.starts_with('.') || node.starts_with("__") {
        node.replace_range(..1, &format!("%{:02X}", node.as_bytes()[0]));
    }
    node
}

fn reserved(node: &str) -> bool {
    matches!(
        node,
        "time" | "zarr.json" | "output_manifest.json" | "blobs" | "tmp" | "locks"
    )
}

pub fn valid_group(group: &str) -> bool {
    group.is_empty()
        || group.split('/').all(|s| {
            !s.is_empty()
                && !s.starts_with('.')
                && !s.starts_with("__")
                && !reserved(s)
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        })
}

/// Normalize a local path and resolve symlinks in its existing prefix.
pub fn local_path(path: &Path) -> std::io::Result<PathBuf> {
    let mut out = std::env::current_dir()?;
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => {
                out.push(other);
                match out.canonicalize() {
                    Ok(real) => out = real,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
    }
    Ok(out)
}

impl Sink {
    pub fn destination(&self) -> PathBuf {
        self.path.join(&self.group)
    }

    pub fn nodes(&self) -> impl Iterator<Item = &str> {
        self.axes
            .values()
            .map(|a| a.node.as_str())
            .chain(self.variables.values().map(|v| v.node.as_str()))
            .chain(["time", "zarr.json", "output_manifest.json"])
    }
}

/// Detect duplicate streams and streams whose destination is another stream's array.
pub fn check_destinations(sinks: &[Sink]) -> std::result::Result<(), String> {
    let paths = sinks
        .iter()
        .map(|s| {
            local_path(&s.destination())
                .map_err(|e| format!("{} group {:?}: {e}", s.path.display(), s.group))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    for (i, (sink, path)) in sinks.iter().zip(&paths).enumerate() {
        for (j, other) in paths.iter().enumerate() {
            if i == j {
                continue;
            }
            if path == other {
                return Err(format!("duplicate stream at {}", path.display()));
            }
            if let Ok(relative) = other.strip_prefix(path) {
                let first = relative
                    .components()
                    .next()
                    .and_then(|c| c.as_os_str().to_str());
                if first.is_some_and(|first| sink.nodes().any(|node| node == first)) {
                    return Err(format!(
                        "stream {} overlaps a node in {}",
                        other.display(),
                        path.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// The prognostic states a sink may select.
struct States<'a> {
    names: Vec<&'a str>,
    shapes: BTreeMap<&'a str, Vec<&'a str>>,
    lengths: BTreeMap<&'a str, usize>,
    /// The models whose files describe the axes' coordinates.
    models: Vec<&'a ModelInfo>,
    units: BTreeMap<&'a str, Option<&'a String>>,
}

impl<'a> States<'a> {
    /// Those of `model`; of a model with a recorded lift, those of the lifted
    /// components in the lifted shape, and those of the rest (spec/plan.md
    /// §7.8).
    fn of(model: &'a ModelInfo) -> Self {
        let mut states = States {
            names: Vec::new(),
            shapes: BTreeMap::new(),
            lengths: BTreeMap::new(),
            models: Vec::new(),
            units: BTreeMap::new(),
        };
        if let Some(lift) = &model.lift {
            for (axis, n) in &lift.axes {
                states.lengths.insert(axis, *n as usize);
            }
            states.add(&lift.host, &[]);
            let axes: Vec<&str> = lift.axes.iter().map(|(a, _)| a.as_str()).collect();
            states.add(model, &axes);
            states.names.sort_unstable();
        } else {
            states.add(model, &[]);
        }
        states
    }

    fn add(&mut self, model: &'a ModelInfo, lead: &[&'a str]) {
        let of_run = |n: &&String| !model.solved.contains(*n) && model.stands_for(n).is_none();
        for name in model.states.iter().filter(of_run) {
            let own = model.shapes[name].iter().map(String::as_str);
            // Both sides of a lift have a shared state.
            if !self.shapes.contains_key(name.as_str()) {
                self.names.push(name);
            }
            self.shapes
                .insert(name, lead.iter().copied().chain(own).collect());
            self.units
                .insert(name, model.flat.state_variables[name].units.as_ref());
        }
        let lengths = model.index_sets.iter();
        self.lengths
            .extend(lengths.map(|(axis, n)| (axis.as_str(), *n as usize)));
        self.models.push(model);
    }
}

pub(crate) fn resolve(rc: &RunConfig, model: &ModelInfo, iv: Interval) -> Result<Option<Output>> {
    let sinks = rc.at("/output/sinks").and_then(Value::as_array);
    let Some(sinks) = sinks.filter(|s| !s.is_empty()) else {
        if rc.at("/output/stream_only") == Some(&Value::Bool(true)) {
            return Err(refuse(
                codes::RUN_CONFIG_INVALID,
                "/output/stream_only",
                "stream_only requires a sink",
            ));
        }
        return Ok(None);
    };
    let invalid = |at: &str, msg: String| refuse(codes::RUN_CONFIG_INVALID, at, msg);
    let cadence = rc
        .at("/output/saveat")
        .map(|v| duration(v, "/output/saveat", model))
        .transpose()?;
    let times = |d| match d {
        Some(d) => {
            let mut times: Vec<_> = multiples(d, iv).collect();
            times.dedup();
            times
        }
        None => vec![iv.end],
    };
    let origin = time_origin_text(model)?;

    let states = States::of(model);
    let grid = |name: &str| {
        states.shapes[name]
            .iter()
            .map(|axis| {
                rc.at(&format!("/axes/faces/{axis}"))
                    .and_then(Value::as_str)
                    .unwrap_or(axis)
                    .to_string()
            })
            .collect::<BTreeSet<_>>()
    };
    let mut grids: BTreeSet<_> = states
        .names
        .iter()
        .map(|n| grid(n))
        .filter(|g| !g.is_empty())
        .collect();
    if grids.is_empty() {
        grids.insert(BTreeSet::new());
    }
    let mut resolved = Vec::new();
    for (i, s) in sinks.iter().enumerate() {
        let at = format!("/output/sinks/{i}");
        let var_at = format!("{at}/variables");
        let path = s["path"].as_str().expect("validated sink path");
        if path.contains("://") || path.contains('\0') {
            return Err(invalid(
                &format!("{at}/path"),
                "expected a local filesystem path".into(),
            ));
        }
        let path = local_path(&rc.dir().join(path))
            .map_err(|e| invalid(&format!("{at}/path"), e.to_string()))?;
        let group = s["group"].as_str().unwrap_or("");
        if !valid_group(group) {
            return Err(invalid(
                &format!("{at}/group"),
                format!("invalid relative Zarr group {group:?}"),
            ));
        }
        let names: Vec<&str> = match s["variables"].as_array() {
            Some(vars) => vars
                .iter()
                .map(|n| n.as_str().expect("validated name"))
                .collect(),
            None if grids.len() == 1 => states.names.clone(),
            None => {
                return Err(invalid(
                    &var_at,
                    "multiple grids require an explicit variable selection".into(),
                ))
            }
        };
        let mut axes = BTreeMap::new();
        let mut variables = BTreeMap::new();
        let mut selected_grid = None;
        let mut nodes = BTreeSet::from(["time".to_string()]);
        for n in names {
            if !states.shapes.contains_key(n) {
                return Err(invalid(&var_at, format!("{n:?} is not a prognostic state")));
            }
            let g = grid(n);
            let g = if g.is_empty() && grids.len() == 1 {
                grids.first().unwrap().clone()
            } else {
                g
            };
            if selected_grid.as_ref().is_some_and(|other| *other != g) {
                return Err(invalid(
                    &var_at,
                    "selected states span multiple grids".into(),
                ));
            }
            selected_grid = Some(g);
            let shape = &states.shapes[n];
            for &axis in shape {
                if axes.contains_key(axis) {
                    continue;
                }
                let node = node_name(axis);
                if !nodes.insert(node.clone()) {
                    return Err(invalid(&var_at, format!("Zarr node collision at {node:?}")));
                }
                let coord = states
                    .models
                    .iter()
                    .find_map(|m| m.file.coordinates.as_ref()?.get(axis));
                let length = states.lengths[axis];
                let values = coord.and_then(|c| c.values.clone());
                if values.as_ref().is_some_and(|v| v.len() != length) {
                    return Err(invalid(
                        &var_at,
                        format!("coordinate {axis:?} does not match its axis length {length}"),
                    ));
                }
                let attrs = coord
                    .map(|c| {
                        [
                            ("units", &c.units),
                            ("standard_name", &c.standard_name),
                            ("axis", &c.axis),
                        ]
                        .into_iter()
                        .filter_map(|(k, v)| {
                            v.as_ref().map(|v| (k.into(), Value::String(v.clone())))
                        })
                        .collect()
                    })
                    .unwrap_or_default();
                axes.insert(
                    axis.to_string(),
                    Axis {
                        node,
                        length,
                        values,
                        attrs,
                    },
                );
            }
            let node = node_name(n);
            if !nodes.insert(node.clone()) {
                return Err(invalid(&var_at, format!("Zarr node collision at {node:?}")));
            }
            let units = states.units[n].cloned();
            variables.insert(
                n.into(),
                Variable {
                    node,
                    axes: shape.iter().map(|a| a.to_string()).collect(),
                    units,
                },
            );
        }
        if variables.is_empty() {
            return Err(invalid(
                &var_at,
                "a sink needs at least one prognostic state".into(),
            ));
        }
        let d = s
            .get("saveat")
            .map(|v| duration(v, &format!("{at}/saveat"), model))
            .transpose()?
            .or(cadence);
        let times = times(d);
        if times.windows(2).any(|w| crate::schedule::lands(w[0], w[1])) {
            return Err(invalid(
                &format!("{at}/saveat"),
                "successive sink times fall within the same landing tolerance".into(),
            ));
        }
        resolved.push(Sink {
            path,
            group: group.into(),
            times,
            axes,
            variables,
        });
    }
    check_destinations(&resolved).map_err(|e| invalid("/output/sinks", e))?;
    Ok(Some(Output {
        times: times(cadence),
        stream_only: rc.at("/output/stream_only") == Some(&Value::Bool(true)),
        time_units: format!("seconds since {origin}"),
        adjoint: rc.at("/adjoint").cloned().map(|mut a| {
            a.as_object_mut()
                .expect("validated adjoint")
                .remove("checkpoint");
            a
        }),
        sinks: resolved,
    }))
}

/// The run config's `restart` (spec/run-config.md §7.3, D198), resolved:
/// `path` and a `from` file against the run config's directory, and the
/// restart times, the multiples of `every` from model time zero in
/// `(t0, tf]` as output times are taken, or `tf` alone without `every`.
/// Rule 9 has checked that the times are tstops on the macro step.
pub(crate) fn resolve_restart(
    rc: &RunConfig,
    model: &ModelInfo,
    iv: Interval,
) -> Result<Option<Restart>> {
    let Some(r) = rc.at("/restart") else {
        return Ok(None);
    };
    let invalid = |at: &str, msg: String| refuse(codes::RUN_CONFIG_INVALID, at, msg);
    if rc.at("/adjoint").is_some() {
        return Err(invalid(
            "/restart",
            "restart resumes a forward run; an adjoint run keeps its own checkpoints".into(),
        ));
    }
    let local = |at: &str, path: &str| {
        if path.contains("://") || path.contains('\0') {
            return Err(invalid(at, "expected a local filesystem path".into()));
        }
        local_path(&rc.dir().join(path)).map_err(|e| invalid(at, e.to_string()))
    };
    let path = local("/restart/path", r["path"].as_str().expect("validated path"))?;
    let times = match r.get("every") {
        Some(v) => {
            let d = duration(v, "/restart/every", model)?;
            let mut times: Vec<_> = multiples(d, iv).collect();
            times.dedup();
            if times.windows(2).any(|w| crate::schedule::lands(w[0], w[1])) {
                return Err(invalid(
                    "/restart/every",
                    "successive restart times fall within the same landing tolerance".into(),
                ));
            }
            times
        }
        None => vec![iv.end],
    };
    let from = match r.get("from").and_then(Value::as_str) {
        None => None,
        Some("latest") => Some("latest".to_string()),
        Some(f) => Some(local("/restart/from", f)?.to_string_lossy().into_owned()),
    };
    Ok(Some(Restart { path, times, from }))
}

/// §7.6 (D286): the plan's `gradient_output`, present exactly when the run
/// config has `adjoint.output`: its directory, resolved against the run
/// config's directory as a sink's path is, and one store per data source
/// of the parameters a `forcing:` entry matches (spec/run-config.md §7.2).
/// `adjoint.output` without a `forcing:` entry is `run_config_invalid`.
/// The model's time origin as output streams name it (`seconds since <origin>`,
/// §7.3): `domain.temporal.reference_time`, else `start`, else the POSIX epoch;
/// an origin EarthSciAST cannot read is `time_origin_invalid`.
fn time_origin_text(model: &ModelInfo) -> Result<&str> {
    let origin = model
        .file
        .domain
        .as_ref()
        .and_then(|d| d.temporal.as_ref())
        .and_then(|t| t.get("reference_time").or_else(|| t.get("start")))
        .and_then(Value::as_str)
        .unwrap_or("1970-01-01T00:00:00Z");
    earthsci_ast::time_origin(&model.file)
        .map_err(|e| refuse(codes::TIME_ORIGIN_INVALID, "/model", e.to_string()))?;
    Ok(origin)
}

pub fn gradient_output(rc: &RunConfig, info: &ModelInfo) -> Result<Option<serde_json::Value>> {
    let Some(o) = rc.at("/adjoint/output") else {
        return Ok(None);
    };
    let at = "/adjoint/output/path";
    let invalid = |msg: String| refuse(codes::RUN_CONFIG_INVALID, at, msg);
    let forcing = crate::settings::wrt_forcing_list(rc, info);
    if forcing.is_empty() {
        return Err(refuse(
            codes::RUN_CONFIG_INVALID,
            "/adjoint/output",
            "adjoint.output names where forcing gradients go, but adjoint.wrt has no forcing: entry that matches a data-fed parameter".to_string(),
        ));
    }
    let path = o["path"].as_str().expect("validated path");
    if path.contains("://") || path.contains('\0') {
        return Err(invalid("expected a local filesystem path".into()));
    }
    let path = local_path(&rc.dir().join(path)).map_err(|e| invalid(e.to_string()))?;
    let mut stores: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for f in forcing {
        stores
            .entry(info.data_fed[&f].source.clone())
            .or_default()
            .push(f);
    }
    let stores: serde_json::Map<String, serde_json::Value> = stores
        .into_iter()
        .map(|(source, parameters)| {
            let store = format!("{source}.zarr");
            (
                source,
                serde_json::json!({"path": store, "parameters": parameters}),
            )
        })
        .collect();
    let origin = time_origin_text(info)?;
    Ok(Some(serde_json::json!({
        "path": path.to_string_lossy(),
        "stores": stores,
        "time_units": format!("seconds since {origin}"),
    })))
}
