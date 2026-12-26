//! Reading the run config (spec/plan.md §4 step 1, spec/run-config.md).
//!
//! The run config stays a `serde_json::Value` throughout planning: every
//! refusal names a JSON pointer into it, and walking the value keeps the
//! pointer at hand.

use crate::error::{codes, refuse, PlanError, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The version of the integrator spec this planner implements.
pub const SPEC_VERSION: &str = "0.1.0";

/// The version of a run config with `lifts`, and of a plan of a recorded
/// lift (spec/run-config.md §7.7, spec/plan.md §7.8).
pub const LIFTS_VERSION: &str = "0.2.0";

/// spec/schemas/run-config.schema.json, embedded from the crate's own copy (a
/// published crate cannot reach spec/; `tools/sync-package-data.sh` refreshes it).
const RUN_CONFIG_SCHEMA: &str = include_str!("../data/schemas/run-config.schema.json");

/// A run config as read from its file.
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// The path the planner was given.
    pub path: PathBuf,
    /// The file's bytes, for `inputs.run_config.sha256` (spec/plan.md §7.7).
    pub bytes: Vec<u8>,
    /// The parsed document.
    pub value: Value,
}

impl RunConfig {
    /// The directory `model` is resolved against (spec/plan.md §4 step 2).
    pub fn dir(&self) -> PathBuf {
        match self.path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        }
    }

    /// The file name without directories (spec/plan.md §7.7).
    pub fn file_name(&self) -> String {
        self.path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// The value at a JSON pointer, if present.
    pub fn at(&self, pointer: &str) -> Option<&Value> {
        self.value.pointer(pointer)
    }

    /// The `model` string as written.
    pub fn model(&self) -> &str {
        self.value
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
    }
}

fn validator() -> &'static jsonschema::Validator {
    static V: OnceLock<jsonschema::Validator> = OnceLock::new();
    V.get_or_init(|| {
        let schema: Value =
            serde_json::from_str(RUN_CONFIG_SCHEMA).expect("run-config schema is JSON");
        jsonschema::draft202012::new(&schema).expect("run-config schema compiles")
    })
}

/// Step 1 of spec/plan.md §4: parse the run config, validate it against
/// `schemas/run-config.schema.json` (`run_config_invalid`) and refuse a
/// version this planner does not implement (`version_unsupported`).
pub fn read(path: &Path) -> Result<RunConfig> {
    let bytes = std::fs::read(path)
        .map_err(|e| PlanError::Io(format!("cannot read {}: {e}", path.display())))?;
    from_bytes(path, bytes)
}

/// [`read`] of a run config's `bytes` already in hand, as if read from
/// `path` (which places its `model` and names it in the plan's `inputs`).
pub fn from_bytes(path: &Path, bytes: Vec<u8>) -> Result<RunConfig> {
    let value: Value = serde_json::from_slice(&bytes).map_err(|e| {
        refuse(
            codes::RUN_CONFIG_INVALID,
            "",
            format!("the run config is not JSON: {e}"),
        )
    })?;
    check_schema(&value)?;
    let version = value
        .get("esm_integrator")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if version != SPEC_VERSION && version != LIFTS_VERSION {
        return Err(refuse(
            codes::VERSION_UNSUPPORTED,
            "/esm_integrator",
            format!("esm_integrator {version} is neither {SPEC_VERSION} nor {LIFTS_VERSION}, the versions this planner implements"),
        ));
    }
    Ok(RunConfig {
        path: path.to_path_buf(),
        bytes,
        value,
    })
}

/// The planner's optimization passes, which the run config's `passes`
/// switches (spec/run-config.md §7.6), in the schema's order. They are not
/// EarthSciAST's optimization passes, which a runtime switches at run time
/// (spec/operator-interface.md §8.1, D249).
pub fn planner_passes() -> Vec<String> {
    let schema: Value = serde_json::from_str(RUN_CONFIG_SCHEMA).expect("run-config schema is JSON");
    schema
        .pointer("/properties/passes/properties")
        .and_then(Value::as_object)
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default()
}

/// The refusal of a run config whose `passes` names one of EarthSciAST's
/// optimization passes: those are switched at run time, and the message says
/// so rather than only that the schema has no such key.
fn check_passes(value: &Value) -> Result<()> {
    let Some(passes) = value.get("passes").and_then(Value::as_object) else {
        return Ok(());
    };
    for name in passes.keys() {
        if earthsci_ast::optimization_passes()
            .iter()
            .any(|p| p.name == name)
        {
            return Err(refuse(
                codes::RUN_CONFIG_INVALID,
                format!("/passes/{}", crate::error::token(name)),
                format!(
                    "`{name}` is an optimization pass of EarthSciAST, not of the planner: \
                     switch it at run time with the runtime's `passes` option (`run_plan \
                     --passes {name}=off`, spec/operator-interface.md §8.1); the run \
                     config's `passes` switch the planner's passes: {}",
                    planner_passes().join(", ")
                ),
            ));
        }
    }
    Ok(())
}

/// Validates a run config against its schema; the refusal points at the
/// first failing instance location. A `passes` key that names one of
/// EarthSciAST's passes is refused first, saying where it is switched.
pub fn check_schema(value: &Value) -> Result<()> {
    check_passes(value)?;
    if let Some(e) = validator().iter_errors(value).next() {
        return Err(refuse(
            codes::RUN_CONFIG_INVALID,
            // At the empty pointer: a failing `oneOf` has no single
            // location (spec/plan.md §4 step 1).
            "",
            format!("the run config does not validate against its schema: {e}"),
        ));
    }
    Ok(())
}

/// A literal duration (spec/run-config.md §2.2) in seconds: a number, or a
/// `"<number> <unit>"` string, the number parsed as binary64 and multiplied
/// by the unit's seconds. `None` when `v` is neither (a parameter name).
pub fn literal_duration(v: &Value) -> Option<f64> {
    if let Some(x) = v.as_f64() {
        return Some(x);
    }
    let s = v.as_str()?;
    for (unit, factor) in [("min", 60.0), ("day", 86400.0), ("h", 3600.0), ("s", 1.0)] {
        if let Some(num) = s.strip_suffix(unit) {
            let num = num.strip_suffix(' ').unwrap_or(num);
            if num.is_empty() || !num.starts_with(|c: char| c.is_ascii_digit()) {
                continue;
            }
            if let Ok(x) = num.parse::<f64>() {
                return Some(x * factor);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn durations() {
        assert_eq!(literal_duration(&json!(2.5)), Some(2.5));
        assert_eq!(literal_duration(&json!("2 h")), Some(7200.0));
        assert_eq!(literal_duration(&json!("1.5min")), Some(90.0));
        assert_eq!(literal_duration(&json!("1e2 s")), Some(100.0));
        assert_eq!(literal_duration(&json!("3650 day")), Some(3650.0 * 86400.0));
        assert_eq!(literal_duration(&json!("0.5 s")), Some(0.5));
        // The number as the nearest binary64, times the unit (spec/plan.md §7.1).
        assert_eq!(literal_duration(&json!("1.1 h")), Some(3960.0000000000005));
        assert_eq!(literal_duration(&json!("1.1h")), Some(1.1 * 3600.0));
        assert_eq!(literal_duration(&json!("Met.dt")), None);
    }

    fn check_dir(dir: &str, valid: bool) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance");
        let mut n = 0;
        for entry in std::fs::read_dir(root.join(dir)).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().and_then(|e| e.to_str()) != Some("json")
                || p.file_name().unwrap() == "expected-errors.json"
            {
                continue;
            }
            let v: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
            let r = check_schema(&v);
            assert_eq!(r.is_ok(), valid, "{}: {r:?}", p.display());
            n += 1;
        }
        assert!(n > 0);
    }

    /// The schema validator agrees with conformance tier 0 on the run-config
    /// fixtures.
    #[test]
    fn schema_fixtures() {
        check_dir("run-configs/valid", true);
        check_dir("run-configs/invalid", false);
    }

    /// A pass of EarthSciAST in the run config's `passes` is refused with a
    /// message that says where it is switched; the planner's own pass is
    /// accepted (D249).
    #[test]
    fn run_config_passes_are_the_planners() {
        assert!(planner_passes().contains(&"kept_observeds".to_string()));
        let mut config = json!({
            "esm_integrator": SPEC_VERSION,
            "model": "model.esm",
            "schedule": {"sequence": [{"leaf": "physics", "alg": "Theta", "theta": 0.5}]},
            "passes": {"kept_observeds": false}
        });
        check_schema(&config).unwrap();
        config["passes"] = json!({"fuse": false});
        let error = check_schema(&config).unwrap_err();
        let PlanError::Refused(r) = &error else {
            panic!("{error}")
        };
        assert_eq!(
            (r.code, r.pointer.as_str()),
            (codes::RUN_CONFIG_INVALID, "/passes/fuse")
        );
        assert!(r.message.contains("at run time"), "{}", r.message);
        assert!(r.message.contains("kept_observeds"), "{}", r.message);
    }

    #[test]
    fn schema_validates_nested_theta_step() {
        let mut config = json!({
            "esm_integrator": SPEC_VERSION,
            "model": "model.esm",
            "schedule": {"sequence": [{"leaf": "physics", "alg": "Theta", "theta": 0.5}]}
        });
        check_schema(&config).unwrap();

        config["schedule"]["sequence"][0]["theta"] = json!(1.5);
        let error = check_schema(&config).unwrap_err();
        assert!(
            matches!(&error, PlanError::Refused(r) if r.code == codes::RUN_CONFIG_INVALID),
            "{error}"
        );
    }
}
