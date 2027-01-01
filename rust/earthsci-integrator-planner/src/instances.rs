//! The authored names of an operator model's intermediates in the run config
//! (spec/run-config.md §2.1). An intermediate that depends on `_var` has one
//! instance per matched state (esm-spec §6.4); in a list of observeds of the
//! schedule its authored name stands for all of them.

use crate::error::{ptr, PlanError};
use crate::runconfig::RunConfig;
use serde_json::Value;
use std::collections::BTreeMap;

/// The keys of a schedule node whose array is a list of observeds.
const LISTS: [&str; 8] = [
    "hold",
    "hold_first",
    "lag",
    "carry",
    "average",
    "step_start",
    "freeze",
    "locate",
];

/// The entry of the run config as written that each entry of a changed list
/// comes from, by their pointers.
pub(crate) struct Written(BTreeMap<String, String>);

impl Written {
    /// `error`, at the entry as written.
    pub(crate) fn at(&self, error: PlanError) -> PlanError {
        match error {
            PlanError::Refused(mut r) => {
                if let Some(at) = self.0.get(&r.pointer) {
                    r.pointer.clone_from(at);
                }
                PlanError::Refused(r)
            }
            other => other,
        }
    }
}

/// Puts the instances flatten recorded for an authored name in its place, in
/// the order of the states, in every list of observeds of the schedule. An
/// observed stays in a list once. A name without an instance stays, and is
/// refused as any name the model does not have.
pub(crate) fn name_instances<'a>(
    rc: &mut RunConfig,
    instances: &dyn Fn(&str) -> Option<&'a Vec<String>>,
) -> Written {
    let mut written = BTreeMap::new();
    if let Some(schedule) = rc.value.get_mut("schedule") {
        walk(schedule, "/schedule", instances, &mut written);
    }
    Written(written)
}

fn walk<'a>(
    v: &mut Value,
    at: &str,
    instances: &dyn Fn(&str) -> Option<&'a Vec<String>>,
    written: &mut BTreeMap<String, String>,
) {
    match v {
        Value::Array(a) => {
            for (i, x) in a.iter_mut().enumerate() {
                walk(x, &ptr(at, i), instances, written);
            }
        }
        Value::Object(o) => {
            for (key, x) in o.iter_mut() {
                let at = ptr(at, key);
                match x {
                    Value::Array(list) if LISTS.contains(&key.as_str()) => {
                        replace(list, &at, instances, written);
                    }
                    _ => walk(x, &at, instances, written),
                }
            }
        }
        _ => {}
    }
}

fn replace<'a>(
    list: &mut Vec<Value>,
    at: &str,
    instances: &dyn Fn(&str) -> Option<&'a Vec<String>>,
    written: &mut BTreeMap<String, String>,
) {
    let of = |x: &Value| {
        let found = x.as_str().and_then(instances);
        found.filter(|names| !names.is_empty())
    };
    if list.iter().all(|x| of(x).is_none()) {
        return;
    }
    let mut out: Vec<Value> = Vec::new();
    for (i, x) in std::mem::take(list).into_iter().enumerate() {
        let names = match of(&x) {
            Some(names) => names.iter().map(|n| Value::from(n.as_str())).collect(),
            None => vec![x],
        };
        for name in names {
            if !out.contains(&name) {
                written.insert(ptr(at, out.len()), ptr(at, i));
                out.push(name);
            }
        }
    }
    *list = out;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{codes, refuse};
    use serde_json::json;

    #[test]
    fn an_authored_name_stands_for_its_instances_in_every_list() {
        let schedule = |q: Value, alone: Value| {
            json!({"sequence": [
                {"split_explicit": {
                    "slow": "A.q", "hold": q, "hold_first": q, "lag": q, "carry": q,
                    "average": q, "step_start": q
                }},
                {"every": {"leaf": ["A.q"], "freeze": q}, "hold": "tendency"},
                {"subcycle": {"leaf": "a"}, "tolerance": {"hold": alone, "locate": alone}}
            ]})
        };
        let mut rc = crate::runconfig::RunConfig {
            path: "run.json".into(),
            bytes: Vec::new(),
            value: json!({"schedule": schedule(
                json!(["B.w", "A.q", "A.C.y.q", "B.z"]), json!(["A.none", "A.q"]))}),
        };
        let of = BTreeMap::from([
            ("A.q", vec!["A.C.x.q".to_string(), "A.C.y.q".to_string()]),
            ("A.none", vec![]),
        ]);
        let written = name_instances(&mut rc, &|n| of.get(n));
        assert_eq!(
            rc.value["schedule"],
            schedule(
                json!(["B.w", "A.C.x.q", "A.C.y.q", "B.z"]),
                json!(["A.none", "A.C.x.q", "A.C.y.q"])
            )
        );
        let at = |p: &str| match written.at(refuse(codes::FREEZE_INVALID, p, "")) {
            PlanError::Refused(r) => r.pointer,
            e => panic!("{e}"),
        };
        let list = "/schedule/sequence/0/split_explicit/step_start";
        assert_eq!(at(&format!("{list}/2")), format!("{list}/1"));
        assert_eq!(at(&format!("{list}/3")), format!("{list}/3"));
        assert_eq!(at("/schedule/sequence/1"), "/schedule/sequence/1");
        let list = "/schedule/sequence/2/tolerance/hold";
        assert_eq!(at(&format!("{list}/2")), format!("{list}/1"));
    }
}
