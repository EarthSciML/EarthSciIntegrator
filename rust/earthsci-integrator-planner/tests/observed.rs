//! `Program::with_observed` and `Program::observed` (issue #91): observed
//! values read from a compiled program without making them states.

use earthsci_integrator_planner::numeric::{
    observed_document, observed_state, Dofs, Forcing, Program, OBSERVED_COMPONENT,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// One state `M.x` (`D(x) = -k x`) with the observeds `a = 3 x`, `b = a + k t`
/// (an observed reading another) and the array `f[i] = c[i] b` (an array
/// observed reading a scalar one).
fn stateful() -> Value {
    json!({
        "esm": "2.6.0",
        "metadata": {"name": "observed_stateful"},
        "index_sets": {"cell": {"kind": "interval", "size": 3}},
        "models": {"M": {
            "variables": {
                "x": {"type": "unknown", "default": 2.0},
                "k": {"type": "parameter", "default": 0.5},
                "c": {"type": "parameter", "shape": ["cell"], "default": [1.0, 2.0, 3.0]},
                "a": {"type": "unknown"},
                "b": {"type": "unknown"},
                "f": {"type": "unknown", "shape": ["cell"]},
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                 "rhs": {"op": "*", "args": [-1, "k", "x"]}},
                {"lhs": "a", "rhs": {"op": "*", "args": [3, "x"]}},
                {"lhs": "b", "rhs": {"op": "+", "args": ["a", {"op": "*", "args": ["k", "t"]}]}},
                {"lhs": "f", "rhs": {
                    "op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": {"from": "cell"}},
                    "expr": {"op": "*", "args": [{"op": "index", "args": ["c", "i"]}, "b"]}}},
            ],
        }},
    })
}

/// No states at all: the parameter `g` and the observeds `y = 2 g` and
/// `z = y + t`.
fn stateless() -> Value {
    json!({
        "esm": "2.6.0",
        "metadata": {"name": "observed_stateless"},
        "models": {"S": {
            "variables": {
                "g": {"type": "parameter", "default": 4.0},
                "y": {"type": "unknown"},
                "z": {"type": "unknown"},
            },
            "equations": [
                {"lhs": "y", "rhs": {"op": "*", "args": [2, "g"]}},
                {"lhs": "z", "rhs": {"op": "+", "args": ["y", "t"]}},
            ],
        }},
    })
}

/// `M.x` with no observeds at all (`D(x) = -k x`).
fn no_observeds() -> Value {
    json!({
        "esm": "2.6.0",
        "metadata": {"name": "observed_none"},
        "models": {"M": {
            "variables": {
                "x": {"type": "unknown", "default": 2.0},
                "k": {"type": "parameter", "default": 0.5},
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                 "rhs": {"op": "*", "args": [-1, "k", "x"]}},
            ],
        }},
    })
}

/// `M.x` (`D(x) = -s x`) with the data-fed parameter `s` (`default` 2) and
/// the observed `y = s x`.
fn fed() -> Value {
    json!({
        "esm": "2.6.0",
        "metadata": {"name": "observed_fed"},
        "data_sources": {"Scale": {
            "kind": "static",
            "source": {"url_template": "data/observed_fed/scale.nc"},
            "metadata": {"esio_format": "netcdf"},
        }},
        "models": {"M": {
            "variables": {
                "x": {"type": "unknown", "default": 1.0},
                "s": {"type": "parameter", "default": 2.0,
                      "update": {"kind": "data", "source": "Scale", "from": {"file_variable": "S"}}},
                "y": {"type": "unknown"},
            },
            "equations": [
                {"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                 "rhs": {"op": "*", "args": [-1, "s", "x"]}},
                {"lhs": "y", "rhs": {"op": "*", "args": ["s", "x"]}},
            ],
        }},
    })
}

fn dofs_x() -> Dofs {
    Dofs::from_shapes([("M.x".to_string(), vec![])])
}

fn param(prog: &Program, name: &str) -> usize {
    prog.program()
        .parameters()
        .iter()
        .position(|s| s.name == name)
        .unwrap_or_else(|| panic!("no parameter {name}"))
}

#[test]
fn observed_document_adds_one_probe_state_per_observed() {
    let (doc, pairs) = observed_document(&stateful()).unwrap();
    assert_eq!(
        pairs,
        vec![
            ("M.a".to_string(), observed_state(0)),
            ("M.b".to_string(), observed_state(1)),
            ("M.f".to_string(), observed_state(2)),
        ]
    );
    // The model itself is unchanged; the probes are a model of their own.
    assert_eq!(doc["models"]["M"], stateful()["models"]["M"]);
    let probe = &doc["models"][OBSERVED_COMPONENT];
    assert_eq!(probe["variables"]["o_3"]["shape"], json!(["cell"]));
    assert_eq!(probe["equations"][1]["rhs"], json!("M.b"));
    // A document that already uses the name is refused.
    let mut clash = stateful();
    clash["models"][OBSERVED_COMPONENT] = json!({"variables": {}, "equations": []});
    assert!(observed_document(&clash).is_err());
    // So is a component of any other kind with that name.
    let mut clash = fed();
    clash["data_sources"][OBSERVED_COMPONENT] = clash["data_sources"]["Scale"].clone();
    assert!(observed_document(&clash).is_err());
}

/// A document read from memory whose model is mounted from a file beside it
/// (a file-relative `ref`) is read against the directory given, as it is
/// when loaded from its file.
#[test]
fn observed_values_of_a_document_with_a_relative_ref() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("observed_relative_ref");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("parts")).unwrap();
    std::fs::write(
        dir.join("parts/m.esm"),
        serde_json::to_vec(&stateful()).unwrap(),
    )
    .unwrap();
    let doc = json!({
        "esm": "2.6.0",
        "metadata": {"name": "observed_mounted"},
        "index_sets": {"cell": {"kind": "interval", "size": 3}},
        "models": {"M": {"ref": "parts/m.esm"}},
    });
    let dofs = dofs_x();
    let prog = Program::with_observed_at(&doc, Some(&dir), (0.0, 10.0), &dofs).unwrap();
    let p = prog.default_parameters().to_vec();
    let obs = prog.observed(&[2.0], &p, 1.0, None).unwrap();
    assert_eq!(obs["M.a"], vec![6.0]);
    // Read against the working directory, the file is not found.
    assert!(Program::with_observed(&doc, (0.0, 10.0), &dofs).is_err());
}

#[test]
fn observed_values_of_a_stateful_document() {
    let dofs = dofs_x();
    let prog = Program::with_observed(&stateful(), (0.0, 10.0), &dofs).unwrap();
    assert_eq!(
        prog.observed_names().collect::<Vec<_>>(),
        ["M.a", "M.b", "M.f"]
    );
    let p = prog.default_parameters().to_vec();
    let obs = prog.observed(&[2.0], &p, 1.0, None).unwrap();
    // `b` reads `a`'s value, not zero; `f` reads `b`'s.
    let want: BTreeMap<String, Vec<f64>> = [
        ("M.a".to_string(), vec![6.0]),
        ("M.b".to_string(), vec![6.5]),
        ("M.f".to_string(), vec![6.5, 13.0, 19.5]),
    ]
    .into();
    assert_eq!(obs, want);

    // Another state, parameter and time.
    let mut p2 = p.clone();
    p2[param(&prog, "M.k")] = 2.0;
    let obs = prog.observed(&[-1.0], &p2, 3.0, None).unwrap();
    assert_eq!(obs["M.a"], vec![-3.0]);
    assert_eq!(obs["M.b"], vec![3.0]);
    assert_eq!(obs["M.f"], vec![3.0, 6.0, 9.0]);

    // The document's own right-hand side is what `Program::new` gives.
    let plain = Program::new(&stateful(), (0.0, 10.0), &dofs).unwrap();
    for u in [2.0, -1.0, 0.25] {
        assert_eq!(
            prog.eval(&dofs, &[u], 1.0, &Forcing::empty()).unwrap(),
            plain.eval(&dofs, &[u], 1.0, &Forcing::empty()).unwrap()
        );
    }
}

#[test]
fn observed_values_of_a_stateless_document() {
    let dofs = Dofs::from_shapes([]);
    let prog = Program::with_observed(&stateless(), (0.0, 10.0), &dofs).unwrap();
    assert_eq!(prog.observed_names().collect::<Vec<_>>(), ["S.y", "S.z"]);
    let mut p = prog.default_parameters().to_vec();
    let obs = prog.observed(&[], &p, 3.0, None).unwrap();
    assert_eq!(obs["S.y"], vec![8.0]);
    assert_eq!(obs["S.z"], vec![11.0]);
    p[param(&prog, "S.g")] = -1.0;
    let obs = prog.observed(&[], &p, 0.5, None).unwrap();
    assert_eq!(obs["S.y"], vec![-2.0]);
    assert_eq!(obs["S.z"], vec![-1.5]);
}

#[test]
fn observed_checks_its_arguments() {
    let dofs = dofs_x();
    let p = {
        let prog = Program::with_observed(&stateful(), (0.0, 10.0), &dofs).unwrap();
        assert!(prog
            .observed(&[1.0, 2.0], prog.default_parameters(), 0.0, None)
            .is_err());
        assert!(prog.observed(&[1.0], &[], 0.0, None).is_err());
        prog.default_parameters().to_vec()
    };
    // A program built without the probe states reports none.
    let plain = Program::new(&stateful(), (0.0, 10.0), &dofs).unwrap();
    assert_eq!(plain.observed_names().count(), 0);
    assert!(plain.observed(&[1.0], &p, 0.0, None).is_err());
}

#[test]
fn a_document_with_no_observeds_reports_none() {
    let dofs = dofs_x();
    let prog = Program::with_observed(&no_observeds(), (0.0, 10.0), &dofs).unwrap();
    assert_eq!(prog.observed_names().count(), 0);
    let p = prog.default_parameters().to_vec();
    assert!(prog.observed(&[2.0], &p, 1.0, None).unwrap().is_empty());
    let plain = Program::new(&no_observeds(), (0.0, 10.0), &dofs).unwrap();
    assert_eq!(
        prog.eval(&dofs, &[2.0], 1.0, &Forcing::empty()).unwrap(),
        plain.eval(&dofs, &[2.0], 1.0, &Forcing::empty()).unwrap()
    );
}

#[test]
fn program_eval_ignores_empty_extra_blocks() {
    let dofs = dofs_x();
    let prog = Program::new(&no_observeds(), (0.0, 10.0), &dofs).unwrap();
    let du = prog
        .eval_extra(&dofs, &[2.0], 1.0, &Forcing::empty(), &[(usize::MAX, &[])])
        .unwrap();
    assert_eq!(du, vec![-1.0]);
}

#[test]
fn observed_values_with_data_fed_parameters() {
    let dofs = dofs_x();
    let prog = Program::with_observed(&fed(), (0.0, 10.0), &dofs).unwrap();
    assert_eq!(prog.forcing_slot_names(), ["M.s"]);
    let p = prog.default_parameters().to_vec();
    // The default forcing set: `s` at its `default`.
    assert_eq!(
        prog.observed(&[3.0], &p, 0.0, None).unwrap()["M.y"],
        vec![6.0]
    );
    // The caller's buffers.
    let f = Forcing::new([("M.s".to_string(), vec![5.0].into())].into());
    assert_eq!(
        prog.observed(&[3.0], &p, 0.0, Some(&f)).unwrap()["M.y"],
        vec![15.0]
    );
    // A forcing set missing the slot's buffer is an error.
    assert!(prog
        .observed(&[3.0], &p, 0.0, Some(&Forcing::empty()))
        .is_err());
}
