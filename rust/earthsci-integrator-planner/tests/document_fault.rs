#![cfg(target_os = "linux")]

use earthsci_integrator_planner::numeric::{DocumentThreads, Dofs, Forcing, Program};
use serde_json::{json, Map, Value};

#[test]
fn threaded_document_reports_a_fault_in_a_later_batched_call() {
    const CHILD: &str = "ESI_TEST_DOCUMENT_FAULT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // EarthSciAST reads the process cap once and starts workers lazily.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "threaded_document_reports_a_fault_in_a_later_batched_call",
            ])
            .env(CHILD, "1")
            .env("RAYON_NUM_THREADS", "2")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{stderr}"
        );
        return;
    }

    // Four independent calls to the same lookup form a batch. Use enough
    // cells for the native executor to dispatch without a forced split.
    let n = 20_000;
    let fields = ["u1", "u2", "u3", "u4"];
    let mut vars = Map::new();
    vars.insert("C".into(), json!({"type": "unknown", "shape": ["c"]}));
    let mut equations = vec![
        json!({"lhs": "C", "rhs": {"op": "const", "args": [], "value": [1.0, 2.0, 3.0, 4.0]}}),
    ];
    let per_cell = |expr: Value| {
        json!({
            "op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, n]},
            "expr": expr
        })
    };
    for (i, field) in fields.iter().enumerate() {
        vars.insert(
            (*field).into(),
            json!({"type": "unknown", "shape": ["i"], "default": 0.5}),
        );
        let at = json!({"op": "index", "args": [field, "i"]});
        let lhs = per_cell(json!({"op": "D", "args": [at], "wrt": "t"}));
        let call = json!({"op": "apply_operator", "args": [], "name": "pick",
                          "bindings": {"a": "C", "x": at}});
        let rhs = per_cell(json!({"op": "+", "args": [call, i + 1]}));
        equations.push(json!({"lhs": lhs, "rhs": rhs}));
    }
    let read_at = |x: Value| {
        json!({"op": "index", "args": ["a",
            {"op": "+", "args": [{"op": "floor", "args": [x]}, 4]}]})
    };
    let doc = json!({
        "esm": "2.0.0", "metadata": {"name": "document-thread-fault"},
        "models": {"M": {
            "variables": vars, "equations": equations,
            "operators": {"pick": {"params": ["a", "x"], "body":
                {"op": "+", "args": [
                    {"op": "*", "args": [2.0, read_at(json!("x"))]},
                    read_at(json!({"op": "-", "args": ["x", 2.0]}))
                ]}
            }}
        }}
    });
    let dofs = Dofs::from_shapes(fields.map(|field| (format!("M.{field}"), vec![n])));
    let serial = Program::new(&doc, (0.0, 1.0), &dofs).unwrap();
    let forcing = Forcing::empty();
    let mut u = vec![0.5; n * fields.len()];
    serial.eval(&dofs, &u, 0.0, &forcing).unwrap();
    // Only the last call reads C[5].
    u[dofs.dofs_of("M.u4").unwrap().start] = 1.5;
    let want = serial.eval(&dofs, &u, 0.0, &forcing).unwrap_err();
    assert!(
        want.starts_with("EarthSciAST evaluation: E_TREEWALK_CONSTARRAY_OOB:"),
        "{want}"
    );

    let threaded = serial.with_document_threads(DocumentThreads::new(2));
    assert!(!tape_worker_started());
    let result = threaded.eval(&dofs, &u, 0.0, &forcing);
    assert!(
        tape_worker_started(),
        "evaluation never dispatched tape work"
    );
    assert_eq!(
        result.err(),
        Some(want),
        "the last batched call must report its fault"
    );
}

fn tape_worker_started() -> bool {
    std::fs::read_dir("/proc/self/task")
        .unwrap()
        .filter_map(|task| std::fs::read_to_string(task.ok()?.path().join("comm")).ok())
        .any(|name| name.starts_with("earthsci-tape-"))
}
