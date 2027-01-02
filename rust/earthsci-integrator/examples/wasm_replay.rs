//! A plan held in memory, run once per request, for timing the runtime
//! compiled to WebAssembly (`wasm32-unknown-unknown`). The host
//! (`tools/wasm-replay/replay.mjs`, under Node) hands the module the plan's
//! files and then one request at a time, `{"values": {...}}` as a line of
//! `run_plan --serve` (D218, [`earthsci_integrator::serve`]), and times each
//! call with its own clock: the module has none, and no files or threads.
//!
//! ```text
//! cargo build --release -p earthsci-integrator --no-default-features --target wasm32-unknown-unknown --example wasm_replay
//! ```
//!
//! The module's interface is plain WebAssembly, with no bindings generator:
//! the host copies bytes into memory it allocates with `esi_alloc`, reads
//! each call's answer (a message, or a run's states as JSON) from
//! `esi_answer_ptr` and `esi_answer_len`, and provides `env.esi_log`, which
//! prints a message (a panic's, or a solve's recovery).

use earthsci_integrator::forcing::DataOptions;
use earthsci_integrator::lifted::{load_lifted_plan_files_with_array_inputs, LiftedSpec};
use earthsci_integrator::planned::load_plan_files_with_array_inputs_and_options;
use earthsci_integrator::serve::{Server, States};
use std::cell::RefCell;
use std::collections::BTreeMap;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    fn esi_log(ptr: *const u8, len: usize);
}

/// Prints `msg` through the host.
fn log(msg: &str) {
    #[cfg(target_arch = "wasm32")]
    unsafe {
        esi_log(msg.as_ptr(), msg.len())
    };
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("{msg}");
}

#[derive(Default)]
struct State {
    files: BTreeMap<String, Vec<u8>>,
    server: Option<Server>,
    /// A lifted plan (spec/plan.md §7.8), whose requests are `{"cells":
    /// [{...}, ...]}`, as `run_plan --serve` takes them.
    lifted: Option<LiftedSpec<f64>>,
    /// The parameters of the prepared request's cells at each macro step.
    steps: serde_json::Value,
    prepared: Option<Prepared>,
    answer: Vec<u8>,
}

/// The request [`esi_prepare`] read, with its initial state and parameters.
enum Prepared {
    Lifted,
    Ordinary {
        values: serde_json::Map<String, serde_json::Value>,
        u: Vec<f64>,
        p: Vec<f64>,
    },
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

/// `len` bytes for the host to write into, which the call they are passed
/// to takes over.
#[no_mangle]
pub extern "C" fn esi_alloc(len: usize) -> *mut u8 {
    std::mem::ManuallyDrop::new(vec![0u8; len]).as_mut_ptr()
}

/// The `len` bytes at `ptr` from [`esi_alloc`], taken over.
///
/// # Safety
///
/// `ptr` and `len` are those of one [`esi_alloc`] call, not yet taken.
unsafe fn take(ptr: *mut u8, len: usize) -> Vec<u8> {
    unsafe { Vec::from_raw_parts(ptr, len, len) }
}

/// The answer of the last call: its address.
#[no_mangle]
pub extern "C" fn esi_answer_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().answer.as_ptr())
}

/// The answer of the last call: its length in bytes.
#[no_mangle]
pub extern "C" fn esi_answer_len() -> usize {
    STATE.with(|s| s.borrow().answer.len())
}

fn bytes(states: &States) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    states.write(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

fn answer(result: Result<Vec<u8>, String>) -> i32 {
    let (code, bytes) = match result {
        Ok(b) => (0, b),
        Err(e) => (1, e.into_bytes()),
    };
    STATE.with(|s| s.borrow_mut().answer = bytes);
    code
}

/// Adds the plan file at `path` (relative to the plan directory) with the
/// given contents.
///
/// # Safety
///
/// Both buffers come from [`esi_alloc`]; they are taken over.
#[no_mangle]
pub unsafe extern "C" fn esi_add_file(
    path: *mut u8,
    path_len: usize,
    data: *mut u8,
    data_len: usize,
) -> i32 {
    let (path, data) = unsafe { (take(path, path_len), take(data, data_len)) };
    answer(
        String::from_utf8(path)
            .map_err(|e| e.to_string())
            .map(|path| {
                STATE.with(|s| s.borrow_mut().files.insert(path, data));
                Vec::new()
            }),
    )
}

/// Loads the plan from the files added, and drops them. `options` is a JSON
/// object with `array_parameters`, the names of the array parameters a
/// request may set, as in `run_plan --serve --array-parameters` (D265).
/// It also takes the run-time options `lanes`, `min_lockstep_lanes` and
/// `passes`, as in `run_plan --lanes`, `--min-lockstep-lanes` and
/// `--passes`. This runner cannot enable `projection_pushdown` on WebAssembly.
/// Invalid pass options leave the uploaded files available for a retry.
/// When `passes` is set, the host logs the pass summary.
/// The run has one thread.
///
/// # Safety
///
/// `options` comes from [`esi_alloc`]; it is taken over.
#[no_mangle]
pub unsafe extern "C" fn esi_load(options: *mut u8, options_len: usize) -> i32 {
    let options = unsafe { take(options, options_len) };
    answer((|| {
        let options: serde_json::Value =
            serde_json::from_slice(&options).map_err(|e| format!("options: {e}"))?;
        // The array parameters a request may set (D265).
        let names = options
            .get("array_parameters")
            .map(<Vec<String> as serde::Deserialize>::deserialize)
            .transpose()
            .map_err(|e| format!("options: array_parameters: {e}"))?
            .unwrap_or_default();
        let mut data = DataOptions::default();
        let passes = options.get("passes");
        if let Some(passes) = passes {
            let text = passes
                .as_str()
                .ok_or("passes: expected a string of pass switches")?;
            data.passes =
                earthsci_integrator::passes::parse_switches(text, earthsci_ast::Compiler::Native)
                    .map_err(|e| format!("passes: {e}"))?;
            if matches!(data.passes.is_on("projection_pushdown"), Ok(true)) {
                return Err("passes: projection_pushdown=on is unavailable on WebAssembly".into());
            }
        }
        let files = STATE.with(|s| std::mem::take(&mut s.borrow_mut().files));
        let lifted = files.get("plan.json").is_some_and(|text| {
            serde_json::from_slice::<serde_json::Value>(text)
                .is_ok_and(|plan| plan.get("lifts").is_some())
        });
        let configure = |spec: &earthsci_integrator::schedule::RunSpec<f64>| {
            if let Some(n) = options["lanes"].as_u64() {
                spec.set_lanes(n as usize);
            }
            if let Some(n) = options["min_lockstep_lanes"].as_u64() {
                spec.set_min_lockstep_lanes(n as usize);
            }
        };
        let (server, lifted) = if lifted {
            let lp = load_lifted_plan_files_with_array_inputs(&files, &data, &names)
                .map_err(|e| format!("load: {e}"))?;
            drop(files);
            if passes.is_some() {
                log(&lp.cell.passes.summary().to_string());
            }
            let spec = LiftedSpec::new(lp, None).map_err(|e| format!("run spec: {e}"))?;
            configure(&spec.spec);
            (None, Some(spec))
        } else {
            let lp = load_plan_files_with_array_inputs_and_options::<f64, _>(&files, &data, names)
                .map_err(|e| format!("load: {e}"))?;
            drop(files);
            if passes.is_some() {
                log(&lp.passes.summary().to_string());
            }
            let server = Server::new(lp).map_err(|e| format!("run spec: {e}"))?;
            configure(&server.spec);
            (Some(server), None)
        };
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.server = server;
            s.lifted = lifted;
            s.prepared = None;
        });
        Ok(Vec::new())
    })())
}

/// Reads the request `{"values": {...}}` and computes the initial state
/// of its run, which [`esi_run`] then runs. The two are timed apart, as
/// `run_plan --serve` reports them ("initial state", "run").
///
/// # Safety
///
/// `request` comes from [`esi_alloc`]; it is taken over.
#[no_mangle]
pub unsafe extern "C" fn esi_prepare(request: *mut u8, request_len: usize) -> i32 {
    let request = unsafe { take(request, request_len) };
    answer(STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.prepared = None;
        if let Some(spec) = &mut s.lifted {
            let req: serde_json::Value =
                serde_json::from_slice(&request).map_err(|e| format!("request: {e}"))?;
            spec.set_all(&req["cells"]).map_err(|e| e.to_string())?;
            s.steps = req["steps"].clone();
            s.prepared = Some(Prepared::Lifted);
            return Ok(Vec::new());
        }
        let server = s.server.as_ref().ok_or("no plan is loaded")?;
        let req: serde_json::Value =
            serde_json::from_slice(&request).map_err(|e| format!("request: {e}"))?;
        let values = req["values"].as_object().cloned().unwrap_or_default();
        let (u, p) = server.initial(&values)?;
        s.prepared = Some(Prepared::Ordinary { values, u, p });
        Ok(Vec::new())
    }))
}

/// Runs the request [`esi_prepare`] read; the answer is the run's states
/// at every output time, as `run_plan --serve` writes them
/// (`{"t": [...], "states": {...}}`), or the error.
#[no_mangle]
pub extern "C" fn esi_run() -> i32 {
    // Taken out for the run, so that the run can log.
    let prepared = STATE.with(|s| s.borrow_mut().prepared.take());
    let Some(prepared) = prepared else {
        return answer(Err("no request is prepared".into()));
    };
    let Prepared::Ordinary {
        values,
        mut u,
        mut p,
    } = prepared
    else {
        let spec = STATE.with(|s| s.borrow_mut().lifted.take().unwrap());
        let steps = STATE.with(|s| s.borrow_mut().steps.take());
        let result = spec
            .forward_steps(&steps)
            .map_err(|e| e.to_string())
            .and_then(|out| bytes(&spec.run_states(&out)));
        STATE.with(|s| s.borrow_mut().lifted = Some(spec));
        return answer(result);
    };
    let mut server = STATE.with(|s| s.borrow_mut().server.take().unwrap());
    let result = (|| {
        server.apply(&values, &mut u, &mut p)?;
        let out = server.run(&u, &p)?;
        for r in &out.recoveries {
            log(&format!(
                "solve {} at t = {}: converged after recover {:?}, {} iterations in the last attempt",
                r.path, r.t, r.recover, r.iterations
            ));
        }
        bytes(&States::of(&server.dofs, &out.outputs))
    })();
    STATE.with(|s| s.borrow_mut().server = Some(server));
    answer(result)
}

/// Sends a panic's message to the host before the module traps. Call once,
/// first.
#[no_mangle]
pub extern "C" fn esi_init() {
    std::panic::set_hook(Box::new(|info| log(&format!("panic: {info}"))));
}

/// How many threads the runtime has started (none, on `wasm32`).
#[no_mangle]
pub extern "C" fn esi_threads_started() -> usize {
    earthsci_integrator::threads_started()
}

#[cfg(test)]
mod tests {
    use super::*;
    use earthsci_integrator::planned::load_plan_with_array_inputs;
    use std::path::Path;

    #[test]
    fn load_rejects_malformed_array_parameter_options() {
        for options in [
            br#"{"array_parameters":"Box.s"}"#.as_slice(),
            br#"{"array_parameters":["Box.s",3]}"#,
            br#"{"array_parameters":null}"#,
        ] {
            let ptr = esi_alloc(options.len());
            let code = unsafe {
                std::ptr::copy_nonoverlapping(options.as_ptr(), ptr, options.len());
                esi_load(ptr, options.len())
            };
            assert_eq!(code, 1);
            STATE.with(|s| {
                let state = s.borrow();
                let error = std::str::from_utf8(&state.answer).unwrap();
                assert!(error.starts_with("options: array_parameters:"), "{error}");
            });
        }
    }

    fn load(options: &[u8]) -> i32 {
        let ptr = esi_alloc(options.len());
        unsafe {
            std::ptr::copy_nonoverlapping(options.as_ptr(), ptr, options.len());
            esi_load(ptr, options.len())
        }
    }

    fn prepare(request: &[u8]) -> i32 {
        let ptr = esi_alloc(request.len());
        unsafe {
            std::ptr::copy_nonoverlapping(request.as_ptr(), ptr, request.len());
            esi_prepare(ptr, request.len())
        }
    }

    fn upload(lifted: bool) {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/toy_advection_reaction/strang.golden");
        let mut files = BTreeMap::from([(
            "plan.json".into(),
            std::fs::read(dir.join("plan.json")).unwrap(),
        )]);
        for entry in std::fs::read_dir(dir.join("derived")).unwrap() {
            let entry = entry.unwrap();
            let path = format!("derived/{}", entry.file_name().to_str().unwrap());
            files.insert(path, std::fs::read(entry.path()).unwrap());
        }
        if lifted {
            let mut plan: serde_json::Value = serde_json::from_slice(&files["plan.json"]).unwrap();
            plan["esm_integrator"] = serde_json::json!("0.2.0");
            plan["lifts"] =
                serde_json::json!([{"axes":[{"index_set":"x","size":2}],"components":["Box"]}]);
            files.insert("plan.json".into(), serde_json::to_vec(&plan).unwrap());
        }
        STATE.with(|s| s.borrow_mut().files = files);
    }

    #[test]
    fn lifted_requests_are_consumed_once() {
        upload(true);
        assert_eq!(load(b"{}"), 0);
        assert_eq!(esi_run(), 1);
        let request = br#"{"cells":[{},{}]}"#;
        assert_eq!(prepare(request), 0);
        assert_eq!(prepare(br#"{"cells":[{},null]}"#), 1);
        assert_eq!(esi_run(), 1);
        assert_eq!(prepare(request), 0);
        assert_eq!(esi_run(), 0);
        assert_eq!(esi_run(), 1);
    }

    #[test]
    fn switching_plans_discards_the_previous_request() {
        for lifted in [false, true, false] {
            upload(lifted);
            assert_eq!(
                load(br#"{"lanes":3,"min_lockstep_lanes":2,"passes":"projection_pushdown=off"}"#),
                0
            );
            STATE.with(|s| assert_eq!(s.borrow().server.is_none(), lifted));
            assert_eq!(esi_run(), 1);
            let request: &[u8] = if lifted {
                br#"{"cells":[{},{}]}"#
            } else {
                b"{}"
            };
            assert_eq!(prepare(request), 0);
            assert_eq!(esi_run(), 0);
            assert_eq!(prepare(request), 0);
        }
    }

    #[test]
    fn unsupported_projection_pushdown_keeps_files_for_retry() {
        upload(false);
        assert_eq!(load(br#"{"passes":"projection_pushdown=on"}"#), 1);
        STATE.with(|s| {
            let state = s.borrow();
            assert_eq!(
                state.answer,
                b"passes: projection_pushdown=on is unavailable on WebAssembly"
            );
        });
        let code = load(br#"{"passes":"projection_pushdown=off"}"#);
        STATE.with(|s| assert_eq!(code, 0, "{}", String::from_utf8_lossy(&s.borrow().answer)));
    }

    #[test]
    fn an_unprepared_run_keeps_the_plan_and_array_overrides() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/conformance/plans/fixtures/toy_subcycle_groups/limits.golden");
        let lp = load_plan_with_array_inputs(&dir, &DataOptions::default(), ["Box.s"]).unwrap();
        let server = Server::new(lp).unwrap();
        STATE.with(|s| s.borrow_mut().server = Some(server));

        assert_eq!(prepare(br#"{"values":{"Box.s":[3.0,20.0]}}"#), 0);
        assert_eq!(esi_run(), 0);
        let states = STATE.with(|s| s.borrow().answer.clone());

        assert_eq!(esi_run(), 1);
        STATE.with(|s| assert_eq!(s.borrow().answer, b"no request is prepared"));

        assert_eq!(prepare(b"{}"), 0);
        assert_eq!(esi_run(), 0);
        STATE.with(|s| assert_eq!(s.borrow().answer, states));
    }
}
