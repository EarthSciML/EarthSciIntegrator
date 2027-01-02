//! The states a run writes as JSON (`serve::States`): the text of the JSON
//! value, written without memory that grows with the states.
#![cfg(not(target_arch = "wasm32"))]

use earthsci_integrator::serve::{states_json, States};
use std::collections::BTreeMap;

#[path = "common/counting.rs"]
mod counting;
use counting::BYTES;

#[test]
fn the_states_are_written_as_their_json_value_is() {
    let dofs = BTreeMap::from([
        ("M.b".to_string(), vec![0]),
        ("M.\"a\"".to_string(), vec![3, 1, 2]),
        ("M.none".to_string(), vec![]),
    ]);
    let outputs = [
        (0.0, vec![1.0, -0.0, 1e-300, 0.1 + 0.2]),
        (600.0, vec![f64::NAN, f64::INFINITY, 1e21, 5e-324]),
    ];
    let mut text = Vec::new();
    States::of(&dofs, &outputs).write(&mut text).unwrap();
    let want = concat!(
        r#"{"t":[0.0,600.0],"states":{"#,
        r#""M.\"a\"":[[0.30000000000000004,-0.0,1e-300],[5e-324,null,1e+21]],"#,
        r#""M.b":[[1.0],[null]],"M.none":[[],[]]}}"#
    );
    assert_eq!(String::from_utf8(text).unwrap(), want);
    assert_eq!(states_json(&dofs, &outputs).to_string(), want);
}

#[test]
fn writing_takes_no_memory_for_the_states() {
    let bytes = |n: usize| {
        let dofs = BTreeMap::from([("M.x".to_string(), (0..n).collect::<Vec<_>>())]);
        let outputs = [(0.0, vec![0.1; n]), (1.0, vec![0.2; n])];
        let states = States::of(&dofs, &outputs);
        let before = BYTES.get();
        states.write(std::io::sink()).unwrap();
        BYTES.get() - before
    };
    assert_eq!(bytes(2), bytes(20_000));
}
