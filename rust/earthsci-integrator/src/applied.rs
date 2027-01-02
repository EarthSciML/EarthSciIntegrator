//! An operator a plan holds once for several states (spec/plan.md §7.8): its
//! documents are written for a state that stands for each of them, and are
//! evaluated for one state after the other. What the cells of a lift give
//! them is the same for each ([`crate::lifted::enter_span`]).

use crate::operator::{Call, Operator, Structure};
use crate::planned::PlannedOperator;
use crate::{Error, Scalar};
use serde_json::{json, Value};
use std::any::Any;
use std::collections::BTreeSet;

/// The `applied` member of an operator's plan entry.
pub(crate) struct Applied<'a> {
    /// The state of the operator's documents that stands for each state.
    pub(crate) state: &'a str,
    pub(crate) states: Vec<&'a str>,
}

impl<'a> Applied<'a> {
    pub(crate) fn of(entry: &'a Value) -> Option<Applied<'a>> {
        let a = entry.get("applied")?;
        Some(Applied {
            state: a["state"].as_str()?,
            states: a["states"]
                .as_array()?
                .iter()
                .filter_map(Value::as_str)
                .collect(),
        })
    }

    /// The operator's entry as it is for `state` alone.
    pub(crate) fn entry_for(&self, entry: &Value, state: &str) -> Value {
        fn replace(v: &mut Value, from: &str, to: &str) {
            match v {
                Value::String(s) if s == from => *s = to.to_string(),
                Value::Array(a) => a.iter_mut().for_each(|x| replace(x, from, to)),
                Value::Object(o) => o.values_mut().for_each(|x| replace(x, from, to)),
                _ => {}
            }
        }
        let mut out = entry.clone();
        out["writes"] = json!([state]);
        replace(&mut out["structure"], self.state, state);
        out
    }
}

/// The states of a plan's documents that stand for others: none is a state of
/// a run.
pub(crate) fn stand_ins(operators: &Value) -> BTreeSet<String> {
    operators
        .as_object()
        .into_iter()
        .flat_map(|o| o.values())
        .filter_map(|e| Some(Applied::of(e)?.state.to_string()))
        .collect()
}

/// The planned operator `op` is, or the first of those it holds.
pub(crate) fn planned(op: &dyn Any) -> Option<&PlannedOperator> {
    op.downcast_ref::<PlannedOperator>()
        .or_else(|| op.downcast_ref::<AppliedOperator>()?.each.first())
}

/// The operator, as one planned operator per state. They share the compiled
/// documents and their workspaces.
pub(crate) struct AppliedOperator {
    name: String,
    each: Vec<PlannedOperator>,
    /// Holds the inputs that are the same for every state. It adds no terms.
    once: Option<PlannedOperator>,
    /// The names of the held inputs, those held once and the first one's:
    /// every state's are the same.
    held: Vec<String>,
    averaged: Vec<String>,
    started: Vec<String>,
}

impl AppliedOperator {
    pub(crate) fn new(
        name: String,
        each: Vec<PlannedOperator>,
        once: Option<PlannedOperator>,
    ) -> AppliedOperator {
        let names = |f: fn(&dyn Operator<f64>) -> &[String]| -> Vec<String> {
            let holders = once.iter().chain(each.first());
            holders.flat_map(|o| f(o).to_vec()).collect()
        };
        AppliedOperator {
            held: names(|o| o.hold_first_inputs().unwrap_or_default()),
            averaged: names(|o| o.averaged()),
            started: names(|o| o.started()),
            name,
            each,
            once,
        }
    }

    fn each<T: Scalar>(&self) -> impl Iterator<Item = &dyn Operator<T>> {
        self.each.iter().map(|o| o as &dyn Operator<T>)
    }

    /// Those that hold inputs: the shared ones first.
    fn holders<T: Scalar>(&self) -> impl Iterator<Item = &dyn Operator<T>> {
        let once = self.once.iter().map(|o| o as &dyn Operator<T>);
        once.chain(self.each())
    }

    fn any<T: Scalar>(&self, f: impl Fn(&dyn Operator<T>) -> bool) -> bool {
        self.each().any(f)
    }

    fn union<T: Scalar>(&self, f: impl Fn(&dyn Operator<T>) -> Vec<usize>) -> Vec<usize> {
        let all: BTreeSet<usize> = self.each().flat_map(f).collect();
        all.into_iter().collect()
    }
}

/// Only its right-hand side is evaluated: the planner refuses a node that
/// needs a derivative of it.
impl<T: Scalar> Operator<T> for AppliedOperator {
    fn name(&self) -> &str {
        &self.name
    }
    fn structure(&self) -> Structure {
        Structure::Dense
    }
    fn depends_on_t(&self) -> bool {
        self.any::<T>(|o| o.depends_on_t())
    }
    fn linear_in_u(&self) -> bool {
        !self.any::<T>(|o| !o.linear_in_u())
    }
    fn writes(&self) -> Vec<usize> {
        self.union::<T>(|o| o.writes())
    }
    fn reads(&self) -> Option<Vec<usize>> {
        Some(self.union::<T>(|o| o.reads().unwrap_or_default()))
    }
    fn provides(&self, call: Call) -> bool {
        call == Call::Rhs
    }
    fn forcing_refresh_times(&self) -> Vec<f64> {
        // One set of documents, so one set of times.
        self.each::<T>()
            .next()
            .map_or(Vec::new(), |o| o.forcing_refresh_times())
    }
    fn fault(&self) -> Option<String> {
        self.holders::<T>().find_map(|o| o.fault())
    }
    fn fixed_parameters(&self) -> &[(usize, f64, String)] {
        self.each
            .first()
            .map_or(&[], |o| Operator::<T>::fixed_parameters(o))
    }
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
    fn holds(&self) -> bool {
        !self.held.is_empty()
    }
    fn hold(&self, u: &[T], p: &[f64], t: f64) {
        let _span = crate::lifted::enter_span(None);
        self.holders().for_each(|o| o.hold(u, p, t));
    }
    fn hold_for(&self, calls: &[Call], u: &[T], p: &[f64], t: f64) {
        let _span = crate::lifted::enter_span(None);
        self.holders().for_each(|o| o.hold_for(calls, u, p, t));
    }
    fn prepare_held(&self, sets: &[String], calls: &[Call]) {
        self.holders::<T>()
            .for_each(|o| o.prepare_held(sets, calls));
    }
    fn hold_first_inputs(&self) -> Option<&[String]> {
        (!self.held.is_empty()).then_some(&self.held)
    }
    fn zero_held(&self, names: &[String]) -> Result<(), Error> {
        self.holders::<T>().try_for_each(|o| o.zero_held(names))
    }
    fn averaged(&self) -> &[String] {
        &self.averaged
    }
    fn accumulate(&self, u: &[T], p: &[f64], t: f64) {
        let _span = crate::lifted::enter_span(None);
        self.holders().for_each(|o| o.accumulate(u, p, t));
    }
    fn average(&self, m: usize) {
        self.holders::<T>().for_each(|o| o.average(m));
    }
    fn started(&self) -> &[String] {
        &self.started
    }
    fn start_step(&self, u: &[T], p: &[f64], t: f64) {
        let _span = crate::lifted::enter_span(None);
        self.holders().for_each(|o| o.start_step(u, p, t));
    }
    fn unlocated_switching(&self) -> bool {
        self.any::<T>(|o| o.unlocated_switching())
    }
    fn rhs(&self, out: &mut [T], u: &[T], p: &[f64], t: f64) {
        let _span = crate::lifted::enter_span(None);
        self.each().for_each(|o| o.rhs(out, u, p, t));
    }
    fn jvp_u(&self, _: &mut [T], _: &[T], _: &[f64], _: f64, _: &[T]) {
        unimplemented!("{}: jvp_u", self.name)
    }
    fn vjp_u(&self, _: &mut [T], _: &[T], _: &[f64], _: f64, _: &[T]) {
        unimplemented!("{}: vjp_u", self.name)
    }
}
