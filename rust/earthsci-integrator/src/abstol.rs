//! Named absolute tolerances (spec/run-config.md §4.2): the values of a
//! `control.abstol` or a subcycle's `tolerance.abstol` that names a parameter
//! or an observed, read from the plan's `abstol` documents (spec/plan.md
//! §6.8).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::Value;

use crate::algebraic::FrozenEval;
use crate::toy::ToyProblem;
use crate::Error;
use earthsci_integrator_solvers::norm::Tolerances;
use earthsci_integrator_solvers::Scalar;

/// The entries of a tolerance vector that documents give.
#[derive(Clone)]
pub struct NamedAbstol {
    what: String,
    // Distinct document elements needed by these DOFs, in local order.
    elements: Vec<Vec<usize>>,
    /// Each document's evaluator, by the name of its value.
    docs: Vec<(String, Arc<dyn FrozenEval>)>,
    /// `(entry of the vector, its model DOF, document, element of the
    /// document's local selection)`, ascending by entry.
    at: Vec<(usize, usize, usize, usize)>,
}

impl std::fmt::Debug for NamedAbstol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.docs.iter().map(|d| d.0.as_str()).collect();
        f.debug_struct("NamedAbstol")
            .field("docs", &names)
            .field("entries", &self.at.len())
            .finish()
    }
}

/// The absolute tolerances of the model DOFs `dofs` that `abstol` gives, a
/// number, a name or an object keyed by state (1e-6 where it says nothing),
/// and what its names give. An entry a name gives is NaN in the vector until
/// [`NamedAbstol::fill`] sets it. `dims` is the plan's `abstol_dims`
/// (spec/plan.md §7.1); `what` is the node, for messages.
pub(crate) fn resolve<'v, T: Scalar>(
    abstol: Option<&'v Value>,
    dims: Option<&BTreeMap<String, Vec<usize>>>,
    pb: &ToyProblem<T>,
    dofs: &[usize],
    what: &str,
) -> Result<(Vec<f64>, Option<Arc<NamedAbstol>>), Error> {
    let bad = |m: String| Error::Config(format!("{what}: {m}"));
    let document = |name: &str| {
        pb.abstols.get(name).cloned().ok_or_else(|| {
            bad(format!("the absolute tolerance {name} has no document; named tolerances come from a plan (spec/plan.md §6.8)"))
        })
    };
    let mut out = vec![1e-6; dofs.len()];
    let of: Box<dyn Fn(usize) -> Option<&'v Value> + '_> = match abstol {
        None => return Ok((out, None)),
        Some(v) if v.is_number() => {
            out.fill(v.as_f64().unwrap_or(f64::NAN));
            return Ok((out, None));
        }
        Some(v @ Value::String(_)) => Box::new(move |_| Some(v)),
        Some(Value::Object(m)) => {
            for (name, val) in m {
                if !val.is_number() && !val.is_string() {
                    return Err(bad(format!("abstol for {name} is not a number or a name")));
                }
                if let Some(name) = val.as_str() {
                    document(name)?;
                }
                // The plan's layout indexes its states by name. The
                // hand-written toys do not have that index.
                if pb
                    .extents
                    .get(name)
                    .is_none_or(|(j, _)| pb.variables.get(*j) != Some(name))
                    && !pb.variables.iter().any(|v| v == name)
                {
                    return Err(Error::Config(format!(
                        "{name:?} is not a variable of {}",
                        pb.name
                    )));
                }
            }
            Box::new(move |j| m.get(&pb.variables[j]))
        }
        Some(v) => return Err(bad(format!("abstol {v}"))),
    };
    let mut docs: Vec<(String, Arc<dyn FrozenEval>)> = Vec::new();
    let mut at = Vec::new();
    let mut elements: Vec<Vec<usize>> = Vec::new();
    let mut positions = std::collections::HashMap::new();
    for (i, &j) in dofs.iter().enumerate() {
        let name = match of(j) {
            None => continue,
            Some(Value::String(name)) => name,
            Some(v) => {
                out[i] = v.as_f64().unwrap_or(f64::NAN);
                continue;
            }
        };
        let d = match docs.iter().position(|d| d.0 == *name) {
            Some(d) => d,
            None => {
                elements.push(Vec::new());
                docs.push((name.clone(), document(name)?));
                docs.len() - 1
            }
        };
        let state = &pb.variables[j];
        let (first, ext) = pb
            .extents
            .get(state)
            .ok_or_else(|| bad(format!("{state} has no extents")))?;
        let dims = dims.and_then(|d| d.get(state)).ok_or_else(|| {
            bad(format!(
                "abstol_dims does not place {name} on {state} (spec/plan.md §7.1)"
            ))
        })?;
        // The state's indices, column-major, then the value's element.
        let (mut element, mut stride) = (0, 1);
        for &d in dims {
            let e = *d
                .checked_sub(1)
                .and_then(|d| ext.get(d))
                .ok_or_else(|| bad(format!("abstol_dims gives {state} the dimension {d}")))?;
            let before: usize = ext[..d - 1].iter().product();
            element += (j - first) / before % e * stride;
            stride *= e;
        }
        out[i] = f64::NAN;
        let local = *positions.entry((d, element)).or_insert_with(|| {
            elements[d].push(element);
            elements[d].len() - 1
        });
        at.push((i, j, d, local));
    }
    let named = (!at.is_empty()).then(|| {
        Arc::new(NamedAbstol {
            what: what.to_owned(),
            docs,
            elements,
            at,
        })
    });
    Ok((out, named))
}

impl NamedAbstol {
    /// Sets the entries of `tol` the documents give to their values at the
    /// model state read through `x`, of length `n`. A value that is not
    /// positive and finite at an entry of the norm ends the run; `describe`
    /// names a model DOF.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill(
        &self,
        tol: &mut Tolerances,
        x: &dyn Fn(usize) -> f64,
        n: usize,
        p: &[f64],
        t: f64,
        describe: &dyn Fn(usize) -> String,
    ) -> Result<(), Error> {
        let what = &self.what;
        let mut values = Vec::with_capacity(self.docs.len());
        for ((name, f), elements) in self.docs.iter().zip(&self.elements) {
            let v = f
                .selected_values(x, n, p, t, elements)
                .map_err(|m| Error::Run(format!("{what}: absolute tolerance {name}: {m}")))?;
            values.push(v);
        }
        for &(i, j, d, e) in &self.at {
            let name = &self.docs[d].0;
            let v = values[d][e];
            if tol.counts(i) && !(v > 0.0 && v.is_finite()) {
                return Err(Error::Run(format!(
                    "InvalidTolerance: {what}: absolute tolerance {name} is {v} at {} at t = {t}; it must be positive and finite (spec/run-config.md §4.2)",
                    describe(j)
                )));
            }
            tol.abstol[i] = v;
        }
        Ok(())
    }

    /// `tol` with the documents' values, or `tol` itself when none names one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn at<'t>(
        named: Option<&Self>,
        tol: &'t Tolerances,
        x: &dyn Fn(usize) -> f64,
        n: usize,
        p: &[f64],
        t: f64,
        describe: &dyn Fn(usize) -> String,
    ) -> Result<Cow<'t, Tolerances>, Error> {
        let Some(named) = named else {
            return Ok(Cow::Borrowed(tol));
        };
        let mut tol = tol.clone();
        named.fill(&mut tol, x, n, p, t, describe)?;
        Ok(Cow::Owned(tol))
    }
}
