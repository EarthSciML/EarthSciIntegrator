//! EarthSciAST's optimization-pass switches for every document of a plan
//! (spec/operator-interface.md §8.1, D249).
//!
//! EarthSciAST names the passes a build applies and lets a caller switch
//! each one per build (`earthsci_ast::PassSwitches`, EarthSciAST's
//! esm-libraries-spec §2.5.14). A run takes the switches as a run-time
//! option ([`DataOptions::passes`], `run_plan --passes`), never a key of the
//! plan or the run config, and every EarthSciAST Problem the runtime builds
//! from the plan is built through [`Builds::problem`], which sets them and
//! tallies the passes each Problem's compiler report says ran. No other code
//! of this crate calls `esm_problem` (the crate's `clippy.toml` refuses it),
//! so a new place that builds a document cannot leave the switches out.
//!
//! [`PassSummary`] is the tally: per pass, whether it is on, for how many of
//! the plan's documents it ran, and how often it changed something.

use crate::forcing::DataOptions;
use earthsci_ast::{
    optimization_passes, Compiler, EsmProblem, PassEffect, PassLevel, PassRecord, PassSwitches,
    ProblemInput, ProblemOptions,
};
use serde_json::{json, Value};
use std::fmt;
use std::sync::{Arc, Mutex};

/// How the runtime builds every EarthSciAST Problem of one plan: the
/// compiler of the documents' programs, the run's pass switches, and the
/// tally of what the builds' passes did. Cloned into everything that builds
/// a document later (an initial state with other defaults, D218); every
/// clone adds to one tally.
#[derive(Clone)]
pub(crate) struct Builds {
    /// The compiler of every program built from the plan's documents
    /// ([`DataOptions::compiler`]; `native` when it names none). Each
    /// Problem itself is built `native`, and its program by this compiler.
    pub(crate) compiler: Compiler,
    switches: PassSwitches,
    tally: PassTally,
}

impl Builds {
    /// The builds of a plan loaded with `data`.
    pub(crate) fn new(data: &DataOptions) -> Self {
        Builds {
            compiler: data.compiler.unwrap_or(Compiler::Native),
            switches: data.passes,
            tally: PassTally::new(data.passes),
        }
    }

    /// EarthSciAST's Problem of `input`, built with the options `opts`
    /// makes and the run's pass switches, which replace whatever `opts`
    /// set. With `fill`, an unknown nothing gives a starting value starts
    /// from it (`numeric::esm_problem_unset_initial`, D229); without, such
    /// an unknown is EarthSciAST's refusal. The Problem's pass records are
    /// added to the tally.
    pub(crate) fn problem(
        &self,
        input: ProblemInput<'_>,
        tspan: (f64, f64),
        mut opts: impl FnMut() -> Result<ProblemOptions, String>,
        fill: Option<f64>,
    ) -> Result<EsmProblem, String> {
        let switches = self.switches;
        let mut with_switches = || {
            let mut o = opts()?;
            o.passes = switches;
            Ok(o)
        };
        // The one place this crate builds a Problem (see the module's
        // documentation and the crate's clippy.toml).
        #[allow(clippy::disallowed_methods)]
        let prob = match fill {
            Some(fill) => earthsci_integrator_planner::numeric::esm_problem_unset_initial(
                input,
                tspan,
                with_switches,
                fill,
            )?,
            None => earthsci_ast::esm_problem(input, tspan, with_switches()?)
                .map_err(|e| e.to_string())?,
        };
        self.tally.add(prob.compiler_report().passes());
        Ok(prob)
    }

    /// The tally every clone of these builds adds to.
    pub(crate) fn tally(&self) -> PassTally {
        self.tally.clone()
    }
}

/// What the passes did over the Problems a loaded plan built: a handle to
/// a tally that later builds (an initial state with other defaults, D218)
/// keep adding to. [`Self::summary`] reads it.
#[derive(Clone)]
pub struct PassTally {
    switches: PassSwitches,
    totals: Arc<Mutex<Totals>>,
}

#[derive(Default)]
struct Totals {
    documents: usize,
    /// Per pass and backend, in the order first reported.
    rows: Vec<(PassRecord, usize)>,
}

impl PassTally {
    fn new(switches: PassSwitches) -> Self {
        PassTally {
            switches,
            totals: Arc::default(),
        }
    }

    fn add(&self, records: &[PassRecord]) {
        let mut t = self.totals.lock().unwrap_or_else(|e| e.into_inner());
        t.documents += 1;
        for r in records {
            let row = match t
                .rows
                .iter()
                .position(|(x, _)| x.name == r.name && x.backend == r.backend)
            {
                Some(i) => &mut t.rows[i],
                None => {
                    t.rows.push((
                        PassRecord {
                            ran: false,
                            fired: 0,
                            ..*r
                        },
                        0,
                    ));
                    t.rows.last_mut().expect("just pushed")
                }
            };
            if r.ran {
                row.0.ran = true;
                row.1 += 1;
            }
            row.0.fired += r.fired;
        }
    }

    /// The summary of every build so far.
    pub fn summary(&self) -> PassSummary {
        let t = self.totals.lock().unwrap_or_else(|e| e.into_inner());
        let mut passes = Vec::new();
        for info in optimization_passes() {
            let on = self
                .switches
                .is_on(info.name)
                .expect("a pass of EarthSciAST's registry");
            let mut reported = false;
            for (r, documents) in t.rows.iter().filter(|(r, _)| r.name == info.name) {
                reported = true;
                passes.push(PassTotal {
                    name: info.name,
                    level: info.level,
                    backend: r.backend,
                    on,
                    default_on: info.default_on,
                    may_change: info.may_change,
                    documents: *documents,
                    fired: r.fired,
                });
            }
            if !reported {
                passes.push(PassTotal {
                    name: info.name,
                    level: info.level,
                    backend: None,
                    on,
                    default_on: info.default_on,
                    may_change: info.may_change,
                    documents: 0,
                    fired: 0,
                });
            }
        }
        PassSummary {
            switches: self.switches,
            documents: t.documents,
            passes,
        }
    }
}

/// The optimization passes over the Problems built for one plan (D249).
#[derive(Clone, Debug, PartialEq)]
pub struct PassSummary {
    /// The run's switches, as given.
    pub switches: PassSwitches,
    /// The Problems built (each derived document once, and each initial
    /// state built since).
    pub documents: usize,
    /// One row per pass of EarthSciAST's registry, in its order, and per
    /// backend the builds reported it for; a pass no build reported has one
    /// row with no backend.
    pub passes: Vec<PassTotal>,
}

/// One pass in a [`PassSummary`].
#[derive(Clone, Debug, PartialEq)]
pub struct PassTotal {
    pub name: &'static str,
    pub level: PassLevel,
    /// The backend the builds ran a backend pass for (`"tape"` or `"xla"`);
    /// `None` for a document pass, or a pass no build reported.
    pub backend: Option<&'static str>,
    /// Whether the run's switches have it on.
    pub on: bool,
    /// Whether it is on when no switch names it.
    pub default_on: bool,
    /// What it may change in a result.
    pub may_change: PassEffect,
    /// The documents whose build ran it.
    pub documents: usize,
    /// Its `fired` counts summed over those builds: how often it changed
    /// something, in the pass's own unit (EarthSciAST's `PassRecord`).
    pub fired: u64,
}

impl PassSummary {
    /// The passes that may change the last bits of a result and are
    /// switched away from their defaults. A run with any is a measuring
    /// run: the plan's results are defined with EarthSciAST's defaults, and
    /// this run's may differ from them in the last bits (D249).
    pub fn measuring(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = self
            .passes
            .iter()
            .filter(|p| p.may_change == PassEffect::LastBits && p.on != p.default_on)
            .map(|p| p.name)
            .collect();
        out.dedup();
        out
    }

    /// The summary as JSON: `{"switches": "fuse=off", "documents": n,
    /// "measuring": [names], "passes": [{"name", "level", "backend", "on",
    /// "default_on", "may_change", "documents", "fired"}, ...]}`, the form a
    /// run's report carries.
    pub fn to_json(&self) -> Value {
        json!({
            "switches": self.switches.to_string(),
            "documents": self.documents,
            "measuring": self.measuring(),
            "passes": self.passes.iter().map(|p| json!({
                "name": p.name,
                "level": p.level.as_str(),
                "backend": p.backend,
                "on": p.on,
                "default_on": p.default_on,
                "may_change": p.may_change.as_str(),
                "documents": p.documents,
                "fired": p.fired,
            })).collect::<Vec<_>>(),
        })
    }
}

impl fmt::Display for PassSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let given = self.switches.to_string();
        writeln!(
            f,
            "optimization passes over {} documents (switches: {})",
            self.documents,
            if given.is_empty() { "none" } else { &given }
        )?;
        writeln!(
            f,
            "  {:<22} {:<9} {:<8} {:<4} {:>10} {:>12}",
            "pass", "level", "backend", "on", "documents", "changes"
        )?;
        for p in &self.passes {
            writeln!(
                f,
                "  {:<22} {:<9} {:<8} {:<4} {:>10} {:>12}",
                p.name,
                p.level.as_str(),
                p.backend.unwrap_or("-"),
                if p.on { "on" } else { "off" },
                p.documents,
                p.fired
            )?;
        }
        let m = self.measuring();
        if !m.is_empty() {
            writeln!(
                f,
                "  a measuring run: {} switched from the default, so results may differ \
                 from the plan's in the last bits",
                m.join(", ")
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(
        name: &'static str,
        backend: Option<&'static str>,
        ran: bool,
        fired: u64,
    ) -> PassRecord {
        PassRecord {
            name,
            level: if backend.is_some() {
                PassLevel::Backend
            } else {
                PassLevel::Document
            },
            backend,
            ran,
            fired,
        }
    }

    /// The tally adds builds per pass and backend, keeps EarthSciAST's
    /// order, and lists a pass no build reported.
    #[test]
    fn tally_sums_builds_in_registry_order() {
        let switches = PassSwitches::parse("fuse=off").unwrap();
        let tally = PassTally::new(switches);
        tally.add(&[
            record("projection_pushdown", None, false, 0),
            record("fuse", Some("tape"), false, 0),
            record("value_numbering", Some("tape"), true, 5),
        ]);
        tally.add(&[
            record("projection_pushdown", None, false, 0),
            record("fuse", Some("tape"), false, 0),
            record("value_numbering", Some("tape"), true, 2),
        ]);
        let s = tally.summary();
        assert_eq!(s.documents, 2);
        assert_eq!(s.passes.len(), optimization_passes().len());
        for (row, info) in s.passes.iter().zip(optimization_passes()) {
            assert_eq!(row.name, info.name);
        }
        let row = |n: &str| s.passes.iter().find(|p| p.name == n).unwrap();
        assert!(!row("fuse").on && row("fuse").documents == 0);
        assert_eq!(
            (
                row("value_numbering").documents,
                row("value_numbering").fired
            ),
            (2, 7)
        );
        assert_eq!(row("narrow").backend, None);
        assert!(s.measuring().is_empty());
        assert_eq!(s.to_json()["switches"], "fuse=off");
        assert!(s.to_string().contains("fuse"));
    }
}
