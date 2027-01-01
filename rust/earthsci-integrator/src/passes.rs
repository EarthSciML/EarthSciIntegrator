//! EarthSciAST's optimization-pass switches for every document of a plan
//! (spec/operator-interface.md §8.1, D249).
//!
//! EarthSciAST names the passes a build applies and lets a caller switch
//! each one per build (`earthsci_ast::PassSwitches`, EarthSciAST's
//! esm-libraries-spec §2.5.14). A run takes the switches as a run-time
//! option ([`DataOptions::passes`], `run_plan --passes`), never a key of the
//! plan or the run config, and every EarthSciAST Problem the runtime builds
//! from the plan is built through [`Builds`], which sets them. No other code
//! of this crate calls `esm_problem` (the crate's `clippy.toml` refuses it),
//! so a new place that builds a document cannot leave the switches out.
//!
//! These are not the planner's passes (`kept_observeds`, ...), which the run
//! config's `passes` switches (spec/run-config.md §7.6) and which have
//! already run when a plan is loaded: [`parse_switches`] refuses a planner
//! pass's name, saying where it is switched, and the planner refuses one of
//! these in the run config.
//!
//! [`PassTally`] keeps what every build of the plan did: per program built
//! from a derived document, its own pass records
//! ([`earthsci_ast::RhsProgram::passes`], read when asked, so the tiling a
//! program's first workspace chooses is in them), and per Problem built for
//! no program (an initial state, the model's data), its compiler report's.
//! [`PassTally::builds`] lists them; [`PassSummary`] adds them up.

use crate::forcing::DataOptions;
use earthsci_ast::{
    optimization_passes, rhs_program_compiled, Compiler, EsmProblem, PassEffect, PassLevel,
    PassRecord, PassSwitches, ProblemInput, ProblemOptions, RhsProgram,
};
use serde_json::{json, Value};
use std::fmt;
use std::sync::{Arc, Mutex};

/// The backend whose passes run for the programs `compiler` builds
/// (EarthSciAST's `PassInfo::backends`): the tape under `native`, the XLA
/// emitter under `xla`; none under the interpreter.
fn backend_of(compiler: Compiler) -> Option<&'static str> {
    match compiler {
        Compiler::Native => Some("tape"),
        Compiler::Xla => Some("xla"),
        _ => None,
    }
}

/// The switches of the text `text` (EarthSciAST's form, `fuse=off,narrow=off`)
/// for a run whose programs `compiler` builds, refused where they would not
/// do what they say (D249): a name of the planner's passes (switched in the
/// run config, spec/run-config.md §7.6), a name EarthSciAST does not know,
/// a part that is not `name=on|off`, or a backend pass of a backend this
/// run does not use ([`check`]).
pub fn parse_switches(text: &str, compiler: Compiler) -> Result<PassSwitches, String> {
    let planner = earthsci_integrator_planner::runconfig::planner_passes();
    for part in text.split(',') {
        let name = part.split('=').next().unwrap_or("").trim();
        if planner.iter().any(|p| p == name) {
            return Err(format!(
                "`{name}` is a pass of the planner, not of EarthSciAST: switch it in the run \
                 config's `passes` (spec/run-config.md §7.6) and plan again; a plan holds \
                 its result. The run-time switches are EarthSciAST's passes: {}",
                pass_names()
            ));
        }
    }
    let switches = PassSwitches::parse(text).map_err(|e| e.to_string())?;
    check(switches, compiler)?;
    Ok(switches)
}

/// EarthSciAST's pass names, in its order.
fn pass_names() -> String {
    optimization_passes()
        .iter()
        .map(|p| p.name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Refuses switches that name a backend pass of a backend whose programs
/// this run does not build: under `xla`, a pass of the tape only, and the
/// like. Switching it would change nothing, and a measurement that switched
/// it would measure nothing (D249).
pub fn check(switches: PassSwitches, compiler: Compiler) -> Result<(), String> {
    let backend = backend_of(compiler);
    for (name, _) in switches.explicit() {
        let Some(info) = optimization_passes().iter().find(|p| p.name == name) else {
            continue;
        };
        if info.level == PassLevel::Backend && !backend.is_some_and(|b| info.backends.contains(&b))
        {
            return Err(format!(
                "`{name}` is a pass of the {} backend, and this run's programs are built by \
                 the {} compiler, which does not run it",
                info.backends.join(" and "),
                compiler.as_str()
            ));
        }
    }
    Ok(())
}

/// How the runtime builds every EarthSciAST Problem and program of one plan:
/// the compiler of the documents' programs, the run's pass switches, and the
/// tally of what the builds' passes did. Cloned into everything that builds
/// a document later (an initial state with other defaults, D218; a shifted
/// product on first use); every clone adds to one tally.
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

    /// These builds with every program compiled by `native`, whatever
    /// compiler the plan's documents take: an initial state is EarthSciAST's
    /// own, bit for bit.
    pub(crate) fn native(&self) -> Self {
        Builds {
            compiler: Compiler::Native,
            ..self.clone()
        }
    }

    /// EarthSciAST's Problem of `input`, built with the options `opts`
    /// makes and the run's pass switches, which replace whatever `opts`
    /// set. With `fill`, an unknown nothing gives a starting value starts
    /// from it (`numeric::esm_problem_unset_initial`, D229); without, such
    /// an unknown is EarthSciAST's refusal.
    fn build(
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
        Ok(prob)
    }

    /// [`Self::build`] of a Problem the runtime uses without a program of
    /// its own (an initial state, the model's data), named `label` in the
    /// tally, which takes its compiler report's pass records.
    pub(crate) fn problem(
        &self,
        label: &str,
        input: ProblemInput<'_>,
        tspan: (f64, f64),
        opts: impl FnMut() -> Result<ProblemOptions, String>,
        fill: Option<f64>,
    ) -> Result<EsmProblem, String> {
        let prob = self.build(input, tspan, opts, fill)?;
        self.tally.push(
            label,
            Built::Problem(prob.compiler_report().passes().to_vec()),
        );
        Ok(prob)
    }

    /// [`Self::build`] and the program the compiler of these builds makes of
    /// it (`rhs_program_compiled`, §8.1), named `label` in the tally, which
    /// keeps the program and reads its pass records when asked.
    pub(crate) fn program(
        &self,
        label: &str,
        input: ProblemInput<'_>,
        tspan: (f64, f64),
        opts: impl FnMut() -> Result<ProblemOptions, String>,
        fill: Option<f64>,
    ) -> Result<(EsmProblem, RhsProgram), String> {
        let prob = self.build(input, tspan, opts, fill)?;
        let prog = rhs_program_compiled(&prob, self.compiler)
            .map_err(|e| format!("EarthSciAST rhs_program ({}): {e}", self.compiler.as_str()))?;
        self.tally.push(
            label,
            Built::Program {
                prog: prog.clone(),
                inherited_document_passes: false,
            },
        );
        Ok((prob, prog))
    }

    /// Count `prog`, a program cut from one of these builds' programs (a
    /// selection of its terms), among the plan's builds as `label`.
    pub(crate) fn note_selection(&self, label: &str, prog: &RhsProgram) {
        self.tally.push(
            label,
            Built::Program {
                prog: prog.clone(),
                inherited_document_passes: true,
            },
        );
    }

    /// The tally every clone of these builds adds to.
    pub(crate) fn tally(&self) -> PassTally {
        self.tally.clone()
    }
}

/// One build of a plan's tally.
#[derive(Clone)]
enum Built {
    /// A Problem built for no program: its compiler report's records.
    Problem(Vec<PassRecord>),
    /// A program: its records are read when asked.
    Program {
        prog: RhsProgram,
        inherited_document_passes: bool,
    },
}

/// What the passes did in one build of a plan ([`PassTally::builds`]).
#[derive(Clone, Debug, PartialEq)]
pub struct BuildPasses {
    /// The build's document: its path in the plan (`derived/<op>.rhs.esm`),
    /// or what the runtime built it for (`initial state`, `model data`).
    pub label: String,
    /// Whether it is a program (EarthSciAST's `RhsProgram`), rather than a
    /// Problem the runtime evaluates without one.
    pub program: bool,
    /// Its pass records: for a program, `RhsProgram::passes` (the document
    /// passes, then the backend passes of the compiler that built it); for a
    /// Problem, its compiler report's.
    pub records: Vec<PassRecord>,
}

/// What the passes did over the Problems and programs a loaded plan built:
/// a handle that later builds (an initial state with other defaults, D218;
/// a shifted product on first use) keep adding to. [`Self::builds`] lists
/// them and [`Self::summary`] adds them up.
#[derive(Clone)]
pub struct PassTally {
    switches: PassSwitches,
    built: Arc<Mutex<Vec<(String, Built)>>>,
    whole_in_groups: WholeInGroups,
    host_reads: HostReads,
}

/// A document that a subcycle's groups evaluate over the whole domain,
/// because it has no evaluation at a group's cells (spec/methods.md §18.5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WholeInGroup {
    /// The document's name in the run profile (spec/profile.md §3.5).
    pub document: String,
    /// The group's index sets.
    pub sets: Vec<String>,
    /// Why: EarthSciAST's refusal of the evaluation at cells.
    pub reason: String,
}

/// The [`WholeInGroup`] documents of a plan, each once, in the order found.
#[derive(Clone, Debug, Default)]
pub(crate) struct WholeInGroups(Arc<Mutex<Vec<WholeInGroup>>>);

impl WholeInGroups {
    pub(crate) fn push(&self, document: &str, sets: &[String], reason: &str) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if !all
            .iter()
            .any(|r| r.document == document && r.sets == sets && r.reason == reason)
        {
            all.push(WholeInGroup {
                document: document.to_string(),
                sets: sets.to_vec(),
                reason: reason.to_string(),
            });
        }
    }
}

/// A document that a lift's columns evaluate for the components that are not
/// lifted, and how many of them share a call (spec/partitioning.md §3.6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostRead {
    /// The document's name in the run profile (spec/profile.md §3.5).
    pub document: String,
    /// The columns of a call whose lanes hold what the columns differ in, or
    /// why the document has no such call.
    pub columns: Result<usize, String>,
}

/// The [`HostRead`]s of a plan, each once, in the order found.
#[derive(Clone, Debug, Default)]
pub(crate) struct HostReads(Arc<Mutex<Vec<HostRead>>>);

impl HostReads {
    pub(crate) fn push(&self, document: &str, columns: Result<usize, String>) {
        let read = HostRead {
            document: document.to_string(),
            columns,
        };
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if !all.contains(&read) {
            all.push(read);
        }
    }
}

impl PassTally {
    fn new(switches: PassSwitches) -> Self {
        PassTally {
            switches,
            built: Arc::default(),
            whole_in_groups: Default::default(),
            host_reads: HostReads::default(),
        }
    }

    /// The tally with the documents `whole` of its plan.
    pub(crate) fn with_whole_in_groups(mut self, whole: WholeInGroups) -> Self {
        self.whole_in_groups = whole;
        self
    }

    /// The documents that groups evaluate over the whole domain because
    /// they have no evaluation at a group's cells, so far: a document is
    /// found when a group first needs it.
    pub fn whole_in_groups(&self) -> Vec<WholeInGroup> {
        let all = self.whole_in_groups.0.lock();
        all.unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Where the documents of this plan say how their host reads are called.
    pub(crate) fn host_reads_record(&self) -> HostReads {
        self.host_reads.clone()
    }

    /// The documents that the columns of a lift have evaluated for the host
    /// so far: each is found at its first evaluation.
    pub fn host_reads(&self) -> Vec<HostRead> {
        let all = self.host_reads.0.lock();
        all.unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn push(&self, label: &str, b: Built) {
        self.built
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((label.to_string(), b));
    }

    /// Every build so far, in the order built, with its pass records.
    pub fn builds(&self) -> Vec<BuildPasses> {
        self.build_records().into_iter().map(|(b, _)| b).collect()
    }

    fn build_records(&self) -> Vec<(BuildPasses, bool)> {
        let built = self.built.lock().unwrap_or_else(|e| e.into_inner()).clone();
        built
            .into_iter()
            .map(|(label, b)| {
                let (program, records, inherited) = match b {
                    Built::Problem(records) => (false, records, false),
                    Built::Program {
                        prog,
                        inherited_document_passes,
                    } => (true, prog.passes().to_vec(), inherited_document_passes),
                };
                (
                    BuildPasses {
                        label,
                        program,
                        records,
                    },
                    inherited,
                )
            })
            .collect()
    }

    /// The summary of every build so far. A selection reports the original
    /// document passes, but only its backend passes ran again.
    pub fn summary(&self) -> PassSummary {
        let builds = self.build_records();
        // Per pass and backend: the builds it ran in and its fired counts.
        let mut rows: Vec<(PassRecord, usize)> = Vec::new();
        let records = builds.iter().flat_map(|(b, inherited)| {
            b.records
                .iter()
                .filter(move |r| !inherited || r.level != PassLevel::Document)
        });
        for r in records {
            let i = match rows
                .iter()
                .position(|(x, _)| x.name == r.name && x.backend == r.backend)
            {
                Some(i) => i,
                None => {
                    rows.push((
                        PassRecord {
                            ran: false,
                            fired: 0,
                            ..*r
                        },
                        0,
                    ));
                    rows.len() - 1
                }
            };
            if r.ran {
                rows[i].0.ran = true;
                rows[i].1 += 1;
            }
            rows[i].0.fired += r.fired;
        }
        let mut passes = Vec::new();
        for info in optimization_passes() {
            let on = self
                .switches
                .is_on(info.name)
                .expect("a pass of EarthSciAST's registry");
            let total = |backend, builds, fired| PassTotal {
                name: info.name,
                level: info.level,
                backend,
                on,
                default_on: info.default_on,
                may_change: info.may_change,
                builds,
                fired,
            };
            let mine: Vec<_> = rows.iter().filter(|(r, _)| r.name == info.name).collect();
            if mine.is_empty() {
                passes.push(total(None, 0, 0));
            }
            for (r, n) in mine {
                passes.push(total(r.backend, *n, r.fired));
            }
        }
        PassSummary {
            switches: self.switches,
            builds: builds.len(),
            programs: builds.iter().filter(|(b, _)| b.program).count(),
            passes,
            whole_in_groups: self.whole_in_groups(),
            host_reads: self.host_reads(),
        }
    }
}

/// The optimization passes over the programs and Problems built for one plan
/// (D249).
#[derive(Clone, Debug, PartialEq)]
pub struct PassSummary {
    /// The run's switches, as given.
    pub switches: PassSwitches,
    /// The builds: each derived document's program once, and each Problem
    /// built for no program (initial states, the model's data).
    pub builds: usize,
    /// How many of those are programs.
    pub programs: usize,
    /// One row per pass of EarthSciAST's registry, in its order, and per
    /// backend the builds reported it for; a pass no build reported has one
    /// row with no backend.
    pub passes: Vec<PassTotal>,
    /// The documents that groups evaluate over the whole domain, and why
    /// ([`PassTally::whole_in_groups`]).
    pub whole_in_groups: Vec<WholeInGroup>,
    /// How the values that the host reads of a lift's columns are evaluated
    /// ([`PassTally::host_reads`]).
    pub host_reads: Vec<HostRead>,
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
    /// The builds that ran it.
    pub builds: usize,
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

    /// The summary as JSON: `{"switches": "fuse=off", "builds": n,
    /// "programs": m, "measuring": [names], "passes": [{"name", "level",
    /// "backend", "on", "default_on", "may_change", "builds", "fired"},
    /// ...], "whole_in_groups": [{"document", "sets", "reason"}, ...],
    /// "host_reads": [{"document", "columns"} or {"document", "reason"},
    /// ...]}`, the form a run's report carries.
    pub fn to_json(&self) -> Value {
        json!({
            "switches": self.switches.to_string(),
            "builds": self.builds,
            "programs": self.programs,
            "measuring": self.measuring(),
            "passes": self.passes.iter().map(|p| json!({
                "name": p.name,
                "level": p.level.as_str(),
                "backend": p.backend,
                "on": p.on,
                "default_on": p.default_on,
                "may_change": p.may_change.as_str(),
                "builds": p.builds,
                "fired": p.fired,
            })).collect::<Vec<_>>(),
            "whole_in_groups": self.whole_in_groups.iter().map(|w| json!({
                "document": w.document,
                "sets": w.sets,
                "reason": w.reason,
            })).collect::<Vec<_>>(),
            "host_reads": self.host_reads.iter().map(|r| match &r.columns {
                Ok(n) => json!({"document": r.document, "columns": n}),
                Err(why) => json!({"document": r.document, "reason": why}),
            }).collect::<Vec<_>>(),
        })
    }
}

impl fmt::Display for PassSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let given = self.switches.to_string();
        writeln!(
            f,
            "optimization passes over {} builds, {} of them programs (switches: {})",
            self.builds,
            self.programs,
            if given.is_empty() { "none" } else { &given }
        )?;
        writeln!(
            f,
            "  {:<22} {:<9} {:<8} {:<4} {:>10} {:>12}",
            "pass", "level", "backend", "on", "builds", "changes"
        )?;
        for p in &self.passes {
            writeln!(
                f,
                "  {:<22} {:<9} {:<8} {:<4} {:>10} {:>12}",
                p.name,
                p.level.as_str(),
                p.backend.unwrap_or("-"),
                if p.on { "on" } else { "off" },
                p.builds,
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
        for w in &self.whole_in_groups {
            writeln!(
                f,
                "  {} is evaluated over the whole domain in every group over {}: {}",
                w.document,
                w.sets.join(", "),
                w.reason
            )?;
        }
        for r in &self.host_reads {
            match &r.columns {
                Ok(n) => writeln!(f, "  {} is evaluated for {n} columns a call", r.document)?,
                Err(why) => writeln!(
                    f,
                    "  {} has no call that holds the inputs of several columns: {why}",
                    r.document
                )?,
            }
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
        for n in [5, 2] {
            tally.push(
                "initial state",
                Built::Problem(vec![
                    record("projection_pushdown", None, false, 0),
                    record("fuse", Some("tape"), false, 0),
                    record("value_numbering", Some("tape"), true, n),
                ]),
            );
        }
        let s = tally.summary();
        assert_eq!((s.builds, s.programs), (2, 0));
        assert_eq!(tally.builds()[0].records[2].fired, 5);
        assert_eq!(s.passes.len(), optimization_passes().len());
        for (row, info) in s.passes.iter().zip(optimization_passes()) {
            assert_eq!(row.name, info.name);
        }
        let row = |n: &str| s.passes.iter().find(|p| p.name == n).unwrap();
        assert!(!row("fuse").on && row("fuse").builds == 0);
        assert_eq!(
            (row("value_numbering").builds, row("value_numbering").fired),
            (2, 7)
        );
        assert_eq!(row("narrow").backend, None);
        assert!(s.measuring().is_empty());
        assert_eq!(s.to_json()["switches"], "fuse=off");
        assert!(s.to_string().contains("fuse"));
    }

    /// A planner pass, an unknown name and a pass of a backend the run does
    /// not use are refused, each saying why (D249).
    #[test]
    fn switches_are_refused_where_they_would_do_nothing() {
        let e = parse_switches("kept_observeds=off", Compiler::Native).unwrap_err();
        assert!(
            e.contains("pass of the planner") && e.contains("run config"),
            "{e}"
        );
        let e = parse_switches("fusion=off", Compiler::Native).unwrap_err();
        assert!(e.contains("no optimization pass is named `fusion`"), "{e}");
        let e = parse_switches("fuse=off", Compiler::Xla).unwrap_err();
        assert!(e.contains("tape backend") && e.contains("xla"), "{e}");
        assert!(parse_switches("value_numbering=off", Compiler::Xla).is_ok());
        let s = parse_switches("fuse=off, projection_pushdown=on", Compiler::Native).unwrap();
        assert!(!s.is_on("fuse").unwrap() && s.is_on("projection_pushdown").unwrap());
    }
}
