//! Plans one run config and writes its plan directory (`plan.json`,
//! `derived/`, `plan.report.json`), or prints the refusal.
//!
//! ```text
//! cargo run -p earthsci-integrator-planner --example plan_one -- <run config> <out> [--validate full]
//! ```
//!
//! `--validate full` adds the numerical check of the bands (spec/plan.md
//! §8.1, D187).

use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan, Options, Validate};
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args().skip(1);
    let usage = "usage: plan_one <run config> <output directory> [--validate structural|full]";
    let rc = PathBuf::from(args.next().expect(usage));
    let out = PathBuf::from(args.next().expect(usage));
    let mut options = Options::default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--validate" => {
                options.validate = args
                    .next()
                    .as_deref()
                    .and_then(Validate::parse)
                    .expect(usage)
            }
            _ => panic!("{usage}"),
        }
    }
    match plan(&rc, &options, &AstDiffBands).and_then(|p| p.write(&out)) {
        Ok(()) => println!("planned {} into {}", rc.display(), out.display()),
        Err(e) => {
            eprintln!("{}: {e}", rc.display());
            std::process::exit(1);
        }
    }
}
