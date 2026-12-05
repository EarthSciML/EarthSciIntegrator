//! Plans one run config and writes its plan directory (`plan.json`,
//! `derived/`, `plan.report.json`), or prints the refusal.
//!
//! ```text
//! cargo run -p earthsci-integrator-planner --example plan_one -- <run config> <out> [--validate full] [--cache <dir>]
//! ```
//!
//! `--validate full` adds the numerical check of the bands (spec/plan.md
//! §8.1, D188). `--cache <dir>` plans through the plan cache in `<dir>`
//! (spec/plan.md §11, D194); without it the cache is `ESI_PLAN_CACHE`'s
//! directory, when that is set and not empty.

use earthsci_integrator_planner::astdiff::AstDiffBands;
use earthsci_integrator_planner::{plan_into, CacheUse, Options, Validate};
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args().skip(1);
    let usage =
        "usage: plan_one <run config> <output directory> [--validate structural|full] [--cache <dir>]";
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
            "--cache" => options.cache = Some(PathBuf::from(args.next().expect(usage))),
            _ => panic!("{usage}"),
        }
    }
    match plan_into(&rc, &out, &options, &AstDiffBands) {
        Ok(used) => {
            match used {
                CacheUse::Off => {}
                CacheUse::Hit { key } => eprintln!("plan cache: hit {key}"),
                CacheUse::Miss { key, store_error } => match store_error {
                    None => eprintln!("plan cache: miss, stored {key}"),
                    Some(e) => eprintln!("plan cache: miss, not stored ({e})"),
                },
                CacheUse::Uncacheable { reason } => eprintln!("plan cache: not used ({reason})"),
            }
            println!("planned {} into {}", rc.display(), out.display())
        }
        Err(e) => {
            eprintln!("{}: {e}", rc.display());
            std::process::exit(1);
        }
    }
}
