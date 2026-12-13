//! Diagnostics: each term's structure-only band probe on its own, in term
//! order, with its operator-node count, time and resident memory, so a term
//! whose probe blows up is named before the process dies.
//!
//! ```text
//! cargo run --release -p earthsci-integrator-planner --example probe_terms -- <run config> [term index]...
//! ```

use earthsci_integrator_planner::astdiff::{operator_nodes, testing};
use earthsci_integrator_planner::{model, runconfig, terms};
use std::path::PathBuf;
use std::time::Instant;

fn rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| {
            s.split_whitespace()
                .nth(1)
                .and_then(|x| x.parse::<f64>().ok())
        })
        .map_or(f64::NAN, |p| p * 4096.0 / 1e6)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let rc = runconfig::read(&PathBuf::from(args.next().expect("run config"))).unwrap();
    let rest: Vec<String> = args.collect();
    let info = model::read(&rc).unwrap();
    let ts = terms::terms(&info).unwrap();
    // `--observed <prefix>`: print the definitions of the observeds whose
    // names start with the prefix (e.g. the assembly component's), then stop.
    if rest.first().map(String::as_str) == Some("--observed") {
        let prefix = rest.get(1).map_or("", String::as_str);
        for t in &ts {
            println!("TERM {} = {}", t.variable, t.expr);
        }
        for (n, e) in &info.observed_defs {
            if n.starts_with(prefix) {
                let s = e.to_string();
                let cut = s.char_indices().nth(400).map_or(s.len(), |(i, _)| i);
                println!("{n} = {}", &s[..cut]);
            }
        }
        return;
    }
    // `--observed-probe <name>...`: each named observed probed alone as the
    // row of a copy of the first term whose dependent variable has its shape.
    if rest.first().map(String::as_str) == Some("--observed-probe") {
        let shape_of = |x: &str| {
            info.shapes
                .get(x)
                .cloned()
                .or_else(|| {
                    info.flat
                        .observed_variables
                        .get(x)
                        .and_then(|v| v.shape.clone())
                })
                .unwrap_or_default()
        };
        for o in &rest[1..] {
            let sh = shape_of(o);
            let Some(base) = ts.iter().find(|t| shape_of(&t.variable) == sh) else {
                eprintln!("observed {o}: no term of shape {sh:?}");
                continue;
            };
            let mut t = base.clone();
            t.expr = earthsci_ast::Expr::Variable(o.clone());
            t.names = info.names_in(&t.expr);
            let t0 = Instant::now();
            let r = testing::probe(&info, std::slice::from_ref(&t));
            let n = match &r {
                Ok(Ok(b)) => format!("{} bands", b[0].len()),
                Ok(Err(m)) => format!("failed: {m}"),
                Err(e) => format!("error: {e:?}"),
            };
            eprintln!(
                "observed {o}: {n}, {:.1} s, {:.0} MB",
                t0.elapsed().as_secs_f64(),
                rss_mb()
            );
        }
        return;
    }
    let only: Vec<usize> = rest.iter().map(|a| a.parse().unwrap()).collect();
    for (k, t) in ts.iter().enumerate() {
        eprintln!(
            "term {k}: {} (contribution {}, summand {}), {} operator nodes (capped at 1e9), provenance {}",
            t.variable,
            t.contribution,
            t.summand,
            operator_nodes(&t.expr, 1_000_000_000),
            t.provenance
        );
    }
    for (k, t) in ts.iter().enumerate() {
        if !only.is_empty() && !only.contains(&k) {
            continue;
        }
        let t0 = Instant::now();
        eprintln!("probing term {k} ({}) at {:.0} MB", t.variable, rss_mb());
        let r = testing::probe(&info, std::slice::from_ref(t));
        let n = match &r {
            Ok(Ok(b)) => format!("{} bands", b[0].len()),
            Ok(Err(m)) => format!("failed: {m}"),
            Err(e) => format!("error: {e:?}"),
        };
        eprintln!(
            "term {k}: {n}, {:.1} s, {:.0} MB",
            t0.elapsed().as_secs_f64(),
            rss_mb()
        );
    }
}
