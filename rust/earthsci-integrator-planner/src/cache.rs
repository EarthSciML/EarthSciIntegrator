//! The plan cache (spec/plan.md §11, D195): a planned run config's plan
//! directory, kept under a key that hashes every input the plan depends on,
//! so planning the same inputs again writes the stored files instead of
//! planning.
//!
//! The key is the SHA-256 of the canonical JSON (§2.1) of a **manifest**:
//! the cache format, the planner's build, the caller's options, the run
//! config, and every file the model's load can read (the model and each file
//! a `ref` reaches, transitively) with the content hash of each, and the
//! environment variables the refs and EarthSciAST read. An entry is
//! immutable: it is written in a directory of its own and renamed into
//! place, so concurrent planners (Slurm jobs sharing the cache) never see a
//! partial entry, and the first one to finish keeps its entry. A hit writes
//! the stored bytes, which are the bytes planning would write: the planner
//! is deterministic in its inputs.

use crate::error::{PlanError, Result};
use crate::runconfig::RunConfig;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// The layout and key version of a cache directory's entries.
pub const FORMAT: u32 = 1;

/// The environment variable that names the cache directory when the caller
/// gives none; empty or unset, there is no cache.
pub const ENV: &str = "ESI_PLAN_CACHE";

/// What [`crate::plan_into`] did with the cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheUse {
    /// No cache directory was given.
    Off,
    /// The plan was written from the cache entry `key`.
    Hit { key: String },
    /// The plan was planned and stored under `key` (or another planner
    /// stored the same entry first); `store_error` says why it could not be
    /// stored, when it could not (the plan is written all the same).
    Miss {
        key: String,
        store_error: Option<String>,
    },
    /// The inputs cannot be keyed (spec/plan.md §11.1), so the plan was
    /// planned and not stored.
    Uncacheable { reason: String },
}

/// The cache directory: `dir`, else [`ENV`]'s value; none when the one
/// that applies is empty.
pub fn directory(dir: Option<&Path>) -> Option<PathBuf> {
    match dir {
        Some(d) => Some(d.to_path_buf()),
        None => std::env::var_os(ENV).map(PathBuf::from),
    }
    .filter(|d| !d.as_os_str().is_empty())
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The planner build's identity: the SHA-256 of the running executable,
/// which holds the planner, EarthSciAST and EarthSciASTDiff as they were
/// built (a rebuild with any change gives another key). Computed once.
fn build_identity() -> std::result::Result<String, String> {
    use std::sync::OnceLock;
    static ID: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    ID.get_or_init(|| {
        let exe = std::env::current_exe().map_err(|e| format!("no executable path: {e}"))?;
        let bytes = fs::read(&exe).map_err(|e| format!("{}: {e}", exe.display()))?;
        Ok(sha256_hex(&bytes))
    })
    .clone()
}

/// Whether an environment variable can change what the planner or
/// EarthSciAST computes (spec/plan.md §11.1): the `ESI_`, `ESS_`, `ESM_`
/// and `EARTHSCI_` families, except the cache's own and the trace.
fn planner_variable(name: &str) -> bool {
    ["ESI_", "ESS_", "ESM_", "EARTHSCI_"]
        .iter()
        .any(|p| name.starts_with(p))
        && name != ENV
        && name != "ESI_PLAN_TRACE"
}

/// Every string under a `ref` key, anywhere in `v` (esm-spec §4.7: every
/// reference the format has is spelled that way).
fn collect_refs(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(map) => {
            if let Some(Value::String(r)) = map.get("ref") {
                out.push(r.clone());
            }
            map.values().for_each(|c| collect_refs(c, out));
        }
        Value::Array(items) => items.iter().for_each(|c| collect_refs(c, out)),
        _ => {}
    }
}

/// `${NAME}` tokens of `r` expanded from the environment, as EarthSciAST
/// expands a ref (esm-spec §4.7); each name read goes into `vars` with its
/// value, or null when it is unset (the token is then kept).
fn expand(r: &str, vars: &mut BTreeMap<String, Value>) -> String {
    let mut out = String::new();
    let mut rest = r;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let name = after.find('}').map(|end| &after[..end]).filter(|n| {
            let mut c = n.chars();
            matches!(c.next(), Some(x) if x.is_ascii_alphabetic() || x == '_')
                && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
        });
        match name {
            Some(name) => {
                let value = std::env::var(name).ok();
                vars.insert(
                    name.to_string(),
                    value.clone().map_or(Value::Null, Value::String),
                );
                match value {
                    Some(v) => out.push_str(&v),
                    None => out.push_str(&rest[start..start + 3 + name.len()]),
                }
                rest = &after[name.len() + 1..];
            }
            None => {
                out.push_str("${");
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The files a load of the model at `root` can read (spec/plan.md §11.1):
/// each file's canonical path and SHA-256, and the environment variables
/// the refs name (null when unset).
struct Scan {
    files: BTreeMap<PathBuf, String>,
    vars: BTreeMap<String, Value>,
}

/// [`Scan`] of the model at `root`, or why there is no key.
fn scan(root: &Path) -> std::result::Result<Scan, String> {
    let canon =
        |p: &Path| fs::canonicalize(p).map_err(|e| format!("cannot resolve {}: {e}", p.display()));
    let mut vars: BTreeMap<String, Value> = BTreeMap::new();
    let mut files: BTreeMap<PathBuf, String> = BTreeMap::new();
    let mut queue: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(lexical) = queue.pop() {
        let identity = canon(&lexical)?;
        if files.contains_key(&identity) {
            continue;
        }
        let bytes = fs::read(&identity).map_err(|e| format!("{}: {e}", identity.display()))?;
        files.insert(identity.clone(), sha256_hex(&bytes));
        // A document that does not decode is refused by the load; it has
        // no refs to follow.
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        let Ok(json) = earthsci_ast::document_json_text(text, &identity) else {
            continue;
        };
        let Ok(doc) = serde_json::from_str::<Value>(&json) else {
            continue;
        };
        let mut refs = Vec::new();
        collect_refs(&doc, &mut refs);
        // A relative ref resolves against its document's directory, both
        // with symlinks resolved (the load's) and as read.
        let mut bases: Vec<PathBuf> = Vec::new();
        for p in [&identity, &lexical] {
            if let Some(d) = p.parent() {
                if !bases.iter().any(|b| b == d) {
                    bases.push(d.to_path_buf());
                }
            }
        }
        for r in refs {
            if r.starts_with("esm:") {
                continue;
            }
            let expanded = expand(&r, &mut vars);
            if expanded.starts_with("esm:") {
                continue;
            }
            if expanded.starts_with("http://") || expanded.starts_with("https://") {
                return Err(format!("the ref {r} names a URL"));
            }
            let mut found = false;
            for b in &bases {
                let p = b.join(&expanded);
                if p.is_file() {
                    queue.push(p);
                    found = true;
                }
            }
            if !found {
                return Err(format!(
                    "the ref {r} in {} names no file",
                    identity.display()
                ));
            }
        }
    }
    Ok(Scan { files, vars })
}

/// The manifest of spec/plan.md §11.1 for the run config `rc` planned with
/// `options`, or why it has none (a ref this scan cannot resolve to a local
/// file, which the load may read some other way).
pub fn manifest(rc: &RunConfig, options: &crate::Options) -> std::result::Result<Value, String> {
    let model = rc.model();
    if model.starts_with("toy:") {
        return Err("the model is a toy problem".into());
    }
    let rc_path = fs::canonicalize(&rc.path)
        .map_err(|e| format!("cannot resolve {}: {e}", rc.path.display()))?;
    let Scan { files, mut vars } = scan(&rc.dir().join(model))?;
    for (k, v) in std::env::vars() {
        if planner_variable(&k) {
            vars.insert(k, Value::String(v));
        }
    }
    let build = build_identity()?;
    Ok(json!({
        "format": FORMAT,
        "planner": {"implementation": "rust", "build": build},
        "options": {
            "time": options.time.clone().unwrap_or(Value::Null),
            "validate": match options.validate {
                crate::Validate::Structural => "structural",
                crate::Validate::Full => "full",
            },
        },
        "run_config": {"path": rc_path.to_string_lossy(), "sha256": sha256_hex(&rc.bytes)},
        "model": {"path": model},
        "files": files
            .iter()
            .map(|(p, h)| json!({"path": p.to_string_lossy(), "sha256": h}))
            .collect::<Vec<_>>(),
        "environment": vars,
    }))
}

/// The key of a manifest: the SHA-256 of its canonical JSON.
pub fn key(manifest: &Value) -> Result<String> {
    let text = crate::jcs::to_string(manifest).map_err(PlanError::Internal)?;
    Ok(sha256_hex(text.as_bytes()))
}

fn entries(dir: &Path) -> PathBuf {
    dir.join(format!("v{FORMAT}"))
}

/// The files of the entry `key` under the cache directory `dir`, when it
/// exists, holds `manifest` and every file has the hash its record gives;
/// `None` otherwise (a miss).
pub fn lookup(dir: &Path, key: &str, manifest: &Value) -> Option<BTreeMap<String, Vec<u8>>> {
    let entry = entries(dir).join(key);
    let record: Value = serde_json::from_slice(&fs::read(entry.join("entry.json")).ok()?).ok()?;
    if record.get("manifest") != Some(manifest) {
        return None;
    }
    let mut out = BTreeMap::new();
    for (path, hash) in record.get("files")?.as_object()? {
        // Paths are the plan directory's, relative and without `..`.
        if path
            .split('/')
            .any(|s| s.is_empty() || s == "." || s == "..")
        {
            return None;
        }
        let bytes = fs::read(entry.join("files").join(path)).ok()?;
        if sha256_hex(&bytes) != hash.as_str()? {
            return None;
        }
        out.insert(path.clone(), bytes);
    }
    out.contains_key("plan.json").then_some(out)
}

/// A name no other process uses: host, process and time.
fn unique(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let host = fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|h| h.trim().to_string())
        .unwrap_or_default();
    format!(".{prefix}-{host}-{}-{nanos}", std::process::id())
}

/// Stores `files` (a plan directory's, by relative path) as the entry `key`
/// under `dir`. The entry is written in a directory of its own and renamed
/// into place; when another planner has put the entry there first, its
/// entry is kept. An entry that is there but does not hold `manifest` and
/// its files (a lookup missed it) is replaced.
pub fn store(
    dir: &Path,
    key: &str,
    manifest: &Value,
    files: &BTreeMap<String, Vec<u8>>,
) -> io::Result<()> {
    let root = entries(dir);
    fs::create_dir_all(&root)?;
    let tmp = root.join(unique(&format!("tmp-{key}")));
    let write = || -> io::Result<()> {
        let mut record = Map::new();
        for (path, bytes) in files {
            let p = tmp.join("files").join(path);
            fs::create_dir_all(p.parent().expect("a file path has a parent"))?;
            fs::write(&p, bytes)?;
            record.insert(path.clone(), Value::String(sha256_hex(bytes)));
        }
        let entry = json!({"manifest": manifest, "files": record});
        fs::write(
            tmp.join("entry.json"),
            serde_json::to_vec_pretty(&entry).map_err(io::Error::other)?,
        )
    };
    if let Err(e) = write() {
        let _ = fs::remove_dir_all(&tmp);
        return Err(e);
    }
    let dest = root.join(key);
    if fs::rename(&tmp, &dest).is_ok() {
        return Ok(());
    }
    // The entry exists. Keep it if it is whole (another planner's); else
    // move it aside, so no reader sees a half-removed entry, and put ours
    // in its place.
    if lookup(dir, key, manifest).is_none() && dest.exists() {
        let trash = root.join(unique(&format!("trash-{key}")));
        if fs::rename(&dest, &trash).is_ok() {
            let _ = fs::remove_dir_all(&trash);
        }
        if fs::rename(&tmp, &dest).is_ok() {
            return Ok(());
        }
    }
    let _ = fs::remove_dir_all(&tmp);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_like_the_loader() {
        let mut vars = BTreeMap::new();
        std::env::set_var("ESI_CACHE_TEST_ROOT", "/a/b");
        assert_eq!(
            expand("${ESI_CACHE_TEST_ROOT}/c.esm", &mut vars),
            "/a/b/c.esm"
        );
        assert_eq!(vars["ESI_CACHE_TEST_ROOT"], json!("/a/b"));
        assert_eq!(
            expand("${ESI_CACHE_TEST_UNSET_X}/c.esm", &mut vars),
            "${ESI_CACHE_TEST_UNSET_X}/c.esm"
        );
        assert_eq!(vars["ESI_CACHE_TEST_UNSET_X"], Value::Null);
        assert_eq!(expand("${1x}/c.esm", &mut vars), "${1x}/c.esm");
        assert_eq!(expand("plain.esm", &mut vars), "plain.esm");
    }

    #[test]
    fn scans_every_ref() {
        let dir = std::env::temp_dir().join(unique("esi-cache-scan-test"));
        let lib = dir.join("lib");
        fs::create_dir_all(&lib).unwrap();
        std::env::set_var("ESI_CACHE_TEST_LIB", lib.to_str().unwrap());
        fs::write(
            dir.join("root.esm"),
            r#"{"models": {"A": {"subsystems": {"B": {"ref": "lib/b.esm"}, "S": {"ref": "esm:std/interp.esm"}}}}}"#,
        )
        .unwrap();
        fs::write(
            lib.join("b.esm"),
            r#"{"imports": [{"ref": "${ESI_CACHE_TEST_LIB}/c.esm"}, {"ref": "./c.esm"}]}"#,
        )
        .unwrap();
        fs::write(lib.join("c.esm"), "not json").unwrap();
        let Scan { files, vars } = scan(&dir.join("root.esm")).unwrap();
        let names: Vec<String> = files
            .keys()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["b.esm", "c.esm", "root.esm"]);
        assert_eq!(vars["ESI_CACHE_TEST_LIB"], json!(lib.to_str().unwrap()));
        // A changed file changes its hash.
        let before = files.clone();
        fs::write(lib.join("c.esm"), "not json either").unwrap();
        assert_ne!(scan(&dir.join("root.esm")).unwrap().files, before);
        // A ref the scan cannot resolve, and a URL, give no key.
        fs::write(lib.join("b.esm"), r#"{"ref": "missing.esm"}"#).unwrap();
        assert!(scan(&dir.join("root.esm"))
            .err()
            .unwrap()
            .contains("names no file"));
        fs::write(lib.join("b.esm"), r#"{"ref": "https://example.org/x.esm"}"#).unwrap();
        assert!(scan(&dir.join("root.esm")).err().unwrap().contains("URL"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn variables() {
        assert!(planner_variable("ESS_ROW_DEDUP"));
        assert!(planner_variable("ESI_SKIP_BAND_CHECK"));
        assert!(!planner_variable(ENV));
        assert!(!planner_variable("ESI_PLAN_TRACE"));
        assert!(!planner_variable("HOME"));
    }
}
