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

use crate::runconfig::RunConfig;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// The layout and key version of a cache directory's entries.
const FORMAT: u32 = 1;

/// The environment variable that names the cache directory when the caller
/// gives none; empty or unset, there is no cache.
const ENV: &str = "ESI_PLAN_CACHE";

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
pub(crate) fn directory(dir: Option<&Path>) -> Option<PathBuf> {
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
        #[cfg(target_os = "linux")]
        let exe = PathBuf::from("/proc/self/exe");
        #[cfg(not(target_os = "linux"))]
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

#[derive(Debug, PartialEq, Eq)]
struct FileVersion {
    size: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity_and_change_time: (u64, u64, i64, i64),
}

impl FileVersion {
    fn from_metadata(meta: &fs::Metadata) -> io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            size: meta.len(),
            modified: meta.modified()?,
            #[cfg(unix)]
            identity_and_change_time: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        })
    }
}

/// A path as found in the document and the file it leads to. The manifest
/// records both: swapping two symlinks can leave the same set of target
/// files while changing which data each reference loads.
#[derive(Debug, PartialEq, Eq)]
struct ResolvedFile {
    canonical: String,
    sha256: String,
}

/// The load's paths and bytes, plus file versions checked across a miss so
/// that a plan built while the inputs were changing does not enter the cache.
struct Scan {
    files: BTreeMap<String, ResolvedFile>,
    versions: BTreeMap<PathBuf, FileVersion>,
    vars: BTreeMap<String, Value>,
}

fn path_text(path: &Path) -> Result<&str, String> {
    path.to_str()
        .ok_or_else(|| format!("{} is not a UTF-8 path", path.display()))
}

fn document_extension(path: &Path) -> Option<&'static str> {
    let path = path.to_str()?;
    [".md", ".typ"].into_iter().find(|ext| path.ends_with(ext))
}

/// [`Scan`] of the model at `root`, or why there is no key.
fn scan(root: &Path) -> Result<Scan, String> {
    let mut vars = BTreeMap::new();
    let mut files = BTreeMap::new();
    let mut versions = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut checked_links = BTreeSet::new();
    let mut queue = vec![(root.to_path_buf(), true)];
    while let Some((lexical, is_root)) = queue.pop() {
        let path = path_text(&lexical)?.to_owned();
        if !seen.insert((path.clone(), is_root)) {
            continue;
        }
        let path_error = |e| format!("{}: {e}", lexical.display());
        for component in lexical.ancestors() {
            if !checked_links.insert(component.to_path_buf()) {
                break;
            }
            let metadata = fs::symlink_metadata(component).map_err(path_error)?;
            if metadata.is_symlink() {
                let version = FileVersion::from_metadata(&metadata).map_err(path_error)?;
                versions.insert(component.to_path_buf(), version);
            }
        }
        let canonical = fs::canonicalize(&lexical).map_err(path_error)?;
        // EarthSciAST can canonicalize references copied out of a mounted
        // component before opening them, changing the format they name.
        // Use ordinary planning when those two formats differ.
        if !is_root && document_extension(&lexical) != document_extension(&canonical) {
            return Err(format!(
                "{} changes format when resolved",
                lexical.display()
            ));
        }
        if !fs::metadata(&canonical).map_err(path_error)?.is_file() {
            return Err(format!("{} is not a regular file", lexical.display()));
        }
        let mut file = fs::File::open(&canonical).map_err(path_error)?;
        let metadata = file.metadata().map_err(path_error)?;
        if !metadata.is_file() {
            return Err(format!("{} is not a regular file", lexical.display()));
        }
        let version = FileVersion::from_metadata(&metadata).map_err(path_error)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(path_error)?;
        let after = FileVersion::from_metadata(&file.metadata().map_err(path_error)?)
            .map_err(path_error)?;
        let resolved = ResolvedFile {
            canonical: path_text(&canonical)?.to_owned(),
            sha256: sha256_hex(&bytes),
        };
        if version != after
            || versions
                .get(&canonical)
                .is_some_and(|before| before != &version)
            || files.get(&path).is_some_and(|before| before != &resolved)
        {
            return Err(format!(
                "{} changed while checking inputs",
                lexical.display()
            ));
        }
        versions.insert(canonical.clone(), version);
        files.insert(path, resolved);

        // EarthSciAST decodes all documents using the requested extension.
        // The root's relative refs use its supplied path's directory. A
        // mounted document's refs use its canonical target's directory.
        let decode_error =
            |e: &dyn std::fmt::Display| format!("cannot decode {}: {e}", lexical.display());
        let text = std::str::from_utf8(&bytes).map_err(|e| decode_error(&e))?;
        let json =
            earthsci_ast::document_json_text(text, &lexical).map_err(|e| decode_error(&e))?;
        let doc = serde_json::from_str(&json).map_err(|e| decode_error(&e))?;
        let base = if is_root { &lexical } else { &canonical }
            .parent()
            .expect("an absolute file path has a parent");
        let mut refs = Vec::new();
        collect_refs(&doc, &mut refs);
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
            if expanded.contains("${") {
                return Err(format!("the ref {r} contains an unexpanded token"));
            }
            queue.push((base.join(&expanded), false));
        }
    }
    Ok(Scan {
        files,
        versions,
        vars,
    })
}

#[derive(PartialEq, Eq)]
pub(crate) struct Snapshot {
    pub(crate) manifest: Value,
    pub(crate) model_hash: String,
    versions: BTreeMap<PathBuf, FileVersion>,
}

impl Snapshot {
    pub(crate) fn key(&self) -> Result<String, String> {
        let text = crate::jcs::to_string(&self.manifest)?;
        Ok(sha256_hex(text.as_bytes()))
    }
}

/// The manifest of spec/plan.md §11.1 and the observed file versions, or
/// why the planner should write the plan without using the cache.
pub(crate) fn snapshot(rc: &RunConfig, options: &crate::Options) -> Result<Snapshot, String> {
    let model = rc.model();
    if model.starts_with("toy:") {
        return Err("the model is a toy problem".into());
    }
    let rc_path = std::path::absolute(&rc.path)
        .map_err(|e| format!("cannot resolve {}: {e}", rc.path.display()))?;
    let rc_identity = fs::canonicalize(&rc_path)
        .map_err(|e| format!("cannot resolve {}: {e}", rc_path.display()))?;
    let model_path = std::path::absolute(rc.dir().join(model))
        .map_err(|e| format!("cannot resolve {model}: {e}"))?;
    let Scan {
        files,
        versions,
        mut vars,
    } = scan(&model_path)?;
    let model_hash = files[path_text(&model_path)?].sha256.clone();
    for (k, v) in std::env::vars_os() {
        let Ok(k) = k.into_string() else { continue };
        if planner_variable(&k) {
            let v = v.into_string().map_err(|_| format!("{k} is not UTF-8"))?;
            vars.insert(k, Value::String(v));
        }
    }
    let build = build_identity()?;
    // Keep an explicitly supplied null and the sign of a floating-point
    // zero distinct, even though canonical JSON normalizes number spellings.
    let time = options
        .time
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(|e| e.to_string())?;
    let manifest = json!({
        "format": FORMAT,
        "planner": {"implementation": "rust", "build": build},
        "options": {
            "time": time,
            "validate": match options.validate {
                crate::Validate::Structural => "structural",
                crate::Validate::Full => "full",
            },
        },
        "run_config": {
            "path": path_text(&rc_path)?,
            "canonical_path": path_text(&rc_identity)?,
            "sha256": sha256_hex(&rc.bytes),
        },
        "model": {"path": model},
        "files": files
            .iter()
            .map(|(path, file)| json!({
                "path": path,
                "canonical_path": file.canonical,
                "sha256": file.sha256,
            }))
            .collect::<Vec<_>>(),
        "environment": vars,
    });
    Ok(Snapshot {
        manifest,
        model_hash,
        versions,
    })
}

fn entries(dir: &Path) -> PathBuf {
    dir.join(format!("v{FORMAT}"))
}

/// The files of the entry `key` under the cache directory `dir`, when it
/// exists, holds `manifest` and every file has the hash its record gives;
/// `None` otherwise (a miss).
pub(crate) fn lookup(dir: &Path, key: &str, manifest: &Value) -> Option<BTreeMap<String, Vec<u8>>> {
    let entry = entries(dir).join(key);
    let record: Value = serde_json::from_slice(&fs::read(entry.join("entry.json")).ok()?).ok()?;
    if record.get("manifest") != Some(manifest) {
        return None;
    }
    let mut out = BTreeMap::new();
    let files = record.get("files")?.as_object()?;
    for (path, hash) in files {
        // Cache records use the same relative paths as the planner's writer.
        if !matches!(path.as_str(), "plan.json" | "plan.report.json")
            && !path
                .strip_prefix("derived/")
                .is_some_and(|name| name.ends_with(".esm") && !name.contains(['/', '\\', ':']))
        {
            return None;
        }
        let bytes = fs::read(entry.join("files").join(path)).ok()?;
        if sha256_hex(&bytes) != hash.as_str()? {
            return None;
        }
        out.insert(path.clone(), bytes);
    }
    let plan: Value = serde_json::from_slice(out.get("plan.json")?).ok()?;
    let derived = plan.get("derived")?.as_object()?;
    if !out.contains_key("plan.report.json") || files.len() != derived.len() + 2 {
        return None;
    }
    for (path, doc) in derived {
        if files.get(path)?.as_str()? != doc.get("sha256")?.as_str()? {
            return None;
        }
    }
    Some(out)
}

/// A name no other process uses: host, process and time.
fn unique(prefix: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let host = fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|h| h.trim().to_string())
        .unwrap_or_default();
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(".{prefix}-{host}-{}-{nanos}-{n}", std::process::id())
}

/// Stores `files` (a plan directory's, by relative path) as the entry `key`
/// under `dir`. The entry is written in a directory of its own and renamed
/// into place; when another planner has put the entry there first, its
/// entry is kept. An entry that is there but does not hold `manifest` and
/// its files (a lookup missed it) is replaced.
pub(crate) fn store(
    dir: &Path,
    key: &str,
    manifest: &Value,
    files: &BTreeMap<String, Vec<u8>>,
) -> io::Result<()> {
    let root = entries(dir);
    fs::create_dir_all(&root)?;
    let tmp = root.join(unique(&format!("tmp-{key}")));
    fs::create_dir(&tmp)?;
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
    let published = fs::rename(&tmp, &dest).or_else(|_| {
        if lookup(dir, key, manifest).is_some() {
            return Ok(());
        }
        // Move a damaged entry aside before replacing it so readers never
        // see a partially removed entry.
        let trash = root.join(unique(&format!("trash-{key}")));
        if fs::rename(&dest, &trash).is_ok() {
            if fs::symlink_metadata(&trash).is_ok_and(|m| m.is_dir()) {
                let _ = fs::remove_dir_all(&trash);
            } else {
                let _ = fs::remove_file(&trash);
            }
        }
        fs::rename(&tmp, &dest).or_else(|err| {
            // A concurrent writer may have published its entry in the meantime.
            if lookup(dir, key, manifest).is_some() {
                Ok(())
            } else {
                Err(err)
            }
        })
    });
    let _ = fs::remove_dir_all(&tmp);
    published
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
        fs::write(lib.join("c.esm"), "{}").unwrap();
        let Scan { files, vars, .. } = scan(&dir.join("root.esm")).unwrap();
        let names: BTreeSet<_> = files
            .keys()
            .map(|p| Path::new(p).file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(names, BTreeSet::from(["b.esm", "c.esm", "root.esm"]));
        assert_eq!(vars["ESI_CACHE_TEST_LIB"], json!(lib.to_str().unwrap()));
        // A changed file changes its hash.
        fs::write(lib.join("c.esm"), "{ }").unwrap();
        assert_ne!(scan(&dir.join("root.esm")).unwrap().files, files);
        // A ref the scan cannot resolve, and a URL, give no key.
        fs::write(lib.join("b.esm"), r#"{"ref": "missing.esm"}"#).unwrap();
        assert!(scan(&dir.join("root.esm"))
            .err()
            .unwrap()
            .contains("missing.esm"));
        fs::write(lib.join("b.esm"), r#"{"ref": "https://example.org/x.esm"}"#).unwrap();
        assert!(scan(&dir.join("root.esm")).err().unwrap().contains("URL"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn scan_keeps_reference_bindings_and_checks_file_versions() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(unique("esi-cache-links-test"));
        fs::create_dir_all(&dir).unwrap();
        let root = dir.join("root.esm");
        let a = dir.join("a.esm");
        let b = dir.join("b.esm");
        let first = dir.join("first.esm");
        let second = dir.join("second.esm");
        fs::write(
            &root,
            r#"{"imports":[{"ref":"first.esm"},{"ref":"second.esm"}]}"#,
        )
        .unwrap();
        fs::write(&a, "{}").unwrap();
        fs::write(&b, "{ }").unwrap();
        symlink(&a, &first).unwrap();
        symlink(&b, &second).unwrap();
        let before = scan(&root).unwrap();

        fs::remove_file(&first).unwrap();
        fs::remove_file(&second).unwrap();
        symlink(&b, &first).unwrap();
        symlink(&a, &second).unwrap();
        assert_ne!(scan(&root).unwrap().files, before.files);

        fs::remove_file(&first).unwrap();
        fs::remove_file(&second).unwrap();
        symlink(&a, &first).unwrap();
        symlink(&b, &second).unwrap();
        let replacement = dir.join("replacement");
        fs::write(&replacement, "{}").unwrap();
        fs::rename(replacement, &a).unwrap();
        let after = scan(&root).unwrap();
        assert_eq!(after.files, before.files);
        assert_ne!(after.versions, before.versions);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn scan_uses_the_root_symlinks_extension_and_directory() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(unique("esi-cache-source-format"));
        let store = dir.join("store");
        fs::create_dir_all(&store).unwrap();
        let root = dir.join("model.md");
        let stored = store.join("document");
        let child = dir.join("child.esm");
        let document = json!({
            "esm": "2.3.0",
            "name": "fixture",
            "models": {"M": {"subsystems": {"leaf": {"ref": "child.esm"}}}},
        });
        fs::write(
            &stored,
            earthsci_ast::print_markdown(document.as_object().unwrap()),
        )
        .unwrap();
        symlink(&stored, &root).unwrap();
        fs::write(&child, "{}").unwrap();
        let before = scan(&root).unwrap();
        assert!(before.files.contains_key(child.to_str().unwrap()));
        fs::write(child, "{ }").unwrap();
        assert_ne!(scan(&root).unwrap().files, before.files);
        fs::remove_dir_all(dir).unwrap();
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
