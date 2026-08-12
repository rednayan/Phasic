//! Where the app's own files live — resolved at *run* time, never baked in at build time.
//!
//! Phasic carries data beside its binary: `runtime/` (the ONNX Runtime shared library) and
//! `models/` (the model zoo).  Anything that reaches for those through a compile-time
//! constant (`env!("CARGO_MANIFEST_DIR")`) or through the process working directory breaks
//! the moment the project is moved, copied to another machine, or shipped — the path it
//! remembers no longer exists.  So the root is *discovered*: walk up from the executable,
//! then from the working directory, looking for a directory that carries the markers, and
//! only fall back to the build-time path if neither walk finds one.
//!
//! The second half of the problem is *persisted* paths — recent files, recent models.  An
//! absolute path saved before a move points nowhere after it.  [`portable`] rewrites paths
//! that live under the root into a `@root/…` form before they are written to disk, and
//! [`resolve`] anchors them against wherever the root is *now*, so a moved project keeps
//! its history instead of silently dropping it.

use std::path::{Path, PathBuf};

/// The prefix a persisted path carries when it was found to live under [`app_root`].
const ROOT_PREFIX: &str = "@root/";

/// How deep to climb looking for the root.  `<root>/target/debug/phasic` needs three; the
/// extra room covers `target/<triple>/release/` and bundle layouts (`Phasic.app/Contents/
/// MacOS/phasic`) without ever climbing out to `/`.
const MAX_CLIMB: usize = 6;

/// Does this directory look like the app root?
///
/// `Cargo.toml` marks the source tree; `runtime/` and `models/` mark an unpacked build,
/// which ships those two directories and no manifest.  Any one of them is enough — a fresh
/// clone has no `models/` (it is generated and gitignored) and a shipped bundle has no
/// `Cargo.toml`.
fn is_root(dir: &Path) -> bool {
    dir.join("Cargo.toml").is_file() || dir.join("runtime").is_dir() || dir.join("models").is_dir()
}

/// The first ancestor of `start` (inclusive) that looks like a root.
fn climb(start: &Path) -> Option<PathBuf> {
    start.ancestors().take(MAX_CLIMB + 1).find(|d| is_root(d)).map(Path::to_path_buf)
}

/// Locate the app root, once per process.
///
/// Order: an explicit `PHASIC_HOME` override; the executable's own directory and its
/// ancestors (covers both `cargo run` out of `target/…` and a shipped build sitting beside
/// its `runtime/`); the working directory and its ancestors (covers `cargo test`, and
/// running the binary from inside the tree); finally the build-time manifest directory,
/// which is right in development and merely harmless anywhere else.
fn discover() -> PathBuf {
    if let Some(p) = std::env::var_os("PHASIC_HOME") {
        let p = PathBuf::from(p);
        if p.is_dir() { return p; }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if let Some(root) = climb(dir) { return root; }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(root) = climb(&cwd) { return root; }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The directory the app's own files hang off — `models/`, `runtime/`, `assets/`.
///
/// Resolved on first use and cached: the answer cannot change while the process runs, and
/// callers on the render path should not pay for a directory walk.
pub fn app_root() -> &'static Path {
    static ROOT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    ROOT.get_or_init(discover)
}

/// The model zoo — `<root>/models`, one directory per model, each with a `manifest.json`.
pub fn models_dir() -> PathBuf { app_root().join("models") }

/// The vendored ONNX Runtime directory — `<root>/runtime`.
pub fn runtime_dir() -> PathBuf { app_root().join("runtime") }

/// The model manifests present in the local zoo, sorted by directory name.
///
/// Discovery, not configuration: whatever `models/` holds *right now* is what the app can
/// offer, wherever the project happens to sit.  An absent or unreadable `models/` yields an
/// empty list rather than an error — the zoo is optional.
pub fn zoo_manifests() -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(models_dir()) else { return Vec::new() };
    let mut out: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path().join("manifest.json"))
        .filter(|p| p.is_file())
        .collect();
    out.sort();
    out
}

/// Serialise a path for persistence, root-relative when it lives inside the project.
///
/// A path under the root becomes `@root/models/sleepfm/manifest.json`, which survives the
/// project being moved.  Anything outside (a recording in the user's home directory, say)
/// is stored absolute, because for those the absolute path *is* the stable one.
pub fn portable(path: &Path) -> String {
    match path.strip_prefix(app_root()) {
        Ok(rel) => format!("{ROOT_PREFIX}{}", rel.to_string_lossy().replace('\\', "/")),
        Err(_)  => path.to_string_lossy().into_owned(),
    }
}

/// Inverse of [`portable`], with a rescue for paths saved before this existed.
///
/// A `@root/…` entry is re-anchored on the current root.  A plain absolute path is returned
/// as-is when it still exists; when it does not, and it once pointed into a `models/`
/// directory, the tail from that component is retried under the current root — which is
/// exactly the case of a zoo entry saved before the project moved.
pub fn resolve(saved: &str) -> PathBuf {
    if let Some(rel) = saved.strip_prefix(ROOT_PREFIX) {
        return app_root().join(rel);
    }
    let p = PathBuf::from(saved);
    if p.exists() { return p; }
    if let Some(tail) = tail_from_models(&p) {
        let rehomed = app_root().join(tail);
        if rehomed.exists() { return rehomed; }
    }
    p
}

/// The `models/…` suffix of a path, if it has one — `/old/place/models/sleepfm/manifest.json`
/// → `models/sleepfm/manifest.json`.  The *last* such component wins, so a project that
/// itself sits under a directory called `models` re-anchors on the inner one.
fn tail_from_models(path: &Path) -> Option<PathBuf> {
    let parts: Vec<_> = path.components().collect();
    let at = parts.iter().rposition(|c| c.as_os_str() == "models")?;
    Some(parts[at..].iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_has_the_markers_it_claims_to_look_for() {
        // Whatever discovery returned for the test binary, it must satisfy `is_root`.
        assert!(is_root(app_root()), "discovered root {:?} carries no marker", app_root());
    }

    #[test]
    fn climb_finds_the_nearest_marked_ancestor() {
        // `<root>/target/debug/deps` is where the test binary actually lives; climbing from
        // any of those must land on the same root, not on a `target/` subdirectory.
        let root = app_root();
        for sub in ["target", "target/debug", "target/debug/deps"] {
            assert_eq!(climb(&root.join(sub)).as_deref(), Some(root), "climbing from {sub}");
        }
    }

    #[test]
    fn climb_stops_rather_than_walking_to_the_filesystem_root() {
        assert_eq!(climb(Path::new("/")), None);
    }

    #[test]
    fn portable_round_trips_an_in_project_path() {
        let p = models_dir().join("sleepfm/manifest.json");
        let s = portable(&p);
        assert!(s.starts_with(ROOT_PREFIX), "{s} is not root-relative");
        assert_eq!(resolve(&s), p);
    }

    #[test]
    fn portable_leaves_outside_paths_absolute() {
        let outside = Path::new("/definitely/not/under/the/project/rec.edf");
        assert_eq!(portable(outside), outside.to_string_lossy());
        assert_eq!(resolve(&portable(outside)), outside);
    }

    #[test]
    fn a_stale_absolute_zoo_path_is_rehomed_on_the_current_root() {
        // What a pre-move install would have written: an absolute path into a `models/`
        // directory that no longer exists.  It resolves onto this checkout's zoo.
        let stale = "/somewhere/it/used/to/live/models/sleepfm/manifest.json";
        let want  = models_dir().join("sleepfm/manifest.json");
        // Only meaningful when the zoo is actually populated (it is gitignored).
        if want.exists() {
            assert_eq!(resolve(stale), want);
        }
        assert_eq!(tail_from_models(Path::new(stale)),
                   Some(PathBuf::from("models/sleepfm/manifest.json")));
    }

    #[test]
    fn a_missing_path_with_no_models_component_is_returned_unchanged() {
        let p = "/no/such/file/anywhere.edf";
        assert_eq!(resolve(p), PathBuf::from(p));
    }
}
