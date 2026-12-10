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

/// The prefix a persisted path carries when it lives under the per-user [`user_dir`] —
/// where installed models go, since an installed app's own directory may not be writable.
const USER_PREFIX: &str = "@user/";

/// How deep to climb looking for the root.  `<root>/target/debug/phasic` needs three; the
/// extra room covers `target/<triple>/release/` and bundle layouts (`Phasic.app/Contents/
/// MacOS/phasic`) without ever climbing out to `/`.
const MAX_CLIMB: usize = 6;

/// Does this directory look like a system or shared-temp root that `climb()` must never
/// claim as Phasic's app root?
fn is_unsafe_climb_dir(dir: &Path) -> bool {
    if dir.parent().is_none() { return true; }
    if dir == std::env::temp_dir() { return true; }
    #[cfg(unix)]
    {
        if matches!(
            dir.to_str(),
            Some("/tmp" | "/var/tmp" | "/usr" | "/usr/local" | "/opt" | "/Applications"
                 | "/var" | "/etc" | "/home" | "/Users")
        ) {
            return true;
        }
    }
    #[cfg(windows)]
    {
        if let Some(s) = dir.to_str() {
            let low = s.trim_end_matches(['\\', '/']).to_ascii_lowercase();
            if matches!(low.as_str(), "c:" | "c:\\program files" | "c:\\program files (x86)") {
                return true;
            }
        }
    }
    false
}

/// Does `manifest` look like Phasic's own `Cargo.toml` (not an unrelated Rust project)?
fn is_phasic_manifest(manifest: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(manifest) else { return false };
    let mut buf = [0u8; 4096];
    let Ok(n) = f.read(&mut buf) else { return false };
    let head = String::from_utf8_lossy(&buf[..n]);
    head.lines().any(|l| l.trim() == r#"name = "phasic""#)
}

/// Does this directory look like the app root?
///
/// Phasic's `Cargo.toml` marks the source tree; `runtime/` and `models/` mark an unpacked
/// build, which ships those two directories and no manifest.  System and shared-temp roots
/// are rejected so an installed binary can never claim `/tmp` or `/usr`.
fn is_root(dir: &Path) -> bool {
    if is_unsafe_climb_dir(dir) { return false; }
    is_phasic_manifest(&dir.join("Cargo.toml"))
        || dir.join("runtime").is_dir()
        || dir.join("models").is_dir()
}

/// The first ancestor of `start` (inclusive) that looks like a root, stopping before
/// system and shared-temp roots.
fn climb(start: &Path) -> Option<PathBuf> {
    for d in start.ancestors().take(MAX_CLIMB + 1) {
        if is_unsafe_climb_dir(d) { break; }
        if is_root(d) { return Some(d.to_path_buf()); }
    }
    None
}

/// Locate the app root, once per process.
///
/// Order: an explicit non-empty `PHASIC_HOME` override; the executable's own directory and
/// its safe ancestors (covers `cargo run` out of `target/…` and a shipped build sitting
/// beside its `runtime/`).  In debug/test builds only, falls back to the working directory
/// and build-time manifest directory; installed release binaries fall back to the
/// executable's directory so launching from an untrusted directory cannot hijack `runtime/`.
fn discover() -> PathBuf {
    if let Some(p) = std::env::var_os("PHASIC_HOME") {
        if !p.is_empty() {
            let p = PathBuf::from(p);
            if p.is_dir() { return p; }
        }
    }
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    if let Some(dir) = exe_dir.as_deref() {
        if let Some(root) = climb(dir) { return root; }
    }
    #[cfg(any(debug_assertions, test))]
    {
        if let Ok(cwd) = std::env::current_dir() {
            if let Some(root) = climb(&cwd) { return root; }
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }
    #[cfg(not(any(debug_assertions, test)))]
    {
        exe_dir.unwrap_or_else(|| PathBuf::from("."))
    }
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

/// The per-user data directory — `~/.local/share/phasic`, `~/Library/Application Support/
/// Phasic`, `%APPDATA%\Phasic\data` — the same place eframe keeps the app's persisted state.
///
/// `PHASIC_USER_DIR` overrides it (tests, portable installs).  `None` only on a platform
/// with no notion of a home directory.
pub fn user_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("PHASIC_USER_DIR") {
        if !p.is_empty() { return Some(PathBuf::from(p)); }
    }
    eframe::storage_dir("Phasic")
}

/// Models installed by the in-app installer (`app::model_install`) — `<user_dir>/models`.
pub fn user_models_dir() -> Option<PathBuf> { user_dir().map(|d| d.join("models")) }

/// User-saved dataset profiles (`profile::DatasetProfile`) — `<user_dir>/profiles`.
pub fn user_profiles_dir() -> Option<PathBuf> { user_dir().map(|d| d.join("profiles")) }

/// The installer's working area — the uv toolchain, its package cache, downloaded sources.
/// Everything here is disposable: "Free conversion tools" deletes it wholesale.
pub fn tools_dir() -> Option<PathBuf> { user_dir().map(|d| d.join("tools")) }

/// Cached remote model catalog fetched by the Model Library — `<user_dir>/catalog-cache.json`.
pub fn catalog_cache_path() -> Option<PathBuf> { user_dir().map(|d| d.join("catalog-cache.json")) }

/// User-configured extra remote catalog URLs — `<user_dir>/catalog-sources.json`.
pub fn catalog_sources_path() -> Option<PathBuf> { user_dir().map(|d| d.join("catalog-sources.json")) }

/// Optional environment override (`PHASIC_CATALOG_URL`) for the default remote `catalog.json` URL.
pub fn catalog_url_override() -> Option<String> {
    std::env::var("PHASIC_CATALOG_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// User-saved Python scripts — `<user_dir>/scripts`.
pub fn user_scripts_dir() -> Option<PathBuf> { user_dir().map(|d| d.join("scripts")) }

/// Persisted Python environment selection for the script runner — `<user_dir>/python-env.json`.
pub fn python_env_config_path() -> Option<PathBuf> { user_dir().map(|d| d.join("python-env.json")) }

/// Persisted trust store mapping canonical script paths to SHA-256 digests — `<user_dir>/script-trust.json`.
pub fn script_trust_path() -> Option<PathBuf> { user_dir().map(|d| d.join("script-trust.json")) }

/// Persisted live-updater preferences & throttle timestamp — `<user_dir>/update-state.json`.
pub fn update_state_path() -> Option<PathBuf> { user_dir().map(|d| d.join("update-state.json")) }

/// Persisted AI Build update access key (mode `0600` on Unix) — `<user_dir>/update-token`.
pub fn update_token_path() -> Option<PathBuf> { user_dir().map(|d| d.join("update-token")) }

/// Staging directory for verified update downloads — `<user_dir>/updates`.
pub fn updates_dir() -> Option<PathBuf> { user_dir().map(|d| d.join("updates")) }

/// `*.json` profile files inside `dir`, sorted, skipping hidden / temporary / backup files.
/// An absent or unreadable `dir` yields an empty list rather than an error.
pub fn profiles_in(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .filter_map(|e| {
            let path = e.path();
            if !path.is_file() { return None; }
            let name = e.file_name();
            let s = name.to_string_lossy();
            if s.starts_with('.') || s.ends_with(".old") || s.ends_with(".phasic-tmp") {
                return None;
            }
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
                .then_some(path)
        })
        .collect();
    out.sort();
    out
}

/// Saved profile JSON files in the user's profiles directory, sorted by filename.
pub fn user_profile_files() -> Vec<PathBuf> {
    user_profiles_dir().map(|d| profiles_in(&d)).unwrap_or_default()
}

/// Target directory for "Save beside dataset": the enclosing BIDS root (up to 3 ancestors
/// containing `dataset_description.json`) if present, else the recording's own parent folder.
pub fn dataset_profile_dir(recording_path: &Path) -> Option<PathBuf> {
    let parent = recording_path.parent()?;
    for anc in parent.ancestors().take(4) {
        if anc.join("dataset_description.json").is_file() {
            return Some(anc.to_path_buf());
        }
    }
    Some(parent.to_path_buf())
}

/// Locate an existing folder-level `phasic-profile.json` for `recording_path`: checks the
/// recording's immediate parent first, then up to 3 parent ancestors **only** when that
/// ancestor is a BIDS dataset root (`dataset_description.json` exists).
pub fn folder_profile_for(recording_path: &Path) -> Option<PathBuf> {
    const NAME: &str = "phasic-profile.json";
    let parent = recording_path.parent()?;
    let direct = parent.join(NAME);
    if direct.is_file() {
        return Some(direct);
    }
    for anc in parent.ancestors().skip(1).take(3) {
        if anc.join("dataset_description.json").is_file() {
            let candidate = anc.join(NAME);
            if candidate.is_file() {
                return Some(candidate);
            }
            break;
        }
    }
    None
}

/// `<dir>/*/manifest.json`, sorted, skipping hidden staging directories (`.import-*`,
/// `.staging-*`) and backup directories (`*.old`).  An absent or unreadable `dir` is an
/// empty list — a model directory is optional, never an error.
pub fn manifests_in(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .filter(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            !s.starts_with('.') && !s.ends_with(".old")
        })
        .map(|e| e.path().join("manifest.json"))
        .filter(|p| p.is_file())
        .collect();
    out.sort();
    out
}

/// The model manifests present in the project's own zoo, sorted by directory name.
///
/// Discovery, not configuration: whatever `models/` holds *right now* is what the app can
/// offer, wherever the project happens to sit.  An absent or unreadable `models/` yields an
/// empty list rather than an error — the zoo is optional.
pub fn zoo_manifests() -> Vec<PathBuf> { manifests_in(&models_dir()) }

/// The manifests of models installed for this user, sorted by directory name.
pub fn installed_manifests() -> Vec<PathBuf> {
    user_models_dir().map(|d| manifests_in(&d)).unwrap_or_default()
}

/// Serialise a path for persistence, root-relative when it lives inside the project.
///
/// A path under the root becomes `@root/models/sleepfm/manifest.json`, which survives the
/// project being moved.  Anything outside (a recording in the user's home directory, say)
/// is stored absolute, because for those the absolute path *is* the stable one.
pub fn portable(path: &Path) -> String { portable_in(path, app_root(), user_dir().as_deref()) }

/// [`portable`] against explicit roots, so it is testable without touching the environment.
fn portable_in(path: &Path, root: &Path, user: Option<&Path>) -> String {
    let rel = |r: &Path| r.to_string_lossy().replace('\\', "/");
    if let Ok(r) = path.strip_prefix(root) { return format!("{ROOT_PREFIX}{}", rel(r)); }
    if let Some(Ok(r)) = user.map(|u| path.strip_prefix(u)) {
        return format!("{USER_PREFIX}{}", rel(r));
    }
    path.to_string_lossy().into_owned()
}

/// Relative tail allowed after `@root/` or `@user/` in persisted paths.
fn is_safe_rel_tail(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.contains('\\')
        && !rel.contains(':')
        && !rel.chars().any(char::is_control)
        && rel.split('/').all(|c| !c.is_empty() && c != "." && c != "..")
}

/// Inverse of [`portable`], with a rescue for paths saved before this existed.
///
/// A `@root/…` entry is re-anchored on the current root.  A plain absolute path is returned
/// as-is when it still exists; when it does not, and it once pointed into a `models/`
/// directory, the tail from that component is retried under the current root (and user dir)
/// — which is exactly the case of a zoo entry saved before the project moved.
pub fn resolve(saved: &str) -> PathBuf {
    if let Some(rel) = saved.strip_prefix(ROOT_PREFIX) {
        return if is_safe_rel_tail(rel) { app_root().join(rel) } else { PathBuf::from(saved) };
    }
    if let Some(rel) = saved.strip_prefix(USER_PREFIX) {
        // No user dir on this platform (or unsafe tail): return something that will not exist.
        if !is_safe_rel_tail(rel) { return PathBuf::from(saved); }
        return user_dir().map(|u| u.join(rel)).unwrap_or_else(|| PathBuf::from(saved));
    }
    let p = PathBuf::from(saved);
    if p.exists() { return p; }
    if let Some(tail) = tail_from_models(&p) {
        let rehomed = app_root().join(&tail);
        if rehomed.exists() { return rehomed; }
        if let Some(user_rehomed) = user_dir().map(|u| u.join(&tail)) {
            if user_rehomed.exists() { return user_rehomed; }
        }
    }
    p
}

/// The `models/…` suffix of a path, if it has one — `/old/place/models/sleepfm/manifest.json`
/// → `models/sleepfm/manifest.json`.  The *last* such component wins, and only normal
/// components are accepted after `models/`.
fn tail_from_models(path: &Path) -> Option<PathBuf> {
    let parts: Vec<_> = path.components().collect();
    let at = parts.iter().rposition(|c| c.as_os_str() == "models")?;
    let tail = &parts[at..];
    if !tail.iter().all(|c| matches!(c, std::path::Component::Normal(_))) {
        return None;
    }
    Some(tail.iter().collect())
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
    fn portable_marks_user_dir_paths() {
        let root = Path::new("/opt/phasic");
        let user = Path::new("/home/u/.local/share/phasic");
        let p = user.join("models/sleepfm/manifest.json");
        assert_eq!(portable_in(&p, root, Some(user)), "@user/models/sleepfm/manifest.json");
        // The project root wins when both could claim a path.
        assert_eq!(portable_in(&root.join("models/x/manifest.json"), root, Some(root)),
                   "@root/models/x/manifest.json");
        // No user dir: absolute, as before.
        assert_eq!(portable_in(&p, root, None), p.to_string_lossy());
        // And `resolve` re-anchors an `@user/` entry on whatever the user dir is now.
        if let Some(u) = user_dir() {
            assert_eq!(resolve("@user/models/a/manifest.json"), u.join("models/a/manifest.json"));
        }
    }

    #[test]
    fn manifests_in_lists_only_dirs_with_a_manifest() {
        let dir = std::env::temp_dir().join(format!("phasic-manifests-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (m, has) in [("b", true), ("a", true), ("empty", false)] {
            std::fs::create_dir_all(dir.join(m)).unwrap();
            if has { std::fs::write(dir.join(m).join("manifest.json"), "{}").unwrap(); }
        }
        std::fs::write(dir.join("stray.txt"), "").unwrap();
        let got = manifests_in(&dir);
        assert_eq!(got, vec![dir.join("a/manifest.json"), dir.join("b/manifest.json")]);
        assert!(manifests_in(&dir.join("absent")).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_path_with_no_models_component_is_returned_unchanged() {
        let p = "/no/such/file/anywhere.edf";
        assert_eq!(resolve(p), PathBuf::from(p));
    }

    #[test]
    fn manifests_in_skips_staging_and_old_backups() {
        let dir = std::env::temp_dir().join(format!("phasic-manifests-skip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for d in ["real", ".import-tmp", ".staging-x", "sleepfm.old"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
            std::fs::write(dir.join(d).join("manifest.json"), "{}").unwrap();
        }
        assert_eq!(manifests_in(&dir), vec![dir.join("real/manifest.json")]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn resolve_refuses_traversal_and_absolute_tails() {
        for bad in ["@root/../../etc/passwd", "@root//etc/passwd", "@user/../secret", "@root/"] {
            assert_eq!(resolve(bad), PathBuf::from(bad), "{bad}");
        }
        assert_eq!(tail_from_models(Path::new("/a/models/../secret")), None);
    }

    #[test]
    fn climb_stops_before_temp_dir_and_rejects_unrelated_cargo_toml() {
        assert_eq!(climb(&std::env::temp_dir()), None);
        let dir = std::env::temp_dir().join(format!("phasic-fake-crate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\nname = \"other\"\n").unwrap();
        assert!(!is_phasic_manifest(&dir.join("Cargo.toml")));
        assert!(!is_root(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn profiles_in_lists_sorted_json_and_skips_hidden_and_temp() {
        let dir = std::env::temp_dir().join(format!("phasic-profiles-in-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("subdir.json")).unwrap();
        for f in ["b.json", "a.json", ".hidden.json", "x.json.phasic-tmp", "y.json.old", "notes.txt"] {
            std::fs::write(dir.join(f), "{}").unwrap();
        }
        assert_eq!(profiles_in(&dir), vec![dir.join("a.json"), dir.join("b.json")]);
        assert!(profiles_in(&dir.join("missing")).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn folder_profile_for_resolves_direct_and_bids_root_only() {
        let root = std::env::temp_dir().join(format!("phasic-folder-prof-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);

        // Plain folder with no BIDS marker: ancestor profile must NOT be picked up.
        let plain_sub = root.join("plain/sub/eeg");
        std::fs::create_dir_all(&plain_sub).unwrap();
        std::fs::write(root.join("plain/phasic-profile.json"), "{}").unwrap();
        let rec_plain = plain_sub.join("rec.edf");
        assert_eq!(folder_profile_for(&rec_plain), None);
        assert_eq!(dataset_profile_dir(&rec_plain), Some(plain_sub.clone()));

        // Direct sibling in same folder wins.
        let direct = plain_sub.join("phasic-profile.json");
        std::fs::write(&direct, "{}").unwrap();
        assert_eq!(folder_profile_for(&rec_plain), Some(direct));

        // BIDS tree: sub-01/ses-01/eeg/file.edf finds dataset root profile via dataset_description.json.
        let bids_root = root.join("bids");
        let bids_eeg  = bids_root.join("sub-01/ses-01/eeg");
        std::fs::create_dir_all(&bids_eeg).unwrap();
        std::fs::write(bids_root.join("dataset_description.json"), "{}").unwrap();
        let bids_prof = bids_root.join("phasic-profile.json");
        std::fs::write(&bids_prof, "{}").unwrap();
        let rec_bids = bids_eeg.join("sub-01_ses-01_task-rest_eeg.edf");
        assert_eq!(dataset_profile_dir(&rec_bids), Some(bids_root.clone()));
        assert_eq!(folder_profile_for(&rec_bids), Some(bids_prof));

        std::fs::remove_dir_all(&root).unwrap();
    }
}
