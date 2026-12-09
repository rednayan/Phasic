//! Bundled zero-dependency `phasic.py` helper injected onto `PYTHONPATH` for every
//! out-of-process Python script and local Python model run.

pub const PHASIC_PY: &str = r#""""Zero-dependency Python helper for Phasic scripts (phasic-script/v1).

Usage:
    import phasic

    with phasic.open() as rec:
        ch = rec.channel(0)          # or rec.numpy() if numpy is installed
        rec.add_annotation(1.0, 0.5, "event")
        rec.add_metric("RMS", "12.4 uV")
"""

from __future__ import annotations

import array
import builtins
import json
import mmap
import os
import sys
from typing import Any, Callable

_file_open = builtins.open

PROTOCOL = "phasic-script/v1"


def _write_f32_le(path: str, rows: Any) -> tuple[int, int]:
    """Write a 2D array-like or numpy ndarray as row-major little-endian float32."""
    if hasattr(rows, "astype") and hasattr(rows, "tofile"):
        arr = rows.astype("<f4", copy=False)
        if getattr(arr, "ndim", 0) == 1:
            arr = arr.reshape((1, arr.shape[0]))
        if getattr(arr, "ndim", 0) != 2:
            raise ValueError(f"expected 2D array, got shape {arr.shape}")
        if not arr.flags["C_CONTIGUOUS"]:
            arr = arr.copy(order="C")
        arr.tofile(path)
        return int(arr.shape[0]), int(arr.shape[1])

    row_list = list(rows)
    n_rows = len(row_list)
    n_cols = len(row_list[0]) if n_rows > 0 else 0
    with _file_open(path, "wb") as f:
        for r in row_list:
            buf = array.array("f", (float(v) for v in r))
            if len(buf) != n_cols:
                raise ValueError(f"inconsistent row length: {len(buf)} != {n_cols}")
            if sys.byteorder != "little":
                buf.byteswap()
            buf.tofile(f)
    return n_rows, n_cols


class Recording:
    """Context manager wrapping one phasic-script/v1 request and its response builder."""

    def __init__(self, request: dict[str, Any] | None = None, *, emit_stdout: bool = False):
        if request is None:
            req_path = os.environ.get("PHASIC_REQUEST")
            if req_path and os.path.isfile(req_path):
                with _file_open(req_path, "r", encoding="utf-8") as f:
                    request = json.load(f)
            else:
                request = json.load(sys.stdin)
        self._req: dict[str, Any] = request
        self._emit_stdout = emit_stdout
        self._file = None
        self._mm = None
        self._view = None
        self._saved = False

        self._summary: str | None = None
        self._annotations: list[dict[str, Any]] = []
        self._annotation_mode: str = "merge"
        self._metrics: list[dict[str, Any]] = []
        self._predictions: dict[str, Any] | None = None
        self._derived: dict[str, Any] | None = None
        self._flag_bad: list[str] = []
        self._seek_s: float | None = None
        self._run_model: str | None = None

    def __enter__(self) -> "Recording":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        if exc_type is None and not self._saved:
            self.save()
        return False

    # ── Request metadata ──────────────────────────────────────────────────────

    @property
    def shape(self) -> tuple[int, int]:
        sh = self._req.get("shape", [0, 0])
        return int(sh[0]), int(sh[1])

    @property
    def n_channels(self) -> int:
        return self.shape[0]

    @property
    def n_samples(self) -> int:
        return self.shape[1]

    @property
    def sfreq(self) -> float:
        return float(self._req.get("sfreq_hz", 0.0))

    @property
    def time_offset_s(self) -> float:
        return float(self._req.get("time_offset_s", 0.0))

    @property
    def source_file(self) -> str | None:
        return self._req.get("source_file")

    @property
    def source_path(self) -> str | None:
        return self._req.get("source_path")

    @property
    def channels(self) -> list[dict[str, Any]]:
        return list(self._req.get("channels", []))

    @property
    def channel_names(self) -> list[str]:
        return [str(c.get("name", f"Ch{i}")) for i, c in enumerate(self.channels)]

    @property
    def bad_channels(self) -> list[str]:
        return list(self._req.get("bad_channels", []))

    @property
    def reference(self) -> str:
        return str(self._req.get("reference", ""))

    @property
    def annotations(self) -> list[dict[str, Any]]:
        return list(self._req.get("annotations", []))

    @property
    def params(self) -> dict[str, Any]:
        p = self._req.get("params")
        return p if isinstance(p, dict) else {}

    @property
    def model(self) -> dict[str, Any] | None:
        m = self._req.get("model")
        return m if isinstance(m, dict) else None

    @property
    def mode(self) -> str:
        return str(self._req.get("mode", "script"))

    @property
    def out_dir(self) -> str:
        return str(self._req["out_dir"])

    @property
    def signal_path(self) -> str:
        return str(self._req["signal_path"])

    # ── Signal accessors ──────────────────────────────────────────────────────

    def _ensure_view(self):
        if self._view is not None:
            return self._view
        n_ch, n_samp = self.shape
        if n_ch == 0 or n_samp == 0:
            return None
        self._file = _file_open(self.signal_path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._view = memoryview(self._mm).cast("f")
        return self._view

    def channel(self, index_or_name: int | str) -> list[float]:
        """Return one channel's samples as a Python list of floats (safe copy)."""
        n_ch, n_samp = self.shape
        if n_ch == 0 or n_samp == 0:
            return []
        if isinstance(index_or_name, str):
            names = self.channel_names
            low = index_or_name.lower()
            idx = next((i for i, n in enumerate(names) if n.lower() == low), None)
            if idx is None:
                raise KeyError(f"channel {index_or_name!r} not found")
        else:
            idx = int(index_or_name)
        if idx < 0:
            idx += n_ch
        if idx < 0 or idx >= n_ch:
            raise IndexError(f"channel index {idx} out of range (0..{n_ch})")
        view = self._ensure_view()
        if view is None:
            return []
        seg = view[idx * n_samp : (idx + 1) * n_samp]
        try:
            return seg.tolist()
        finally:
            seg.release()

    def numpy(self):
        """Return a read-only numpy.memmap of shape (n_channels, n_samples), dtype='<f4'."""
        import numpy as np

        n_ch, n_samp = self.shape
        if n_ch == 0 or n_samp == 0:
            return np.empty((n_ch, n_samp), dtype="<f4")
        return np.memmap(self.signal_path, dtype="<f4", mode="r", shape=(n_ch, n_samp))

    def close(self) -> None:
        if self._view is not None:
            try:
                self._view.release()
            except Exception:
                pass
            self._view = None
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None

    # ── Progress, logs & outputs ──────────────────────────────────────────────

    def progress(self, frac: float, msg: str = "") -> None:
        print(
            json.dumps({"type": "progress", "frac": max(0.0, min(1.0, float(frac))), "msg": str(msg)}),
            flush=True,
        )

    def log(self, msg: str) -> None:
        print(json.dumps({"type": "log", "msg": str(msg)}), flush=True)

    def set_summary(self, text: str) -> None:
        self._summary = str(text)

    def add_annotation(self, onset_s: float, duration_s: float, text: str) -> None:
        self._annotations.append({
            "onset_s": float(onset_s),
            "duration_s": max(0.0, float(duration_s)),
            "text": str(text),
        })

    def set_annotation_mode(self, mode: str) -> None:
        self._annotation_mode = str(mode)

    def add_metric(self, name: str, value: Any, channel: str | None = None) -> None:
        row: dict[str, Any] = {"name": str(name), "value": str(value)}
        if channel is not None:
            row["channel"] = str(channel)
        self._metrics.append(row)

    def set_derived(
        self,
        data: Any,
        sfreq_hz: float,
        channels: list[dict[str, Any]] | list[str] | None = None,
        title: str = "Derived",
    ) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        out_path = os.path.join(self.out_dir, "derived.f32")
        n_ch, n_samp = _write_f32_le(out_path, data)
        ch_descs: list[dict[str, str]] = []
        if channels is None:
            ch_descs = [{"name": f"Ch{i + 1}", "kind": "Eeg", "unit": "uV"} for i in range(n_ch)]
        else:
            for i, c in enumerate(channels):
                if isinstance(c, str):
                    ch_descs.append({"name": c, "kind": "Eeg", "unit": "uV"})
                elif isinstance(c, dict):
                    ch_descs.append({
                        "name": str(c.get("name", f"Ch{i + 1}")),
                        "kind": str(c.get("kind", "Eeg")),
                        "unit": str(c.get("unit", "uV")),
                    })
        self._derived = {
            "title": str(title),
            "sfreq_hz": float(sfreq_hz),
            "file": "derived.f32",
            "shape": [n_ch, n_samp],
            "channels": ch_descs,
        }

    def set_predictions(
        self,
        labels: list[str],
        *,
        items: list[dict[str, Any]] | None = None,
        values: Any = None,
        kind: str = "Probs",
        name: str | None = None,
        start_s: float | None = None,
        window_s: float | None = None,
        hop_s: float | None = None,
    ) -> None:
        track: dict[str, Any] = {
            "name": str(name or (self.model.get("name") if self.model else "") or "Script"),
            "labels": [str(x) for x in labels],
            "kind": str(kind),
        }
        if start_s is not None:
            track["start_s"] = float(start_s)
        if window_s is not None:
            track["window_s"] = float(window_s)
        if hop_s is not None:
            track["hop_s"] = float(hop_s)
        if values is not None:
            os.makedirs(self.out_dir, exist_ok=True)
            out_path = os.path.join(self.out_dir, "scores.f32")
            n_rows, n_cols = _write_f32_le(out_path, values)
            track["values_file"] = "scores.f32"
            track["shape"] = [n_rows, n_cols]
        elif items is not None:
            track["items"] = list(items)
        self._predictions = track

    def set_embeddings(
        self,
        values: Any,
        *,
        name: str | None = None,
    ) -> None:
        """Emit per-window embedding vectors (`[N, D]`) for an `OutputKind::Embedding` model."""
        self.set_predictions([], values=values, kind="Embedding", name=name)

    def flag_bad_channels(self, names: list[str]) -> None:
        for n in names:
            s = str(n)
            if s and s not in self._flag_bad:
                self._flag_bad.append(s)

    def seek(self, time_s: float) -> None:
        self._seek_s = float(time_s)

    def run_model(self, model_id_or_path: str) -> None:
        s = str(model_id_or_path).strip()
        if s:
            self._run_model = s

    def build_response(self) -> dict[str, Any]:
        resp: dict[str, Any] = {
            "protocol": PROTOCOL,
            "ok": True,
            "annotations": self._annotations,
            "annotation_mode": self._annotation_mode,
            "metrics": self._metrics,
        }
        if self._summary is not None:
            resp["summary"] = self._summary
        if self._predictions is not None:
            resp["predictions"] = self._predictions
        if self._derived is not None:
            resp["derived"] = self._derived
        if self._flag_bad:
            resp["flag_bad_channels"] = self._flag_bad
        if self._seek_s is not None:
            resp["seek_s"] = self._seek_s
        if self._run_model is not None:
            resp["run_model"] = self._run_model
        return resp

    def save(self) -> None:
        self._saved = True
        resp = self.build_response()
        os.makedirs(self.out_dir, exist_ok=True)
        out_path = os.path.join(self.out_dir, "response.json")
        with _file_open(out_path, "w", encoding="utf-8") as f:
            json.dump(resp, f)
        if self._emit_stdout or os.environ.get("PHASIC_SERVE") == "1":
            print(json.dumps(resp), flush=True)


def open_recording(request: dict[str, Any] | None = None, *, emit_stdout: bool = False) -> Recording:
    return Recording(request=request, emit_stdout=emit_stdout)


# Shadow-safe alias: `with phasic.open() as rec:`
open = open_recording  # noqa: A001


def serve(handler: Callable[[Recording], None]) -> None:
    """Warm persistent worker loop (`--serve` / `PHASIC_SERVE=1`).

    Reads one JSON request line per recording from stdin, invokes `handler(rec)`,
    and emits one JSON response line per recording while keeping weights in memory.
    """
    if os.environ.get("PHASIC_SERVE") != "1" and "--serve" not in sys.argv[1:]:
        with open_recording() as rec:
            handler(rec)
        return

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            with open_recording(request=req, emit_stdout=True) as rec:
                handler(rec)
        except Exception as exc:
            err_resp = {"protocol": PROTOCOL, "ok": False, "error": str(exc)}
            print(json.dumps(err_resp), flush=True)
"#;

/// PEP 484 type stub (`phasic.pyi`) for IDE autocomplete & type checking in external editors
/// (VS Code / Pylance, Pyright, PyCharm, Cursor, Neovim).
pub const PHASIC_PYI: &str = r#""""Type stubs for Phasic's bundled `phasic` Python helper (phasic-script/v1)."""

from __future__ import annotations

from typing import Any, Callable, Literal

PROTOCOL: str

class Recording:
    """Context manager wrapping one phasic-script/v1 request and its response builder."""

    def __init__(
        self,
        request: dict[str, Any] | None = ...,
        *,
        emit_stdout: bool = ...,
    ) -> None: ...
    def __enter__(self) -> Recording: ...
    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool: ...

    @property
    def shape(self) -> tuple[int, int]:
        """Signal matrix shape `(n_channels, n_samples)`."""
        ...
    @property
    def n_channels(self) -> int: ...
    @property
    def n_samples(self) -> int: ...
    @property
    def sfreq(self) -> float:
        """Sampling frequency in Hz (0.0 in standalone mode)."""
        ...
    @property
    def time_offset_s(self) -> float:
        """Start timestamp offset in seconds (non-zero for live LSL snapshots)."""
        ...
    @property
    def source_file(self) -> str | None: ...
    @property
    def source_path(self) -> str | None: ...
    @property
    def channels(self) -> list[dict[str, Any]]:
        """Per-channel descriptors (`name`, `kind`, `unit`, `valid`, optional `pos`)."""
        ...
    @property
    def channel_names(self) -> list[str]: ...
    @property
    def bad_channels(self) -> list[str]: ...
    @property
    def reference(self) -> str: ...
    @property
    def annotations(self) -> list[dict[str, Any]]: ...
    @property
    def params(self) -> dict[str, Any]:
        """Values from `# phasic:param` UI controls."""
        ...
    @property
    def model(self) -> dict[str, Any] | None:
        """Windowing & manifest metadata when invoked as a local Python model backend."""
        ...
    @property
    def mode(self) -> str: ...
    @property
    def out_dir(self) -> str: ...
    @property
    def signal_path(self) -> str: ...

    def channel(self, index_or_name: int | str) -> list[float]:
        """Return one channel's samples as a Python list of floats (safe copy, stdlib only)."""
        ...
    def numpy(self) -> Any:
        """Return a read-only `numpy.memmap` of shape `(n_channels, n_samples)`, dtype `<f4`."""
        ...
    def close(self) -> None: ...

    def progress(self, frac: float, msg: str = ...) -> None:
        """Stream a progress update (`0.0..=1.0`) to Phasic's UI."""
        ...
    def log(self, msg: str) -> None:
        """Stream a log line to Phasic's script/inference console."""
        ...
    def set_summary(self, text: str) -> None: ...
    def add_annotation(self, onset_s: float, duration_s: float, text: str) -> None: ...
    def set_annotation_mode(self, mode: Literal["merge", "replace"] | str) -> None: ...
    def add_metric(self, name: str, value: Any, channel: str | None = ...) -> None: ...
    def set_derived(
        self,
        data: Any,
        sfreq_hz: float,
        channels: list[dict[str, Any]] | list[str] | None = ...,
        title: str = ...,
    ) -> None:
        """Emit derived/loaded channels (`[n_channels, n_samples]`) to open as a new BAKED tab."""
        ...
    def set_predictions(
        self,
        labels: list[str],
        *,
        items: list[dict[str, Any]] | None = ...,
        values: Any = ...,
        kind: Literal["Probs", "Logits", "Embedding"] | str = ...,
        name: str | None = ...,
        start_s: float | None = ...,
        window_s: float | None = ...,
        hop_s: float | None = ...,
    ) -> None:
        """Emit a prediction lane (either inline `items` or a 2D `[N, C]` `values` array)."""
        ...
    def set_embeddings(
        self,
        values: Any,
        *,
        name: str | None = ...,
    ) -> None:
        """Emit per-window embedding vectors (`[N, D]`) for an `OutputKind::Embedding` model."""
        ...
    def flag_bad_channels(self, names: list[str]) -> None:
        """Suggest channels to flag as bad for spherical-spline interpolation."""
        ...
    def seek(self, time_s: float) -> None:
        """Suggest a timestamp (seconds) to jump the waveform plot to."""
        ...
    def run_model(self, model_id_or_path: str) -> None:
        """Offer a one-click action to run an installed Phasic model on the recording or derived tab."""
        ...
    def build_response(self) -> dict[str, Any]: ...
    def save(self) -> None: ...

def open_recording(
    request: dict[str, Any] | None = ...,
    *,
    emit_stdout: bool = ...,
) -> Recording: ...

open = open_recording

def serve(handler: Callable[[Recording], None]) -> None:
    """Warm persistent worker loop (`--serve` / `PHASIC_SERVE=1`) for local Python models."""
    ...
"#;

/// Ensure `phasic.pyi` exists and is up to date inside `dir` (writes only when missing or changed).
pub fn ensure_sdk_stub(dir: &std::path::Path) -> std::io::Result<std::path::PathBuf> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join("phasic.pyi");
    if std::fs::read_to_string(&path).ok().as_deref() != Some(PHASIC_PYI) {
        std::fs::write(&path, PHASIC_PYI)?;
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phasic_pyi_stub_parses_in_python3_and_writes_idempotently() {
        let dir = std::env::temp_dir().join(format!("phasic-pyi-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let p1 = ensure_sdk_stub(&dir).expect("write phasic.pyi");
        assert!(p1.is_file());
        let mtime1 = std::fs::metadata(&p1).unwrap().modified().unwrap();

        // Second call with identical contents must be a no-op.
        let p2 = ensure_sdk_stub(&dir).expect("idempotent ensure_sdk_stub");
        assert_eq!(p1, p2);
        let mtime2 = std::fs::metadata(&p2).unwrap().modified().unwrap();
        assert_eq!(mtime1, mtime2);

        let py = if cfg!(windows) { "python" } else { "python3" };
        let status = std::process::Command::new(py)
            .args([
                "-B",
                "-c",
                "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())",
            ])
            .arg(&p1)
            .status()
            .expect("invoke python3 to parse phasic.pyi");
        assert!(status.success(), "phasic.pyi must be valid Python stub syntax");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
