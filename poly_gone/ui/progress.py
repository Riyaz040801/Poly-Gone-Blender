"""Thread-safe progress state, POST_PIXEL viewport HUD, and isolated QEM subprocess worker."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Protocol, runtime_checkable

import bpy
from bpy.app.handlers import persistent
import numpy as np

from ..core._deps import _DEV_SITE_DIR, import_optional

_WORKER_SCRIPT = r"""
import os
import sys
import numpy as np
import fast_simplification

in_npz, out_npz, target_s, agg_s, border_s = sys.argv[1:6]
with np.load(in_npz) as data:
    pts = np.asarray(data["scaled_points"], dtype=np.float64)
    tris = np.asarray(data["tris"], dtype=np.int32)

out_pts, out_tris = fast_simplification.simplify(
    pts,
    tris,
    target_count=int(target_s),
    agg=float(agg_s),
    preserve_border=bool(int(border_s)),
)

tmp_out = out_npz + ".tmp"
with open(tmp_out, "wb") as fh:
    np.savez(
        fh,
        out_points=np.asarray(out_pts, dtype=np.float64),
        out_tris=np.asarray(out_tris, dtype=np.int32),
    )
os.replace(tmp_out, out_npz)
""".strip()


# What the user reads while each internal stage runs.
_PLAIN_STAGES = {
    "Backup & Repair": "Cleaning up the model",
    "Occlusion Culling": "Looking for hidden parts",
    "Classifying & Remeshing": "Building the new faces",
    "Preparing Coarse Decimate": "Getting the model ready",
    "Coarse Decimate Pass 1": "Making a lighter copy",
    "Coarse Decimate Pass 2": "Making a lighter copy",
    "Coarse QEM Pass 1": "Making a lighter copy",
    "Coarse QEM Pass 2": "Making a lighter copy",
    "Reconstructing Coarse BMesh": "Making a lighter copy",
    "Repair & Occlusion Culling": "Cleaning up the model",
    "Fine Topology Remesh": "Building the new faces",
    "Organic Quad Remesh": "Building the new faces",
    "Solving Clean Quads (QuadLoom)": "Building the new faces",
    "Committing Mesh": "Checking the result",
    "Initializing": "Getting ready",
    "Analyzing topology": "Studying the model",
    "Dissolving flat panels": "Cleaning flat areas",
    "Voxelizing and reflowing quads": "Building the new faces",
    "Trying QuadLoom solver": "Building the new faces",
    "Trying QuadWild CLI solver": "Building the new faces",
    "Running QuadriFlow + safe projection": "Building the new faces",
    "Committing rearranged mesh": "Checking the result",
}


def plain_stage(label: str) -> str:
    """Return the everyday wording for an internal stage name."""
    return _PLAIN_STAGES.get(label, label)


@dataclass(frozen=True, slots=True)
class ProgressSnapshot:
    """Immutable point-in-time view of ``ProgressState`` for HUD/UI rendering."""

    active: bool
    title: str
    stage_label: str
    stage_index: int
    stage_total: int
    fraction: float
    detail: str
    started_at: float
    elapsed_sec: float
    cancel_requested: bool
    target_obj_name: str
    mouse: tuple[int, int] | None = None


@dataclass
class ProgressState:
    """Thread-safe global progress tracker for Poly Gone modal operations."""

    active: bool = False
    title: str = ""
    stage_label: str = ""
    stage_index: int = 0
    stage_total: int = 0
    fraction: float = 0.0
    detail: str = ""
    started_at: float = 0.0
    cancel_requested: bool = False
    target_obj_name: str = ""
    mouse: tuple[int, int] | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    def start(
        self,
        title: str,
        stage_total: int = 1,
        target_obj_name: str = "",
        stage_label: str = "",
        detail: str = "",
        stage_index: int | None = None,
    ) -> None:
        """Initialize a new active progress session."""
        with self._lock:
            self.active = True
            self.title = str(title)
            self.stage_total = max(1, int(stage_total))
            if stage_index is not None:
                self.stage_index = max(0, int(stage_index))
            else:
                self.stage_index = 1 if stage_label else 0
            self.stage_label = str(stage_label)
            self.fraction = 0.0
            self.detail = str(detail)
            self.started_at = time.monotonic()
            self.cancel_requested = False
            self.target_obj_name = str(target_obj_name)

    def update(
        self,
        fraction: float | None = None,
        stage_label: str | None = None,
        stage_index: int | None = None,
        stage_total: int | None = None,
        detail: str | None = None,
        title: str | None = None,
    ) -> None:
        """Update progress fields atomically."""
        with self._lock:
            if title is not None:
                self.title = str(title)
            if stage_total is not None:
                self.stage_total = max(1, int(stage_total))
            if stage_index is not None:
                self.stage_index = max(0, int(stage_index))
            if stage_label is not None:
                self.stage_label = str(stage_label)
            if detail is not None:
                self.detail = str(detail)
            if fraction is not None:
                try:
                    val = float(fraction)
                except (TypeError, ValueError):
                    val = self.fraction
                if math.isfinite(val):
                    self.fraction = max(0.0, min(1.0, val))

    def follow_mouse(self, event: bpy.types.Event) -> None:
        """Remember where the cursor is, in window pixels, so the percentage can follow it."""
        with self._lock:
            self.mouse = (int(event.mouse_x), int(event.mouse_y))

    def request_cancel(self) -> None:
        """Signal cooperative cancellation and terminate any running QEM subprocesses."""
        with self._lock:
            self.cancel_requested = True
            if self.active and not self.detail:
                self.detail = "Cancelling safely..."
        cancel_all_active_jobs()

    def finish(self) -> None:
        """Reset state once an operation completes or is cancelled."""
        with self._lock:
            self.active = False
            self.title = ""
            self.stage_label = ""
            self.stage_index = 0
            self.stage_total = 0
            self.fraction = 0.0
            self.detail = ""
            self.started_at = 0.0
            self.cancel_requested = False
            self.target_obj_name = ""
            self.mouse = None

    def elapsed_sec(self) -> float:
        """Return elapsed wall-clock seconds since ``start()``, or 0.0 when inactive."""
        with self._lock:
            if not self.active or self.started_at <= 0.0:
                return 0.0
            return max(0.0, time.monotonic() - self.started_at)

    def snapshot(self) -> ProgressSnapshot:
        """Return an immutable snapshot of the current state."""
        with self._lock:
            elapsed = 0.0
            if self.active and self.started_at > 0.0:
                elapsed = max(0.0, time.monotonic() - self.started_at)
            return ProgressSnapshot(
                active=self.active,
                title=self.title,
                stage_label=self.stage_label,
                stage_index=self.stage_index,
                stage_total=self.stage_total,
                fraction=self.fraction,
                detail=self.detail,
                started_at=self.started_at,
                elapsed_sec=elapsed,
                cancel_requested=self.cancel_requested,
                target_obj_name=self.target_obj_name,
                mouse=self.mouse,
            )


@runtime_checkable
class SubprocessWorkerProtocol(Protocol):
    """Protocol for cancellable, cleanable background subprocess worker jobs."""

    def poll(self) -> str: ...
    def cancel(self) -> None: ...
    def cleanup(self) -> None: ...


_PROGRESS_STATE = ProgressState()
_ACTIVE_JOBS_LOCK = threading.RLock()
_ACTIVE_JOBS: set[SubprocessWorkerProtocol] = set()

_HUD_LOCK = threading.RLock()
_hud_handler: Any = None
_hud_shader: Any = None
_badge_handlers: list[tuple[Any, str]] = []


def get_progress_state() -> ProgressState:
    """Return the global thread-safe ``ProgressState`` registry."""
    return _PROGRESS_STATE


def register_active_job(job: SubprocessWorkerProtocol) -> None:
    """Track an active subprocess worker so cancel/load_pre guards clean it up."""
    with _ACTIVE_JOBS_LOCK:
        _ACTIVE_JOBS.add(job)


def unregister_active_job(job: SubprocessWorkerProtocol) -> None:
    """Remove a finished or cleaned-up subprocess worker from tracking."""
    with _ACTIVE_JOBS_LOCK:
        _ACTIVE_JOBS.discard(job)


# Backward-compatible private aliases.
_register_active_job = register_active_job
_unregister_active_job = unregister_active_job


def cancel_all_active_jobs() -> int:
    """Terminate and clean up all currently tracked subprocess worker jobs."""
    with _ACTIVE_JOBS_LOCK:
        jobs = list(_ACTIVE_JOBS)
    for job in jobs:
        try:
            job.cancel()
        except Exception:
            pass
        try:
            job.cleanup()
        except Exception:
            pass
        unregister_active_job(job)
    return len(jobs)


def _is_blender_binary(path: Path) -> bool:
    name = path.name.lower()
    if name == "blender" or name.startswith("blender.") or name == "blender-launcher.exe":
        return True
    try:
        if sys.executable:
            exe_path = Path(sys.executable).resolve()
            if "blender" in exe_path.name.lower() and path.resolve() == exe_path:
                return True
    except OSError:
        pass
    return False


def find_bundled_python() -> str | None:
    """Locate Blender's bundled standalone Python interpreter (never ``blender.exe``)."""
    prefix = Path(sys.prefix)
    candidates: list[Path] = []
    if os.name == "nt":
        candidates.extend(
            [
                prefix / "bin" / "python.exe",
                prefix / "python.exe",
            ]
        )
    else:
        candidates.extend(
            [
                prefix / "bin" / "python3",
                prefix / "bin" / "python",
                prefix / "bin" / f"python{sys.version_info.major}.{sys.version_info.minor}",
            ]
        )

    if sys.executable:
        candidates.append(Path(sys.executable))

    for candidate in candidates:
        try:
            if candidate.is_file() and not _is_blender_binary(candidate):
                return str(candidate)
        except OSError:
            continue
    return None


def _dir_contains_package_no_import(base_dir: Path, package_name: str) -> bool:
    """Return True if ``base_dir`` directly contains ``package_name`` without importing it."""
    try:
        if not base_dir.is_dir():
            return False
    except OSError:
        return False

    pkg_dir = base_dir / package_name
    try:
        if pkg_dir.is_dir():
            if (pkg_dir / "__init__.py").is_file() or (pkg_dir / "__init__.pyc").is_file():
                return True
            for ext in ("*.pyd", "*.so", "*.dylib"):
                if any(pkg_dir.glob(ext)):
                    return True
    except OSError:
        pass

    for candidate in (f"{package_name}.py", f"{package_name}.pyd", f"{package_name}.so"):
        try:
            if (base_dir / candidate).is_file():
                return True
        except OSError:
            pass

    for pattern in (f"{package_name}.*.pyd", f"{package_name}.*.so"):
        try:
            if any(base_dir.glob(pattern)):
                return True
        except OSError:
            pass

    return False


def _root_from_spec_origin(origin: str, package_name: str) -> str | None:
    if not origin or origin in {"built-in", "frozen"}:
        return None
    try:
        origin_path = Path(origin).resolve()
    except OSError:
        return None
    if origin_path.name.startswith("__init__."):
        return str(origin_path.parent.parent)
    if origin_path.parent.name == package_name:
        return str(origin_path.parent.parent)
    return str(origin_path.parent)


def find_package_root_no_import(package_name: str) -> str | None:
    """Locate a package's parent site-packages root without importing or executing it.

    Critical on Windows for native ``.pyd`` extensions (e.g. ``quadloom_native``) so the
    parent Blender process never loads and DLL-locks the binary.
    """
    if not package_name or not isinstance(package_name, str):
        return None
    top_name = package_name.strip()
    if not top_name:
        return None

    # Only call importlib.util.find_spec for top-level names; dotted names can import parents.
    if "." not in top_name:
        try:
            spec = importlib.util.find_spec(top_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is not None:
            locs = getattr(spec, "submodule_search_locations", None)
            if locs:
                for loc in locs:
                    if not loc:
                        continue
                    try:
                        return str(Path(loc).resolve().parent)
                    except OSError:
                        continue
            root = _root_from_spec_origin(getattr(spec, "origin", "") or "", top_name)
            if root is not None:
                return root

    candidate_dirs: list[Path] = []
    seen: set[str] = set()

    def _add_dir(path_obj: Path) -> None:
        try:
            key = str(path_obj.resolve()).lower() if os.name == "nt" else str(path_obj.resolve())
        except OSError:
            key = str(path_obj)
        if key not in seen:
            seen.add(key)
            candidate_dirs.append(path_obj)

    if _DEV_SITE_DIR is not None:
        _add_dir(Path(_DEV_SITE_DIR))

    for entry in sys.path:
        if entry:
            _add_dir(Path(entry))

    # Also inspect sibling .dev_site_py* directories (preferring current major.minor first).
    py_tag = f".dev_site_py{sys.version_info.major}{sys.version_info.minor}"
    dev_roots: list[Path] = []
    if _DEV_SITE_DIR is not None:
        dev_roots.append(Path(_DEV_SITE_DIR).parent)
    try:
        dev_roots.append(Path(__file__).resolve().parents[2])
    except IndexError:
        pass

    matching_dev: list[Path] = []
    other_dev: list[Path] = []
    for dev_root in dev_roots:
        try:
            if not dev_root.is_dir():
                continue
            for child in sorted(dev_root.glob(".dev_site_py*")):
                if not child.is_dir():
                    continue
                if child.name.lower().startswith(py_tag):
                    matching_dev.append(child)
                else:
                    other_dev.append(child)
        except OSError:
            continue

    for dev_dir in matching_dev:
        _add_dir(dev_dir)
    for dev_dir in other_dev:
        _add_dir(dev_dir)

    target_name = top_name.split(".")[0]
    for base_dir in candidate_dirs:
        if _dir_contains_package_no_import(base_dir, target_name):
            try:
                return str(base_dir.resolve())
            except OSError:
                return str(base_dir)
    return None


def _build_worker_env() -> dict[str, str]:
    """Assemble ``PYTHONPATH`` so isolated worker finds ``fast_simplification``."""
    env = os.environ.copy()
    extra_paths: list[str] = []

    fast_simp = import_optional("fast_simplification")
    if fast_simp is not None and getattr(fast_simp, "__file__", None):
        parent_site = str(Path(fast_simp.__file__).resolve().parent.parent)
        extra_paths.append(parent_site)

    if _DEV_SITE_DIR.is_dir():
        extra_paths.append(str(_DEV_SITE_DIR))

    for entry in sys.path:
        if not entry:
            continue
        low = entry.lower()
        if "wheels" in low or "site-packages" in low or ".dev_site_py" in low:
            extra_paths.append(entry)

    existing = env.get("PYTHONPATH", "")
    if existing:
        extra_paths.extend(existing.split(os.pathsep))

    deduped: list[str] = []
    seen: set[str] = set()
    for p in extra_paths:
        if p and p not in seen:
            seen.add(p)
            deduped.append(p)
    if deduped:
        env["PYTHONPATH"] = os.pathsep.join(deduped)
    return env


def run_qem_sync_fallback(
    scaled_points: np.ndarray,
    tris: np.ndarray,
    target_tris: int,
    agg: float = 4.0,
    preserve_border: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``fast_simplification.simplify`` synchronously if standalone Python is unavailable."""
    fast_simp = import_optional("fast_simplification")
    if fast_simp is None:
        raise RuntimeError("fast_simplification is not available for QEM fallback")

    pts = np.asarray(scaled_points, dtype=np.float64)
    tri_arr = np.asarray(tris, dtype=np.int32)
    out_pts, out_tris = fast_simp.simplify(
        pts,
        tri_arr,
        target_count=int(target_tris),
        agg=float(agg),
        preserve_border=bool(preserve_border),
    )
    return (
        np.asarray(out_pts, dtype=np.float64),
        np.asarray(out_tris, dtype=np.int32),
    )


class SubprocessQEMJob:
    """Non-blocking isolated subprocess wrapper for ``fast_simplification.simplify``."""

    def __init__(
        self,
        scaled_points: np.ndarray,
        tris: np.ndarray,
        target_tris: int,
        agg: float = 4.0,
        preserve_border: bool = True,
        python_executable: str | None = None,
        timeout_sec: float | None = 120.0,
    ) -> None:
        self.target_tris = int(target_tris)
        self.agg = float(agg)
        self.preserve_border = bool(preserve_border)
        if timeout_sec is not None:
            t_val = float(timeout_sec)
            if math.isfinite(t_val) and t_val >= 0.0:
                self.timeout_sec: float | None = t_val
                self._deadline: float | None = time.monotonic() + t_val
            else:
                self.timeout_sec = None
                self._deadline = None
        else:
            self.timeout_sec = None
            self._deadline = None
        self.error_message: str = ""
        self._cancelled = False
        self._cleaned = False
        self._fallback_result: tuple[np.ndarray, np.ndarray] | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self._stderr_handle: Any = None
        self._stderr_path: Path | None = None
        self._temp_dir: Path | None = None
        self.in_npz: Path | None = None
        self.out_npz: Path | None = None

        pts = np.asarray(scaled_points, dtype=np.float64)
        tri_arr = np.asarray(tris, dtype=np.int32)

        py_exe = python_executable if python_executable is not None else find_bundled_python()
        if py_exe is None:
            try:
                self._fallback_result = run_qem_sync_fallback(
                    pts,
                    tri_arr,
                    target_tris=self.target_tris,
                    agg=self.agg,
                    preserve_border=self.preserve_border,
                )
            except Exception as exc:
                self.error_message = str(exc)
            return

        tmp_dir = Path(tempfile.mkdtemp(prefix="polygone_qem_"))
        self._temp_dir = tmp_dir
        self.in_npz = tmp_dir / "input.npz"
        self.out_npz = tmp_dir / "output.npz"
        self._stderr_path = tmp_dir / "stderr.log"

        try:
            with open(self.in_npz, "wb") as fh:
                np.savez(fh, scaled_points=pts, tris=tri_arr)

            self._stderr_handle = open(self._stderr_path, "wb")
            creationflags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
            )
            cmd = [
                py_exe,
                "-c",
                _WORKER_SCRIPT,
                str(self.in_npz),
                str(self.out_npz),
                str(self.target_tris),
                str(self.agg),
                str(int(self.preserve_border)),
            ]
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_handle,
                env=_build_worker_env(),
                creationflags=creationflags,
            )
            _register_active_job(self)
        except Exception as exc:
            self.error_message = str(exc)
            self._close_stderr()
            self.cleanup()

    @property
    def error(self) -> str:
        """Error message alias kept in sync with ``error_message``."""
        return self.error_message

    @error.setter
    def error(self, value: str) -> None:
        self.error_message = str(value)

    @property
    def deadline(self) -> float | None:
        """Wall-clock monotonic deadline after which ``poll()`` terminates the worker."""
        return self._deadline

    def _close_stderr(self) -> None:
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
            self._stderr_handle = None

    def _read_stderr_text(self) -> str:
        self._close_stderr()
        if self._stderr_path is not None and self._stderr_path.is_file():
            try:
                return self._stderr_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                return ""
        return ""

    def poll(self) -> str:
        """Return ``'running'``, ``'done'``, or ``'error'``."""
        if self._cancelled or self.error_message:
            return "error"
        if self._fallback_result is not None:
            return "done"
        if self.proc is None:
            return "error"

        rc = self.proc.poll()
        if rc is None:
            if self._deadline is not None and time.monotonic() >= self._deadline:
                t_label = f"{self.timeout_sec:.1f}" if self.timeout_sec is not None else "0.0"
                self.error = f"Timed out after {t_label}s"
                self.cancel()
                return "error"
            return "running"

        self._close_stderr()
        unregister_active_job(self)
        if rc == 0 and self.out_npz is not None and self.out_npz.is_file():
            return "done"

        stderr_txt = self._read_stderr_text()
        self.error_message = stderr_txt or f"QEM worker exited with code {rc}"
        return "error"

    def wait(self, timeout: float | None = None) -> str:
        """Wait for completion up to ``timeout`` seconds and return status string."""
        if self.proc is not None and self.proc.poll() is None and not self._cancelled:
            eff_timeout = timeout
            if self._deadline is not None:
                remaining = max(0.0, self._deadline - time.monotonic())
                eff_timeout = remaining if eff_timeout is None else min(eff_timeout, remaining)
            try:
                self.proc.wait(timeout=eff_timeout)
            except subprocess.TimeoutExpired:
                if self._deadline is not None and time.monotonic() >= self._deadline:
                    return self.poll()
                return "running"
        return self.poll()

    def read_result(self) -> tuple[np.ndarray, np.ndarray]:
        """Load simplified ``(out_points, out_tris)`` and clean up temporary artifacts."""
        if self._fallback_result is not None:
            res = self._fallback_result
            self._fallback_result = None
            return res

        status = self.poll()
        if status == "running":
            raise RuntimeError("SubprocessQEMJob is still running")
        if status != "done" or self.out_npz is None:
            msg = self.error_message or "SubprocessQEMJob failed"
            self.cleanup()
            raise RuntimeError(msg)

        try:
            with np.load(self.out_npz) as npz:
                out_points = np.array(npz["out_points"], dtype=np.float64)
                out_tris = np.array(npz["out_tris"], dtype=np.int32)
            return out_points, out_tris
        finally:
            self.cleanup()

    def cancel(self) -> None:
        """Terminate the worker subprocess (if running) and delete temporary files."""
        self._cancelled = True
        if not self.error_message:
            self.error_message = "Cancelled"
        _unregister_active_job(self)
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=1.0)
            except Exception:
                pass
        self._close_stderr()
        self.cleanup()

    def cleanup(self) -> None:
        """Remove temporary working directory safely."""
        if self._cleaned:
            return
        self._cleaned = True
        _unregister_active_job(self)
        self._close_stderr()
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)

    def __del__(self) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.cancel()
            else:
                self.cleanup()
        except Exception:
            pass


def trigger_ui_redraw(context: bpy.types.Context | None = None) -> None:
    """Tag all 3D Viewport WINDOW and UI regions for redraw."""
    if bpy.app.background:
        return
    wm = getattr(context, "window_manager", None) if context is not None else None
    if wm is None:
        wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        screen = getattr(window, "screen", None)
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
                for region in area.regions:
                    if region.type in {"WINDOW", "UI"}:
                        region.tag_redraw()


def begin_wm_progress(
    context: bpy.types.Context | None = None,
    min_val: int = 0,
    max_val: int = 100,
) -> None:
    """Start Blender's status-bar progress indicator safely."""
    wm = getattr(context, "window_manager", None) if context is not None else None
    if wm is None:
        wm = getattr(bpy.context, "window_manager", None)
    if wm is not None:
        try:
            wm.progress_begin(int(min_val), int(max_val))
        except Exception:
            pass


def update_wm_progress(fraction: float, context: bpy.types.Context | None = None) -> None:
    """Update Blender's status-bar progress indicator in ``[0, 100]``."""
    wm = getattr(context, "window_manager", None) if context is not None else None
    if wm is None:
        wm = getattr(bpy.context, "window_manager", None)
    if wm is not None:
        try:
            val = float(fraction)
            pct = int(round(max(0.0, min(1.0, val if math.isfinite(val) else 0.0)) * 100.0))
            wm.progress_update(pct)
        except Exception:
            pass


def end_wm_progress(context: bpy.types.Context | None = None) -> None:
    """End Blender's status-bar progress indicator safely."""
    wm = getattr(context, "window_manager", None) if context is not None else None
    if wm is None:
        wm = getattr(bpy.context, "window_manager", None)
    if wm is not None:
        try:
            wm.progress_end()
        except Exception:
            pass


def _rect_tris(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], ...]:
    return (
        (x0, y0),
        (x1, y0),
        (x1, y1),
        (x0, y0),
        (x1, y1),
        (x0, y1),
    )


def _rect_border_lines(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], ...]:
    return (
        (x0, y0),
        (x1, y0),
        (x1, y0),
        (x1, y1),
        (x1, y1),
        (x0, y1),
        (x0, y1),
        (x0, y0),
    )


def _fit_text(fontid: int, text: str, max_width: float) -> str:
    import blf

    if max_width <= 20.0 or not text:
        return ""
    w, _ = blf.dimensions(fontid, text)
    if w <= max_width:
        return text
    ellipsis = "..."
    ew, _ = blf.dimensions(fontid, ellipsis)
    if ew >= max_width:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        mw, _ = blf.dimensions(fontid, text[:mid] + ellipsis)
        if mw <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ellipsis


def _draw_cursor_badge() -> None:
    """Draw a turning ring and the percentage beside the cursor, in whichever region it is over."""
    snap = _PROGRESS_STATE.snapshot()
    region = getattr(bpy.context, "region", None)
    if bpy.app.background or not snap.active or snap.mouse is None or region is None:
        return
    x, y = snap.mouse[0] - region.x, snap.mouse[1] - region.y
    if not (0 <= x < region.width and 0 <= y < region.height):
        return

    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader

    global _hud_shader
    if _hud_shader is None:
        _hud_shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    scale = max(0.5, min(3.0, float(bpy.context.preferences.system.ui_scale)))
    text = f"{int(round(snap.fraction * 100.0))}%"
    blf.size(0, max(12, int(15 * scale)))
    text_w, _ = blf.dimensions(0, text)
    height, ring = 28.0 * scale, 8.0 * scale
    width = 2.0 * ring + text_w + 26.0 * scale
    # Beside the cursor, flipped to the other side when it would leave the region.
    x0 = x + 18.0 * scale
    if x0 + width > region.width:
        x0 = max(2.0, x - 12.0 * scale - width)
    y0 = min(max(2.0, y - height - 8.0 * scale), region.height - height - 2.0)

    def fill(points: list[tuple[float, float]], color: tuple[float, float, float, float]) -> None:
        _hud_shader.bind()
        _hud_shader.uniform_float("color", color)
        batch_for_shader(_hud_shader, "TRIS", {"pos": points}).draw(_hud_shader)

    gpu.state.blend_set("ALPHA")
    try:
        fill(list(_rect_tris(x0, y0, x0 + width, y0 + height)), (0.09, 0.10, 0.12, 0.94))
        cx, cy = x0 + 8.0 * scale + ring, y0 + height * 0.5
        dots = 8
        lead = int(time.monotonic() * 10.0) % dots
        size = 1.8 * scale
        for i in range(dots):
            angle = -2.0 * math.pi * i / dots
            px, py = cx + ring * math.cos(angle), cy + ring * math.sin(angle)
            fade = 0.2 + 0.8 * (1.0 - ((lead - i) % dots) / dots)
            fill(list(_rect_tris(px - size, py - size, px + size, py + size)), (0.32, 0.72, 1.0, fade))
        blf.color(0, 1.0, 1.0, 1.0, 1.0)
        blf.position(0, cx + ring + 8.0 * scale, y0 + 8.5 * scale, 0.0)
        blf.draw(0, text)
    finally:
        gpu.state.blend_set("NONE")


def _draw_progress_hud() -> None:
    """SpaceView3D POST_PIXEL draw callback rendering the bottom-center loading card."""
    if bpy.app.background:
        return

    snap = _PROGRESS_STATE.snapshot()
    if not snap.active:
        return

    context = bpy.context
    region = getattr(context, "region", None)
    if region is None:
        return
    rw = int(getattr(region, "width", 0))
    rh = int(getattr(region, "height", 0))
    # The sidebar is drawn on top of this region, so centre the card in what stays visible.
    for other in getattr(getattr(context, "area", None), "regions", ()):
        if other.type == "UI" and region.x < other.x < region.x + rw and other.width > 1:
            rw = other.x - region.x
    if rw < 80 or rh < 80:
        return

    ui_scale = 1.0
    prefs = getattr(context, "preferences", None)
    sys_prefs = getattr(prefs, "system", None) if prefs is not None else None
    if sys_prefs is not None:
        try:
            ui_scale = max(0.5, min(3.0, float(sys_prefs.ui_scale)))
        except (TypeError, ValueError):
            ui_scale = 1.0

    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader

    global _hud_shader
    if _hud_shader is None:
        _hud_shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    card_w = min(480.0 * ui_scale, max(160.0, rw - 32.0))
    card_h = 104.0 * ui_scale
    x0 = (rw - card_w) * 0.5
    y0 = max(14.0, min(28.0 * ui_scale, rh - card_h - 14.0))
    x1 = x0 + card_w
    y1 = y0 + card_h
    pad = 14.0 * ui_scale
    inner_w = max(40.0, card_w - 2.0 * pad)

    fill_frac = max(0.0, min(1.0, snap.fraction))
    accent_color = (
        (0.95, 0.55, 0.15, 0.96) if snap.cancel_requested else (0.24, 0.65, 0.98, 0.96)
    )
    border_color = (
        (0.95, 0.55, 0.15, 0.85) if snap.cancel_requested else (0.32, 0.66, 0.96, 0.82)
    )

    bar_x0 = x0 + pad
    bar_x1 = x1 - pad
    bar_y0 = y0 + 28.0 * ui_scale
    bar_y1 = bar_y0 + 11.0 * ui_scale

    gpu.state.blend_set("ALPHA")
    try:
        # Card background
        bg_batch = batch_for_shader(
            _hud_shader,
            "TRIS",
            {"pos": _rect_tris(x0, y0, x1, y1)},
        )
        _hud_shader.bind()
        _hud_shader.uniform_float("color", (0.09, 0.10, 0.12, 0.88))
        bg_batch.draw(_hud_shader)

        # Card border
        gpu.state.line_width_set(1.5)
        border_batch = batch_for_shader(
            _hud_shader,
            "LINES",
            {"pos": _rect_border_lines(x0, y0, x1, y1)},
        )
        _hud_shader.uniform_float("color", border_color)
        border_batch.draw(_hud_shader)

        # Progress bar track
        track_batch = batch_for_shader(
            _hud_shader,
            "TRIS",
            {"pos": _rect_tris(bar_x0, bar_y0, bar_x1, bar_y1)},
        )
        _hud_shader.uniform_float("color", (0.18, 0.20, 0.25, 0.95))
        track_batch.draw(_hud_shader)

        # Progress bar fill
        if fill_frac > 0.0:
            fill_x1 = bar_x0 + (bar_x1 - bar_x0) * fill_frac
            fill_batch = batch_for_shader(
                _hud_shader,
                "TRIS",
                {"pos": _rect_tris(bar_x0, bar_y0, fill_x1, bar_y1)},
            )
            _hud_shader.uniform_float("color", accent_color)
            fill_batch.draw(_hud_shader)

        # Text rendering (Blender 4.2-5.3 2-arg blf.size)
        fontid = 0
        blf.size(fontid, max(10, int(14 * ui_scale)))
        blf.color(fontid, 0.96, 0.97, 0.99, 1.0)
        title_str = _fit_text(fontid, snap.title or "Poly Gone — Processing...", inner_w)
        blf.position(fontid, x0 + pad, y1 - 24.0 * ui_scale, 0.0)
        blf.draw(fontid, title_str)

        blf.size(fontid, max(10, int(11 * ui_scale)))
        blf.color(fontid, 0.78, 0.84, 0.92, 0.95)
        if snap.stage_total > 1 and snap.stage_index > 0 and snap.stage_label:
            stage_text = f"Step {snap.stage_index} of {snap.stage_total}: {plain_stage(snap.stage_label)}"
        elif snap.stage_label:
            stage_text = plain_stage(snap.stage_label)
        else:
            stage_text = "Working..."
        if snap.detail:
            stage_text = f"{stage_text} - {plain_stage(snap.detail)}"
        stage_text = _fit_text(fontid, stage_text, inner_w)
        blf.position(fontid, x0 + pad, y1 - 45.0 * ui_scale, 0.0)
        blf.draw(fontid, stage_text)

        blf.size(fontid, max(10, int(10 * ui_scale)))
        pct_text = f"{int(round(fill_frac * 100.0)):d}%  |  working for {snap.elapsed_sec:.0f} s"
        blf.color(fontid, 0.90, 0.94, 0.98, 0.95)
        blf.position(fontid, x0 + pad, y0 + 9.0 * ui_scale, 0.0)
        blf.draw(fontid, pct_text)

        hint_text = "Stopping..." if snap.cancel_requested else "Press Esc to stop"
        pct_w, _ = blf.dimensions(fontid, pct_text)
        hint_avail = max(0.0, inner_w - pct_w - 12.0 * ui_scale)
        hint_fit = _fit_text(fontid, hint_text, hint_avail)
        if hint_fit:
            hw, _ = blf.dimensions(fontid, hint_fit)
            blf.color(
                fontid,
                0.96 if snap.cancel_requested else 0.70,
                0.68 if snap.cancel_requested else 0.75,
                0.35 if snap.cancel_requested else 0.82,
                0.92,
            )
            blf.position(fontid, x1 - pad - hw, y0 + 9.0 * ui_scale, 0.0)
            blf.draw(fontid, hint_fit)
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


def enable_progress_hud() -> None:
    """Register the decoupled SpaceView3D POST_PIXEL loading HUD handler."""
    if bpy.app.background:
        return
    global _hud_handler
    with _HUD_LOCK:
        if _hud_handler is not None:
            return
        _hud_handler = bpy.types.SpaceView3D.draw_handler_add(
            _draw_progress_hud,
            (),
            "WINDOW",
            "POST_PIXEL",
        )
        for region_type in ("WINDOW", "UI"):
            handler = bpy.types.SpaceView3D.draw_handler_add(_draw_cursor_badge, (), region_type, "POST_PIXEL")
            _badge_handlers.append((handler, region_type))


def disable_progress_hud() -> None:
    """Unregister the SpaceView3D POST_PIXEL loading HUD handler safely."""
    global _hud_handler, _hud_shader
    with _HUD_LOCK:
        if _hud_handler is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(_hud_handler, "WINDOW")
            except Exception:
                pass
            _hud_handler = None
        while _badge_handlers:
            handler, region_type = _badge_handlers.pop()
            try:
                bpy.types.SpaceView3D.draw_handler_remove(handler, region_type)
            except Exception:
                pass
        _hud_shader = None


def is_progress_hud_enabled() -> bool:
    """Return whether the POST_PIXEL progress HUD draw handler is currently registered."""
    return _hud_handler is not None


def cancel_active_progress(context: bpy.types.Context | None = None) -> None:
    """Cancel active progress state, kill running worker subprocesses, and tear down HUD."""
    _PROGRESS_STATE.request_cancel()
    cancel_all_active_jobs()
    _PROGRESS_STATE.finish()
    disable_progress_hud()
    end_wm_progress(context)


@persistent
def _on_load_pre(_filepath: str = "") -> None:
    """Lifecycle guard cancelling active workers/HUD before loading another .blend file."""
    cancel_active_progress()


def register_progress_handlers() -> None:
    """Register persistent load_pre teardown guard for Poly Gone progress HUD and workers."""
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)


def unregister_progress_handlers() -> None:
    """Unregister load_pre teardown guard and clean up any active progress/subprocesses."""
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    cancel_active_progress()
