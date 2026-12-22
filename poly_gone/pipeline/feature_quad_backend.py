"""Isolated, DLL-lock-free subprocess backend for ``quadloom_native`` (API 13).

CRITICAL ISOLATION INVARIANT:
This module MUST NEVER import ``quadloom_native`` in Blender's parent process.
Package discovery uses ``find_package_root_no_import("quadloom_native")`` and
execution always runs inside Blender's bundled Python launched with ``-I``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import bpy
import numpy as np

from ..core.attr_transfer import (
    SourceAttributeData,
    apply_quadloom_transfer_map_to_mesh,
    extract_mesh_transfer_source,
)
from ..core.topology_metrics import compute_output_face_cap
from ..ui.progress import (
    find_bundled_python,
    find_package_root_no_import,
    register_active_job,
    unregister_active_job,
)

QUADLOOM_API_VERSION = 13
_FINITE_COORD_LIMIT = 1e30

_QUADLOOM_WORKER_SCRIPT = r"""
import json
import os
import sys
import traceback

import numpy as np

in_npz, out_npz, meta_json, pkg_root, params_json = sys.argv[1:6]
expected_api = int(sys.argv[6])
do_transfer = bool(int(sys.argv[7]))

if pkg_root and pkg_root not in sys.path:
    sys.path.insert(0, pkg_root)

try:
    import quadloom_native as ql
except Exception as exc:
    sys.stderr.write(
        f"Failed to import quadloom_native from {pkg_root!r}: {type(exc).__name__}: {exc}\n"
    )
    sys.exit(2)

info = ql.build_info()
actual_api = info.get("api")
if actual_api != expected_api:
    sys.stderr.write(
        f"quadloom_native API mismatch: expected api=={expected_api}, got api=={actual_api!r} "
        f"(version={info.get('version')!r}). Please restart Blender to reload the bundled extension.\n"
    )
    sys.exit(3)

params = json.loads(params_json)
quad_cfg = params.get("quad")
if not isinstance(quad_cfg, dict):
    sys.stderr.write("Invalid params: missing 'quad' dict.\n")
    sys.exit(4)
target_quads = int(quad_cfg.get("target_quads", 0))
if target_quads <= 0:
    sys.stderr.write(
        f"Refusing to run quadloom_native with non-positive target_quads={target_quads}.\n"
    )
    sys.exit(5)
quad_cfg["enabled"] = True
quad_cfg["target_quads"] = target_quads

with np.load(in_npz) as data:
    positions = np.ascontiguousarray(data["positions"], dtype=np.float32)
    indices = np.ascontiguousarray(data["indices"], dtype=np.uint32)
    sharp_edges = (
        np.ascontiguousarray(data["sharp_edges"], dtype=np.uint32)
        if "sharp_edges" in data.files and data["sharp_edges"].size > 0
        else None
    )
    seam_edges = (
        np.ascontiguousarray(data["seam_edges"], dtype=np.uint32)
        if "seam_edges" in data.files and data["seam_edges"].size > 0
        else None
    )
    material = (
        np.ascontiguousarray(data["material"], dtype=np.int32)
        if "material" in data.files and data["material"].size > 0
        else None
    )

ctrl = ql.Control()
kwargs = {"params": params}
if sharp_edges is not None:
    kwargs["sharp_edges"] = sharp_edges
if seam_edges is not None:
    kwargs["seam_edges"] = seam_edges
if material is not None:
    kwargs["material"] = material

try:
    res = ql.run(positions, indices, ctrl, **kwargs)
except Exception as exc:
    sys.stderr.write(
        f"quadloom_native.run failed: {type(exc).__name__}: {exc}\n"
        f"{traceback.format_exc()}"
    )
    sys.exit(6)

quads = res.get("quads")
if not isinstance(quads, dict):
    quad_err = res.get("quad_error") or "quadloom_native.run returned no quads dict"
    sys.stderr.write(f"quadloom_native produced no quad mesh: {quad_err}\n")
    sys.exit(7)

out_positions = np.frombuffer(quads["positions"], dtype=np.float32).reshape((-1, 3)).copy()
out_face_offsets = np.frombuffer(quads["face_offsets"], dtype=np.uint32).copy()
out_face_indices = np.frombuffer(quads["face_indices"], dtype=np.uint32).copy()

if out_face_offsets.size < 2 or out_positions.shape[0] == 0:
    sys.stderr.write("quadloom_native returned empty quad geometry.\n")
    sys.exit(8)

save_arrays = {
    "positions": out_positions,
    "face_offsets": out_face_offsets,
    "face_indices": out_face_indices,
}

warnings_out = [
    (
        f"{w.get('stage')}: {w.get('message')}"
        if (isinstance(w, dict) and w.get("stage") and w.get("message"))
        else str(w.get("message", w) if isinstance(w, dict) else w)
    )
    for w in (res.get("warnings") or ())
]
quad_err = res.get("quad_error")
if quad_err:
    warnings_out.append(str(quad_err))

if do_transfer:
    try:
        t_kwargs = {}
        if material is not None:
            t_kwargs["face_keys"] = np.ascontiguousarray(material, dtype=np.uint32)
        tmap = ql.transfer_map(
            positions,
            indices,
            out_positions,
            out_face_offsets,
            out_face_indices,
            ctrl,
            **t_kwargs,
        )
        if "corner_triangles" in tmap and tmap["corner_triangles"] is not None:
            save_arrays["corner_triangles"] = np.frombuffer(
                tmap["corner_triangles"], dtype=np.uint32
            ).copy()
        if "corner_weights" in tmap and tmap["corner_weights"] is not None:
            save_arrays["corner_weights"] = np.frombuffer(
                tmap["corner_weights"], dtype=np.float32
            ).reshape((-1, 3)).copy()
        if "face_triangles" in tmap and tmap["face_triangles"] is not None:
            save_arrays["face_triangles"] = np.frombuffer(
                tmap["face_triangles"], dtype=np.uint32
            ).copy()
        if "vertex_triangles" in tmap and tmap["vertex_triangles"] is not None:
            save_arrays["vertex_triangles"] = np.frombuffer(
                tmap["vertex_triangles"], dtype=np.uint32
            ).copy()
        if "vertex_weights" in tmap and tmap["vertex_weights"] is not None:
            save_arrays["vertex_weights"] = np.frombuffer(
                tmap["vertex_weights"], dtype=np.float32
            ).reshape((-1, 3)).copy()
    except Exception as exc:
        warnings_out.append(
            f"quadloom_native.transfer_map failed: {type(exc).__name__}: {exc}"
        )

tmp_out = out_npz + ".tmp"
with open(tmp_out, "wb") as fh:
    np.savez(fh, **save_arrays)
os.replace(tmp_out, out_npz)

meta_payload = {
    "api": actual_api,
    "version": str(info.get("version", "")),
    "face_count": int(max(0, out_face_offsets.size - 1)),
    "warnings": warnings_out,
}
tmp_meta = meta_json + ".tmp"
with open(tmp_meta, "w", encoding="utf-8") as fh:
    json.dump(meta_payload, fh)
os.replace(tmp_meta, meta_json)
""".strip()


@dataclass(frozen=True, slots=True)
class QuadLoomConfig:
    """Configuration for an isolated ``quadloom_native`` subprocess run."""

    target_quads: int
    crease_angle_deg: float = 35.0
    detect_sharp: bool = True
    use_seams: bool = True
    timeout_sec: float = 90.0
    max_input_tris: int = 120_000
    transfer_attributes: bool = True


@dataclass(frozen=True, slots=True)
class QuadLoomResult:
    """Result payload returned by ``SubprocessQuadLoomJob.read_result()``."""

    success: bool
    backend_used: str
    positions: np.ndarray | None
    face_offsets: np.ndarray | None
    face_indices: np.ndarray | None
    transfer_map: dict[str, np.ndarray] | None
    warnings: tuple[str, ...]
    error: str
    face_count: int


def is_quadloom_available() -> bool:
    """Return True if ``quadloom_native`` and bundled Python are discoverable without importing."""
    return (
        find_package_root_no_import("quadloom_native") is not None
        and find_bundled_python() is not None
    )


def _sanitize_mesh_arrays(
    positions: np.ndarray,
    indices: np.ndarray,
    *,
    sharp_edges: np.ndarray | None = None,
    seam_edges: np.ndarray | None = None,
    material: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    list[str],
]:
    """Filter NaN/Inf/FLT_MAX vertices, out-of-range indices, and degenerate triangles."""
    warnings: list[str] = []
    pos = np.asarray(positions, dtype=np.float32)
    if pos.size == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint32),
            None,
            None,
            None,
            warnings,
        )
    if pos.ndim != 2 or pos.shape[1] != 3:
        pos = pos.reshape((-1, 3))

    idx_raw = np.asarray(indices)
    if idx_raw.size == 0:
        return (
            np.ascontiguousarray(pos, dtype=np.float32),
            np.empty((0, 3), dtype=np.uint32),
            None,
            None,
            None,
            warnings,
        )
    if idx_raw.ndim != 2 or idx_raw.shape[1] != 3:
        idx_raw = idx_raw.reshape((-1, 3))

    n_verts = pos.shape[0]
    n_tris = idx_raw.shape[0]

    finite_v = np.all(np.isfinite(pos), axis=1) & np.all(
        np.abs(pos) < _FINITE_COORD_LIMIT, axis=1
    )
    if not np.all(finite_v):
        dropped_v = int(np.sum(~finite_v))
        warnings.append(f"Filtered {dropped_v} non-finite/FLT_MAX input vertices before QuadLoom.")

    valid_idx_i64 = idx_raw.astype(np.int64, copy=False)
    in_range = np.all((valid_idx_i64 >= 0) & (valid_idx_i64 < n_verts), axis=1)
    safe_i64 = np.where(in_range[:, None], valid_idx_i64, 0)
    verts_finite = in_range & np.all(finite_v[safe_i64], axis=1)
    non_degen = (
        verts_finite
        & (safe_i64[:, 0] != safe_i64[:, 1])
        & (safe_i64[:, 1] != safe_i64[:, 2])
        & (safe_i64[:, 0] != safe_i64[:, 2])
    )
    if not np.all(non_degen):
        dropped_t = int(np.sum(~non_degen))
        warnings.append(f"Filtered {dropped_t} invalid or degenerate triangles before QuadLoom.")

    remap: np.ndarray | None = None
    if not np.all(finite_v):
        valid_v_idx = np.flatnonzero(finite_v)
        if valid_v_idx.size == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.uint32),
                None,
                None,
                None,
                warnings,
            )
        remap = np.full(n_verts, -1, dtype=np.int64)
        remap[valid_v_idx] = np.arange(valid_v_idx.size, dtype=np.int64)
        pos_out = np.ascontiguousarray(pos[valid_v_idx], dtype=np.float32)
        kept_tris = safe_i64[non_degen]
        idx_out = np.ascontiguousarray(remap[kept_tris], dtype=np.uint32)
    else:
        pos_out = np.ascontiguousarray(pos, dtype=np.float32)
        idx_out = np.ascontiguousarray(safe_i64[non_degen], dtype=np.uint32)

    out_n_verts = pos_out.shape[0]

    def _remap_edges(edges: np.ndarray | None) -> np.ndarray | None:
        if edges is None:
            return None
        e_arr = np.asarray(edges)
        if e_arr.size == 0:
            return None
        e_arr = e_arr.reshape((-1, 2)).astype(np.int64, copy=False)
        ok = np.all((e_arr >= 0) & (e_arr < n_verts), axis=1)
        e_ok = e_arr[ok]
        if e_ok.size == 0:
            return None
        if remap is not None:
            e_mapped = remap[e_ok]
            ok2 = np.all((e_mapped >= 0) & (e_mapped < out_n_verts), axis=1)
            e_ok = e_mapped[ok2]
        if e_ok.size == 0:
            return None
        ok3 = e_ok[:, 0] != e_ok[:, 1]
        e_ok = e_ok[ok3]
        if e_ok.size == 0:
            return None
        return np.ascontiguousarray(e_ok, dtype=np.uint32)

    sharp_out = _remap_edges(sharp_edges)
    seam_out = _remap_edges(seam_edges)

    mat_out: np.ndarray | None = None
    if material is not None:
        m_arr = np.asarray(material, dtype=np.int32).reshape((-1,))
        if m_arr.shape[0] == n_tris:
            m_kept = m_arr[non_degen]
            if m_kept.size > 0 and np.unique(m_kept).size > 1:
                mat_out = np.ascontiguousarray(m_kept, dtype=np.int32)
        elif m_arr.size > 0:
            warnings.append(
                f"Material array length ({m_arr.shape[0]}) did not match triangle count ({n_tris}); ignored."
            )

    return (pos_out, idx_out, sharp_out, seam_out, mat_out, warnings)


def _extract_edge_pairs_for_quadloom(
    mesh: bpy.types.Mesh,
    *,
    detect_sharp: bool,
    use_seams: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract marked sharp and UV-seam edge vertex-index pairs from ``mesh``."""
    n_e = len(mesh.edges)
    if n_e == 0 or (not detect_sharp and not use_seams):
        return (None, None)

    e_verts = np.empty(n_e * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", e_verts)
    e_verts = e_verts.reshape((n_e, 2))

    sharp_edges: np.ndarray | None = None
    if detect_sharp:
        sharp_attr = mesh.attributes.get("sharp_edge")
        if (
            sharp_attr is not None
            and sharp_attr.domain == "EDGE"
            and sharp_attr.data_type == "BOOLEAN"
        ):
            flags = np.empty(n_e, dtype=bool)
            sharp_attr.data.foreach_get("value", flags)
            if np.any(flags):
                sharp_edges = np.ascontiguousarray(e_verts[flags], dtype=np.uint32)

    seam_edges: np.ndarray | None = None
    if use_seams:
        flags = np.empty(n_e, dtype=bool)
        mesh.edges.foreach_get("use_seam", flags)
        if np.any(flags):
            seam_edges = np.ascontiguousarray(e_verts[flags], dtype=np.uint32)

    return (sharp_edges, seam_edges)


def _build_quadloom_params(config: QuadLoomConfig, has_materials: bool) -> dict[str, Any]:
    """Build verified ``quadloom_native`` API 13 params dictionary (key ``'quad'``)."""
    angle_deg = float(config.crease_angle_deg)
    if not math.isfinite(angle_deg):
        angle_deg = 35.0
    angle_deg = max(1.0, min(179.0, angle_deg))
    return {
        "features": {
            "angle_deg": angle_deg,
            "use_angle": bool(config.detect_sharp),
            "use_marked_sharp": bool(config.detect_sharp),
            "use_seams": bool(config.use_seams),
            "use_material_boundaries": bool(has_materials),
            "use_open_boundaries": True,
        },
        "quad": {
            "enabled": True,
            "target_quads": int(config.target_quads),
        },
    }


def _mark_sharp_edges_on_mesh_by_angle(
    mesh: bpy.types.Mesh,
    crease_angle_rad: float,
) -> None:
    """Mark interior manifold edges whose dihedral angle meets ``crease_angle_rad`` as sharp."""
    n_v = len(mesh.vertices)
    n_p = len(mesh.polygons)
    n_e = len(mesh.edges)
    n_l = len(mesh.loops)
    if n_v == 0 or n_p == 0 or n_e == 0 or n_l == 0:
        return

    mesh.calc_loop_triangles()
    n_lt = len(mesh.loop_triangles)
    if n_lt == 0:
        return

    coords = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape((n_v, 3))

    lt_verts = np.empty(n_lt * 3, dtype=np.int32)
    lt_poly = np.empty(n_lt, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", lt_verts)
    mesh.loop_triangles.foreach_get("polygon_index", lt_poly)
    lt_verts = lt_verts.reshape((n_lt, 3))

    v0 = coords[lt_verts[:, 0]].astype(np.float64, copy=False)
    v1 = coords[lt_verts[:, 1]].astype(np.float64, copy=False)
    v2 = coords[lt_verts[:, 2]].astype(np.float64, copy=False)
    cross = np.cross(v1 - v0, v2 - v0)
    poly_normals = np.zeros((n_p, 3), dtype=np.float64)
    poly_normals[:, 0] = np.bincount(lt_poly, weights=cross[:, 0], minlength=n_p)
    poly_normals[:, 1] = np.bincount(lt_poly, weights=cross[:, 1], minlength=n_p)
    poly_normals[:, 2] = np.bincount(lt_poly, weights=cross[:, 2], minlength=n_p)
    n_lens = np.linalg.norm(poly_normals, axis=1)
    valid_n = n_lens > 1e-18
    poly_normals[valid_n] /= n_lens[valid_n, None]

    loop_edges = np.empty(n_l, dtype=np.int32)
    mesh.loops.foreach_get("edge_index", loop_edges)
    loop_totals = np.empty(n_p, dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", loop_totals)
    loop_poly = np.repeat(np.arange(n_p, dtype=np.int32), loop_totals)

    edge_deg = np.bincount(loop_edges, minlength=n_e)
    two_mask = edge_deg[loop_edges] == 2
    if not np.any(two_mask):
        return

    e2 = loop_edges[two_mask]
    p2 = loop_poly[two_mask]
    order = np.argsort(e2)
    e2_s = e2[order]
    p2_s = p2[order]
    edges_2 = e2_s[0::2]
    pa = p2_s[0::2]
    pb = p2_s[1::2]

    dots = np.clip(np.einsum("ij,ij->i", poly_normals[pa], poly_normals[pb]), -1.0, 1.0)
    valid_pair = valid_n[pa] & valid_n[pb]
    cos_crease = math.cos(max(0.0, min(math.pi, float(crease_angle_rad))))

    sharp_attr = mesh.attributes.get("sharp_edge")
    if (
        sharp_attr is not None
        and sharp_attr.domain == "EDGE"
        and sharp_attr.data_type == "BOOLEAN"
    ):
        sharp_flags = np.empty(n_e, dtype=bool)
        sharp_attr.data.foreach_get("value", sharp_flags)
    else:
        sharp_flags = np.zeros(n_e, dtype=bool)
        if sharp_attr is None:
            sharp_attr = mesh.attributes.new(name="sharp_edge", type="BOOLEAN", domain="EDGE")

    sharp_flags[edges_2] = valid_pair & (dots <= cos_crease)
    sharp_attr.data.foreach_set("value", sharp_flags)


class SubprocessQuadLoomJob:
    """Non-blocking isolated subprocess wrapper for ``quadloom_native`` (API 13).

    Satisfies ``ui.progress.SubprocessWorkerProtocol`` and NEVER imports
    ``quadloom_native`` in the parent Blender process.
    """

    def __init__(
        self,
        positions: np.ndarray,
        indices: np.ndarray,
        config: QuadLoomConfig,
        *,
        sharp_edges: np.ndarray | None = None,
        seam_edges: np.ndarray | None = None,
        material: np.ndarray | None = None,
        python_executable: str | None = None,
    ) -> None:
        self.config = config
        self.error_message: str = ""
        self._warnings: list[str] = []
        self._cancelled = False
        self._cleaned = False
        self._registered = False
        self.proc: subprocess.Popen[bytes] | None = None
        self._stderr_handle: Any = None
        self._stderr_path: Path | None = None
        self._temp_dir: Path | None = None
        self.in_npz: Path | None = None
        self.out_npz: Path | None = None
        self._meta_json: Path | None = None

        timeout_raw = float(config.timeout_sec)
        if math.isfinite(timeout_raw) and timeout_raw >= 0.0:
            self.timeout_sec: float | None = timeout_raw
            self._deadline: float | None = time.monotonic() + timeout_raw
        else:
            self.timeout_sec = None
            self._deadline = None

        if int(config.target_quads) <= 0:
            self.error_message = (
                f"QuadLoom requires explicit target_quads > 0 (got {config.target_quads})."
            )
            return

        pkg_root = find_package_root_no_import("quadloom_native")
        if pkg_root is None:
            self.error_message = "quadloom_native package not found (no-import lookup)."
            return

        py_exe = python_executable if python_executable is not None else find_bundled_python()
        if py_exe is None:
            self.error_message = "Bundled standalone Python interpreter not found."
            return

        (
            clean_pos,
            clean_idx,
            clean_sharp,
            clean_seam,
            clean_mat,
            san_warnings,
        ) = _sanitize_mesh_arrays(
            positions,
            indices,
            sharp_edges=sharp_edges,
            seam_edges=seam_edges,
            material=material,
        )
        self._warnings.extend(san_warnings)

        if clean_pos.shape[0] == 0 or clean_idx.shape[0] == 0:
            self.error_message = "No valid finite triangles remain after sanitization."
            return

        if clean_idx.shape[0] > int(config.max_input_tris):
            self.error_message = (
                f"Input triangle count ({clean_idx.shape[0]:,}) exceeds QuadLoom limit "
                f"({int(config.max_input_tris):,}); pre-decimate or separate first."
            )
            return

        params = _build_quadloom_params(config, has_materials=(clean_mat is not None))
        tmp_dir = Path(tempfile.mkdtemp(prefix="polygone_ql_"))
        self._temp_dir = tmp_dir
        self.in_npz = tmp_dir / "input.npz"
        self.out_npz = tmp_dir / "out.npz"
        self._meta_json = tmp_dir / "meta.json"
        self._stderr_path = tmp_dir / "stderr.log"

        try:
            save_dict: dict[str, np.ndarray] = {
                "positions": clean_pos,
                "indices": clean_idx,
            }
            if clean_sharp is not None:
                save_dict["sharp_edges"] = clean_sharp
            if clean_seam is not None:
                save_dict["seam_edges"] = clean_seam
            if clean_mat is not None:
                save_dict["material"] = clean_mat

            with open(self.in_npz, "wb") as fh:
                np.savez(fh, **save_dict)

            self._stderr_handle = open(self._stderr_path, "wb")
            creationflags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                if os.name == "nt"
                else 0
            )
            cmd = [
                py_exe,
                "-I",
                "-c",
                _QUADLOOM_WORKER_SCRIPT,
                str(self.in_npz),
                str(self.out_npz),
                str(self._meta_json),
                str(pkg_root),
                json.dumps(params),
                str(QUADLOOM_API_VERSION),
                str(int(bool(config.transfer_attributes))),
            ]
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_handle,
                creationflags=creationflags,
            )
            register_active_job(self)
            self._registered = True
        except Exception as exc:
            self.error_message = f"{type(exc).__name__}: {exc}"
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
        if self.proc is None:
            return "error"

        rc = self.proc.poll()
        if rc is None:
            if self._deadline is not None and time.monotonic() >= self._deadline:
                t_label = f"{self.timeout_sec:.1f}" if self.timeout_sec is not None else "0.0"
                self.error_message = f"QuadLoom timed out after {t_label}s."
                self.cancel()
                return "error"
            return "running"

        self._close_stderr()
        if self._registered:
            unregister_active_job(self)
            self._registered = False

        if rc == 0 and self.out_npz is not None and self.out_npz.is_file():
            return "done"

        stderr_txt = self._read_stderr_text()
        self.error_message = stderr_txt or f"QuadLoom worker exited with code {rc}"
        return "error"

    def wait(self, timeout: float | None = None) -> str:
        """Wait for worker completion up to ``timeout`` (bounded by deadline) and return status."""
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

    def read_result(self) -> QuadLoomResult:
        """Load worker output buffers into a ``QuadLoomResult`` and clean up temp artifacts."""
        status = self.poll()
        if status == "running":
            raise RuntimeError("SubprocessQuadLoomJob is still running")
        if status != "done" or self.out_npz is None:
            err = self.error_message or "SubprocessQuadLoomJob failed"
            warnings = tuple(self._warnings)
            self.cleanup()
            return QuadLoomResult(
                success=False,
                backend_used="QUADLOOM",
                positions=None,
                face_offsets=None,
                face_indices=None,
                transfer_map=None,
                warnings=warnings,
                error=err,
                face_count=0,
            )

        warnings = list(self._warnings)
        try:
            if self._meta_json is not None and self._meta_json.is_file():
                try:
                    meta = json.loads(self._meta_json.read_text(encoding="utf-8"))
                    if isinstance(meta, dict):
                        for item in meta.get("warnings", ()):
                            warnings.append(str(item))
                except (OSError, json.JSONDecodeError):
                    pass

            with np.load(self.out_npz) as npz:
                out_pos = np.array(npz["positions"], dtype=np.float32, copy=True)
                out_off = np.array(npz["face_offsets"], dtype=np.uint32, copy=True)
                out_idx = np.array(npz["face_indices"], dtype=np.uint32, copy=True)

                tmap: dict[str, np.ndarray] = {}
                for key in (
                    "corner_triangles",
                    "corner_weights",
                    "face_triangles",
                    "vertex_triangles",
                    "vertex_weights",
                ):
                    if key in npz.files:
                        tmap[key] = np.array(npz[key], copy=True)

            face_count = int(max(0, out_off.size - 1))
            if out_pos.ndim != 2 or out_pos.shape[1] != 3:
                out_pos = out_pos.reshape((-1, 3))
            if face_count <= 0 or out_pos.shape[0] == 0:
                return QuadLoomResult(
                    success=False,
                    backend_used="QUADLOOM",
                    positions=None,
                    face_offsets=None,
                    face_indices=None,
                    transfer_map=None,
                    warnings=tuple(warnings),
                    error="QuadLoom output contained zero valid faces.",
                    face_count=0,
                )

            return QuadLoomResult(
                success=True,
                backend_used="QUADLOOM",
                positions=out_pos,
                face_offsets=out_off,
                face_indices=out_idx,
                transfer_map=tmap if tmap else None,
                warnings=tuple(warnings),
                error="",
                face_count=face_count,
            )
        except Exception as exc:
            return QuadLoomResult(
                success=False,
                backend_used="QUADLOOM",
                positions=None,
                face_offsets=None,
                face_indices=None,
                transfer_map=None,
                warnings=tuple(warnings),
                error=f"Failed to read QuadLoom output: {type(exc).__name__}: {exc}",
                face_count=0,
            )
        finally:
            self.cleanup()

    def cancel(self) -> None:
        """Terminate the worker subprocess (if running) and clean up temp files."""
        self._cancelled = True
        if not self.error_message:
            self.error_message = "Cancelled"
        if self._registered:
            unregister_active_job(self)
            self._registered = False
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
        if self._registered:
            unregister_active_job(self)
            self._registered = False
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


def apply_quadloom_result_to_mesh(
    src_attr: SourceAttributeData,
    result: QuadLoomResult,
    dst_mesh: bpy.types.Mesh,
    crease_angle_rad: float = math.radians(35.0),
) -> tuple[bool, list[str]]:
    """Build ``dst_mesh`` from ``QuadLoomResult`` and transfer UVs, materials, and creases."""
    warnings: list[str] = list(result.warnings)
    if (
        not result.success
        or result.positions is None
        or result.face_offsets is None
        or result.face_indices is None
    ):
        if result.error:
            warnings.append(result.error)
        return (False, warnings)

    pos = np.asarray(result.positions, dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 3:
        pos = pos.reshape((-1, 3))
    offsets = np.asarray(result.face_offsets, dtype=np.int64).reshape((-1,))
    indices = np.asarray(result.face_indices, dtype=np.int64).reshape((-1,))

    if pos.shape[0] == 0 or offsets.size < 2 or indices.size == 0:
        warnings.append("QuadLoom result has empty geometry buffers.")
        return (False, warnings)

    finite_v = np.all(np.isfinite(pos), axis=1) & np.all(
        np.abs(pos) < _FINITE_COORD_LIMIT, axis=1
    )
    n_verts = pos.shape[0]
    n_idx = indices.shape[0]
    n_faces = offsets.size - 1

    faces_list: list[list[int]] = []
    kept_face_indices: list[int] = []
    kept_corner_indices: list[int] = []

    for fi in range(n_faces):
        start = int(offsets[fi])
        end = int(offsets[fi + 1])
        if start < 0 or end <= start or end > n_idx or (end - start) < 3:
            continue
        f_idx = indices[start:end]
        if np.any((f_idx < 0) | (f_idx >= n_verts)):
            continue
        if not np.all(finite_v[f_idx]):
            continue
        f_list = [int(v) for v in f_idx]
        if len(set(f_list)) != len(f_list):
            continue
        faces_list.append(f_list)
        kept_face_indices.append(fi)
        kept_corner_indices.extend(range(start, end))

    if not faces_list:
        warnings.append("No valid non-degenerate faces remain in QuadLoom output.")
        return (False, warnings)

    filtered_count = n_faces - len(faces_list)
    if filtered_count > 0:
        warnings.append(
            f"Filtered {filtered_count} invalid or degenerate QuadLoom output faces."
        )

    # Compact vertex coordinates so non-finite vertices are never written into Blender.
    used_mask = np.zeros(n_verts, dtype=bool)
    for f_list in faces_list:
        for vi in f_list:
            used_mask[vi] = True
    used_verts = np.flatnonzero(used_mask)
    remap = np.full(n_verts, -1, dtype=np.int64)
    remap[used_verts] = np.arange(used_verts.size, dtype=np.int64)

    verts_list = pos[used_verts].tolist()
    remapped_faces = [[int(remap[vi]) for vi in f_list] for f_list in faces_list]

    dst_mesh.clear_geometry()
    dst_mesh.from_pydata(verts_list, [], remapped_faces)
    dst_mesh.update()

    if len(dst_mesh.polygons) == 0:
        warnings.append("Blender rejected all QuadLoom output faces.")
        return (False, warnings)

    if result.transfer_map is not None:
        tmap_to_apply: dict[str, Any] = dict(result.transfer_map)
        if filtered_count > 0:
            ft = tmap_to_apply.get("face_triangles")
            if ft is not None:
                ft_arr = np.asarray(ft).reshape((-1,))
                k_f = np.asarray(kept_face_indices, dtype=np.int64)
                if k_f.size > 0 and int(k_f.max()) < ft_arr.shape[0]:
                    tmap_to_apply["face_triangles"] = ft_arr[k_f]
            ct = tmap_to_apply.get("corner_triangles")
            cw = tmap_to_apply.get("corner_weights")
            if ct is not None and cw is not None:
                ct_arr = np.asarray(ct).reshape((-1,))
                cw_arr = np.asarray(cw, dtype=np.float32).reshape((-1, 3))
                k_c = np.asarray(kept_corner_indices, dtype=np.int64)
                if (
                    k_c.size > 0
                    and int(k_c.max()) < ct_arr.shape[0]
                    and int(k_c.max()) < cw_arr.shape[0]
                ):
                    tmap_to_apply["corner_triangles"] = ct_arr[k_c]
                    tmap_to_apply["corner_weights"] = cw_arr[k_c]

        warnings.extend(
            apply_quadloom_transfer_map_to_mesh(src_attr, dst_mesh, tmap_to_apply)
        )

    _mark_sharp_edges_on_mesh_by_angle(dst_mesh, crease_angle_rad)
    dst_mesh.update()
    return (True, warnings)


def run_quadloom_on_mesh(
    src_mesh: bpy.types.Mesh,
    dst_mesh: bpy.types.Mesh,
    config: QuadLoomConfig,
) -> tuple[bool, QuadLoomResult | None, list[str]]:
    """Run ``QuadLoom`` synchronously on ``src_mesh`` and apply output onto ``dst_mesh``."""
    warnings: list[str] = []
    if len(src_mesh.polygons) == 0 or len(src_mesh.vertices) == 0:
        return (False, None, ["Source mesh is empty."])

    if int(config.target_quads) <= 0:
        return (
            False,
            None,
            [f"QuadLoom requires explicit target_quads > 0 (got {config.target_quads})."],
        )

    if not is_quadloom_available():
        return (
            False,
            None,
            ["quadloom_native or bundled Python is unavailable."],
        )

    src_attr = extract_mesh_transfer_source(src_mesh)
    input_tris = int(src_attr.tri_indices.shape[0])
    if input_tris == 0:
        return (False, None, ["Source mesh contains zero triangles."])

    sharp_edges, seam_edges = _extract_edge_pairs_for_quadloom(
        src_mesh,
        detect_sharp=config.detect_sharp,
        use_seams=config.use_seams,
    )
    material: np.ndarray | None = None
    if (
        len(src_attr.material_slots) > 1
        and src_attr.tri_poly_idx.size == input_tris
        and src_attr.poly_material_idx.size > 0
    ):
        tri_mats = src_attr.poly_material_idx[src_attr.tri_poly_idx]
        if np.unique(tri_mats).size > 1:
            material = np.ascontiguousarray(tri_mats, dtype=np.int32)

    job = SubprocessQuadLoomJob(
        src_attr.positions,
        src_attr.tri_indices,
        config,
        sharp_edges=sharp_edges,
        seam_edges=seam_edges,
        material=material,
    )
    try:
        status = job.wait()
        if status == "running":
            job.cancel()
            return (False, None, ["QuadLoom job did not finish before timeout."])
        result = job.read_result()
    finally:
        job.cleanup()

    warnings.extend(result.warnings)
    if not result.success:
        if result.error and result.error not in warnings:
            warnings.append(result.error)
        return (False, result, warnings)

    face_cap = compute_output_face_cap(input_tris, config.target_quads)
    if result.face_count > face_cap:
        msg = (
            f"QuadLoom output ({result.face_count:,} faces) exceeded safety face cap "
            f"({face_cap:,}); rejecting result."
        )
        warnings.append(msg)
        return (False, result, warnings)

    ok_apply, apply_warnings = apply_quadloom_result_to_mesh(
        src_attr,
        result,
        dst_mesh,
        crease_angle_rad=math.radians(config.crease_angle_deg),
    )
    for w in apply_warnings:
        if w not in warnings:
            warnings.append(w)
    return (ok_apply, result, warnings)
