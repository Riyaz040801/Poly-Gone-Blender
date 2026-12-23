"""Run long jobs in a second, hidden Blender so the user's Blender never freezes."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import bpy
import numpy as np

from ..core.carry_over import is_rigged, replace_mesh_data
from ..core.occlusion import OcclusionConfig, cull_occluded_object
from ..core.rearrange import RearrangeConfig, rearrange_mesh_object
from ..core.repair import RepairConfig, repair_mesh_object
from ..ui.progress import register_active_job, unregister_active_job
from .runner import (
    ENGINE_OVERRIDE_PROP_KEY,
    OFF_ORIGIN_PROP_KEY,
    OPEN_CUT_PROP_KEY,
    OptimizePipelineConfig,
    _get_owned_backup,
    backup_original_object,
    create_optimize_session,
)

_PACKAGE = __package__.rsplit(".", 1)[0]
_PACKAGE_DIR = Path(__file__).resolve().parents[1]
_WORKER = Path(__file__).with_name("_background_worker.py")
_START_TIMEOUT_SEC = 90.0
# Below this size the simple goals finish faster than a second Blender can start.
_QUICK_TRIS = 20_000
# A stuck solver must not run for ever: a fixed allowance plus time for the model's size.
_TIME_LIMIT_SEC = 600.0
_TIME_LIMIT_SEC_PER_TRI = 0.001
_STANDARD_STAGE_ENDS = (0.25, 0.50, 0.85, 1.0)


def _mesh_fingerprint(mesh: bpy.types.Mesh) -> tuple[int, int, str]:
    """Identify the current geometry, to notice edits made while the job was running."""
    points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", points)
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    digest = hashlib.blake2b(points.tobytes(), digest_size=16)
    digest.update(corners.tobytes())
    return (len(mesh.vertices), len(mesh.polygons), digest.hexdigest())


def _read_when_free(path: Path) -> bytes:
    """Read ``path``, waiting a moment if a virus scanner still holds the new file."""
    for _ in range(20):
        try:
            return path.read_bytes()
        except PermissionError:
            time.sleep(0.1)
    return path.read_bytes()


class BackgroundSession:
    """One job in a hidden Blender, stepped like ``OptimizePipelineSession``.

    ``step()`` never blocks for long: it starts the job, checks on it, or applies its result.
    """

    def __init__(
        self,
        context: bpy.types.Context,
        obj: bpy.types.Object,
        config: OptimizePipelineConfig | RearrangeConfig | RepairConfig | OcclusionConfig,
        keep_backup: bool | None = None,
    ) -> None:
        if obj.mode == "EDIT":
            obj.update_from_editmode()
        self.context = context
        self.config = config
        self._keep_backup = bool(getattr(config, "keep_backup", False) if keep_backup is None else keep_backup)
        self.report: Any = None
        self.error: str | None = None
        self.stage_label = "Getting ready"
        self.stage_total = 1
        self.step_index = 0
        self.uses_fallback = False
        self._obj_name = obj.name
        self._tris = sum(max(1, n - 2) for n in self._loop_totals(obj.data))
        self._time_limit = _TIME_LIMIT_SEC + self._tris * _TIME_LIMIT_SEC_PER_TRI
        self._fingerprint = _mesh_fingerprint(obj.data)
        self._folder: Path | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: Any = None
        self._started_at = 0.0
        self._heard = False
        self._stage_start = 0.0
        self._stage_from = 0.0
        self._stage_to = 0.05
        self._stage_key: tuple[int, str] = (-1, "")
        self._shown = 0.0
        self._local: Any = None

    @staticmethod
    def _loop_totals(mesh: bpy.types.Mesh) -> list[int]:
        totals = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", totals)
        return totals.tolist()

    @property
    def _kind(self) -> str:
        kinds = {RearrangeConfig: "REARRANGE", RepairConfig: "REPAIR", OcclusionConfig: "CULL"}
        return kinds.get(type(self.config), "OPTIMIZE")

    @property
    def fraction(self) -> float:
        """Estimated progress.

        A single stage can run for minutes without reporting, so inside a stage the value moves
        towards the stage's end at a pace based on model size, and never passes it.
        """
        if self._local is not None:
            return float(self._local.fraction)
        if self._stage_start > 0.0:
            pace = max(3.0, self._tris / 20_000.0)
            share = 1.0 - math.exp(-(time.monotonic() - self._stage_start) / pace)
            self._shown = max(self._shown, self._stage_from + (self._stage_to - self._stage_from) * share * 0.97)
        return self._shown

    # -- starting -----------------------------------------------------------------------------

    def _launch(self, obj: bpy.types.Object) -> None:
        self._folder = Path(tempfile.mkdtemp(prefix="polygone_job_"))
        temps: list[bpy.types.Object] = []
        try:
            names = [self._make_stand_in(obj, temps)]
            backup = _get_owned_backup(obj) if self._kind == "REARRANGE" else None
            if backup is not None:
                names.append(self._make_stand_in(backup, temps))
            bpy.data.libraries.write(str(self._folder / "job.blend"), set(temps))
        finally:
            for temp in temps:
                mesh = temp.data
                bpy.data.objects.remove(temp, do_unlink=True)
                bpy.data.meshes.remove(mesh)

        config = self.config
        if self._kind == "OPTIMIZE":
            config = replace(config, keep_backup=False)  # The backup belongs in the user's file.
        (self._folder / "config.pkl").write_bytes(pickle.dumps(config))
        job = {
            "kind": self._kind,
            "package": _PACKAGE,
            "package_dir": str(_PACKAGE_DIR),
            "sys_path": [p for p in sys.path if p],
            "name": self._obj_name,
            "object": names[0],
            "backup": names[1] if len(names) > 1 else "",
        }
        (self._folder / "job.json").write_text(json.dumps(job), encoding="utf-8")

        flags = 0
        if os.name == "nt":
            # Lower priority keeps the visible Blender smooth while this one works.
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        self._log = open(self._folder / "log.txt", "wb")
        self._proc = subprocess.Popen(
            [
                bpy.app.binary_path,
                "--background",
                "--factory-startup",
                "--python",
                str(_WORKER),
                "--",
                str(self._folder),
            ],
            stdin=subprocess.PIPE,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        register_active_job(self)
        self._started_at = self._stage_start = time.monotonic()

    @staticmethod
    def _make_stand_in(obj: bpy.types.Object, temps: list[bpy.types.Object]) -> str:
        """Copy only what the job needs, without materials, rigs, or anything they link to."""
        mesh = obj.data.copy()
        for i in range(len(mesh.materials)):
            mesh.materials[i] = None  # Keep the slot, so face assignments stay valid.
        if mesh.shape_keys is not None:
            mesh.shape_keys.animation_data_clear()
        mesh.animation_data_clear()
        temp = bpy.data.objects.new("_PolyGoneJob", mesh)
        temps.append(temp)
        for key in (OPEN_CUT_PROP_KEY, OFF_ORIGIN_PROP_KEY, ENGINE_OVERRIDE_PROP_KEY):
            if key in obj:
                temp[key] = obj[key]
        if is_rigged(obj):
            temp.modifiers.new("Rig", "ARMATURE")
        return temp.name

    # -- running ------------------------------------------------------------------------------

    def step(self) -> str:
        """Return ``running``, ``finished``, or ``error``."""
        if self.error is not None:
            return "error"
        if self.report is not None:
            return "finished"
        if self._local is not None:
            return self._step_local()
        try:
            obj = bpy.data.objects.get(self._obj_name)
            if obj is None or obj.type != "MESH":
                return self._fail("The model was deleted while Poly Gone was working.")
            if self._proc is None:
                try:
                    self._launch(obj)
                except Exception as exc:
                    return self._use_this_blender(obj, exc)
                return "running"

            self._read_progress()
            if (self._folder / "result.pkl").is_file():
                return self._apply_result(obj)
            if self._proc.poll() is not None:
                if not self._heard:
                    return self._use_this_blender(obj, "the helper did not start")
                return self._fail("The helper stopped unexpectedly. Your model was not changed.")
            if time.monotonic() - self._started_at > self._time_limit:
                return self._fail("This took too long, so it was stopped. Your model was not changed.")
            if not self._heard and time.monotonic() - self._started_at > _START_TIMEOUT_SEC:
                return self._use_this_blender(obj, "the helper took too long to start")
            return "running"
        except Exception as exc:
            return self._fail(f"{type(exc).__name__}: {exc}")

    def _read_progress(self) -> None:
        try:
            state = json.loads((self._folder / "progress.json").read_bytes())
        except (OSError, ValueError):
            return
        self._heard = True
        key = (state["index"], state["label"])
        if key == self._stage_key:
            return
        self._stage_key = key
        self.step_index, self.stage_total, self.stage_label = state["index"], state["total"], state["label"]
        self._stage_start = time.monotonic()
        self._stage_from = max(self._shown, state["fraction"])
        if self._kind != "OPTIMIZE":
            end = state["fraction"] + 0.3
        elif self.stage_total == len(_STANDARD_STAGE_ENDS):
            end = _STANDARD_STAGE_ENDS[min(self.step_index, len(_STANDARD_STAGE_ENDS) - 1)]
        else:
            end = (self.step_index + 1) / self.stage_total
        self._stage_to = max(self._stage_from, min(0.99, end))

    def _apply_result(self, obj: bpy.types.Object) -> str:
        # Written by our own worker into a private temporary folder.
        result = pickle.loads(_read_when_free(self._folder / "result.pkl"))
        if result["error"]:
            return self._fail(result["error"])
        if result["changed"]:
            if obj.mode == "EDIT":
                obj.update_from_editmode()
            if _mesh_fingerprint(obj.data) != self._fingerprint:
                return self._fail("You edited the model while Poly Gone was working, so your version was kept.")
            with bpy.data.libraries.load(str(self._folder / "result.blend"), link=False) as (_src, dst):
                dst.meshes = [result["mesh"]]
            mesh = dst.meshes[0]
            try:
                if self._keep_backup and _get_owned_backup(obj) is None:
                    backup_original_object(self.context, obj)
                replace_mesh_data(obj, mesh)
            finally:
                bpy.data.meshes.remove(mesh)
        self.report = result["report"]
        self._shown = 1.0
        self._stage_start = 0.0
        self.cleanup()
        return "finished"

    def _use_this_blender(self, obj: bpy.types.Object, reason: object) -> str:
        """Fall back to working inside this Blender when a second one cannot run."""
        print(f"Poly Gone: working in this window because {reason}")
        self.cancel()
        self.cleanup()
        self.uses_fallback = True
        if self._kind != "OPTIMIZE":
            if self._keep_backup and _get_owned_backup(obj) is None:
                backup_original_object(self.context, obj)
            if self._kind == "REARRANGE":
                self.report = rearrange_mesh_object(self.context, obj, self.config)
            elif self._kind == "REPAIR":
                self.report = repair_mesh_object(obj, self.config)
            else:
                self.report = cull_occluded_object(obj, self.config)
            return "finished"
        self._local = create_optimize_session(self.context, obj, self.config)
        return "running"

    def _step_local(self) -> str:
        status = self._local.step()
        self.stage_label, self.stage_total = self._local.stage_label, self._local.stage_total
        self.step_index = self._local.step_index
        self.report, self.error = self._local.report, self._local.error
        return status

    def _fail(self, message: str) -> str:
        self.error = message
        self.cancel()
        self.cleanup()
        return "error"

    # -- stopping -----------------------------------------------------------------------------

    def poll(self) -> str:
        """Report process state for the shared job registry."""
        return "running" if self._proc is not None and self._proc.poll() is None else "finished"

    def cancel(self) -> None:
        """Stop the hidden Blender and any solver it started."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=False,
            )
        else:
            proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass

    def abort(self) -> None:
        """Cancel the job, leaving the user's model as it was."""
        if self._local is not None:
            self._local.abort()
        self.cancel()
        self.cleanup()

    def cleanup(self) -> None:
        """Close handles and delete the private job folder."""
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.cancel()
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.close()
        if self._log is not None:
            self._log.close()
            self._log = None
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)
            self._folder = None
        unregister_active_job(self)


class StepwiseSession:
    """Run a generator a little at a time inside this Blender, keeping the window alive.

    The user cannot click in the scene meanwhile, because the generator holds on to parts of it.
    """

    blocks_input = True
    stage_label = "Working"

    def __init__(self, steps: Generator[None, None, Any], tris: int) -> None:
        self.report: Any = None
        self.error: str | None = None
        self._steps = steps
        self._started_at = time.monotonic()
        self._pace = max(1.0, tris / 150_000.0)

    @property
    def fraction(self) -> float:
        """Estimated progress, based on model size."""
        return 1.0 - math.exp(-(time.monotonic() - self._started_at) / self._pace)

    def step(self) -> str:
        """Work for a moment, then return ``running``, ``finished``, or ``error``."""
        until = time.monotonic() + 0.1
        try:
            while time.monotonic() < until:
                next(self._steps)
        except StopIteration as done:
            self.report = done.value
            return "finished"
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return "error"
        return "running"

    def abort(self) -> None:
        """Stop, leaving the scene as it was."""
        self._steps.close()


def create_responsive_session(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    config: OptimizePipelineConfig,
    source_tris: int,
) -> Any:
    """Pick a hidden Blender for slow work, or this one when the job is over in a moment."""
    if source_tris <= _QUICK_TRIS and config.topology_goal in ("ULTRA_LOW", "LEGACY"):
        return create_optimize_session(context, obj, config)
    return BackgroundSession(context, obj, config)


__all__ = ["BackgroundSession", "StepwiseSession", "create_responsive_session"]
