"""Runs one Poly Gone job inside a hidden Blender. Started by ``background.py``, never imported.

Usage: ``blender --background --factory-startup --python _background_worker.py -- <job folder>``
"""

import importlib
import importlib.util
import json
import os
import pickle
import shutil
import sys
import threading
import types
from pathlib import Path

import bpy


def _exit_with_parent(folder: Path) -> None:
    """Stop, and delete the job files, when the Blender that started this one is gone."""
    try:
        while sys.stdin.buffer.read(1):
            pass
    finally:
        for name, module in list(sys.modules.items()):
            if name.endswith(".ui.progress"):
                module.cancel_all_active_jobs()
        shutil.rmtree(folder, ignore_errors=True)
        os._exit(3)


def _import_package(name: str, folder: str) -> None:
    """Import the add-on under the exact name it has in the parent, so pickles match."""
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            module = types.ModuleType(parent)
            module.__path__ = []
            sys.modules[parent] = module
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(folder, "__init__.py"), submodule_search_locations=[folder]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    for _ in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # The parent is reading the old file right now.
            threading.Event().wait(0.02)


def main() -> None:
    folder = Path(sys.argv[sys.argv.index("--") + 1])
    threading.Thread(target=_exit_with_parent, args=(folder,), daemon=True).start()
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    for entry in job["sys_path"]:
        if entry not in sys.path:
            sys.path.append(entry)

    def emit(index: int, total: int, label: str, fraction: float) -> None:
        state = {"index": index, "total": total, "label": label, "fraction": fraction}
        _write_atomic(folder / "progress.json", json.dumps(state).encode())

    result = {"report": None, "changed": False, "error": ""}
    try:
        _import_package(job["package"], job["package_dir"])
        runner = importlib.import_module(job["package"] + ".pipeline.runner")

        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        with bpy.data.libraries.load(str(folder / "job.blend"), link=False) as (_src, dst):
            dst.objects = [name for name in (job["object"], job["backup"]) if name]
        obj = dst.objects[0]
        obj.name = job["name"]
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        if job["backup"]:
            backup = dst.objects[1]
            backup[runner.SOURCE_PROP_KEY] = obj.name
            obj[runner.BACKUP_PROP_KEY] = backup.name

        config = pickle.loads((folder / "config.pkl").read_bytes())
        if job["kind"] == "REARRANGE":
            rearrange = importlib.import_module(job["package"] + ".core.rearrange")
            result["report"] = rearrange.rearrange_mesh_object(
                bpy.context, obj, config, progress_cb=lambda fraction, label: emit(1, 1, label, fraction)
            )
            result["changed"] = result["report"].success
        elif job["kind"] == "REPAIR":
            emit(0, 1, "Cleaning up the model", 0.0)
            repair = importlib.import_module(job["package"] + ".core.repair")
            result["report"] = repair.repair_mesh_object(obj, config)
            result["changed"] = True
        elif job["kind"] == "CULL":
            emit(0, 1, "Looking for hidden parts", 0.0)
            occlusion = importlib.import_module(job["package"] + ".core.occlusion")
            result["report"] = occlusion.cull_occluded_object(obj, config)
            result["changed"] = result["report"].culled_faces > 0
        else:

            class ReportingSession(runner.OptimizePipelineSession):
                """Report each stage as it begins, since one stage can run for minutes."""

                def __setattr__(self, name: str, value: object) -> None:
                    super().__setattr__(name, value)
                    if name == "stage_label" and hasattr(self, "stage_total"):
                        emit(self.step_index, self.stage_total, value, self.fraction)

            session = ReportingSession(bpy.context, obj, config, use_subprocess_qem=False)
            emit(0, session.stage_total, session.stage_label, 0.0)
            while True:
                status = session.step()
                if status == "finished":
                    break
                if status == "error":
                    raise RuntimeError(session.error or "Optimization failed")
                if session.active_quadloom_job is not None:
                    session.active_quadloom_job.wait(timeout=0.05)
            result["report"] = session.report
            result["changed"] = not session.report.kept_original

        if result["changed"]:
            obj.data.name = "PolyGoneResult"
            result["mesh"] = obj.data.name
            bpy.data.libraries.write(str(folder / "result.blend"), {obj.data})
    except Exception as exc:
        import traceback

        traceback.print_exc()
        result = {"report": None, "changed": False, "error": f"{type(exc).__name__}: {exc}"}
    _write_atomic(folder / "result.pkl", pickle.dumps(result))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
