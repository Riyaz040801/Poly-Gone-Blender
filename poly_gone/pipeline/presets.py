"""Preset profiles, settings-to-config builder, and JSON preset import/export."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from .runner import OptimizePipelineConfig, _VALID_ENGINE_MODES

_MIN_TARGET_TRIS = 12
_MAX_TARGET_TRIS = 10_000_000
_MIN_CREASE_ANGLE_RAD = math.radians(1.0)
_MAX_CREASE_ANGLE_RAD = math.radians(179.0)
_MIN_AGGRESSIVENESS = 0.0
_MAX_AGGRESSIVENESS = 10.0
_SUPPORTED_SCHEMA_VERSION = 1

_PRESET_SETTINGS_FIELDS: tuple[str, ...] = (
    "engine_mode",
    "strict_budget",
    "cull_internals",
    "heal_non_manifold",
    "force_watertight",
    "dissolve_coplanar",
    "lock_features",
    "aggressiveness",
    "join_quads",
    "lock_circular_holes",
)

_BOOL_SETTINGS_FIELDS: tuple[str, ...] = (
    "strict_budget",
    "dissolve_coplanar",
    "cull_internals",
    "heal_non_manifold",
    "force_watertight",
    "lock_features",
    "symmetry_x",
    "symmetry_y",
    "symmetry_z",
    "keep_backup",
    "join_quads",
    "lock_circular_holes",
)

_EXPORT_SETTINGS_FIELDS: tuple[str, ...] = (
    "preset",
    "engine_mode",
    "target_tris",
    "strict_budget",
    "crease_angle",
    "dissolve_coplanar",
    "cull_internals",
    "heal_non_manifold",
    "force_watertight",
    "lock_features",
    "aggressiveness",
    "symmetry_x",
    "symmetry_y",
    "symmetry_z",
    "keep_backup",
    "join_quads",
    "lock_circular_holes",
)


@dataclass(frozen=True, slots=True)
class PresetProfile:
    """Immutable optimization profile definition for 1-click Poly Gone presets."""

    preset_id: str
    name: str
    description: str
    engine_mode: str
    strict_budget: bool
    cull_internals: bool
    heal_non_manifold: bool
    force_watertight: bool
    dissolve_coplanar: bool
    lock_features: bool
    aggressiveness: float
    join_quads: bool
    lock_circular_holes: bool


PRESETS: dict[str, PresetProfile] = {
    "GAME_ASSET": PresetProfile(
        preset_id="GAME_ASSET",
        name="Game Asset",
        description="Strict triangle budget with internal culling and crease locks",
        engine_mode="HYBRID_AUTO",
        strict_budget=True,
        cull_internals=True,
        heal_non_manifold=True,
        force_watertight=False,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=7.0,
        join_quads=True,
        lock_circular_holes=True,
    ),
    "SUBD_READY": PresetProfile(
        preset_id="SUBD_READY",
        name="Sub-D Ready",
        description="Clean quad-dominant topology with minimal poles",
        engine_mode="ORGANIC",
        strict_budget=False,
        cull_internals=True,
        heal_non_manifold=True,
        force_watertight=False,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=5.0,
        join_quads=True,
        lock_circular_holes=True,
    ),
    "PRINT_WATERTIGHT": PresetProfile(
        preset_id="PRINT_WATERTIGHT",
        name="3D Print Watertight",
        description="Manifold watertight shell with thin/debris cleanup",
        engine_mode="HYBRID_AUTO",
        strict_budget=True,
        cull_internals=True,
        heal_non_manifold=True,
        force_watertight=True,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=6.0,
        join_quads=True,
        lock_circular_holes=True,
    ),
    "AI_CLEANUP": PresetProfile(
        preset_id="AI_CLEANUP",
        name="AI Mesh Cleanup",
        description="Heal fused/non-manifold AI geometry and rebuild clean flow",
        engine_mode="HYBRID_AUTO",
        strict_budget=True,
        cull_internals=True,
        heal_non_manifold=True,
        force_watertight=False,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=7.0,
        join_quads=True,
        lock_circular_holes=True,
    ),
}

PRESET_ENUM_ITEMS: tuple[tuple[str, str, str], ...] = tuple(
    (profile.preset_id, profile.name, profile.description)
    for profile in PRESETS.values()
)


def apply_preset_to_settings(settings: Any, preset_id: str) -> None:
    """Apply preset profile values to ``settings`` without triggering recursive updates."""
    profile = PRESETS.get(preset_id)
    if profile is None:
        raise ValueError(f"Unknown preset {preset_id!r}; expected one of {sorted(PRESETS)}")

    for field_name in _PRESET_SETTINGS_FIELDS:
        if hasattr(settings, field_name):
            setattr(settings, field_name, getattr(profile, field_name))

    # Assign `preset` only when out of sync to avoid re-entering Blender's update callback.
    if hasattr(settings, "preset") and getattr(settings, "preset", None) != preset_id:
        settings.preset = preset_id


def build_pipeline_config_from_settings(
    settings: Any,
    quadwild_executable: str = "",
) -> OptimizePipelineConfig:
    """Build an ``OptimizePipelineConfig`` from scene ``PolyGoneSettings``."""
    preset_id = getattr(settings, "preset", "")
    profile = PRESETS.get(preset_id) if isinstance(preset_id, str) else None

    raw_mode = getattr(
        settings,
        "engine_mode",
        profile.engine_mode if profile is not None else "HYBRID_AUTO",
    )
    engine_mode = str(raw_mode).upper()
    if engine_mode not in _VALID_ENGINE_MODES:
        raise ValueError(
            f"Unsupported engine_mode {raw_mode!r}; expected one of {sorted(_VALID_ENGINE_MODES)}"
        )

    default_join_quads = profile.join_quads if profile is not None else True
    default_lock_holes = profile.lock_circular_holes if profile is not None else True

    return OptimizePipelineConfig(
        target_tris=max(1, int(getattr(settings, "target_tris", 10000))),
        strict_budget=bool(getattr(settings, "strict_budget", True)),
        crease_angle_rad=float(getattr(settings, "crease_angle", math.radians(35.0))),
        coplanar_angle_rad=float(getattr(settings, "coplanar_angle", math.radians(1.5))),
        heal_non_manifold=bool(getattr(settings, "heal_non_manifold", True)),
        force_watertight=bool(getattr(settings, "force_watertight", False)),
        cull_internals=bool(getattr(settings, "cull_internals", True)),
        dissolve_coplanar=bool(getattr(settings, "dissolve_coplanar", True)),
        lock_features=bool(getattr(settings, "lock_features", True)),
        aggressiveness=max(
            _MIN_AGGRESSIVENESS,
            min(_MAX_AGGRESSIVENESS, float(getattr(settings, "aggressiveness", 7.0))),
        ),
        keep_backup=bool(getattr(settings, "keep_backup", True)),
        engine_mode=engine_mode,
        symmetry_x=bool(getattr(settings, "symmetry_x", False)),
        symmetry_y=bool(getattr(settings, "symmetry_y", False)),
        symmetry_z=bool(getattr(settings, "symmetry_z", False)),
        quadwild_executable=str(quadwild_executable or ""),
        join_quads=bool(getattr(settings, "join_quads", default_join_quads)),
        lock_circular_holes=bool(getattr(settings, "lock_circular_holes", default_lock_holes)),
    )


def _require_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric value for {field_name!r}, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Expected finite value for {field_name!r}, got {value!r}")
    return num


def export_settings_json(settings: Any, filepath: str | Path) -> None:
    """Serialize ``settings`` optimization fields to a JSON preset file."""
    path = Path(filepath)
    payload: dict[str, Any] = {"schema_version": _SUPPORTED_SCHEMA_VERSION}
    for field_name in _EXPORT_SETTINGS_FIELDS:
        if not hasattr(settings, field_name):
            continue
        val = getattr(settings, field_name)
        if field_name in _BOOL_SETTINGS_FIELDS:
            payload[field_name] = bool(val)
        elif field_name == "target_tris":
            payload[field_name] = int(val)
        elif field_name in ("crease_angle", "aggressiveness"):
            payload[field_name] = float(val)
        else:
            payload[field_name] = str(val)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def import_settings_json(settings: Any, filepath: str | Path) -> None:
    """Validate, clamp, and load optimization settings from a JSON preset file."""
    path = Path(filepath)
    raw_text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid preset JSON in {str(path)!r}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {str(path)!r}, got {type(data).__name__}")

    if "schema_version" in data:
        ver = data["schema_version"]
        if isinstance(ver, bool) or not isinstance(ver, int) or ver != _SUPPORTED_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported preset schema_version {ver!r}; expected {_SUPPORTED_SCHEMA_VERSION}"
            )

    validated: dict[str, Any] = {}

    if "preset" in data:
        preset_val = data["preset"]
        if not isinstance(preset_val, str) or preset_val not in PRESETS:
            raise ValueError(f"Invalid preset {preset_val!r}; expected one of {sorted(PRESETS)}")
        validated["preset"] = preset_val

    if "engine_mode" in data:
        mode_val = data["engine_mode"]
        if not isinstance(mode_val, str) or mode_val.upper() not in _VALID_ENGINE_MODES:
            raise ValueError(
                f"Invalid engine_mode {mode_val!r}; expected one of {sorted(_VALID_ENGINE_MODES)}"
            )
        validated["engine_mode"] = mode_val.upper()

    if "target_tris" in data:
        num_tris = _require_finite_number(data["target_tris"], "target_tris")
        validated["target_tris"] = max(_MIN_TARGET_TRIS, min(_MAX_TARGET_TRIS, int(round(num_tris))))

    if "crease_angle" in data:
        angle_rad = _require_finite_number(data["crease_angle"], "crease_angle")
        validated["crease_angle"] = max(
            _MIN_CREASE_ANGLE_RAD,
            min(_MAX_CREASE_ANGLE_RAD, angle_rad),
        )
    elif "crease_angle_deg" in data:
        angle_deg = _require_finite_number(data["crease_angle_deg"], "crease_angle_deg")
        validated["crease_angle"] = max(
            _MIN_CREASE_ANGLE_RAD,
            min(_MAX_CREASE_ANGLE_RAD, math.radians(angle_deg)),
        )

    if "aggressiveness" in data:
        agg = _require_finite_number(data["aggressiveness"], "aggressiveness")
        validated["aggressiveness"] = max(_MIN_AGGRESSIVENESS, min(_MAX_AGGRESSIVENESS, agg))

    for field_name in _BOOL_SETTINGS_FIELDS:
        if field_name in data:
            val = data[field_name]
            if not isinstance(val, bool):
                raise ValueError(
                    f"Expected boolean value for {field_name!r}, got {type(val).__name__}"
                )
            validated[field_name] = val

    # Always apply preset defaults first (even if preset already matches) so sparse imports reset cleanly.
    if "preset" in validated:
        apply_preset_to_settings(settings, validated["preset"])

    for field_name, val in validated.items():
        if field_name == "preset":
            continue
        if hasattr(settings, field_name):
            setattr(settings, field_name, val)
