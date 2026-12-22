"""Preset profiles, settings-to-config builder, and JSON preset import/export."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from .runner import (
    OptimizePipelineConfig,
    _VALID_ENGINE_MODES,
    _VALID_QUALITY_LEVELS,
    _VALID_TOPOLOGY_GOALS,
    resolve_quality_target_tris,
)

_MIN_TARGET_TRIS = 12
_MAX_TARGET_TRIS = 10_000_000
_MIN_CREASE_ANGLE_RAD = math.radians(1.0)
_MAX_CREASE_ANGLE_RAD = math.radians(179.0)
_MIN_AGGRESSIVENESS = 0.0
_MAX_AGGRESSIVENESS = 10.0
_MIN_MAX_DEVIATION_PCT = 0.0
_MAX_MAX_DEVIATION_PCT = 100.0
_MIN_TARGET_RATIO = 0.01
_MAX_TARGET_RATIO = 1.0
_MIN_LARGE_MESH_TRIS = 1_000
_MAX_LARGE_MESH_TRIS = 50_000_000
_MIN_CHUNK_TRIS = 1_000
_MAX_CHUNK_TRIS = 10_000_000
_SUPPORTED_SCHEMA_VERSION = 1

_VALID_BUDGET_INPUT_MODES = frozenset({"TRIS", "RATIO"})
_VALID_SEPARATION_SURFACES = frozenset({"AUTO_DETECT", "HARD_SURFACE", "ORGANIC"})
_VALID_SEPARATION_MODES = frozenset(
    {"AUTO", "BY_LOOSE_PARTS", "BY_SURFACE_ZONE", "BY_MATERIAL", "SPATIAL_CHUNKS"}
)
_VALID_BATCH_BUDGET_MODES = frozenset({"PER_OBJECT", "TOTAL_BUDGET"})

_PRESET_SETTINGS_FIELDS: tuple[str, ...] = (
    "engine_mode",
    "strict_budget",
    "cull_internals",
    "cull_interior_faces",
    "heal_non_manifold",
    "force_watertight",
    "dissolve_coplanar",
    "lock_features",
    "aggressiveness",
    "join_quads",
    "lock_circular_holes",
    "max_deviation_pct",
    "coarse_to_fine_enabled",
    "budget_input_mode",
    "target_ratio",
    "large_mesh_threshold_tris",
    "separation_surface_type",
    "separation_mode",
    "max_chunk_tris",
    "batch_budget_mode",
    "topology_goal",
    "quality_level",
)

_BOOL_SETTINGS_FIELDS: tuple[str, ...] = (
    "strict_budget",
    "dissolve_coplanar",
    "cull_internals",
    "cull_interior_faces",
    "heal_non_manifold",
    "force_watertight",
    "lock_features",
    "symmetry_x",
    "symmetry_y",
    "symmetry_z",
    "keep_backup",
    "join_quads",
    "lock_circular_holes",
    "coarse_to_fine_enabled",
)

_INT_SETTINGS_FIELDS: tuple[str, ...] = (
    "target_tris",
    "large_mesh_threshold_tris",
    "max_chunk_tris",
)

_FLOAT_SETTINGS_FIELDS: tuple[str, ...] = (
    "crease_angle",
    "aggressiveness",
    "max_deviation_pct",
    "target_ratio",
)

_EXPORT_SETTINGS_FIELDS: tuple[str, ...] = (
    "preset",
    "engine_mode",
    "budget_input_mode",
    "target_tris",
    "target_ratio",
    "strict_budget",
    "crease_angle",
    "dissolve_coplanar",
    "cull_internals",
    "cull_interior_faces",
    "heal_non_manifold",
    "force_watertight",
    "lock_features",
    "aggressiveness",
    "max_deviation_pct",
    "coarse_to_fine_enabled",
    "large_mesh_threshold_tris",
    "separation_surface_type",
    "separation_mode",
    "max_chunk_tris",
    "batch_budget_mode",
    "symmetry_x",
    "symmetry_y",
    "symmetry_z",
    "keep_backup",
    "join_quads",
    "lock_circular_holes",
    "topology_goal",
    "quality_level",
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
    cull_interior_faces: bool = False
    max_deviation_pct: float = 1.5
    coarse_to_fine_enabled: bool = True
    budget_input_mode: str = "TRIS"
    target_ratio: float = 0.5
    large_mesh_threshold_tris: int = 500_000
    separation_surface_type: str = "AUTO_DETECT"
    separation_mode: str = "AUTO"
    max_chunk_tris: int = 250_000
    batch_budget_mode: str = "TOTAL_BUDGET"
    topology_goal: str = "LEGACY"
    quality_level: str = "MEDIUM"


PresetDefinition = PresetProfile


PRESETS: dict[str, PresetProfile] = {
    "GAME_ASSET": PresetProfile(
        preset_id="GAME_ASSET",
        name="Game Asset",
        description="Structure-preserving triangle reduction with crease and hole locks",
        engine_mode="HYBRID_AUTO",
        strict_budget=False,
        cull_internals=True,
        heal_non_manifold=True,
        force_watertight=False,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=3.0,
        join_quads=True,
        lock_circular_holes=True,
        cull_interior_faces=False,
        max_deviation_pct=1.5,
    ),
    "GAME_LOW": PresetProfile(
        preset_id="GAME_LOW",
        name="Game Low-Poly",
        description="LOD-ready reduction targeting 25% ratio while preserving silhouettes",
        engine_mode="HYBRID_AUTO",
        strict_budget=False,
        cull_internals=True,
        heal_non_manifold=True,
        force_watertight=False,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=3.0,
        join_quads=True,
        lock_circular_holes=True,
        cull_interior_faces=False,
        max_deviation_pct=1.5,
        budget_input_mode="RATIO",
        target_ratio=0.25,
    ),
    "UNITY_UNREAL_EXPORT": PresetProfile(
        preset_id="UNITY_UNREAL_EXPORT",
        name="Unity / Unreal Export",
        description="Real-time engine export preserving UVs, materials, and sharp edges",
        engine_mode="HYBRID_AUTO",
        strict_budget=False,
        cull_internals=True,
        heal_non_manifold=True,
        force_watertight=False,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=3.0,
        join_quads=True,
        lock_circular_holes=True,
        cull_interior_faces=False,
        max_deviation_pct=1.5,
        budget_input_mode="RATIO",
        target_ratio=0.5,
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
        aggressiveness=3.0,
        join_quads=True,
        lock_circular_holes=True,
        cull_interior_faces=False,
        max_deviation_pct=1.5,
    ),
    "CAD_PRECISION": PresetProfile(
        preset_id="CAD_PRECISION",
        name="CAD Precision",
        description="Strict hard-surface silhouette, hole, and bevel preservation",
        engine_mode="HARD_SURFACE",
        strict_budget=False,
        cull_internals=True,
        heal_non_manifold=True,
        force_watertight=False,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=2.0,
        join_quads=True,
        lock_circular_holes=True,
        cull_interior_faces=False,
        max_deviation_pct=0.5,
        separation_surface_type="HARD_SURFACE",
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
        aggressiveness=3.0,
        join_quads=True,
        lock_circular_holes=True,
        cull_interior_faces=False,
        max_deviation_pct=1.5,
    ),
    "AI_CLEANUP": PresetProfile(
        preset_id="AI_CLEANUP",
        name="AI Mesh Cleanup",
        description="Heal fused/non-manifold AI geometry safely without crushing detail",
        engine_mode="HYBRID_AUTO",
        strict_budget=False,
        cull_internals=True,
        heal_non_manifold=True,
        force_watertight=False,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=3.0,
        join_quads=True,
        lock_circular_holes=True,
        cull_interior_faces=False,
        max_deviation_pct=1.5,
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
        if not hasattr(settings, field_name):
            continue
        val = getattr(profile, field_name)
        if field_name == "topology_goal" and val == "LEGACY":
            # Blender's EnumProperty only exposes CLEAN_QUADS/KEEP_FLAT/ULTRA_LOW in the UI.
            continue
        setattr(settings, field_name, val)

    # Assign `preset` only when out of sync to avoid re-entering Blender's update callback.
    if hasattr(settings, "preset") and getattr(settings, "preset", None) != preset_id:
        settings.preset = preset_id


def build_simple_pipeline_config(
    settings: Any,
    source_tris: int,
    quadwild_executable: str = "",
) -> OptimizePipelineConfig:
    """Build an ``OptimizePipelineConfig`` for Easy Mode (``ui_mode == 'SIMPLE'``).

    Explicit precedence rule: ignores hidden advanced fields such as
    ``preset='AI_CLEANUP'``, ``strict_budget``, ``target_tris``, ``target_ratio``,
    ``budget_input_mode``, and ``aggressiveness`` so Easy Mode always reflects
    only ``engine_mode`` + ``topology_goal`` + ``quality_level``.
    """
    raw_mode = str(getattr(settings, "engine_mode", "HYBRID_AUTO") or "HYBRID_AUTO").upper()
    engine_mode = "HYBRID_AUTO" if raw_mode == "AUTO" else raw_mode
    if engine_mode not in _VALID_ENGINE_MODES:
        raise ValueError(
            f"Unsupported engine_mode {raw_mode!r}; expected one of {sorted(_VALID_ENGINE_MODES)}"
        )

    raw_goal = str(getattr(settings, "topology_goal", "CLEAN_QUADS") or "CLEAN_QUADS").upper()
    topology_goal = raw_goal if raw_goal in _VALID_TOPOLOGY_GOALS else "CLEAN_QUADS"

    raw_quality = str(getattr(settings, "quality_level", "MEDIUM") or "MEDIUM").upper()
    quality_level = raw_quality if raw_quality in _VALID_QUALITY_LEVELS else "MEDIUM"

    resolved_target = resolve_quality_target_tris(max(0, int(source_tris)), quality_level)
    coarse_threshold = (
        120_000
        if (topology_goal == "CLEAN_QUADS" and engine_mode == "HARD_SURFACE")
        else 200_000
    )

    return OptimizePipelineConfig(
        target_tris=resolved_target,
        strict_budget=False,
        crease_angle_rad=math.radians(35.0),
        coplanar_angle_rad=math.radians(1.5),
        heal_non_manifold=True,
        force_watertight=False,
        cull_internals=False,
        dissolve_coplanar=True,
        lock_features=True,
        aggressiveness=3.0,
        keep_backup=bool(getattr(settings, "keep_backup", True)),
        engine_mode=engine_mode,
        symmetry_x=False,
        symmetry_y=False,
        symmetry_z=False,
        quadwild_executable=str(quadwild_executable or ""),
        join_quads=True,
        lock_circular_holes=True,
        max_deviation_pct=2.5,
        cull_interior_faces=False,
        coarse_to_fine_enabled=True,
        coarse_threshold_tris=coarse_threshold,
        coarse_stage1_target=400_000,
        coarse_stage2_target=120_000 if coarse_threshold == 120_000 else 160_000,
        overlay_proxy_max_tris=250_000,
        topology_goal=topology_goal,
        quality_level=quality_level,
    )


def build_pipeline_config_from_settings(
    settings: Any,
    quadwild_executable: str = "",
    source_tris: int | None = None,
) -> OptimizePipelineConfig:
    """Build an ``OptimizePipelineConfig`` from scene ``PolyGoneSettings``."""
    ui_mode = str(getattr(settings, "ui_mode", "ADVANCED") or "ADVANCED").upper()
    if ui_mode == "SIMPLE":
        return build_simple_pipeline_config(
            settings,
            source_tris=int(source_tris) if source_tris is not None else 0,
            quadwild_executable=quadwild_executable,
        )

    preset_id = getattr(settings, "preset", "")
    profile = PRESETS.get(preset_id) if isinstance(preset_id, str) else None

    raw_mode = getattr(
        settings,
        "engine_mode",
        profile.engine_mode if profile is not None else "HYBRID_AUTO",
    )
    engine_mode = str(raw_mode).upper()
    if engine_mode == "AUTO":
        engine_mode = "HYBRID_AUTO"
    if engine_mode not in _VALID_ENGINE_MODES:
        raise ValueError(
            f"Unsupported engine_mode {raw_mode!r}; expected one of {sorted(_VALID_ENGINE_MODES)}"
        )

    default_strict = profile.strict_budget if profile is not None else False
    default_agg = profile.aggressiveness if profile is not None else 3.0
    default_join_quads = profile.join_quads if profile is not None else True
    default_lock_holes = profile.lock_circular_holes if profile is not None else True
    default_max_dev = profile.max_deviation_pct if profile is not None else 1.5
    default_cull_faces = profile.cull_interior_faces if profile is not None else False
    default_coarse = profile.coarse_to_fine_enabled if profile is not None else True
    default_goal = profile.topology_goal if profile is not None else "LEGACY"
    default_quality = profile.quality_level if profile is not None else "MEDIUM"

    raw_goal = str(getattr(settings, "topology_goal", default_goal) or default_goal).upper()
    if profile is not None and profile.topology_goal == "LEGACY" and str(getattr(settings, "ui_mode", "ADVANCED")).upper() == "ADVANCED":
        topology_goal = "LEGACY"
    else:
        topology_goal = raw_goal if raw_goal in _VALID_TOPOLOGY_GOALS else "LEGACY"
    raw_quality = str(getattr(settings, "quality_level", default_quality) or default_quality).upper()
    quality_level = raw_quality if raw_quality in _VALID_QUALITY_LEVELS else "MEDIUM"

    budget_mode = str(getattr(settings, "budget_input_mode", "TRIS")).upper()
    if source_tris is not None and source_tris > 0 and budget_mode == "RATIO":
        ratio = max(
            _MIN_TARGET_RATIO,
            min(_MAX_TARGET_RATIO, float(getattr(settings, "target_ratio", 0.5))),
        )
        resolved_target = max(_MIN_TARGET_TRIS, int(round(source_tris * ratio)))
    else:
        resolved_target = max(1, int(getattr(settings, "target_tris", 10000)))

    return OptimizePipelineConfig(
        target_tris=resolved_target,
        strict_budget=bool(getattr(settings, "strict_budget", default_strict)),
        crease_angle_rad=float(getattr(settings, "crease_angle", math.radians(35.0))),
        coplanar_angle_rad=float(getattr(settings, "coplanar_angle", math.radians(1.5))),
        heal_non_manifold=bool(getattr(settings, "heal_non_manifold", True)),
        force_watertight=bool(getattr(settings, "force_watertight", False)),
        cull_internals=bool(getattr(settings, "cull_internals", True)),
        dissolve_coplanar=bool(getattr(settings, "dissolve_coplanar", True)),
        lock_features=bool(getattr(settings, "lock_features", True)),
        aggressiveness=max(
            _MIN_AGGRESSIVENESS,
            min(_MAX_AGGRESSIVENESS, float(getattr(settings, "aggressiveness", default_agg))),
        ),
        keep_backup=bool(getattr(settings, "keep_backup", True)),
        engine_mode=engine_mode,
        symmetry_x=bool(getattr(settings, "symmetry_x", False)),
        symmetry_y=bool(getattr(settings, "symmetry_y", False)),
        symmetry_z=bool(getattr(settings, "symmetry_z", False)),
        quadwild_executable=str(quadwild_executable or ""),
        join_quads=bool(getattr(settings, "join_quads", default_join_quads)),
        lock_circular_holes=bool(getattr(settings, "lock_circular_holes", default_lock_holes)),
        max_deviation_pct=max(
            _MIN_MAX_DEVIATION_PCT,
            min(_MAX_MAX_DEVIATION_PCT, float(getattr(settings, "max_deviation_pct", default_max_dev))),
        ),
        cull_interior_faces=bool(getattr(settings, "cull_interior_faces", default_cull_faces)),
        coarse_to_fine_enabled=bool(getattr(settings, "coarse_to_fine_enabled", default_coarse)),
        topology_goal=topology_goal,
        quality_level=quality_level,
    )


def preset_to_pipeline_config(
    preset_or_settings: str | PresetProfile | Any,
    target_tris: int | None = None,
    quadwild_executable: str = "",
    source_tris: int | None = None,
) -> OptimizePipelineConfig:
    """Build an ``OptimizePipelineConfig`` from a preset ID, ``PresetProfile``, or settings."""
    if isinstance(preset_or_settings, str):
        profile = PRESETS.get(preset_or_settings)
        if profile is None:
            raise ValueError(
                f"Unknown preset {preset_or_settings!r}; expected one of {sorted(PRESETS)}"
            )
    elif isinstance(preset_or_settings, PresetProfile):
        profile = preset_or_settings
    else:
        return build_pipeline_config_from_settings(
            preset_or_settings,
            quadwild_executable=quadwild_executable,
            source_tris=source_tris,
        )

    if target_tris is not None:
        resolved_target = max(1, int(target_tris))
    elif source_tris is not None and source_tris > 0 and profile.budget_input_mode == "RATIO":
        resolved_target = max(_MIN_TARGET_TRIS, int(round(source_tris * profile.target_ratio)))
    else:
        resolved_target = 10000

    return OptimizePipelineConfig(
        target_tris=resolved_target,
        strict_budget=profile.strict_budget,
        heal_non_manifold=profile.heal_non_manifold,
        force_watertight=profile.force_watertight,
        cull_internals=profile.cull_internals,
        dissolve_coplanar=profile.dissolve_coplanar,
        lock_features=profile.lock_features,
        aggressiveness=profile.aggressiveness,
        engine_mode=profile.engine_mode,
        quadwild_executable=str(quadwild_executable or ""),
        join_quads=profile.join_quads,
        lock_circular_holes=profile.lock_circular_holes,
        max_deviation_pct=profile.max_deviation_pct,
        cull_interior_faces=profile.cull_interior_faces,
        coarse_to_fine_enabled=profile.coarse_to_fine_enabled,
        topology_goal=profile.topology_goal,
        quality_level=profile.quality_level,
    )


def _require_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric value for {field_name!r}, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Expected finite value for {field_name!r}, got {value!r}")
    return num


def settings_to_preset_dict(settings: Any) -> dict[str, Any]:
    """Serialize ``settings`` optimization fields into a JSON-compatible dictionary."""
    payload: dict[str, Any] = {"schema_version": _SUPPORTED_SCHEMA_VERSION}
    for field_name in _EXPORT_SETTINGS_FIELDS:
        if not hasattr(settings, field_name):
            continue
        val = getattr(settings, field_name)
        if field_name in _BOOL_SETTINGS_FIELDS:
            payload[field_name] = bool(val)
        elif field_name in _INT_SETTINGS_FIELDS:
            payload[field_name] = int(val)
        elif field_name in _FLOAT_SETTINGS_FIELDS:
            payload[field_name] = float(val)
        else:
            payload[field_name] = str(val)
    return payload


def export_settings_json(settings: Any, filepath: str | Path) -> None:
    """Serialize ``settings`` optimization fields to a JSON preset file."""
    path = Path(filepath)
    payload = settings_to_preset_dict(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validate_enum_field(
    data: dict[str, Any],
    field_name: str,
    valid_values: frozenset[str],
    validated: dict[str, Any],
) -> None:
    if field_name not in data:
        return
    raw_val = data[field_name]
    if not isinstance(raw_val, str) or raw_val.upper() not in valid_values:
        raise ValueError(
            f"Invalid {field_name} {raw_val!r}; expected one of {sorted(valid_values)}"
        )
    validated[field_name] = raw_val.upper()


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

    _validate_enum_field(data, "engine_mode", _VALID_ENGINE_MODES, validated)
    _validate_enum_field(data, "budget_input_mode", _VALID_BUDGET_INPUT_MODES, validated)
    _validate_enum_field(data, "separation_surface_type", _VALID_SEPARATION_SURFACES, validated)
    _validate_enum_field(data, "separation_mode", _VALID_SEPARATION_MODES, validated)
    _validate_enum_field(data, "batch_budget_mode", _VALID_BATCH_BUDGET_MODES, validated)
    _validate_enum_field(data, "topology_goal", _VALID_TOPOLOGY_GOALS, validated)
    _validate_enum_field(data, "quality_level", _VALID_QUALITY_LEVELS, validated)

    if "target_tris" in data:
        num_tris = _require_finite_number(data["target_tris"], "target_tris")
        validated["target_tris"] = max(_MIN_TARGET_TRIS, min(_MAX_TARGET_TRIS, int(round(num_tris))))

    if "large_mesh_threshold_tris" in data:
        num_thresh = _require_finite_number(
            data["large_mesh_threshold_tris"], "large_mesh_threshold_tris"
        )
        validated["large_mesh_threshold_tris"] = max(
            _MIN_LARGE_MESH_TRIS, min(_MAX_LARGE_MESH_TRIS, int(round(num_thresh)))
        )

    if "max_chunk_tris" in data:
        num_chunk = _require_finite_number(data["max_chunk_tris"], "max_chunk_tris")
        validated["max_chunk_tris"] = max(
            _MIN_CHUNK_TRIS, min(_MAX_CHUNK_TRIS, int(round(num_chunk)))
        )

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

    if "max_deviation_pct" in data:
        dev_pct = _require_finite_number(data["max_deviation_pct"], "max_deviation_pct")
        validated["max_deviation_pct"] = max(
            _MIN_MAX_DEVIATION_PCT, min(_MAX_MAX_DEVIATION_PCT, dev_pct)
        )

    if "target_ratio" in data:
        ratio = _require_finite_number(data["target_ratio"], "target_ratio")
        validated["target_ratio"] = max(_MIN_TARGET_RATIO, min(_MAX_TARGET_RATIO, ratio))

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
    elif "topology_goal" not in validated and hasattr(settings, "topology_goal"):
        # Mock/non-RNA settings accepting LEGACY default to LEGACY; Blender UI EnumProperty skips it cleanly.
        try:
            settings.topology_goal = "LEGACY"
        except TypeError:
            pass

    for field_name, val in validated.items():
        if field_name == "preset":
            continue
        if hasattr(settings, field_name):
            setattr(settings, field_name, val)


def import_preset_json(settings: Any, filepath: str | Path) -> None:
    """Alias for ``import_settings_json``."""
    import_settings_json(settings, filepath)
