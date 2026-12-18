"""Non-destructive backup stack and rollback helpers for Poly Gone."""

from __future__ import annotations

import bpy

BACKUP_COLLECTION_NAME = "_PolyGone_Backups"
BACKUP_PROP_KEY = "poly_gone_backup_name"
SOURCE_PROP_KEY = "poly_gone_source_name"


def _get_or_create_backup_collection(scene: bpy.types.Scene) -> bpy.types.Collection:
    """Return the hidden backup collection, creating and linking it if missing."""
    collection = bpy.data.collections.get(BACKUP_COLLECTION_NAME)
    if collection is None:
        collection = bpy.data.collections.new(BACKUP_COLLECTION_NAME)
        scene.collection.children.link(collection)
    collection.hide_viewport = True
    collection.hide_render = True
    return collection


def backup_original_object(
    context: bpy.types.Context,
    obj: bpy.types.Object,
) -> bpy.types.Object:
    """Create a hidden non-destructive backup snapshot of ``obj`` and link metadata."""
    if obj.type != "MESH" or obj.data is None:
        raise TypeError(f"Expected MESH object, got {obj.type!r}")

    backup_col = _get_or_create_backup_collection(context.scene)

    backup_mesh = obj.data.copy()
    backup_mesh.name = f"{obj.data.name}_PG_Backup"

    backup_obj = obj.copy()
    backup_obj.data = backup_mesh
    backup_obj.name = f"{obj.name}_PG_Backup"
    backup_obj[SOURCE_PROP_KEY] = obj.name

    backup_col.objects.link(backup_obj)
    obj[BACKUP_PROP_KEY] = backup_obj.name
    return backup_obj


def restore_original_object(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    remove_backup: bool = True,
) -> bool:
    """Restore mesh data on ``obj`` from its recorded non-destructive backup."""
    backup_name = obj.get(BACKUP_PROP_KEY)
    if not backup_name:
        return False

    backup_obj = bpy.data.objects.get(backup_name)
    if backup_obj is None or backup_obj.data is None:
        return False

    old_mesh = obj.data
    restored_mesh = backup_obj.data.copy()
    restored_mesh.name = old_mesh.name if old_mesh else f"{obj.name}_Mesh"
    obj.data = restored_mesh

    if old_mesh is not None and old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)

    if remove_backup:
        backup_data = backup_obj.data
        bpy.data.objects.remove(backup_obj, do_unlink=True)
        if backup_data is not None and backup_data.users == 0:
            bpy.data.meshes.remove(backup_data)
        if BACKUP_PROP_KEY in obj:
            del obj[BACKUP_PROP_KEY]

    return True
