"""Remove duplicate COCO instances created by overlapping image tiles.

Annotations are transformed from tile pixels into the absolute coordinate
system recorded by :mod:`CZI_slicer` before any cross-tile comparison.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union


@dataclass(frozen=True)
class GlobalInstance:
    """An annotation represented in the original CZI coordinate system."""

    annotation: dict[str, Any]
    image: dict[str, Any]
    geometry: Polygon | MultiPolygon
    centroid: tuple[float, float]
    radius: float


DEFAULT_SETTINGS = {
    "min_overlap": 0.95,
    "keep_rule": "worm_probability",
    "candidate_margin": 0.0,
    "max_center_distance": None,
    "same_category_only": True,
    "same_channel_only": True,
}


def _validate_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    result = {**DEFAULT_SETTINGS, **dict(settings)}
    if not 0.0 <= float(result["min_overlap"]) <= 1.0:
        raise ValueError("settings['min_overlap'] must be between 0 and 1")
    if result["keep_rule"] not in {"worm_probability", "area"}:
        raise ValueError("settings['keep_rule'] must be 'worm_probability' or 'area'")
    if float(result["candidate_margin"]) < 0:
        raise ValueError("settings['candidate_margin'] must be non-negative")
    maximum = result["max_center_distance"]
    if maximum is not None and float(maximum) <= 0:
        raise ValueError("settings['max_center_distance'] must be positive or None")
    return result


def tile_to_global_coordinates(
    coordinates: Sequence[Sequence[float]] | np.ndarray,
    image: Mapping[str, Any],
) -> np.ndarray:
    """Transform N x 2 tile coordinates into absolute original-CZI pixels.

    ``orig_image_position`` follows ``[x, y, width, height]`` as defined by
    ``TileMetadata.orig_image_position`` in ``CZI_slicer.py``.
    """
    points = np.asarray(coordinates, dtype=float)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("coordinates must have shape (N, 2) or (N, 3)")
    try:
        origin_x, origin_y, source_width, source_height = map(
            float, image["orig_image_position"]
        )
        tile_width, tile_height = float(image["width"]), float(image["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"image {image.get('id')} lacks valid tile-position metadata"
        ) from exc
    if min(source_width, source_height, tile_width, tile_height) <= 0:
        raise ValueError(f"image {image.get('id')} has non-positive dimensions")
    global_points = points[:, :2].copy()
    global_points[:, 0] = origin_x + global_points[:, 0] * source_width / tile_width
    global_points[:, 1] = origin_y + global_points[:, 1] * source_height / tile_height
    return global_points


def segmentation_to_global_geometry(
    segmentation: Any, image: Mapping[str, Any]
) -> Polygon | MultiPolygon:
    """Convert a COCO polygon segmentation to a valid global-space geometry."""
    if not isinstance(segmentation, list) or not segmentation:
        raise ValueError("only non-empty COCO polygon segmentations are supported")
    parts = segmentation if isinstance(segmentation[0], (list, np.ndarray)) else [segmentation]
    polygons = []
    for part in parts:
        values = np.asarray(part, dtype=float)
        if values.ndim == 1:
            if values.size < 6 or values.size % 2:
                continue
            values = values.reshape(-1, 2)
        elif values.ndim == 2 and values.shape[1] in (2, 3):
            values = values[:, :2]
        else:
            continue
        values = values[np.isfinite(values).all(axis=1)]
        if len(values) < 3:
            continue
        polygon = Polygon(tile_to_global_coordinates(values, image))
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if not polygon.is_empty and polygon.area > 0:
            polygons.append(polygon)
    if not polygons:
        raise ValueError("segmentation contains no valid polygon")
    geometry = unary_union(polygons)
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    if isinstance(geometry, GeometryCollection):
        polygonal = [part for part in geometry.geoms if isinstance(part, (Polygon, MultiPolygon))]
        geometry = unary_union(polygonal)
    if not isinstance(geometry, (Polygon, MultiPolygon)) or geometry.is_empty:
        raise ValueError("segmentation did not produce polygonal geometry")
    return geometry


def _make_instances(coco: Mapping[str, Any]) -> tuple[list[GlobalInstance], list[int]]:
    images = {image["id"]: image for image in coco.get("images", [])}
    instances, skipped = [], []
    for annotation in coco.get("annotations", []):
        try:
            image = images[annotation["image_id"]]
            geometry = segmentation_to_global_geometry(annotation["segmentation"], image)
        except (KeyError, TypeError, ValueError):
            skipped.append(annotation.get("id"))
            continue
        min_x, min_y, max_x, max_y = geometry.bounds
        centroid = geometry.centroid
        # A circumscribed bounding-box radius guarantees that intersecting
        # geometries pass the distance prefilter when candidate_margin is zero.
        radius = 0.5 * float(np.hypot(max_x - min_x, max_y - min_y))
        instances.append(GlobalInstance(
            annotation=annotation,
            image=image,
            geometry=geometry,
            centroid=(centroid.x, centroid.y),
            radius=radius,
        ))
    return instances, skipped


def _connected_components(adjacency: np.ndarray) -> list[list[int]]:
    seen: set[int] = set()
    groups = []
    for start in range(len(adjacency)):
        if start in seen or not adjacency[start].any():
            continue
        stack, component = [start], []
        seen.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            neighbours = np.flatnonzero(adjacency[node])
            for neighbour in neighbours:
                neighbour = int(neighbour)
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        if len(component) > 1:
            groups.append(component)
    return groups


def indentify_overlapgroups(
    instances: Sequence[GlobalInstance], settings: Mapping[str, Any]
) -> tuple[list[list[int]], np.ndarray]:
    """Derive candidate groups from a pairwise centroid-distance matrix.

    The intentionally misspelled name follows the requested public API.
    Group entries are indices into ``instances``. Segmentation intersections
    are *not* calculated here.
    """
    settings = _validate_settings(settings)
    count = len(instances)
    if not count:
        return [], np.empty((0, 0), dtype=float)
    centers = np.asarray([instance.centroid for instance in instances])
    distances = cdist(centers, centers)
    radii = np.asarray([instance.radius for instance in instances])
    limits = radii[:, None] + radii[None, :] + float(settings["candidate_margin"])
    if settings["max_center_distance"] is not None:
        limits = np.minimum(limits, float(settings["max_center_distance"]))
    adjacency = distances <= limits
    np.fill_diagonal(adjacency, False)
    for left in range(count):
        for right in np.flatnonzero(adjacency[left, left + 1:]) + left + 1:
            a, b = instances[left], instances[int(right)]
            same_czi = a.image.get("orig_czi_name") == b.image.get("orig_czi_name")
            same_image = a.annotation.get("image_id") == b.annotation.get("image_id")
            same_category = a.annotation.get("category_id") == b.annotation.get("category_id")
            same_channel = a.image.get("channel") == b.image.get("channel")
            allowed = same_czi and not same_image
            allowed &= not settings["same_category_only"] or same_category
            allowed &= not settings["same_channel_only"] or same_channel
            adjacency[left, right] = adjacency[right, left] = allowed
    return _connected_components(adjacency), distances


# Correctly spelled alias, while preserving the specifically requested name.
identify_overlapgroups = indentify_overlapgroups


def segmentation_overlap(first: GlobalInstance, second: GlobalInstance) -> float:
    """Return intersection divided by the smaller segmentation area.

    This overlap coefficient reaches one when a clipped annotation is wholly
    contained in a fuller annotation, unlike intersection-over-union.
    """
    smaller_area = min(first.geometry.area, second.geometry.area)
    if smaller_area <= 0 or not first.geometry.envelope.intersects(second.geometry.envelope):
        return 0.0
    return float(first.geometry.intersection(second.geometry).area / smaller_area)


def _duplicate_components(
    instances: Sequence[GlobalInstance], candidate_groups: Sequence[Sequence[int]], threshold: float
) -> tuple[list[list[int]], int]:
    duplicate_groups, comparisons = [], 0
    for candidates in candidate_groups:
        local = np.zeros((len(candidates), len(candidates)), dtype=bool)
        for row, left in enumerate(candidates):
            for column in range(row + 1, len(candidates)):
                right = candidates[column]
                comparisons += 1
                if segmentation_overlap(instances[left], instances[right]) >= threshold:
                    local[row, column] = local[column, row] = True
        for component in _connected_components(local):
            duplicate_groups.append([candidates[index] for index in component])
    return duplicate_groups, comparisons


def _keep_index(group: Sequence[int], instances: Sequence[GlobalInstance], rule: str) -> int:
    def rank(index: int) -> tuple[float, float, int]:
        instance = instances[index]
        annotation = instance.annotation
        primary = (float(annotation.get("worm_probability", float("-inf")))
                   if rule == "worm_probability" else float(instance.geometry.area))
        # Deterministic ties: fuller global area, then lower annotation id.
        return primary, float(instance.geometry.area), -int(annotation.get("id", index))
    return max(group, key=rank)


def _atomic_json_dump(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     delete=False) as handle:
        json.dump(data, handle, indent=2)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def proofread_annotations(coco_path: os.PathLike | str, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Remove cross-tile duplicate annotations and rewrite the COCO file safely.

    Parameters are ``min_overlap``, ``keep_rule``, ``candidate_margin``, optional
    ``max_center_distance``, ``same_category_only``, ``same_channel_only``, and
    optional ``output_path``. By default the input JSON is atomically replaced.

    Returns a report containing candidate/duplicate groups and removed IDs.
    """
    normalized = _validate_settings(settings)
    source = Path(coco_path)
    with source.open(encoding="utf-8") as handle:
        coco = json.load(handle)
    instances, skipped = _make_instances(coco)
    candidate_groups, distance_matrix = indentify_overlapgroups(instances, normalized)
    duplicate_groups, comparisons = _duplicate_components(
        instances, candidate_groups, float(normalized["min_overlap"])
    )
    candidate_group_ids = [[instances[index].annotation["id"] for index in group]
                           for group in candidate_groups]
    duplicate_group_ids = [[instances[index].annotation["id"] for index in group]
                           for group in duplicate_groups]
    removed_ids, kept_ids = set(), []
    for group in duplicate_groups:
        keep = _keep_index(group, instances, normalized["keep_rule"])
        kept_ids.append(instances[keep].annotation["id"])
        removed_ids.update(instances[index].annotation["id"] for index in group if index != keep)
    coco["annotations"] = [
        annotation for annotation in coco.get("annotations", [])
        if annotation.get("id") not in removed_ids
    ]
    annotation_id_map = {}
    for new_id, annotation in enumerate(coco["annotations"], start=1):
        annotation_id_map[annotation["id"]] = new_id
        annotation["id"] = new_id
    destination = Path(normalized.get("output_path") or source)
    _atomic_json_dump(coco, destination)
    return {
        "output_path": str(destination),
        "annotations_before": len(coco.get("annotations", [])) + len(removed_ids),
        "annotations_after": len(coco.get("annotations", [])),
        "removed_annotation_ids": sorted(removed_ids),
        "kept_annotation_ids": kept_ids,
        "annotation_id_map": annotation_id_map,
        "skipped_annotation_ids": skipped,
        "candidate_groups": candidate_group_ids,
        "duplicate_groups": duplicate_group_ids,
        "precise_overlap_comparisons": comparisons,
        "distance_matrix_shape": distance_matrix.shape,
    }


__all__ = [
    "GlobalInstance", "tile_to_global_coordinates",
    "segmentation_to_global_geometry", "indentify_overlapgroups",
    "identify_overlapgroups", "segmentation_overlap", "proofread_annotations",
]


''' Original prompt: Oi chatty mate, I need another instance proofreading function for Coco-style annotated instances. Please create a new file (json_proofreading.py) with all required functions. The input to the parent function or class (name proofread_annotations) should be the path to the coco file and a settings dictionary that contains all critical parameters for the operations.

The major concern is that there are multiple annotations for the same instance arising from the tiling. So the function should identify instance pairs or groups (could be more than 2) that could potentially overlap. (i.e. by calculating pairwise distances from the center of masses of the instances). However, when identifying potentially overlapping annotations and later calculating the precise overlap, be aware that the segmentations in the annotations are stored in the individual image space of the parent image (the tile). For comparing all annotations, their segmentation data x,y, coordinates need to be converted back into the global space of the original czi montage image, this requires scaling their x and y coordinates by the ratio between orig_tile_size and target_tile_size (current resolution) and then adding the the x and y coordinates of tile coordinate of the parent image of the annotation. So the conversion between the image space of the tile (and also the values you find in the annotations) and the original image space can be derived from the properties of the parent image of each annotation. The properties of the parent images should look like this: 

{
      "id": 1,
      "file_name": "OSM6_NG_R2_T1_070526_rep2_r000_c013_x60840_y0.png",
      "width": 1300,
      "height": 1300,
      "orig_czi_name": "OSM6_NG_R2_T1_070526_rep2.czi",
      "orig_image_position": [
        -63099,
        2160,
        5200,
        5200
      ],
      "orig_pixel_size": [
        0.43999999999999995,
        0.43999999999999995
      ],
      "sub_pixel_size": [
        1.7599999999999996,
        1.7599999999999996
      ],
      "channel": 0
    }

So in  "orig_image_position" (x_pos, y_pos, x_width, y_height, please verify in CZI_slicer.py that this is really the convention) position and dimensions of the tile in the original space, “width” and “height” referring to the scaled tile dimensions. "orig_pixel_size" is referring to original CZI image pixel size while  "sub_pixel_size" is referring to the pixelsize in the tile. These image dimensionality data can be used to reconstruct the position of the instance in the original image space. 

Please make sure that the compuationally costly comparison of area overlap is not performed globally. Constrain the number and sizes of candidate overlap groups by first computing a pairwise distance matrix. From this distance matrix derive the overlap groups. 
Please package  this into operation into a function called indentify_overlapgroups so that it can later be tweaked or adapted easily.   
For each identified overlap group it should first be tested if there is really an overlap. The min_required overlap should is stored in the settings (i.e. settings = {"min_overlap":0.95})  Since individual instances might be arrayed in closely associated groups, looking at the overlap in bounding boxes might yield false positives. So the overlap needs to be calculated based on the segmentation itself. 
Note that there might be multiple partial annotations of the same instance meaning resulting from clipping during tiling so that smaller partial annotations overlapping with a full ones. The algorithm also needs to account for this case. If there is overlap greater than min_overlap, Keep rules should be applied. If settings[“keep_rule”] == “wormiformity” the instance with higher wormiforimity score should be kept and the others should be eliminated from the coco file. wormiformity is a property of the annotation it is a number ranging from 0 to 1. If settings[“keep_rule”] == “area”, the annotation with larger area should be kept. The conda environment that can run the code is called worm_analytic_suite. You find an example json here: /home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2.json 
'''

