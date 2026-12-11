#!/usr/bin/env python3
"""Interactive CZI tiling and segmentation-to-COCO inference pipeline.

The module deliberately keeps CZI I/O, preview selection, detection, and workflow
coordination as separate classes.  Heavy optional dependencies are imported only
when their feature is used, so grid generation and COCO conversion remain usable
on machines without pylibCZIrw, Tk, or Ultralytics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from background_corr import destripe
from PIL import Image, ImageDraw, ImageTk


NumberPair = Union[Sequence[int], Sequence[float]]


@dataclass(frozen=True)
class Tile:
    """A tile in zero-based image coordinates (not CZI stage coordinates)."""

    id: int
    row: int
    column: int
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self) -> Tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0


@dataclass
class TileMetadata:
    czi_name: str
    tile: Tile
    czi_origin: Tuple[int, int]
    orig_pixel_size: Tuple[float, float]
    sub_pixel_size: Tuple[float, float]
    channel: int
    file_name: str
    output_shape: Tuple[int, int]

    @property
    def orig_image_position(self) -> List[int]:
        """Absolute CZI x/y plus source width/height."""
        return [
            self.czi_origin[0] + self.tile.x,
            self.czi_origin[1] + self.tile.y,
            self.tile.width,
            self.tile.height,
        ]


def _pair(value: NumberPair, name: str, cast: Callable = int) -> Tuple[Any, Any]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly [x, y]")
    return cast(value[0]), cast(value[1])


def validate_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Return normalized settings and reject dangerous/ambiguous values early."""
    settings = dict(settings)
    # Keep the misspelling from the original specification usable while exposing
    # the correctly spelled key everywhere internally.
    if "segmenation_model" in settings and "segmentation_model" not in settings:
        settings["segmentation_model"] = settings["segmenation_model"]
    defaults = {
        "orig_tile_size": [5200, 5200],
        "target_tile_size": [1300, 1300],
        "tiling_overlap": [0.2, 0.2],
        "output_directory": ".",
        "exported_channels": [],
        "keypoint_model": None,
        "segmentation_model": None,
        "class_definition": None,
        "confidence": 0.25,
        "largest_component": True,
        "device": None,
    }
    result = {**defaults, **settings}
    original = _pair(result["orig_tile_size"], "orig_tile_size", int)
    target = _pair(result["target_tile_size"], "target_tile_size", int)
    overlap = _pair(result["tiling_overlap"], "tiling_overlap", float)
    if min(*original, *target) <= 0:
        raise ValueError("orig_tile_size and target_tile_size values must be positive")
    if any(not 0.0 <= v <= 0.9 for v in overlap):
        raise ValueError("tiling_overlap values must range from 0 to 0.9")
    result["orig_tile_size"] = original
    result["target_tile_size"] = target
    result["tiling_overlap"] = overlap
    channels = result.get("exported_channels") or [0]
    result["exported_channels"] = [int(c) for c in channels]
    result["output_directory"] = str(Path(result["output_directory"]).expanduser())
    return result


def _axis_starts(length: int, tile: int, overlap: float) -> List[int]:
    """Cover an axis completely, anchoring the final tile to the far edge."""
    if length <= tile:
        return [0]
    step = max(1, int(round(tile * (1.0 - overlap))))
    starts = list(range(0, length - tile + 1, step))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def generate_tile_grid(
    image_size: NumberPair,
    tile_size: NumberPair,
    overlap: NumberPair,
) -> List[Tile]:
    """Generate deterministic row-major tiles; edge tiles never leave the image."""
    width, height = _pair(image_size, "image_size", int)
    tile_w, tile_h = _pair(tile_size, "tile_size", int)
    overlap_x, overlap_y = _pair(overlap, "overlap", float)
    if width <= 0 or height <= 0 or tile_w <= 0 or tile_h <= 0:
        raise ValueError("image and tile dimensions must be positive")
    if any(not 0.0 <= v <= 0.9 for v in (overlap_x, overlap_y)):
        raise ValueError("overlap values must range from 0 to 0.9")
    xs = _axis_starts(width, tile_w, overlap_x)
    ys = _axis_starts(height, tile_h, overlap_y)
    tiles: List[Tile] = []
    for row, y in enumerate(ys):
        for column, x in enumerate(xs):
            tiles.append(Tile(len(tiles), row, column, x, y, min(tile_w, width), min(tile_h, height)))
    return tiles


class CziPreview:
    """Tk grid editor. Green tiles are exported; red tiles are skipped."""

    def __init__(self, overview: np.ndarray, image_name: str, tiles: Sequence[Tile], image_size: NumberPair):
        self.overview = _as_rgb_uint8(overview)
        self.image_name = image_name
        self.tiles = list(tiles)
        self.image_size = _pair(image_size, "image_size", int)
        self.active = {tile.id for tile in tiles}
        self.accepted = False

    def show(self) -> List[Tile]:
        import tkinter as tk

        root = tk.Tk()
        root.title(f"CZI tile selection - {self.image_name}")
        tk.Label(root, text=self.image_name, font=("Arial", 16)).pack(pady=4)
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        max_w, max_h = int(screen_w * 0.85), int(screen_h * 0.75)
        scale = min(max_w / self.overview.shape[1], max_h / self.overview.shape[0], 1.0)
        display_w = max(1, int(round(self.overview.shape[1] * scale)))
        display_h = max(1, int(round(self.overview.shape[0] * scale)))
        display = Image.fromarray(self.overview).resize((display_w, display_h), Image.Resampling.LANCZOS)
        canvas = tk.Canvas(root, width=display_w, height=display_h, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        photo = ImageTk.PhotoImage(display)
        canvas.create_image(0, 0, image=photo, anchor="nw")
        sx, sy = display_w / self.image_size[0], display_h / self.image_size[1]

        def redraw() -> None:
            canvas.delete("grid")
            for tile in self.tiles:
                color = "#19c53b" if tile.id in self.active else "#e12828"
                x0, y0 = tile.x * sx, tile.y * sy
                x1, y1 = (tile.x + tile.width) * sx, (tile.y + tile.height) * sy
                canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2, tags=("grid",))
                cx, cy = tile.center[0] * sx, tile.center[1] * sy
                radius = max(3, min(7, int(min(display_w, display_h) / 150)))
                canvas.create_oval(cx-radius, cy-radius, cx+radius, cy+radius, fill=color, outline="white", tags=("grid",))

        def click(event: Any) -> None:
            # Pick the nearest centre; require the click to lie in that tile.
            tile = min(self.tiles, key=lambda t: (event.x - t.center[0]*sx)**2 + (event.y - t.center[1]*sy)**2)
            if tile.x*sx <= event.x <= (tile.x+tile.width)*sx and tile.y*sy <= event.y <= (tile.y+tile.height)*sy:
                self.active.symmetric_difference_update({tile.id})
                redraw()

        def accept() -> None:
            self.accepted = True
            root.destroy()

        def decline() -> None:
            self.active.clear()
            self.accepted = True
            root.destroy()

        canvas.bind("<Button-1>", click)
        controls = tk.Frame(root)
        controls.pack(pady=8)
        tk.Button(controls, text="Accept selection", command=accept, bg="#8fe89d").pack(side="left", padx=8)
        tk.Button(controls, text="Decline all", command=decline, bg="#f19a9a").pack(side="left", padx=8)
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        redraw()
        root.mainloop()
        # Closing the window is treated as cancellation, never as accidental export.
        return [tile for tile in self.tiles if self.accepted and tile.id in self.active]


def czi_preview(overview: np.ndarray, image_name: str, tiles: Sequence[Tile], image_size: NumberPair) -> List[Tile]:
    """Functional entry point for the interactive preview."""
    return CziPreview(overview, image_name, tiles, image_size).show()


def _as_rgb_uint8(array: np.ndarray) -> np.ndarray:
    """Normalize common pylibCZIrw output layouts into an RGB uint8 image."""
    image = np.asarray(array)
    image = np.squeeze(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    elif image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (3, 4):
        image = np.moveaxis(image, 0, -1)
    if image.ndim != 3:
        raise ValueError(f"Unsupported CZI image shape: {image.shape}")
    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    if image.shape[2] >= 3:
        # pylibCZIrw returns BGR(A) for brightfield data.
        image = image[:, :, :3][:, :, ::-1]
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.integer):
            max_value = float(np.iinfo(image.dtype).max)
            image = image.astype(np.float32) * (255.0 / max_value)
        else:
            finite = image[np.isfinite(image)]
            high = float(np.percentile(finite, 99.9)) if finite.size else 1.0
            image = image.astype(np.float32) * (255.0 / max(high, 1e-12))
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


class ZeissImageIO:
    """Read overviews and selected rectangular planes with pylibCZIrw."""

    def __init__(self, czi_path: Union[str, Path]):
        self.path = Path(czi_path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

    @staticmethod
    def _library() -> Any:
        try:
            from pylibCZIrw import czi as pyczi
        except ImportError as exc:
            raise ImportError("CZI support requires pylibCZIrw in the active environment") from exc
        return pyczi

    def info(self) -> Dict[str, Any]:
        pyczi = self._library()
        with pyczi.open_czi(str(self.path)) as doc:
            rect = doc.total_bounding_rectangle
            bbox = dict(doc.total_bounding_box)
            metadata = doc.metadata
        channel_range = bbox.get("C", (0, 1))
        return {
            "origin": (int(rect[0]), int(rect[1])),
            "size": (int(rect[2]), int(rect[3])),
            "channels": list(range(int(channel_range[0]), int(channel_range[1]))),
            "pixel_size": self._pixel_size_um(metadata),
        }

    @staticmethod
    def _pixel_size_um(metadata: Mapping[str, Any]) -> Tuple[float, float]:
        """Read modern CZI scaling values (stored in metres), then legacy values."""
        try:
            scaling = metadata["ImageDocument"]["Metadata"]["Scaling"]
            distances = scaling["Items"]["Distance"]
            if isinstance(distances, Mapping):
                distances = [distances]
            values = {str(item.get("@Id")): float(item["Value"]) * 1e6 for item in distances}
            if "X" in values and "Y" in values:
                return values["X"], values["Y"]
        except (KeyError, TypeError, ValueError):
            pass
        try:
            raw = metadata["ImageDocument"]["Metadata"]["ImageScaling"]["ImagePixelSize"]
            x, y = str(raw).split(",")[:2]
            return float(x), float(y)
        except (KeyError, TypeError, ValueError):
            return 1.0, 1.0

    def overview(self, max_size: int = 1600, channel: int = 0) -> np.ndarray:
        info = self.info()
        width, height = info["size"]
        zoom = min(1.0, max_size / max(width, height))
        pyczi = self._library()
        with pyczi.open_czi(str(self.path)) as doc:
            raw = doc.read(
                plane={"T": 0, "Z": 0, "C": int(channel)},
                zoom=zoom,
                roi=(*info["origin"], width, height),
            )
        return _as_rgb_uint8(raw)

    def export_tiles(
        self,
        tiles: Sequence[Tile],
        target_size: NumberPair,
        output_directory: Union[str, Path],
        channels: Optional[Sequence[int]] = None,
    ) -> Iterator[Tuple[np.ndarray, TileMetadata]]:
        """Read, resize, save, and yield one image at a time to bound memory use."""
        target_w, target_h = _pair(target_size, "target_size", int)
        output = Path(output_directory)
        output.mkdir(parents=True, exist_ok=True)
        info = self.info()
        available = set(info["channels"])
        selected = list(channels) if channels else [0]
        missing = set(selected) - available
        if missing:
            raise ValueError(f"CZI has channels {sorted(available)}, requested {sorted(missing)}")
        pyczi = self._library()
        with pyczi.open_czi(str(self.path)) as doc:
            for tile in tiles:
                for channel in selected:
                    roi = (info["origin"][0] + tile.x, info["origin"][1] + tile.y, tile.width, tile.height)
                    raw = doc.read(plane={"T": 0, "Z": 0, "C": int(channel)}, zoom=1.0, roi=roi)
                    rgb = _as_rgb_uint8(raw)
                    interpolation = cv2.INTER_AREA if rgb.shape[1] >= target_w and rgb.shape[0] >= target_h else cv2.INTER_CUBIC
                    resized = cv2.resize(rgb, (target_w, target_h), interpolation=interpolation)
                    corrected = destripe(resized)
                    suffix = f"_c{channel}" if len(selected) > 1 or channel != 0 else ""
                    name = f"{self.path.stem}_r{tile.row:03d}_c{tile.column:03d}_x{tile.x}_y{tile.y}{suffix}.png"
                    Image.fromarray(corrected).save(output / name)
                    original_px = info["pixel_size"]
                    sub_px = (original_px[0] * tile.width / target_w, original_px[1] * tile.height / target_h)
                    metadata = TileMetadata(
                        czi_name=self.path.name,
                        tile=tile,
                        czi_origin=info["origin"],
                        orig_pixel_size=original_px,
                        sub_pixel_size=sub_px,
                        channel=int(channel),
                        file_name=name,
                        output_shape=(target_w, target_h),
                    )
                    yield corrected, metadata


def _numpy(value: Any) -> np.ndarray:
    if value is None:
        return np.empty((0,))
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def load_class_definition(path: Optional[Union[str, Path]]) -> List[Dict[str, Any]]:
    """Load ``name,R,G,B,id`` rows used by AnnotationTool.

    The colour columns are retained as optional COCO metadata.  Category IDs in
    this file are global IDs and therefore take precedence over a model's local,
    zero-based class index.
    """
    if path is None:
        return []
    csv_path = Path(path).expanduser()
    if not csv_path.is_file():
        raise FileNotFoundError(f"class_definition file not found: {csv_path}")
    categories: List[Dict[str, Any]] = []
    names, ids = set(), set()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        for line_number, row in enumerate(csv.reader(stream), start=1):
            if not row or all(not value.strip() for value in row):
                continue
            if len(row) < 5:
                raise ValueError(f"{csv_path}:{line_number}: expected name,R,G,B,id")
            try:
                name = row[0].strip()
                color = [int(row[index]) for index in (1, 2, 3)]
                category_id = int(row[4])
            except ValueError as exc:
                # Permit a conventional header row, although AnnotationTool's
                # original file format has no header.
                if line_number == 1 and row[4].strip().lower() in {"id", "class_id", "category_id"}:
                    continue
                raise ValueError(f"{csv_path}:{line_number}: invalid class definition row {row!r}") from exc
            if not name or name in names or category_id in ids:
                raise ValueError(f"{csv_path}:{line_number}: duplicate/empty class name or id")
            names.add(name)
            ids.add(category_id)
            categories.append({
                "id": category_id,
                "name": name,
                "supercategory": "worm",
                "color": color,
                "keypoints": ["head", "tail"],
                "skeleton": [[1, 2]],
            })
    return categories


def _one_result(result: Any) -> Any:
    """Accept either one Ultralytics Results object or predict()'s result list."""
    if isinstance(result, (list, tuple)):
        return result[0] if result else None
    return result


def _largest_component_segmentation(
    mask_data: Any, index: int, height: int, width: int
) -> Optional[List[List[float]]]:
    """Convert one YOLO pixel mask's largest 8-connected component to COCO."""
    if mask_data is None:
        return None
    masks = _numpy(mask_data)
    if masks.ndim == 2:
        masks = masks[None, ...]
    if masks.ndim != 3 or index >= len(masks):
        return None
    mask = (masks[index] > 0.5).astype(np.uint8)
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if component_count <= 1:
        return []
    component_areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(component_areas)) + 1
    largest_mask = (labels == largest_label).astype(np.uint8)
    contours, _ = cv2.findContours(
        largest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return []
    polygon = contour.reshape(-1, 2).astype(float)
    return [polygon.reshape(-1).tolist()]


def _result_detections(
    result: Any, largest_component: bool = False
) -> List[Dict[str, Any]]:
    """Turn an Ultralytics Results object into plain, testable records."""
    result = _one_result(result)
    if result is None or getattr(result, "boxes", None) is None:
        return []
    boxes = result.boxes
    xyxy = _numpy(boxes.xyxy)
    classes = _numpy(boxes.cls).astype(int)
    confidences = _numpy(boxes.conf)
    names = getattr(result, "names", {})
    height, width = map(int, result.orig_shape)
    detections: List[Dict[str, Any]] = []
    mask_object = getattr(result, "masks", None)
    polygons = getattr(mask_object, "xy", None) if mask_object is not None else None
    mask_data = getattr(mask_object, "data", None) if mask_object is not None else None
    for index, box in enumerate(xyxy):
        x0, y0, x1, y1 = map(float, box)
        if max(box) <= 1.0:
            x0, x1, y0, y1 = x0*width, x1*width, y0*height, y1*height
        class_id = int(classes[index])
        record: Dict[str, Any] = {
            "bbox_xyxy": [x0, y0, x1, y1],
            "category_id": class_id,
            "category_name": str(names.get(class_id, class_id) if isinstance(names, Mapping) else names[class_id]),
            "score": float(confidences[index]),
        }
        component_segmentation = None
        if largest_component:
            component_segmentation = _largest_component_segmentation(
                mask_data, index, height, width
            )
        if component_segmentation is not None:
            record["segmentation"] = component_segmentation
        elif polygons is not None and index < len(polygons):
            polygon = _numpy(polygons[index]).astype(float)
            if polygon.size and np.max(polygon) <= 1.0:
                polygon[:, 0] *= width
                polygon[:, 1] *= height
            record["segmentation"] = [polygon.reshape(-1).tolist()] if polygon.shape[0] >= 3 else []
        detections.append(record)
    return detections


def yolo_to_coco_adapter_complete(
    image_name: str,
    segmentation_result: Any,
    image_metadata: Optional[Union[TileMetadata, Mapping[str, Any]]] = None,
    keypoint_predictor: Optional[Any] = None,
    categories: Optional[Sequence[Mapping[str, Any]]] = None,
    largest_component: bool = True,
) -> Dict[str, Any]:
    """Convert segmentation results and predict head/tail from each outline.

    Unlike the older file-writing adapter, this returns a COCO fragment so a
    caller can accumulate many images and write atomically at the end.
    """
    segmentation_result = _one_result(segmentation_result)
    if segmentation_result is None:
        raise ValueError("A YOLO segmentation result is required")
    height, width = map(int, segmentation_result.orig_shape)
    detections = _result_detections(segmentation_result, largest_component=largest_component)
    custom: Dict[str, Any] = {}
    if isinstance(image_metadata, TileMetadata):
        custom = {
            "orig_czi_name": image_metadata.czi_name,
            "orig_image_position": image_metadata.orig_image_position,
            "orig_pixel_size": list(image_metadata.orig_pixel_size),
            "sub_pixel_size": list(image_metadata.sub_pixel_size),
            "channel": image_metadata.channel,
        }
    elif image_metadata:
        custom = dict(image_metadata)
    image = {"id": 0, "file_name": image_name, "width": width, "height": height, **custom}
    annotations = []
    category_list = [dict(category) for category in (categories or [])]
    categories_by_name = {str(category["name"]): category for category in category_list}
    categories_by_id = {int(category["id"]): category for category in category_list}
    for item in detections:
        polygons = item.get("segmentation", [])
        if not polygons:
            continue  # No outline exists for the CNN to use.
        x0, y0, x1, y1 = item["bbox_xyxy"]
        category_name = str(item["category_name"])
        configured_category = categories_by_name.get(category_name)
        category_id = int(configured_category["id"] if configured_category else item["category_id"])
        if configured_category is None and category_id in categories_by_id:
            # A model-local ID must never silently point at an unrelated global
            # CSV category. Allocate a stable free ID for this fragment instead.
            category_id = max(categories_by_id, default=0) + 1
        annotation = {
            "id": 0,
            "image_id": 0,
            "category_id": category_id,
            "bbox": [x0, y0, x1-x0, y1-y0],
            "area": float((x1-x0)*(y1-y0)),
            "iscrowd": 0,
            "score": float(item["score"]),
        }
        annotation["segmentation"] = polygons
        if keypoint_predictor is not None:
            # The largest polygon is the same training convention used by the CNN.
            def polygon_area(polygon: Sequence[float]) -> float:
                vertices = np.asarray(polygon, dtype=float).reshape(-1, 2)
                return abs(np.dot(vertices[:, 0], np.roll(vertices[:, 1], -1)) -
                           np.dot(vertices[:, 1], np.roll(vertices[:, 0], -1))) / 2

            outline = np.asarray(max(polygons, key=polygon_area), dtype=float).reshape(-1, 2)
            points, probabilities = keypoint_predictor.predict(outline)
            points = np.asarray(points, dtype=float)
            if points.shape != (2, 2) or not np.isfinite(points).all():
                raise ValueError("Keypoint CNN must return two finite (x, y) points")
            annotation["keypoints"] = [float(value) for point in points for value in (*point, 2)]
            annotation["num_keypoints"] = 2
            annotation["keypoint_probability"] = np.asarray(probabilities, dtype=float).tolist()
        annotations.append(annotation)
        if category_id not in categories_by_id:
            category = {
                "id": category_id,
                "name": category_name,
                "supercategory": "worm",
                "keypoints": ["head", "tail"],
                "skeleton": [[1, 2]],
            }
            category_list.append(category)
            categories_by_id[category_id] = category
            categories_by_name[category_name] = category
    return {"image": image, "annotations": annotations, "categories": category_list}


class DetectorIO:
    """YOLO segmentation followed by a reusable outline keypoint CNN."""

    def __init__(
        self,
        segmentation_model: Optional[Union[str, Path, Any]],
        keypoint_model: Optional[Union[str, Path, Any]],
        confidence: float = 0.25,
        device: Optional[str] = None,
        class_definition: Optional[Union[str, Path]] = None,
        largest_component: bool = True,
    ):
        self.segmentation_source = segmentation_model
        self.keypoint_source = keypoint_model
        self.confidence = float(confidence)
        self.device = device
        self.largest_component = bool(largest_component)
        self.categories = load_class_definition(class_definition)
        self._validate_checkpoint(self.segmentation_source, "segmentation_model")
        if self.keypoint_source is None:
            raise ValueError("keypoint_model must be a 1D CNN checkpoint or predictor")
        self._validate_checkpoint(self.keypoint_source, "keypoint_model")
        self._segmentation_model = None
        self._keypoint_model = None

    @staticmethod
    def _validate_checkpoint(source: Any, setting_name: str) -> None:
        if source is not None and not hasattr(source, "predict"):
            checkpoint = Path(source).expanduser()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"{setting_name} checkpoint not found: {checkpoint}")

    @staticmethod
    def _load(source: Any, expected_task: str, setting_name: str) -> Any:
        if source is None or hasattr(source, "predict"):
            return source
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("DetectorIO requires ultralytics") from exc
        checkpoint = Path(source).expanduser().resolve()
        model = YOLO(str(checkpoint))
        actual_task = getattr(model, "task", None)
        if actual_task != expected_task:
            raise ValueError(
                f"{setting_name} must load a YOLO {expected_task!r} model, "
                f"but {checkpoint} reports task {actual_task!r}"
            )
        return model

    def _segmentation_detector(self) -> Any:
        if self._segmentation_model is None:
            self._segmentation_model = self._load(
                self.segmentation_source, "segment", "segmentation_model"
            )
        return self._segmentation_model

    def _outline_predictor(self) -> Any:
        if self._keypoint_model is None:
            if hasattr(self.keypoint_source, "predict"):
                self._keypoint_model = self.keypoint_source
            else:
                from kpt_segmentation import OutlineKeypointPredictor
                self._keypoint_model = OutlineKeypointPredictor(
                    Path(self.keypoint_source).expanduser().resolve(), device=self.device or "cpu"
                )
        return self._keypoint_model

    def predict(self, image: Union[str, Path, np.ndarray, Image.Image]) -> Any:
        """Return the raw YOLO segmentation result for one image."""
        seg_model = self._segmentation_detector()
        if seg_model is None:
            raise ValueError("segmentation_model is required")
        kwargs = {"conf": self.confidence, "verbose": False}
        if self.device is not None:
            kwargs["device"] = self.device
        source = np.asarray(image) if isinstance(image, Image.Image) else str(image) if isinstance(image, Path) else image
        return _one_result(seg_model.predict(source=source, **kwargs))

    def predict_coco(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        image_name: Optional[str] = None,
        image_metadata: Optional[Union[TileMetadata, Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        seg = self.predict(image)
        keypoint_predictor = self._outline_predictor()
        name = image_name or (Path(image).name if isinstance(image, (str, Path)) else "image.png")
        
        return yolo_to_coco_adapter_complete(
            name, seg, image_metadata, keypoint_predictor=keypoint_predictor,
            categories=self.categories,
            largest_component=self.largest_component,
        )


class Slicer:
    """Coordinate preview, streaming CZI export, inference, and COCO reports."""

    def __init__(
        self,
        czi_files: Sequence[Union[str, Path]],
        settings: Mapping[str, Any],
        output_directory: Optional[Union[str, Path]] = None,
        preview_function: Optional[Callable] = czi_preview,
        detector: Optional[DetectorIO] = None,
    ):
        self.settings = validate_settings(settings)
        if output_directory is not None:
            self.settings["output_directory"] = str(Path(output_directory).expanduser())
        self.czi_files = [Path(path) for path in czi_files]
        self.output_directory = Path(self.settings["output_directory"])
        self.preview_function = preview_function
        self.detector = detector or DetectorIO(
            self.settings["segmentation_model"], self.settings["keypoint_model"],
            self.settings["confidence"], self.settings["device"],
            class_definition=self.settings["class_definition"],
            largest_component=self.settings["largest_component"],
        )
        self.selections: Dict[Path, List[Tile]] = {}

    def preview_all(self) -> Dict[Path, List[Tile]]:
        """Collect every selection before expensive tile export begins."""
        for path in self.czi_files:
            io = ZeissImageIO(path)
            info = io.info()
            grid = generate_tile_grid(info["size"], self.settings["orig_tile_size"], self.settings["tiling_overlap"])
            if self.preview_function is None:
                selected = grid
            else:
                overview = io.overview(channel=self.settings["exported_channels"][0])
                selected = list(self.preview_function(overview, path.name, grid, info["size"]))
            self.selections[path] = selected
        return self.selections

    @staticmethod
    def _merge_fragment(coco: Dict[str, Any], fragment: Dict[str, Any]) -> None:
        image = dict(fragment["image"])
        image["id"] = len(coco["images"]) + 1
        coco["images"].append(image)
        next_annotation = len(coco["annotations"]) + 1
        for annotation in fragment["annotations"]:
            item = dict(annotation)
            item["id"] = next_annotation
            item["image_id"] = image["id"]
            coco["annotations"].append(item)
            next_annotation += 1
        known = {category["id"] for category in coco["categories"]}
        coco["categories"].extend(category for category in fragment["categories"] if category["id"] not in known)

    def process(self, interactive_preview: bool = True) -> Dict[str, Dict[str, int]]:
        self.output_directory.mkdir(parents=True, exist_ok=True)
        if interactive_preview or not self.selections:
            self.preview_all()
        report: Dict[str, Dict[str, int]] = {}
        for path in self.czi_files:
            selected = self.selections.get(path, [])
            coco: Dict[str, Any] = {
                "info": {"description": f"Predictions for {path.name}", "date_created": datetime.now(timezone.utc).isoformat()},
                "images": [], "annotations": [], "categories": [],
            }
            if hasattr(self.detector, "categories"):
                coco["categories"] = [dict(category) for category in self.detector.categories]
            image_dir = self.output_directory / path.stem
            io = ZeissImageIO(path)
            for _image, metadata in io.export_tiles(
                selected, self.settings["target_tile_size"], image_dir, self.settings["exported_channels"]
            ):
                # Use the saved file as the inference source. Ultralytics treats
                # ndarray inputs as BGR, while export_tiles yields RGB; loading
                # the PNG here follows the same preprocessing path as an
                # external ``model.predict("tile.png")`` call.
                tile_path = image_dir / metadata.file_name
                fragment = self.detector.predict_coco(tile_path, metadata.file_name, metadata)
                self._merge_fragment(coco, fragment)
            coco_path = self.output_directory / f"{path.stem}.json"
            temporary = coco_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(coco, indent=2), encoding="utf-8")
            temporary.replace(coco_path)
            category_names = {category["id"]: category["name"] for category in coco["categories"]}
            counts = Counter(category_names.get(annotation["category_id"], str(annotation["category_id"])) for annotation in coco["annotations"])
            report[path.name] = dict(sorted(counts.items()))
        report_path = self.output_directory / "prediction_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


# Requested spelling/capitalization and descriptive compatibility aliases.
SLICER = Slicer
Zeiss_image_io = ZeissImageIO
detector_io = DetectorIO


def _main() -> None:
    parser = argparse.ArgumentParser(description="Tile CZI files and run segmentation plus outline keypoint inference")
    parser.add_argument("czi", nargs="+", help="One or more CZI files")
    parser.add_argument("--settings", required=True, help="JSON settings file")
    parser.add_argument("--no-preview", action="store_true", help="Process every tile without opening Tk")
    args = parser.parse_args()
    settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    workflow = Slicer(args.czi, settings)
    report = workflow.process(interactive_preview=not args.no_preview)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    _main()
