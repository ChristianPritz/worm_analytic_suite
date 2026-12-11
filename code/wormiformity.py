"""Shape-based quality scoring for COCO worm segmentations.

The final two entries of every feature vector are always ``has_hole`` and
``rim_score``. ``score_wormiformity`` is intentionally a replaceable heuristic.
"""
from __future__ import annotations

import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.special import expit
from shapely.geometry import MultiPoint
from skimage.draw import polygon as rasterize_polygon
from skimage.measure import perimeter as mask_perimeter
from skimage.morphology import skeletonize

try:
    from measurements import rim_score
except Exception:  # measurements currently has heavy optional/import-time dependencies
    try:
        from .measurements import rim_score
    except Exception:  # pragma: no cover - standalone-module fallback
        def rim_score(coords, shapes):
            """Dependency-free equivalent of measurements.rim_score."""
            def edgeness(points, size):
                spread = points.max() - points.min()
                if spread <= 0:
                    return 0.0
                rim_distance = min(points.min(), size - points.max()) + 1
                if rim_distance <= 0:
                    return 1.0
                return float(np.median((points - points.min()) / spread / rim_distance))
            return max(edgeness(coords[:, 0], shapes[0]),
                       edgeness(coords[:, 1], shapes[1]))


FEATURE_NAMES = (
    "area_fraction", "perimeter_normalized", "elongation", "circularity",
    "solidity", "skeleton_length_to_width", "width_cv",
    "skeleton_endpoints", "skeleton_branchpoints", "turning_angle_std",
    "sharp_turn_fraction", "perimeter_to_hull_perimeter", "has_hole",
    "rim_score",
)


def _polygon_arrays(segmentation: Any) -> list[np.ndarray]:
    """Convert COCO polygons (or N x 3 x/y/visibility input) to N x 2 arrays."""
    if isinstance(segmentation, np.ndarray):
        parts: Iterable[Any] = [segmentation]
    elif isinstance(segmentation, list):
        if not segmentation:
            return []
        parts = segmentation if isinstance(segmentation[0], (list, np.ndarray)) else [segmentation]
    else:
        return []
    polygons = []
    for part in parts:
        values = np.asarray(part, dtype=float)
        if values.ndim == 2 and values.shape[1] in (2, 3):
            coords = values[:, :2]
        elif values.ndim == 1 and values.size >= 6 and values.size % 2 == 0:
            coords = values.reshape(-1, 2)
        else:
            continue
        coords = coords[np.isfinite(coords).all(axis=1)]
        if len(coords) >= 3:
            polygons.append(coords)
    return polygons


def _segmentation_mask(segmentation: Any, image_size: tuple[int, int]) -> np.ndarray:
    height, width = map(int, image_size)
    if isinstance(segmentation, dict):
        try:
            from pycocotools import mask as coco_mask
        except ImportError as exc:
            raise ImportError("RLE segmentations require pycocotools") from exc
        rle = segmentation
        if isinstance(rle.get("counts"), list):
            rle = coco_mask.frPyObjects(rle, height, width)
        mask = coco_mask.decode(rle).astype(bool)
        return np.any(mask, axis=2) if mask.ndim == 3 else mask
    mask = np.zeros((height, width), dtype=bool)
    for coords in _polygon_arrays(segmentation):
        rr, cc = rasterize_polygon(coords[:, 1], coords[:, 0], shape=mask.shape)
        mask[rr, cc] = True
    return mask


def _crop_bounds(annotation: dict, image_size: tuple[int, int], margin: int = 10) -> tuple[int, int, int, int]:
    """Return a clipped ``(left, top, right, bottom)`` annotation crop."""
    height, width = map(int, image_size)
    polygons = _polygon_arrays(annotation.get("segmentation"))
    if polygons:
        coordinates = np.vstack(polygons)
        x_min, y_min = coordinates.min(axis=0)
        x_max, y_max = coordinates.max(axis=0)
    else:
        bbox = annotation.get("bbox")
        if bbox is not None and len(bbox) >= 4:
            x, y, box_width, box_height = map(float, bbox[:4])
            x_min, y_min, x_max, y_max = x, y, x + box_width, y + box_height
        else:
            mask = _segmentation_mask(annotation.get("segmentation"), image_size)
            ys, xs = np.where(mask)
            if not len(xs):
                raise ValueError("cannot determine bounds of empty segmentation")
            x_min, x_max = float(xs.min()), float(xs.max() + 1)
            y_min, y_max = float(ys.min()), float(ys.max() + 1)
    left = max(0, int(np.floor(x_min)) - margin)
    top = max(0, int(np.floor(y_min)) - margin)
    right = min(width, int(np.ceil(x_max)) + margin)
    bottom = min(height, int(np.ceil(y_max)) + margin)
    if right <= left or bottom <= top:
        raise ValueError("annotation has an empty bounding box")
    return left, top, right, bottom


def _read_grayscale_image(path: Path) -> np.ndarray:
    """Read an image as a two-dimensional 8-bit grayscale array."""
    if not path.is_file():
        raise FileNotFoundError(f"COCO image not found: {path}")
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _skeleton_degrees(skeleton: np.ndarray) -> tuple[int, int]:
    padded = np.pad(skeleton.astype(np.uint8), 1)
    neighbours = np.zeros_like(skeleton, dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            if (dy, dx) != (1, 1):
                neighbours += padded[dy:dy + skeleton.shape[0], dx:dx + skeleton.shape[1]]
    degrees = neighbours[skeleton]
    return int(np.sum(degrees == 1)), int(np.sum(degrees >= 3))


def _smoothness_features(polygons: list[np.ndarray]) -> tuple[float, float]:
    angles = []
    for coords in polygons:
        previous = coords - np.roll(coords, 1, axis=0)
        following = np.roll(coords, -1, axis=0) - coords
        denominator = np.linalg.norm(previous, axis=1) * np.linalg.norm(following, axis=1)
        valid = denominator > 0
        cosine = np.sum(previous[valid] * following[valid], axis=1) / denominator[valid]
        angles.extend(np.arccos(np.clip(cosine, -1.0, 1.0)))
    if not angles:
        return 0.0, 0.0
    turns = np.abs(np.pi - np.asarray(angles))
    return float(np.std(turns)), float(np.mean(turns > np.deg2rad(60)))


def calculate_shape_vector(segmentation: Any, image_size: tuple[int, int]) -> np.ndarray:
    """Calculate descriptors; ``image_size`` is ``(height, width)``.

    The result order is :data:`FEATURE_NAMES`. The final entries are always
    the binary hole indicator and rim score.
    """
    height, width = map(int, image_size)
    polygons = _polygon_arrays(segmentation)
    mask = _segmentation_mask(segmentation, (height, width))
    if not mask.any():
        raise ValueError("segmentation produces an empty mask")
    ys, xs = np.where(mask)
    area = float(mask.sum())
    perimeter = float(mask_perimeter(mask))
    points = np.column_stack((xs, ys))
    hull = MultiPoint(points).convex_hull
    centered = points - points.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(np.cov(centered, rowvar=False)) if len(points) > 2 else np.zeros(2)
    elongation = float(np.sqrt(max(eigenvalues[-1], 0) / max(eigenvalues[0], 1e-12)))
    circularity = float(4 * np.pi * area / perimeter**2) if perimeter else 0.0
    solidity = float(min(1.0, area / hull.area)) if hull.area else 0.0
    distance = distance_transform_edt(mask)
    skeleton = skeletonize(mask)
    widths = 2 * distance[skeleton]
    mean_width = float(widths.mean()) if widths.size else 0.0
    width_cv = float(widths.std() / mean_width) if mean_width else 0.0
    endpoints, branchpoints = _skeleton_degrees(skeleton)
    angle_std, sharp_fraction = _smoothness_features(polygons)
    has_hole = float(bool((binary_fill_holes(mask) & ~mask).any()))
    all_coords = np.vstack(polygons) if polygons else points.astype(float)
    # measurements.rim_score expects (width, height).
    edge_score = float(rim_score(all_coords, (width, height)))
    edge_score = edge_score if np.isfinite(edge_score) else 0.0
    return np.asarray([
        area / max(height * width, 1), perimeter / max(height + width, 1),
        elongation, circularity, solidity,
        float(skeleton.sum() / mean_width) if mean_width else 0.0, width_cv,
        endpoints, branchpoints, angle_std, sharp_fraction,
        perimeter / hull.length if hull.length else 0.0, has_hole, edge_score,
    ], dtype=float)


def score_wormiformity(feature_vector: np.ndarray) -> float:
    """Return a temporary heuristic score in [0, 1]."""
    f = np.nan_to_num(np.asarray(feature_vector, dtype=float), nan=0.0, posinf=10.0)
    if f.size != len(FEATURE_NAMES):
        raise ValueError(f"expected {len(FEATURE_NAMES)} features, got {f.size}")
    reward = (1.8 * np.tanh(max(f[2] - 1.0, 0.0) / 3.0)
              + 1.4 * np.tanh(f[5] / 12.0)
              + np.exp(-0.8 * abs(f[7] - 2.0)))
    penalty = (1.6 * min(f[6], 2.0) + 0.35 * f[8] + 0.7 * f[10]
               + 0.25 * max(f[11] - 1.0, 0.0) + 2.0 * f[-2]
               + 3.0 * max(f[-1], 0.0))
    return float(np.clip(expit(reward - penalty - 0.8), 0.0, 1.0))


def calculate_wormiformity(
    coco_path: os.PathLike | str,
    debug: bool = False,
    image_path: os.PathLike | str | None = None,
):
    """Score annotations and optionally return IDs, features, polygons, and crops.

    ``image_path`` is the directory containing the files named by the COCO
    ``images`` records. When it is omitted, zero-size uint8 arrays are used as
    placeholders so that index 3 is always a list of NumPy arrays.
    """
    path = Path(coco_path)
    with path.open(encoding="utf-8") as handle:
        coco = json.load(handle)
    images = {image["id"]: image for image in coco.get("images", [])}
    ids, vectors, segmentations, crops = [], [], [], []
    image_directory = Path(image_path) if image_path is not None else None
    loaded_images: dict[Any, np.ndarray] = {}
    for annotation in coco.get("annotations", []):
        image = images.get(annotation.get("image_id"))
        if image is None or "segmentation" not in annotation:
            continue
        vector = calculate_shape_vector(annotation["segmentation"], (image["height"], image["width"]))
        annotation["wormiformity"] = score_wormiformity(vector)
        annotation["has_hole"] = bool(vector[-2])
        annotation["rim_score"] = float(vector[-1])
        if debug:
            ids.append(annotation["id"])
            vectors.append(vector)
            parts = _polygon_arrays(annotation["segmentation"])
            segmentations.append(parts[0] if len(parts) == 1 else parts)
            if image_directory is None:
                crops.append(np.empty((0, 0), dtype=np.uint8))
            else:
                image_id = annotation.get("image_id")
                if image_id not in loaded_images:
                    loaded_images[image_id] = _read_grayscale_image(
                        image_directory / image["file_name"]
                    )
                grayscale = loaded_images[image_id]
                bounds = _crop_bounds(annotation, grayscale.shape)
                left, top, right, bottom = bounds
                crops.append(grayscale[top:bottom, left:right].copy())
    with path.open("w", encoding="utf-8") as handle:
        json.dump(coco, handle, indent=2)
    if debug:
        matrix = np.vstack(vectors) if vectors else np.empty((0, len(FEATURE_NAMES)))
        return [np.asarray(ids), matrix, segmentations, crops]
    return None


def suppress_artifacts(json_path: str, settings: dict) -> dict:
    """Score COCO segmentations and retain only the requested artifact classes.

    ``worm_probability`` is the classifier's probability for ``artifact_class``.
    Annotation IDs are rebuilt consecutively; image IDs and their references
    are preserved. The input JSON is replaced only after all predictions succeed.
    """
    from artifact_classification.artifact_classifier import load_classifier

    model_path = settings["artifact_suppression_model"]
    permitted = settings["permitted_classes"]
    if isinstance(permitted, (str, bytes)) or not isinstance(permitted, (list, tuple, set)):
        raise ValueError("permitted_classes must be a collection of class IDs")
    if any(type(value) is not int or value not in range(4) for value in permitted):
        raise ValueError("permitted_classes must contain only integer IDs 0 through 3")
    permitted = set(permitted)
    model = load_classifier(model_path)
    if not hasattr(model, "predict_proba"):
        raise ValueError("artifact_suppression_model must support predict_proba")

    path = Path(json_path)
    with path.open(encoding="utf-8") as handle:
        coco = json.load(handle)
    images = {image["id"]: image for image in coco.get("images", [])}
    if len(images) != len(coco.get("images", [])):
        raise ValueError("COCO images contain duplicate IDs")

    annotations = coco.get("annotations", [])
    vectors = []
    for annotation in annotations:
        image = images.get(annotation.get("image_id"))
        if image is None:
            raise ValueError(f"annotation {annotation.get('id')} refers to a missing image")
        if "segmentation" not in annotation:
            raise ValueError(f"annotation {annotation.get('id')} has no segmentation")
        vectors.append(calculate_shape_vector(
            annotation["segmentation"], (image["height"], image["width"])
        ))

    retained = []
    counts = {class_id: 0 for class_id in range(4)}
    if vectors:
        matrix = np.vstack(vectors)
        predicted = model.predict(matrix)
        probabilities = model.predict_proba(matrix)
        classes = np.asarray(model.classes_, dtype=int)
        if (probabilities.shape != (len(vectors), len(classes)) or
                predicted.shape != (len(vectors),) or
                not np.isfinite(probabilities).all()):
            raise ValueError("Classifier returned invalid probabilities")
        class_columns = {int(class_id): column for column, class_id in enumerate(classes)}
        for annotation, vector, class_id, row in zip(annotations, vectors, predicted, probabilities):
            class_id = int(class_id)
            if class_id not in class_columns or class_id not in counts:
                raise ValueError(f"Classifier returned unexpected class {class_id}")
            counts[class_id] += 1
            if class_id not in permitted:
                continue
            annotation["shape_vector"] = vector.tolist()
            annotation["has_hole"] = bool(vector[-2])
            annotation["rim_score"] = float(vector[-1])
            annotation["artifact_class"] = class_id
            annotation["worm_probability"] = float(row[class_columns[class_id]])
            annotation.pop("wormiformity", None)
            annotation["id"] = len(retained) + 1
            retained.append(annotation)
    coco["annotations"] = retained
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(coco, handle, indent=2, allow_nan=False)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)
    return {"annotations_before": len(annotations), "annotations_after": len(retained),
            "removed": len(annotations) - len(retained), "predicted_classes": counts}


score_coco_segmentations = calculate_wormiformity


def delete_low_wormiformity(coco_path: os.PathLike | str, cutoff: float) -> int:
    """Delete annotations below the stored cutoff in place; return deletion count."""
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be between 0 and 1")
    path = Path(coco_path)
    with path.open(encoding="utf-8") as handle:
        coco = json.load(handle)
    before = len(coco.get("annotations", []))
    coco["annotations"] = [ann for ann in coco.get("annotations", [])
                           if float(ann.get("wormiformity", 0.0)) >= cutoff]
    with path.open("w", encoding="utf-8") as handle:
        json.dump(coco, handle, indent=2)
    return before - len(coco["annotations"])


def save_wormiformity_data(data: list, save_path: os.PathLike | str) -> None:
    """Atomically save debug/training data, including ragged polygons."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _looks_like_label_vector(value: Any, count: int) -> bool:
    """Distinguish legacy labels from the new (potentially ragged) crop list."""
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != count:
        return False
    return all(item is None or np.isscalar(item) for item in value)


def read_wormiformity_data(path: os.PathLike | str) -> list:
    """Read data and migrate the former 3/4-item format when necessary."""
    with Path(path).open("rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, list) or len(data) not in (3, 4, 5):
        raise ValueError("wormiformity data must be a list with 3, 4, or 5 entries")
    count = len(data[0])
    if len(data) == 3:
        data.append([np.empty((0, 0), dtype=np.uint8) for _ in range(count)])
    elif len(data) == 4:
        # Old annotated files stored their one-dimensional label vector here.
        if _looks_like_label_vector(data[3], count):
            data.insert(3, [np.empty((0, 0), dtype=np.uint8) for _ in range(count)])
    return data


def annotate_wormiformity(
    data: list,
    save_path: os.PathLike | str,
    numeric_labels: np.ndarray | None = None,
) -> list:
    """Interactively label polygons and crash-save after every answer.

    ``numeric_labels`` contains the allowed label values. Pressing ``b`` while
    annotating moves back one instance so that its label can be corrected.
    Existing callers default to the original binary labels, 0 and 1.
    """
    if numeric_labels is None:
        numeric_labels = np.asarray([0, 1])
    if not isinstance(numeric_labels, np.ndarray):
        raise TypeError("numeric_labels must be a numpy array")
    if numeric_labels.ndim != 1 or numeric_labels.size == 0:
        raise ValueError("numeric_labels must be a non-empty one-dimensional array")
    if not np.issubdtype(numeric_labels.dtype, np.number):
        raise TypeError("numeric_labels must contain numeric values")
    allowed_labels = np.asarray(numeric_labels, dtype=float)
    if not np.isfinite(allowed_labels).all():
        raise ValueError("numeric_labels must contain only finite values")
    if np.unique(allowed_labels).size != allowed_labels.size:
        raise ValueError("numeric_labels must not contain duplicate values")
    if not isinstance(data, list) or len(data) not in (3, 4, 5):
        raise ValueError("data must contain ids, features, segmentations, crops, and optional labels")
    count = len(data[0])
    if len(data) == 3:
        data.append([np.empty((0, 0), dtype=np.uint8) for _ in range(count)])
    if len(data) == 4:
        # Accept old in-memory annotated data as well as new unlabelled data.
        if _looks_like_label_vector(data[3], count):
            data.insert(3, [np.empty((0, 0), dtype=np.uint8) for _ in range(count)])
        else:
            data.append(np.full(count, np.nan, dtype=float))
    if len(data) == 5:
        data[4] = np.asarray(data[4], dtype=float)
        if data[4].shape != (count,):
            raise ValueError("label array length must match annotation ids")
    save_wormiformity_data(data, save_path)
    missing = np.flatnonzero(np.isnan(data[4]))
    if missing.size == 0:
        return data
    index = int(missing[0])
    label_prompt = "/".join(str(value) for value in numeric_labels.tolist())
    while index < count:
        parts = data[2][index]
        if isinstance(parts, np.ndarray):
            parts = [parts]
        figure, axis = plt.subplots()
        crop = data[3][index]
        polygons = [np.asarray(polygon, dtype=float) for polygon in parts]
        all_coordinates = np.vstack(polygons)
        left = max(0, int(np.floor(all_coordinates[:, 0].min())) - 10)
        top = max(0, int(np.floor(all_coordinates[:, 1].min())) - 10)
        has_crop = crop is not None and np.asarray(crop).size > 0
        if has_crop:
            axis.imshow(np.asarray(crop), cmap="gray", vmin=0, vmax=255)
        for polygon in parts:
            polygon = np.asarray(polygon, dtype=float)
            if has_crop:
                polygon = polygon - np.asarray([left, top])
            axis.fill(polygon[:, 0], polygon[:, 1], alpha=0.35)
            axis.plot(polygon[:, 0], polygon[:, 1], color="red", linewidth=1)
        axis.set_aspect("equal")
        if not has_crop:
            axis.invert_yaxis()
        axis.set_title(f"Annotation {data[0][index]} ({index + 1}/{count})")
        plt.show(block=False)
        while True:
            answer = input(
                f"Label [{label_prompt}], b for back, or q to save and quit: "
            ).strip().lower()
            if answer == "b":
                if index == 0:
                    print("Already at the first annotation.")
                else:
                    plt.close(figure)
                    index -= 1
                    break
                continue
            try:
                label = float(answer)
            except ValueError:
                label = np.nan
            if np.any(allowed_labels == label):
                data[4][index] = label
                save_wormiformity_data(data, save_path)
                remaining = np.flatnonzero(np.isnan(data[4][index + 1:]))
                index = count if remaining.size == 0 else index + 1 + int(remaining[0])
                break
            if answer in {"q", "quit", "exit"}:
                plt.close(figure)
                return data
            print(f"Please enter one of [{label_prompt}], b, or q.")
        plt.close(figure)
    return data


save_data = save_wormiformity_data
read_data = read_wormiformity_data

__all__ = [
    "FEATURE_NAMES", "calculate_shape_vector", "score_wormiformity",
    "calculate_wormiformity", "score_coco_segmentations", "suppress_artifacts",
    "delete_low_wormiformity", "annotate_wormiformity",
    "save_wormiformity_data", "read_wormiformity_data", "save_data", "read_data",
]



''' original prompt: Oi chatty mate, I need a function that scores coco segmentations based on their shape. I want you to look and adapt wormiformity.py in the code folder to the following instructions:  The parent function should take the path to a cocofile and iterate over all contained segmentations. Each segmentation should be subjected to function calculate_shape_vector. This function takes the segmentation, the original image size as input and then calculates shape descriptors (choose descriptors that help to identify wormshaped objects, look at the metrics present in the file and adapt if necessary), metrics related to the smoothness of the polygon. The last two digits in the shape vector are 0 or 1 if the shape has a whole inside and the rim_score. (can be imported: from measurements import rim_score). 
If the input argument debug = True then: 
all the feature vectors are vertically concatenated and stored in a numpy array. The numpy array is then saved output variable data (list) at index 1. It also contains at index 0 a numpy array of the corresponding annotation indentifiers and at index 2 the segmentations (probably as list of numpy arrays. Convert the segmenetation annotations into n x 2 array, original annotations are x,y,visibility format). 
in any case the feature vector is then handed over to the function score_wormiformity that scores the feature vector between 0 and 1 (return argument). Now make something up that returns a value between 0 and 1, a dummy function. Anything that you think could separate fragments of incomplete worms from full worms, given the metrics you chose before. I will later replace it by a classifier-based algorithm.  Save the return argument from the function as the property wormiformity in the annotation in the json file. Also save the the values of rim_score (last digit of feature vector) and hole true or false (last but one value in the feature vector), in the annotation (properties: rim_score and has_hole). 
Also include a function that allows deleting annoations that are below a certain wormiformity score. The function takes the path to the cocofile and cut-off value as input and then iterates over all the instances and deletes any annotation below the wormiformity cut off. 
Can u please also provide a function (annotate_wormiformity) that also lets me iterate over the debug output from before. It takes the list with the ids, feature vectors,  segmentations, and a save path for the output argument of this function as input. Then it plots the segmentation and asks the user to provide a numeric label (0 and 1) for each segmentation. This label is then stored in a numpy array which is then saved at the index 3 of the list.  This will allow me to train a classifier. Can u also include functions that save and read these lists. Can u also make it crash save: So when the input list has only 3 members, it assumes that no annotation has been performed it instantiates an array full of  nan values. if the input list has four members it starts at first nan to iterate. Can u make the read function accessible from outside the function please. The conda environment that can run the code is called worm_analytic_suite. You find an example json file in the subfolder examples (merged_sets.json). '''
