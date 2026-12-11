#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 18 14:28:19 2026

@author: wormulon
"""



import os,json, copy, random,shutil,yaml
import cv2
from pathlib import Path
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d


def _polygon_area(poly):
    """Return the absolute shoelace area of one flat COCO polygon."""
    coords = np.asarray(poly, dtype=float)
    if coords.size < 6 or coords.size % 2:
        return 0.0
    coords = coords.reshape(-1, 2)
    x, y = coords[:, 0], coords[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) * 0.5)


def _segmentation_area(segmentation):
    """Return the combined area of all polygon components in a segmentation."""
    if not isinstance(segmentation, list):
        return 0.0
    return sum(_polygon_area(poly) for poly in segmentation)


def smooth_and_interpolate_coco(coco_path, params):
    """
    Smooth and interpolate all polygon segmentations in a COCO file.

    Parameters
    ----------
    coco_path : str
        Path to COCO JSON file.

    params : dict
        {
            "smoothing": {
                "enabled": True,
                "sigma": 2.0
            },
            "interpolation": {
                "mode": "fixed_points",   # fixed_points, fixed_density, dynamic_density
                "num_points": 200,        # used if mode == fixed_points
                "density": 0.1,           # used if mode == fixed_density
                "base_density": 0.075,    # density at the 95th-percentile area
                "scaling_coefficient": 1  # exponent for inverse-area scaling
            },
            "output_path": None  # optional new file path
        }
    """

    with open(coco_path, "r") as f:
        coco = json.load(f)

    smoothing_enabled = params.get("smoothing", {}).get("enabled", False)
    sigma = params.get("smoothing", {}).get("sigma", 2.0)

    interp_mode = params.get("interpolation", {}).get("mode", "fixed_points")
    num_points = params.get("interpolation", {}).get("num_points", 200)
    density = params.get("interpolation", {}).get("density", 0.1)
    base_density = params.get("interpolation", {}).get("base_density", 0.075)
    scaling_coefficient = params.get("interpolation", {}).get("scaling_coefficient", 1.0)

    valid_modes = {"fixed_points", "fixed_density", "dynamic_density"}
    if interp_mode not in valid_modes:
        raise ValueError(
            "Interpolation mode must be 'fixed_points', 'fixed_density', or 'dynamic_density'"
        )

    reference_area = None
    annotation_areas = {}
    if interp_mode == "dynamic_density":
        if base_density <= 0:
            raise ValueError("base_density must be greater than zero")
        if scaling_coefficient < 0:
            raise ValueError("scaling_coefficient must be zero or greater")
        for index, annotation in enumerate(coco.get("annotations", [])):
            area = _segmentation_area(annotation.get("segmentation"))
            if area > 0:
                annotation_areas[index] = area
        if not annotation_areas:
            raise ValueError("dynamic_density requires at least one positive-area polygon segmentation")
        reference_area = float(np.percentile(list(annotation_areas.values()), 95))

    for annotation_index, ann in enumerate(coco["annotations"]):
        if "segmentation" not in ann:
            continue

        # Skip RLE masks
        if not isinstance(ann["segmentation"], list):
            continue

        polygons = ann["segmentation"]

        new_polygons = []

        for poly in polygons:
            coords = np.array(poly).reshape(-1, 2)

            # Ensure closed polygon
            if not np.allclose(coords[0], coords[-1]):
                coords = np.vstack([coords, coords[0]])

            x = coords[:, 0]
            y = coords[:, 1]

            # --------------------------------
            # SMOOTHING
            # --------------------------------
            if smoothing_enabled:
                x = gaussian_filter1d(x, sigma=sigma, mode='wrap')
                y = gaussian_filter1d(y, sigma=sigma, mode='wrap')

            smoothed = np.column_stack([x, y])

            # --------------------------------
            # ARC LENGTH PARAMETRIZATION
            # --------------------------------
            deltas = np.diff(smoothed, axis=0)
            seg_lengths = np.sqrt((deltas ** 2).sum(axis=1))
            cumulative = np.insert(np.cumsum(seg_lengths), 0, 0)
            total_length = cumulative[-1]

            if total_length == 0:
                continue

            # --------------------------------
            # INTERPOLATION MODE
            # --------------------------------
            if interp_mode == "fixed_points":
                target_n = num_points

            elif interp_mode == "fixed_density":
                target_n = max(int(total_length * density), 10)

            else:  # dynamic_density
                worm_area = annotation_areas.get(annotation_index)
                if worm_area is None:
                    continue
                effective_density = base_density * (
                    reference_area / worm_area
                ) ** scaling_coefficient
                target_n = max(int(total_length * effective_density), 10)

            new_distances = np.linspace(0, total_length, target_n)

            new_x = np.interp(new_distances, cumulative, x)
            new_y = np.interp(new_distances, cumulative, y)

            new_coords = np.column_stack([new_x, new_y]).flatten().tolist()
            new_polygons.append(new_coords)

        ann["segmentation"] = new_polygons

    # --------------------------------
    # SAVE
    # --------------------------------
    output_path = params.get("output_path")
    if output_path is None:
        output_path = coco_path

    with open(output_path, "w") as f:
        json.dump(coco, f)

    print(f"Updated COCO file saved to: {output_path}")




def inspect_and_verify_coco(
    coco_json_path,
    delete_invalid=False,
    shrink_keypoints=False,
):
    """
    Inspects and verifies a COCO annotation file.

    Parameters
    ----------
    coco_json_path : str
        Path to COCO json file.

    delete_invalid : bool
        If True, removes annotations missing segmentation or keypoints.
        If False, only flags them.

    shrink_keypoints : bool
        If True, keeps only first and last keypoint (x,y,v triplets).

    Returns
    -------
    None
        Saves a verified JSON file with suffix '_verified.json'.
    """

    with open(coco_json_path, "r") as f:
        coco = json.load(f)

    annotations = coco.get("annotations", [])
    verified_annotations = []
    seen = set()
    removed_count = 0
    flagged_count = 0
    duplicate_count = 0

    for ann in annotations:
        ann_copy = copy.deepcopy(ann)

        # ---------- Check required fields ----------
        has_seg = "segmentation" in ann_copy and ann_copy["segmentation"]
        has_kp = "keypoints" in ann_copy and ann_copy["keypoints"]

        if not (has_seg and has_kp):
            flagged_count += 1
            print(f"[FLAGGED] Annotation ID {ann_copy.get('id')} missing segmentation or keypoints")

            if delete_invalid:
                removed_count += 1
                continue

        # ---------- Shrink keypoints ----------
        if shrink_keypoints and has_kp:
            kps = ann_copy["keypoints"]
            if len(kps) >= 6:  # at least 2 keypoints (x,y,v)
                first = kps[:3]
                last = kps[-3:]
                ann_copy["keypoints"] = first + last
                ann_copy["num_keypoints"] = 2

        # ---------- Detect duplicates ----------
        key = (
            ann_copy.get("image_id"),
            ann_copy.get("category_id"),
            tuple(ann_copy.get("bbox", [])),
            str(ann_copy.get("segmentation")),
            tuple(ann_copy.get("keypoints", [])),
        )

        if key in seen:
            duplicate_count += 1
            print(f"[DUPLICATE] Annotation ID {ann_copy.get('id')}")
            continue

        seen.add(key)
        verified_annotations.append(ann_copy)

    # Replace annotations
    coco["annotations"] = verified_annotations

    # ---------- Save new file ----------
    base, ext = os.path.splitext(coco_json_path)
    new_path = f"{base}_verified{ext}"

    with open(new_path, "w") as f:
        json.dump(coco, f, indent=4)

    print("\n===== COCO INSPECTION COMPLETE =====")
    print(f"Original annotations: {len(annotations)}")
    print(f"Verified annotations: {len(verified_annotations)}")
    print(f"Duplicates removed: {duplicate_count}")
    print(f"Flagged missing entries: {flagged_count}")
    if delete_invalid:
        print(f"Deleted invalid entries: {removed_count}")
    print(f"Saved verified file to: {new_path}")

def split_coco_annotations(
    input_json,
    output_train_json,
    output_val_json,
    train_ratio=0.8,
    seed=42
):
    random.seed(seed)

    # Load COCO file
    with open(input_json, 'r') as f:
        coco = json.load(f)

    images = coco['images']
    annotations = coco['annotations']
    categories = coco['categories']

    # Shuffle images
    random.shuffle(images)

    # Split images
    split_index = int(len(images) * train_ratio)
    train_images = images[:split_index]
    val_images = images[split_index:]

    # Get image IDs
    train_image_ids = set(img['id'] for img in train_images)
    val_image_ids = set(img['id'] for img in val_images)

    # Split annotations by image_id
    train_annotations = [
        ann for ann in annotations if ann['image_id'] in train_image_ids
    ]
    val_annotations = [
        ann for ann in annotations if ann['image_id'] in val_image_ids
    ]

    # Create output dicts
    train_coco = {
        "images": train_images,
        "annotations": train_annotations,
        "categories": categories
    }

    val_coco = {
        "images": val_images,
        "annotations": val_annotations,
        "categories": categories
    }

    # Save files
    with open(output_train_json, 'w') as f:
        json.dump(train_coco, f, indent=4)

    with open(output_val_json, 'w') as f:
        json.dump(val_coco, f, indent=4)

    print(f"Train images: {len(train_images)}, annotations: {len(train_annotations)}")
    print(f"Val images: {len(val_images)}, annotations: {len(val_annotations)}")




def convert_coco_json(
    src_img_dir,
    json_path,
    images_dir,
    output_dir,
    base_dir,
    use_segments=True,
    use_keypoints=False,
    copy_images=True,
    label = ''
):
    """
    Convert COCO JSON to YOLO format and optionally copy images, 
    then generate YOLO dataset YAML file in base_dir.

    Parameters
    ----------
    src_img_dir : str
        Directory of original images
    json_path : str
        Path to COCO json file
    images_dir : str
        Directory where YOLO images will be stored
    output_dir : str
        Directory where YOLO labels will be stored
    base_dir : str
        Base folder where the dataset.yaml will be saved
    use_segments : bool
        Use segmentation polygons
    use_keypoints : bool
        Use keypoints
    copy_images : bool
        Copy images into YOLO image folder
    """

    with open(json_path) as f:
        data = json.load(f)

    src_img_dir = Path(src_img_dir)
    output_dir = Path(output_dir)
    images_dir = Path(images_dir)
    base_dir = Path(base_dir)

    os.makedirs(output_dir, exist_ok=True)

    # Create corresponding images directory
    if copy_images:
        images_output_dir = Path(images_dir)
        os.makedirs(images_output_dir, exist_ok=True)

    # Map image_id → image info
    images = {img["id"]: img for img in data["images"]}

    # Map image_id → annotations
    anns = defaultdict(list)
    for ann in data["annotations"]:
        anns[ann["image_id"]].append(ann)

    # Category mapping
    categories = {cat["id"]: i for i, cat in enumerate(data["categories"])}
    class_names = [cat["name"] for cat in data["categories"]]

    print("Category mapping:")
    for cat in data["categories"]:
        print(f"{cat['name']} → {categories[cat['id']]}")

    for img_id, img_info in images.items():

        file_name = img_info["file_name"]
        width = img_info["width"]
        height = img_info["height"]

        label_path = output_dir / (Path(file_name).stem + ".txt")
        lines = []

        for ann in anns[img_id]:

            cls = categories[ann["category_id"]]
            x, y, w, h = ann["bbox"]

            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w /= width
            h /= height

            if use_keypoints and "keypoints" in ann:

                keypoints = ann["keypoints"]
                kpts_out = []

                for i in range(0, len(keypoints), 3):
                    kx = keypoints[i] / width
                    ky = keypoints[i + 1] / height
                    kv = keypoints[i + 2]
                    kpts_out.extend([kx, ky, kv])

                line = [cls, x_center, y_center, w, h] + kpts_out

            elif use_segments and "segmentation" in ann:

                segments = ann["segmentation"]

                for seg in segments:
                    seg_norm = []
                    for i in range(0, len(seg), 2):
                        px = seg[i] / width
                        py = seg[i + 1] / height
                        seg_norm.extend([px, py])

                    line = [cls] + seg_norm
                    lines.append(" ".join(map(str, line)))
                continue

            else:
                line = [cls, x_center, y_center, w, h]

            lines.append(" ".join(map(str, line)))

        with open(label_path, "w") as f:
            if lines:
                f.write("\n".join(lines))

        # ---------- Copy image ----------
        if copy_images:

            src_img = src_img_dir / file_name
            dst_img = images_output_dir / file_name

            if src_img.exists():
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)
            else:
                print(f"[WARNING] Missing image: {src_img}")

    # ---- Generate dataset.yaml ----
    yamlname = label + "dataset.yaml"
    yaml_path = base_dir / yamlname
    yaml_data = {
        "train": str(Path(images_dir) / ""),
        "val": str(Path(images_dir) / ""),
        "nc": len(class_names),
        "names": class_names
    }

    with open(yaml_path, "w") as f:
        yaml.dump(yaml_data, f)

    print(f"\nConversion complete → {output_dir}")
    print(f"YOLO dataset YAML saved → {yaml_path}")
    



def yolo_to_coco_adapter(
    image_name,
    yolo_result,
    json_path,
    largest_component=True
):
    """
    Convert Ultralytics YOLO result object to COCO format and append to JSON.

    Parameters
    ----------
    image_name : str
        Image filename.

    yolo_result : ultralytics.engine.results.Results
        YOLO result object.

    json_path : str or pathlib.Path
        Path to the COCO JSON file.

    largest_component : bool, optional
        If True, segmentation masks are cleaned by retaining only the
        largest connected pixel component for each instance.

        If False, the original YOLO polygon (masks.xy) is used directly.

    Notes
    -----
    When largest_component=True, the operation is performed on the
    pixel-level binary mask (masks.data), NOT on masks.xy. This makes
    it possible to remove disconnected segmentation artifacts before
    converting the mask to a COCO polygon.
    """

    json_path = Path(json_path)

    # ------------------------------------------------------------
    # 1️⃣ Load or create COCO structure
    # ------------------------------------------------------------
    if not json_path.exists():
        print(f"[INFO] COCO file not found. Creating new file at {json_path}")

        coco_data = {
            "images": [],
            "annotations": [],
            "categories": []
        }

        json_path.parent.mkdir(parents=True, exist_ok=True)

    else:
        with open(json_path, "r") as f:
            coco_data = json.load(f)

    # ------------------------------------------------------------
    # 2️⃣ Image ID handling
    # ------------------------------------------------------------
    existing_images = {
        img["file_name"]: img
        for img in coco_data["images"]
    }

    height, width = yolo_result.orig_shape

    if image_name in existing_images:

        image_id = existing_images[image_name]["id"]

    else:

        existing_ids = [
            img["id"]
            for img in coco_data["images"]
        ]

        image_id = max(existing_ids) + 1 if existing_ids else 1

        coco_data["images"].append({
            "id": image_id,
            "file_name": image_name,
            "width": int(width),
            "height": int(height)
        })

    # ------------------------------------------------------------
    # 3️⃣ Sync categories
    # ------------------------------------------------------------
    model_names = yolo_result.names

    existing_cat_ids = {
        cat["id"]
        for cat in coco_data["categories"]
    }

    for class_id, class_name in model_names.items():

        if class_id not in existing_cat_ids:

            coco_data["categories"].append({
                "id": int(class_id),
                "name": class_name,
                "supercategory": "none"
            })

    # ------------------------------------------------------------
    # 4️⃣ Annotation ID handling
    # ------------------------------------------------------------
    existing_ann_ids = [
        ann["id"]
        for ann in coco_data["annotations"]
    ]

    next_ann_id = (
        max(existing_ann_ids) + 1
        if existing_ann_ids
        else 1
    )

    # ------------------------------------------------------------
    # 5️⃣ Add detections
    # ------------------------------------------------------------
    boxes = yolo_result.boxes
    masks = yolo_result.masks
    keypoints = yolo_result.keypoints

    if boxes is not None:

        xyxy = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        for i in range(len(xyxy)):

            x_min, y_min, x_max, y_max = xyxy[i]

            # ----------------------------------------------------
            # Detect normalization (0-1)
            # ----------------------------------------------------
            if max(xyxy[i]) <= 1.0:

                x_min *= width
                x_max *= width
                y_min *= height
                y_max *= height

            box_w = x_max - x_min
            box_h = y_max - y_min

            annotation = {
                "id": next_ann_id,
                "image_id": image_id,
                "category_id": int(classes[i]),
                "bbox": [
                    float(x_min),
                    float(y_min),
                    float(box_w),
                    float(box_h)
                ],
                "area": float(box_w * box_h),
                "iscrowd": 0,
                "score": float(confs[i])
            }

            # ----------------------------------------------------
            # Masks / segmentation
            # ----------------------------------------------------
            if masks is not None:

                # =================================================
                # OPTION 1:
                # Original YOLO polygon
                # =================================================
                if not largest_component:

                    if masks.xy is not None:

                        polygon = masks.xy[i].copy()

                        # Check normalization
                        if np.max(polygon) <= 1.0:

                            polygon[:, 0] *= width
                            polygon[:, 1] *= height

                        annotation["segmentation"] = [
                            polygon.flatten().tolist()
                        ]

                # =================================================
                # OPTION 2:
                # Keep only largest connected component
                # =================================================
                else:
                    print('######################################')
                    print('CONNECTED COMPONENTS!!!!!!!!!!!!!!!!!')
                    print('######################################')
                    # Get pixel-level mask
                    mask = masks.data[i].cpu().numpy()

                    # ------------------------------------------------
                    # Convert to binary mask
                    # ------------------------------------------------
                    mask = (mask > 0.5).astype(np.uint8)

                    # ------------------------------------------------
                    # Resize to original image dimensions if needed
                    # ------------------------------------------------
                    if (
                        mask.shape[0] != height
                        or mask.shape[1] != width
                    ):

                        mask = cv2.resize(
                            mask,
                            (int(width), int(height)),
                            interpolation=cv2.INTER_NEAREST
                        )

                    # ------------------------------------------------
                    # Find connected components
                    #
                    # connectivity=8 means diagonal pixels are
                    # considered part of the same component.
                    # ------------------------------------------------
                    num_labels, labels, stats, _ = (
                        cv2.connectedComponentsWithStats(
                            mask,
                            connectivity=8
                        )
                    )

                    # ------------------------------------------------
                    # Ignore background (label 0)
                    # ------------------------------------------------
                    if num_labels > 1:

                        component_areas = stats[1:, cv2.CC_STAT_AREA]

                        # Index in the full label array
                        largest_label = (
                            np.argmax(component_areas) + 1
                        )

                        # Keep only largest component
                        largest_mask = (
                            labels == largest_label
                        ).astype(np.uint8)

                        # ------------------------------------------------
                        # Extract external contour
                        # ------------------------------------------------
                        contours, _ = cv2.findContours(
                            largest_mask,
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE
                        )

                        if len(contours) > 0:

                            # In principle there should be one contour,
                            # but select the largest as an additional
                            # safety measure.
                            contour = max(
                                contours,
                                key=cv2.contourArea
                            )

                            # Remove singleton / degenerate contours
                            if len(contour) >= 3:

                                polygon = (
                                    contour.reshape(-1, 2)
                                    .astype(float)
                                )

                                annotation["segmentation"] = [
                                    polygon.flatten().tolist()
                                ]

                    else:

                        # No foreground pixels
                        annotation["segmentation"] = []

            # ----------------------------------------------------
            # Keypoints
            # ----------------------------------------------------
            if keypoints is not None:

                kpts = keypoints.xy[i].cpu().numpy()

                if np.max(kpts) <= 1.0:

                    kpts[:, 0] *= width
                    kpts[:, 1] *= height

                # COCO expects [x,y,v] triplets
                # YOLO gives only x,y → set visibility = 2
                kpt_list = []

                for x, y in kpts:

                    kpt_list.extend([
                        float(x),
                        float(y),
                        2
                    ])

                annotation["keypoints"] = kpt_list
                annotation["num_keypoints"] = len(kpts)

            # ----------------------------------------------------
            # Add annotation
            # ----------------------------------------------------
            coco_data["annotations"].append(annotation)

            next_ann_id += 1

    # ------------------------------------------------------------
    # 6️⃣ Save JSON
    # ------------------------------------------------------------
    with open(json_path, "w") as f:

        json.dump(
            coco_data,
            f,
            indent=4
        )

    print(
        f"[SUCCESS] COCO file updated at {json_path}"
    )



# =============================================================================
#  Keypoint adapter
# =============================================================================


"""
Convert a custom COCO keypoint dataset into Ultralytics YOLO Pose format.

Expected COCO annotation:
    {
        "images": [
            {
                "id": 1,
                "file_name": "image001.png",
                "width": 1280,
                "height": 1280
            },
            ...
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [x, y, width, height],
                "keypoints": [
                    head_x, head_y, head_visibility,
                    tail_x, tail_y, tail_visibility
                ],
                ...
            }
        ],
        "categories": [
            {
                "id": 1,
                "name": "worm"
            }
        ]
    }

Output:
    output/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── dataset.yaml

YOLO pose label format:
    class cx cy w h
    kp1_x kp1_y kp1_visibility
    kp2_x kp2_y kp2_visibility

All coordinates are normalized to [0, 1].
"""




def load_coco(json_path: Path) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def convert_bbox(bbox, img_width, img_height):
    """
    COCO:
        [x_min, y_min, width, height]

    YOLO:
        [cx, cy, width, height]
    """

    x, y, w, h = bbox

    # Convert to center coordinates.
    cx = x + w / 2.0
    cy = y + h / 2.0

    # Normalize.
    cx /= img_width
    cy /= img_height
    w /= img_width
    h /= img_height

    return (
        clamp(cx),
        clamp(cy),
        clamp(w),
        clamp(h),
    )


def convert_keypoints(keypoints, img_width, img_height):
    
    
    NUM_KEYPOINTS = 2
    KEYPOINT_NAMES = ["head", "tail"]

    """
    COCO keypoints:
        [x, y, visibility, x, y, visibility, ...]

    YOLO pose:
        [x_norm, y_norm, visibility, ...]

    Visibility follows the COCO convention:
        0 = not labeled
        1 = labeled but not visible
        2 = labeled and visible
    """

    expected_length = NUM_KEYPOINTS * 3

    if len(keypoints) != expected_length:
        raise ValueError(
            f"Expected {expected_length} keypoint values "
            f"for {NUM_KEYPOINTS} keypoints, got {len(keypoints)}"
        )

    output = []

    for i in range(NUM_KEYPOINTS):
        x = float(keypoints[i * 3])
        y = float(keypoints[i * 3 + 1])
        visibility = float(keypoints[i * 3 + 2])

        # Normalize coordinates.
        x /= img_width
        y /= img_height

        output.extend([
            clamp(x),
            clamp(y),
            visibility,
        ])

    return output


def make_output_dirs(output_dir: Path):
    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)




def write_dataset_yaml(
    output_dir: Path,
    categories: list,
):
    """
    Write Ultralytics dataset YAML.

    For this dataset we expect one class: worm.
    """

    names = {
        index: category["name"]
        for index, category in enumerate(categories)
    }

    yaml_lines = [
        "# Ultralytics YOLO pose dataset",
        "",
        f"path: {output_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        "# Two keypoints: head and tail",
        "kpt_shape: [2, 3]",
        "",
        "# Head/tail have semantic identities.",
        "# They should NOT be swapped during horizontal flipping.",
        "flip_idx: [0, 1]",
        "",
        "names:",
    ]

    for index, name in names.items():
        yaml_lines.append(f"  {index}: {name}")

    yaml_lines.extend([
        "",
        "kpt_names:",
    ])

    for index in names:
        yaml_lines.append(f"  {index}:")
        yaml_lines.append("    - head")
        yaml_lines.append("    - tail")

    yaml_path = output_dir / "dataset.yaml"

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")

    print(f"\nDataset YAML written to:")
    print(f"  {yaml_path}")


def build_category_mapping(train_coco, val_coco, collapse_classes=False):
    """
    Build a category_id -> contiguous YOLO class mapping
    from both JSON files.

    If collapse_classes=True, every COCO category maps to YOLO
    class 0 ("worm").

    COCO category IDs are allowed to be arbitrary integers.
    YOLO class IDs must be contiguous starting at zero.
    """

    categories_by_id = {}

    for coco in (train_coco, val_coco):
        for category in coco.get("categories", []):
            category_id = category["id"]

            if category_id in categories_by_id:
                existing_name = categories_by_id[category_id]["name"]

                if existing_name != category["name"]:
                    raise ValueError(
                        f"Category ID {category_id} has conflicting names: "
                        f"{existing_name!r} vs {category['name']!r}"
                    )

            categories_by_id[category_id] = category

    if collapse_classes:
        # Collapse every COCO category into one YOLO class.
        # All biological stages/classes become:
        #     YOLO class 0 = worm
        category_mapping = {
            category_id: 0
            for category_id in categories_by_id
        }

        categories = [
            {
                "id": 0,
                "name": "worm",
            }
        ]

        return category_mapping, categories

    categories = sorted(
        categories_by_id.values(),
        key=lambda c: c["id"],
    )

    category_mapping = {
        category["id"]: index
        for index, category in enumerate(categories)
    }

    return category_mapping, categories

def process_split(
    json_path: Path,
    images_dir: Path,
    output_dir: Path,
    split: str,
    category_mapping: dict,
    skip_unannotated: bool = False,
):
    print(f"\nProcessing {split}: {json_path}")

    coco = load_coco(json_path)

    images = {
        img["id"]: img
        for img in coco["images"]
    }

    annotations_by_image = defaultdict(list)

    for ann in coco["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)

    copied_images = 0
    written_annotations = 0
    skipped_annotations = 0
    skipped_images = 0

    for image_id, image_info in images.items():

        file_name = image_info["file_name"]
        img_width = image_info["width"]
        img_height = image_info["height"]

        # --------------------------------------------------------
        # Get ALL annotations belonging to this image.
        #
        # This may include:
        #   - bounding boxes
        #   - segmentations
        #   - keypoints
        #   - etc.
        # --------------------------------------------------------

        image_annotations = annotations_by_image.get(
            image_id,
            [],
        )

        # --------------------------------------------------------
        # IMPORTANT:
        #
        # If skip_unannotated=True, we require the image to have
        # at least ONE annotation containing actual keypoints.
        #
        # Annotations containing only:
        #   bbox
        #   segmentation
        #
        # are NOT sufficient.
        #
        # keypoints=None
        # keypoints=[]
        #
        # are also treated as missing keypoints.
        # --------------------------------------------------------

        if skip_unannotated:

            has_keypoint_annotation = False

            for ann in image_annotations:

                keypoints = ann.get("keypoints")

                if (
                    keypoints is not None
                    and len(keypoints) > 0
                ):
                    has_keypoint_annotation = True
                    break

            if not has_keypoint_annotation:

                skipped_images += 1

                print(
                    f"  Skipping image without keypoints: "
                    f"{file_name}"
                )

                continue

        # --------------------------------------------------------
        # Validate source image
        # --------------------------------------------------------

        source_image = images_dir / file_name

        if not source_image.exists():
            raise FileNotFoundError(
                f"Image referenced by COCO JSON does not exist:\n"
                f"  {source_image}"
            )

        # --------------------------------------------------------
        # Copy image
        #
        # This happens ONLY after the keypoint check above.
        # --------------------------------------------------------

        output_image_name = Path(file_name).name

        destination_image = (
            output_dir
            / "images"
            / split
            / output_image_name
        )

        shutil.copy2(
            source_image,
            destination_image,
        )

        copied_images += 1

        # --------------------------------------------------------
        # Create corresponding label path
        # --------------------------------------------------------

        label_name = destination_image.stem + ".txt"

        label_path = (
            output_dir
            / "labels"
            / split
            / label_name
        )

        yolo_lines = []

        # --------------------------------------------------------
        # Convert annotations
        # --------------------------------------------------------

        for ann in image_annotations:

            category_id = ann["category_id"]

            if category_id not in category_mapping:

                print(
                    f"WARNING: unknown category_id={category_id}; "
                    f"skipping annotation {ann.get('id')}"
                )

                skipped_annotations += 1
                continue

            # ----------------------------------------------------
            # Bounding box
            # ----------------------------------------------------

            bbox = ann.get("bbox")

            if bbox is None or len(bbox) != 4:

                print(
                    f"WARNING: invalid bbox in annotation "
                    f"{ann.get('id')}; skipping"
                )

                skipped_annotations += 1
                continue

            x, y, w, h = map(float, bbox)

            if w <= 0 or h <= 0:

                print(
                    f"WARNING: non-positive bbox in annotation "
                    f"{ann.get('id')}; skipping"
                )

                skipped_annotations += 1
                continue

            cx, cy, w_norm, h_norm = convert_bbox(
                bbox,
                img_width,
                img_height,
            )

            # ----------------------------------------------------
            # Keypoints
            # ----------------------------------------------------

            keypoints = ann.get("keypoints")

            if keypoints is None or len(keypoints) == 0:

                print(
                    f"WARNING: annotation {ann.get('id')} "
                    f"has no keypoints; skipping"
                )

                skipped_annotations += 1
                continue

            try:

                yolo_keypoints = convert_keypoints(
                    keypoints,
                    img_width,
                    img_height,
                )

            except ValueError as exc:

                print(
                    f"WARNING: annotation {ann.get('id')}: "
                    f"{exc}; skipping"
                )

                skipped_annotations += 1
                continue

            # ----------------------------------------------------
            # YOLO class
            # ----------------------------------------------------

            class_id = category_mapping[category_id]

            values = [
                class_id,
                cx,
                cy,
                w_norm,
                h_norm,
                *yolo_keypoints,
            ]

            line = (
                f"{values[0]} "
                + " ".join(
                    f"{v:.6f}"
                    for v in values[1:]
                )
            )

            yolo_lines.append(line)

            written_annotations += 1

        # --------------------------------------------------------
        # IMPORTANT SAFETY CHECK
        #
        # It is possible that the image technically contained
        # a keypoints field, but that annotation was invalid:
        #
        #   - wrong number of keypoint values
        #   - invalid data
        #   - invalid bbox
        #
        # If skip_unannotated=True and NONE of the annotations
        # survived conversion, remove the copied image instead
        # of leaving an image with an empty YOLO label.
        # --------------------------------------------------------

        if skip_unannotated and not yolo_lines:

            print(
                f"  Removing image because no valid YOLO "
                f"pose annotations could be created: "
                f"{file_name}"
            )

            if destination_image.exists():
                destination_image.unlink()

            if label_path.exists():
                label_path.unlink()

            skipped_images += 1

            continue

        # --------------------------------------------------------
        # Write label file
        # --------------------------------------------------------

        with open(
            label_path,
            "w",
            encoding="utf-8",
        ) as f:
            f.write(
                "\n".join(yolo_lines)
            )

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    print(
        f"  Images copied:       {copied_images}"
    )

    print(
        f"  Images skipped:      {skipped_images}"
    )

    print(
        f"  Annotations written: {written_annotations}"
    )

    print(
        f"  Annotations skipped: {skipped_annotations}"
    )



def convert_coco_to_yolo_pose(
    images_dir,
    train_json,
    val_json,
    output_dir,
    collapse_classes=False,
    class_mapping=None,
    skip_unannotated=False,
):
    """
    Convert COCO keypoint annotations to Ultralytics YOLO pose format.

    Class modes
    -----------
    1. collapse_classes=True:
       All COCO categories become one YOLO class.

    2. class_mapping=None and collapse_classes=False:
       One-to-one mapping. Every COCO category becomes a YOLO class.

    3. class_mapping=dict:
       Custom mapping. Multiple COCO categories can be grouped
       into a single YOLO class.

       Example:
           class_mapping = {
               "L1": "small_worm",
               "L2": "small_worm",
               "L3": "large_worm",
               "L4": "large_worm",
               "Adult": "adult",
           }

       COCO category names are mapped to YOLO class names.

    Parameters
    ----------
    images_dir : str or Path
        Directory containing original images.

    train_json : str or Path
        COCO training annotations.

    val_json : str or Path
        COCO validation annotations.

    output_dir : str or Path
        Output YOLO dataset directory.

    collapse_classes : bool, default=False
        If True, all categories are mapped to class 0 ("worm").

    class_mapping : dict, optional
        Dictionary mapping COCO category names to YOLO class names.
        If supplied, it takes precedence over one-to-one mapping.
        Every COCO category must be included.

    skip_unannotated : bool, default=False
        If True, images without valid pose annotations are excluded.

    Notes
    -----
    The original COCO JSON files are never modified.
    """

    from pathlib import Path

    images_dir = Path(images_dir)
    train_json = Path(train_json)
    val_json = Path(val_json)
    output_dir = Path(output_dir)

    # ------------------------------------------------------------
    # Validate paths
    # ------------------------------------------------------------

    if not images_dir.exists():
        raise FileNotFoundError(images_dir)

    if not train_json.exists():
        raise FileNotFoundError(train_json)

    if not val_json.exists():
        raise FileNotFoundError(val_json)

    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # Load COCO files
    # ------------------------------------------------------------

    train_coco = load_coco(train_json)
    val_coco = load_coco(val_json)

    # ------------------------------------------------------------
    # Collect categories from both splits
    # ------------------------------------------------------------

    categories_by_id = {}

    for coco in (train_coco, val_coco):
        for category in coco["categories"]:

            category_id = category["id"]

            if category_id in categories_by_id:
                previous = categories_by_id[category_id]

                if previous["name"] != category["name"]:
                    raise ValueError(
                        f"Category ID {category_id} has "
                        "different names between JSON files."
                    )
            else:
                categories_by_id[category_id] = category

    categories = sorted(
        categories_by_id.values(),
        key=lambda c: c["id"],
    )

    coco_names = {
        category["name"]
        for category in categories
    }

    # ------------------------------------------------------------
    # Build COCO → YOLO mapping
    # ------------------------------------------------------------

    if collapse_classes:

        if class_mapping is not None:
            raise ValueError(
                "Use either collapse_classes=True or "
                "class_mapping, not both."
            )

        yolo_names = ["worm"]

        category_mapping = {
            category["id"]: 0
            for category in categories
        }

    elif class_mapping is not None:

        # Validate dictionary keys
        missing = coco_names - set(class_mapping.keys())
        extra = set(class_mapping.keys()) - coco_names

        if missing:
            raise ValueError(
                "Missing COCO categories in class_mapping: "
                f"{sorted(missing)}"
            )

        if extra:
            raise ValueError(
                "Unknown category names in class_mapping: "
                f"{sorted(extra)}"
            )

        # Preserve the order in which YOLO classes first appear
        yolo_names = list(dict.fromkeys(
            class_mapping[c["name"]]
            for c in categories
        ))

        yolo_name_to_id = {
            name: index
            for index, name in enumerate(yolo_names)
        }

        category_mapping = {
            category["id"]: yolo_name_to_id[
                class_mapping[category["name"]]
            ]
            for category in categories
        }

    else:

        # One-to-one mapping
        yolo_names = [
            category["name"]
            for category in categories
        ]

        category_mapping = {
            category["id"]: index
            for index, category in enumerate(categories)
        }

    # ------------------------------------------------------------
    # Create YOLO category list for dataset YAML
    # ------------------------------------------------------------

    yolo_categories = [
        {
            "id": index,
            "name": name,
        }
        for index, name in enumerate(yolo_names)
    ]

    # ------------------------------------------------------------
    # Print mapping information
    # ------------------------------------------------------------

    print("COCO → YOLO Pose conversion")
    print("=" * 60)

    if collapse_classes:
        print("\nClass mode: COLLAPSED")

    elif class_mapping is not None:
        print("\nClass mode: CUSTOM MAPPING")

    else:
        print("\nClass mode: ONE-TO-ONE")

    print(f"\nCOCO classes: {len(categories)}")
    print(f"YOLO classes: {len(yolo_names)}")

    print("\nCategory mapping:")

    for category in categories:

        category_id = category["id"]
        yolo_id = category_mapping[category_id]

        print(
            f"  COCO {category_id}: "
            f"{category['name']} → "
            f"YOLO {yolo_id}: "
            f"{yolo_names[yolo_id]}"
        )

    print("\nKeypoints:")
    print("  0: head")
    print("  1: tail")

    print(
        "\nKeypoint filtering: "
        f"{skip_unannotated}"
    )

    # ------------------------------------------------------------
    # Create output directories
    # ------------------------------------------------------------

    make_output_dirs(output_dir)

    # ------------------------------------------------------------
    # Process training split
    # ------------------------------------------------------------

    process_split(
        train_json,
        images_dir,
        output_dir,
        "train",
        category_mapping,
        skip_unannotated=skip_unannotated,
    )

    # ------------------------------------------------------------
    # Process validation split
    # ------------------------------------------------------------

    process_split(
        val_json,
        images_dir,
        output_dir,
        "val",
        category_mapping,
        skip_unannotated=skip_unannotated,
    )

    # ------------------------------------------------------------
    # Write dataset YAML
    # ------------------------------------------------------------

    write_dataset_yaml(
        output_dir,
        yolo_categories,
    )

    print("\n" + "=" * 60)
    print("Conversion complete.")
    print(f"Dataset: {output_dir}")
    print(f"YAML:    {output_dir / 'dataset.yaml'}")

