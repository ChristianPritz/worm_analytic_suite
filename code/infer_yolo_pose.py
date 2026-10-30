#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 23 14:08:28 2026

@author: wormulon
"""
from pathlib import Path
import matplotlib.pyplot as plt
import cv2
from ultralytics import YOLO
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import yaml


def view_yolo_pose_samples(
    data_yaml,
    split="train",
    indices=None,
):
    """
    Display selected images and YOLO pose annotations using Matplotlib.

    Parameters
    ----------
    data_yaml : str or Path
        Path to the YOLO dataset YAML file.

    split : {"train", "val"}
        Dataset split to inspect.

    indices : list[int]
        Zero-based indices of images to display.

        Example:
            indices=[0, 5, 20, 100]

    Example
    -------
    view_yolo_pose_samples(
        "datasets/worms/data.yaml",
        split="train",
        indices=[0, 10, 25],
    )
    """

    # ------------------------------------------------------------
    # Validate arguments
    # ------------------------------------------------------------

    if split not in ("train", "val"):
        raise ValueError(
            "split must be either 'train' or 'val'."
        )

    if indices is None:
        raise ValueError(
            "Please provide a list of image indices."
        )

    # ------------------------------------------------------------
    # Load dataset YAML
    # ------------------------------------------------------------

    data_yaml = Path(data_yaml).resolve()

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_yaml}"
        )

    with open(data_yaml, "r") as f:
        data = yaml.safe_load(f)

    # ------------------------------------------------------------
    # Determine dataset root
    # ------------------------------------------------------------

    # YOLO datasets commonly have:
    #
    # path: /some/dataset
    # train: images/train
    # val: images/val
    #
    # If "path" is absent, use the YAML directory.

    dataset_root = data.get("path", "")

    if dataset_root:
        dataset_root = Path(dataset_root)

        if not dataset_root.is_absolute():
            dataset_root = data_yaml.parent / dataset_root
    else:
        dataset_root = data_yaml.parent

    dataset_root = dataset_root.resolve()

    # ------------------------------------------------------------
    # Get image directory / file list
    # ------------------------------------------------------------

    split_path = data.get(split)

    if split_path is None:
        raise KeyError(
            f"Dataset YAML does not contain '{split}'."
        )

    # YOLO YAML can specify either a directory or a text file.
    split_path = Path(split_path)

    if not split_path.is_absolute():
        split_path = dataset_root / split_path

    split_path = split_path.resolve()

    # ------------------------------------------------------------
    # Build image list
    # ------------------------------------------------------------

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
    }

    if split_path.is_file():

        # Dataset split specified as a .txt file containing
        # one image path per line.
        with open(split_path, "r") as f:
            image_paths = [
                Path(line.strip())
                for line in f
                if line.strip()
            ]

        # Make relative paths relative to the dataset root.
        image_paths = [
            p if p.is_absolute() else dataset_root / p
            for p in image_paths
        ]

    elif split_path.is_dir():

        image_paths = sorted(
            p
            for p in split_path.rglob("*")
            if p.suffix.lower() in image_extensions
        )

    else:
        raise FileNotFoundError(
            f"Could not find dataset split: {split_path}"
        )

    # ------------------------------------------------------------
    # Find label corresponding to an image
    # ------------------------------------------------------------

    def get_label_path(image_path):
        """
        Convert:

            images/train/example.jpg

        into:

            labels/train/example.txt
        """

        parts = list(image_path.parts)

        try:
            image_index = parts.index("images")
            parts[image_index] = "labels"
        except ValueError:
            # Fallback: put labels next to the image.
            return image_path.with_suffix(".txt")

        label_path = Path(*parts).with_suffix(".txt")

        return label_path

    # ------------------------------------------------------------
    # Display requested samples
    # ------------------------------------------------------------

    for index in indices:

        if not isinstance(index, int):
            raise TypeError(
                f"Indices must be integers. Got: {index!r}"
            )

        if index < 0 or index >= len(image_paths):
            print(
                f"Skipping index {index}: "
                f"valid range is 0-{len(image_paths) - 1}."
            )
            continue

        image_path = image_paths[index]
        label_path = get_label_path(image_path)

        # --------------------------------------------------------
        # Load image
        # --------------------------------------------------------

        image = cv2.imread(str(image_path))

        if image is None:
            print(
                f"Could not read image: {image_path}"
            )
            continue

        # Convert BGR -> RGB for Matplotlib.
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        height, width = image.shape[:2]

        # --------------------------------------------------------
        # Load annotations
        # --------------------------------------------------------

        annotations = []

        if label_path.exists():

            with open(label_path, "r") as f:

                for line_number, line in enumerate(f, start=1):

                    values = line.strip().split()

                    if not values:
                        continue

                    try:
                        values = [float(v) for v in values]
                    except ValueError:
                        print(
                            f"Invalid annotation in "
                            f"{label_path}, line {line_number}"
                        )
                        continue

                    # At minimum:
                    #
                    # class
                    # bbox: xc yc w h
                    #
                    if len(values) < 5:
                        print(
                            f"Invalid annotation in "
                            f"{label_path}, line {line_number}"
                        )
                        continue

                    class_id = int(values[0])

                    xc, yc, box_w, box_h = values[1:5]

                    # Normalized YOLO bbox -> pixels.
                    x1 = (xc - box_w / 2) * width
                    y1 = (yc - box_h / 2) * height
                    x2 = (xc + box_w / 2) * width
                    y2 = (yc + box_h / 2) * height

                    # Remaining values are keypoints:
                    #
                    # x y [visibility]
                    #
                    keypoint_values = values[5:]

                    keypoints = []

                    if len(keypoint_values) >= 2:

                        # Most common YOLO pose formats:
                        #
                        # x y
                        # x y v
                        #
                        step = 3 if len(keypoint_values) % 3 == 0 else 2

                        for i in range(
                            0,
                            len(keypoint_values) - 1,
                            step,
                        ):

                            x = keypoint_values[i] * width
                            y = keypoint_values[i + 1] * height

                            visibility = None

                            if (
                                step == 3
                                and i + 2 < len(keypoint_values)
                            ):
                                visibility = keypoint_values[i + 2]

                            keypoints.append(
                                (x, y, visibility)
                            )

                    annotations.append(
                        {
                            "class_id": class_id,
                            "bbox": (x1, y1, x2, y2),
                            "keypoints": keypoints,
                        }
                    )

        # --------------------------------------------------------
        # Plot
        # --------------------------------------------------------

        fig, ax = plt.subplots(
            figsize=(12, 10)
        )

        ax.imshow(image)

        # Draw every object.
        for annotation in annotations:

            class_id = annotation["class_id"]

            x1, y1, x2, y2 = annotation["bbox"]

            # Bounding box
            rect = plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                linewidth=2,
            )

            ax.add_patch(rect)

            # Class label
            ax.text(
                x1,
                max(0, y1 - 5),
                f"class {class_id}",
                fontsize=10,
                backgroundcolor="white",
            )

            # Keypoints
            for x, y, visibility in annotation["keypoints"]:

                # If visibility exists and is 0, don't display
                # the keypoint.
                if visibility is not None and visibility <= 0:
                    continue

                ax.scatter(
                    x,
                    y,
                    s=30,
                )

        # --------------------------------------------------------
        # Figure information
        # --------------------------------------------------------

        ax.set_title(
            f"{split} | index={index} | "
            f"{image_path.name}\n"
            f"image: {width} × {height} | "
            f"annotations: {len(annotations)}"
        )

        ax.axis("off")

        plt.tight_layout()
        plt.show()
        plt.close(fig)




def infer_yolo_pose(
    images,
    model,
    show=False,
    conf=0.25,
    imgsz=1280,
    device=None,
    **predict_kwargs,
):
    """
    Run YOLO pose/keypoint inference on one image or multiple images.

    Ultralytics automatically:
        1. Resizes/letterboxes images for inference according to `imgsz`.
        2. Runs inference on the resized image.
        3. Maps bounding boxes and keypoints back to the original
           image coordinate system.

    Parameters
    ----------
    images : str, Path, or list[str | Path]
        Path to a single image or a list of image paths.

    model : str, Path, ultralytics.YOLO
        YOLO pose model or path to a trained YOLO pose model.

    show : bool, default=False
        If True, display each annotated image using Matplotlib.

    conf : float, default=0.25
        Minimum confidence threshold for detections.

    imgsz : int or tuple, default=1280
        Inference image size.

        An integer such as 1280 means the image is resized to fit
        within a 1280x1280 inference target while preserving its
        aspect ratio.

        A tuple can also be supplied, e.g. (720, 1280).

    device : str, int, or None, default=None
        Device to use, e.g. "cuda:0", 0, or "cpu".
        If None, Ultralytics chooses automatically.

    **predict_kwargs
        Additional arguments passed directly to model.predict().

        For example:
            rect=False
            iou=0.5
            max_det=100

    Returns
    -------
    results : list
        List of Ultralytics Results objects, one per input image.

        Detection boxes and pose keypoints are returned in the
        ORIGINAL image coordinate system.

    Notes
    -----
    Ultralytics handles image resizing, letterbox padding, and
    mapping predictions back to the original image dimensions.

    Therefore, no manual scaling of boxes or keypoints is required.
    """

    # ------------------------------------------------------------
    # Normalise image input
    # ------------------------------------------------------------

    if isinstance(images, (str, Path)):
        image_paths = [Path(images)]

    elif isinstance(images, (list, tuple)):
        image_paths = [Path(p) for p in images]

    else:
        raise TypeError(
            "images must be a path, Path object, list, or tuple "
            "of image paths."
        )

    # ------------------------------------------------------------
    # Validate image paths
    # ------------------------------------------------------------

    for image_path in image_paths:

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if not image_path.is_file():
            raise ValueError(
                f"Image path is not a file: {image_path}"
            )

    # ------------------------------------------------------------
    # Load model if a path was supplied
    # ------------------------------------------------------------

    if isinstance(model, (str, Path)):
        model = YOLO(str(model))

    elif not isinstance(model, YOLO):
        raise TypeError(
            "model must be either an Ultralytics YOLO object "
            "or a path to a YOLO model."
        )

    # ------------------------------------------------------------
    # Build prediction arguments
    # ------------------------------------------------------------

    predict_args = {
        "conf": conf,
        "imgsz": imgsz,
        "verbose": True,
    }

    if device is not None:
        predict_args["device"] = device

    # Allow the caller to override/add any Ultralytics arguments.
    predict_args.update(predict_kwargs)

    # ------------------------------------------------------------
    # Run inference
    # ------------------------------------------------------------

    results = model.predict(
        source=[str(p) for p in image_paths],
        **predict_args,
    )

    # ------------------------------------------------------------
    # Optional Matplotlib visualization
    # ------------------------------------------------------------

    if show:

        for image_path, result in zip(image_paths, results):

            # result.plot() returns an annotated image.
            #
            # Ultralytics draws the annotations using coordinates
            # corresponding to the original image.
            annotated = result.plot()

            # result.plot() returns BGR (OpenCV convention).
            # Matplotlib expects RGB.
            annotated_rgb = cv2.cvtColor(
                annotated,
                cv2.COLOR_BGR2RGB,
            )

            # Get original dimensions for the figure aspect ratio.
            height, width = result.orig_shape

            # Keep the displayed image at approximately the same
            # aspect ratio as the original image.
            display_width = 12
            display_height = display_width * height / width

            plt.figure(
                figsize=(display_width, display_height)
            )

            plt.imshow(annotated_rgb)
            plt.title(image_path.name)
            plt.axis("off")
            plt.tight_layout()

            # Show this image and wait for the Matplotlib window
            # to be closed before moving to the next image.
            plt.show()

    return results
