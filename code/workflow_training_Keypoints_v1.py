#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 12:35:27 2026

@author: wormulon


"""

import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def plot_random_yolo_pose_samples(
    images_dir,
    labels_dir,
    n=12,
    seed=None,
    figsize=(16, 12),
    show_boxes=True,
    show_class=True,
):
    """
    Randomly plot images from a YOLO pose dataset.

    Keypoints:
        Keypoint 0 (head): '+'
        Keypoint 1 (tail): 'o'

    Expected YOLO pose label format:
        class_id x_center y_center width height
        head_x head_y head_visibility
        tail_x tail_y tail_visibility

    Coordinates are normalized to [0, 1].
    """

    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
    }

    image_paths = [
        p for p in images_dir.iterdir()
        if p.suffix.lower() in image_extensions
    ]

    if not image_paths:
        raise ValueError(f"No images found in {images_dir}")

    if seed is not None:
        random.seed(seed)

    n = min(n, len(image_paths))
    selected_images = random.sample(image_paths, n)

    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        squeeze=False,
    )

    for ax, image_path in zip(axes.flat, selected_images):

        image = cv2.imread(str(image_path))

        if image is None:
            ax.set_title(f"Could not read {image_path.name}")
            ax.axis("off")
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        H, W = image.shape[:2]

        ax.imshow(image)

        label_path = labels_dir / f"{image_path.stem}.txt"

        n_instances = 0

        if label_path.exists():

            with open(label_path, "r") as f:

                for line in f:

                    values = line.strip().split()

                    if not values:
                        continue

                    values = list(map(float, values))

                    if len(values) < 11:
                        continue

                    class_id = int(values[0])

                    # Bounding box
                    cx, cy, bw, bh = values[1:5]

                    # Head and tail keypoints
                    head_x, head_y, head_v = values[5:8]
                    tail_x, tail_y, tail_v = values[8:11]

                    # Convert normalized coordinates to pixels
                    cx *= W
                    cy *= H
                    bw *= W
                    bh *= H

                    head_x *= W
                    head_y *= H

                    tail_x *= W
                    tail_y *= H

                    n_instances += 1

                    # Bounding box
                    if show_boxes:
                        rect = plt.Rectangle(
                            (cx - bw / 2, cy - bh / 2),
                            bw,
                            bh,
                            fill=False,
                            edgecolor="yellow",
                            linewidth=0.8,
                        )
                        ax.add_patch(rect)

                    # Head: plus symbol
                    if head_v > 0:
                        ax.plot(
                            head_x,
                            head_y,
                            marker="+",
                            color="red",
                            markersize=9,
                            markeredgewidth=2,
                            linestyle="none",
                        )

                    # Tail: circle symbol
                    if tail_v > 0:
                        ax.plot(
                            tail_x,
                            tail_y,
                            marker="o",
                            color="cyan",
                            markersize=6,
                            markeredgewidth=1.5,
                            markerfacecolor="none",
                            linestyle="none",
                        )

                    if show_class:
                        ax.text(
                            cx,
                            cy,
                            str(class_id),
                            color="white",
                            fontsize=7,
                            bbox=dict(
                                facecolor="black",
                                alpha=0.6,
                                pad=1,
                            ),
                        )

        ax.set_title(
            f"{image_path.name}\n"
            f"Worms: {n_instances}",
            fontsize=9,
        )

        ax.axis("off")

    # Hide unused subplot axes
    for ax in axes.flat[n:]:
        ax.axis("off")

    # Legend
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D(
            [0], [0],
            marker="+",
            color="red",
            linestyle="none",
            markersize=9,
            markeredgewidth=2,
            label="Head",
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="cyan",
            markerfacecolor="none",
            linestyle="none",
            markersize=7,
            label="Tail",
        ),
    ]

    fig.legend(
        handles=legend_elements,
        loc="upper right",
    )

    plt.tight_layout()
    plt.show()

    return selected_images

#The paths are defined in workflow file for dataset asssembly. 
images_dir = "/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/images/train"
labels_dir = "/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/labels/train"
train_json = "/media/my_device/training data/worm_outline_training_dat/split_dataset/train_verified.json"
val_json = "/media/my_device/training data/worm_outline_training_dat/split_dataset/val_verified.json"
output_dir = "/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints"



plot_random_yolo_pose_samples(
    images_dir,
    labels_dir,
    n=1,
    figsize=(16, 12),
    show_boxes=True,
    show_class=True,
)

from pathlib import Path

from ultralytics import YOLO
from infer_yolo_pose import view_yolo_pose_samples


# =============================================================================
# CONFIGURATION
# =============================================================================

DATA = (
    "/media/my_device/training data/worm_outline_training_dat/"
    "Yolo dataset keypoints/dataset.yaml"
)

# Folder containing previous training results
RUN_DIR = Path(
    "/home/wormulon/models/worm_analytic_suite/code/"
    "runs/pose/runs/worm_pose/Heads_tails_yolo8l_1280_finetune-4"
)

LAST_CHECKPOINT = RUN_DIR / "weights" / "last.pt"
BEST_CHECKPOINT = RUN_DIR / "weights" / "best.pt"


# Training modes:
#
# "resume"   = continue interrupted training
# "finetune" = train further from previously trained weights
# "scratch"  = start a completely new training run
#
TRAINING_MODE = "scratch"


# Used only when TRAINING_MODE = "scratch"
#
# "pretrained" = initialise from pretrained YOLO pose weights
# "random"     = initialise from architecture YAML with random weights
#
SCRATCH_INITIALISATION = "random"


# Model architecture
MODEL_SIZE = "yolov8l"


IMAGE_SIZE = 1280
BATCH_SIZE = 8

base_lr = 5e-3
epochs = 500


# =============================================================================
# INSPECT TRAINING SAMPLES
# =============================================================================

view_yolo_pose_samples(
    DATA,
    split="train",
    indices=[
        0, 15, 28, 27, 83, 99, 77, 100,
        150, 160, 170, 180, 190, 200, 210
    ],
)


# =============================================================================
# COMMON TRAINING PARAMETERS
# =============================================================================

TRAINING_ARGS = dict(

    data=DATA,

    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    epochs=epochs,

    device=0,
    amp=True,
    workers=4,
    cache=False,

    optimizer="AdamW",
    lr0=base_lr,
    lrf=0.01,
    warmup_epochs=5.0,
    cos_lr=True,

    project="runs/worm_pose",

    exist_ok=False,

    save=True,
    save_period=10,

    val=True,
    patience=60,
    plots=True,

    # Geometric augmentation
    degrees=5.0,
    translate=0.05,
    scale=0.15,
    shear=0.0,
    perspective=0.0,

    # No flips: preserve orientation-dependent appearance
    fliplr=0.0,
    flipud=0.0,

    # Initially disabled
    mosaic=0.0,
    mixup=0.0,

    hsv_h=0.0,
    hsv_s=0.10,
    hsv_v=0.10,
)


# =============================================================================
# OPTION A: RESUME INTERRUPTED TRAINING
# =============================================================================

if TRAINING_MODE == "resume":

    if not LAST_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {LAST_CHECKPOINT.resolve()}"
        )

    model = YOLO(str(LAST_CHECKPOINT))

    # Restores optimizer, scheduler and epoch
    results = model.train(resume=True)


# =============================================================================
# OPTION B: FINE-TUNE EXISTING MODEL
# =============================================================================

elif TRAINING_MODE == "finetune":

    checkpoint = (
        BEST_CHECKPOINT
        if BEST_CHECKPOINT.is_file()
        else LAST_CHECKPOINT
    )

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"No checkpoint found: {checkpoint.resolve()}"
        )

    model = YOLO(str(checkpoint))

    TRAINING_ARGS["lr0"] = base_lr
    TRAINING_ARGS["warmup_epochs"] = 3.0

    TRAINING_ARGS["name"] = (
        "Heads_tails_yolo8l_1280_finetune"
    )

    results = model.train(**TRAINING_ARGS)


# =============================================================================
# OPTION C: FRESH YOLO NETWORK
# =============================================================================

elif TRAINING_MODE == "scratch":

    if SCRATCH_INITIALISATION == "pretrained":

        # New training run with pretrained pose weights
        model = YOLO(f"{MODEL_SIZE}-pose.pt")

        print("\nInitialising fresh model from pretrained weights.")

    elif SCRATCH_INITIALISATION == "random":

        # Completely new architecture with random weights
        model = YOLO(f"{MODEL_SIZE}-pose.yaml")

        print("\nInitialising fresh model with RANDOM weights.")

    else:
        raise ValueError(
            "SCRATCH_INITIALISATION must be "
            "'pretrained' or 'random'."
        )

    TRAINING_ARGS["name"] = (
        f"Heads_tails_{MODEL_SIZE}_"
        f"{SCRATCH_INITIALISATION}"
    )

    results = model.train(**TRAINING_ARGS)


else:

    raise ValueError(
        "TRAINING_MODE must be "
        "'resume', 'finetune' or 'scratch'."
    )


# =============================================================================
# REPORT RESULTS
# =============================================================================

print("\nTraining finished.")

print(f"Results directory: {results.save_dir}")

print(
    "Best model:",
    Path(results.save_dir) / "weights" / "best.pt"
)

print(
    "Last model:",
    Path(results.save_dir) / "weights" / "last.pt"
)


# =============================================================================
#  Inference
# =============================================================================

from infer_yolo_pose import infer_yolo_pose


file_list = [
"/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/images/val/C_0G_G3_T1_170725rep1_20251007_113113_8.png",
"/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/images/val/C_210726_rep2_20260723_120515_0.png",
"/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/images/val/C_LH_G1_T1_240426_rep3_20260716_141411_2.png",
"/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/images/val/C_NG_G1_T1_240426_rep2_20260716_143655_5.png",
"/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/images/val/C_STARVED_TREATED_080525rep1_20260122_122003_0.png",
"/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/images/val/OSM6_LH_G1_T1_240426_rep2_20260716_144637_6.png",
"/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/images/val/OSM6_NG_G1_T1_240426_rep2_20260717_084216_6.png"]
model = YOLO("/home/wormulon/models/worm_analytic_suite/code/runs/pose/runs/worm_pose/yolo8m_1280-3/weights/best.pt")

for i in file_list:

    
    results = infer_yolo_pose(
        i,
        model,
        show=True,
        conf=0.30,
        imgsz=1280,
    )
    





