#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 12:35:27 2026

@author: wormulon
"""

from coco_to_yolo import *
from measurements import *
from annotation_tool_v13 import AnnotationTool


images_dir = "/media/my_device/training data/worm_outline_training_dat/images"
train_json = "/media/my_device/training data/worm_outline_training_dat/split_dataset/train_verified.json"
val_json = "/media/my_device/training data/worm_outline_training_dat/split_dataset/val_verified.json"
output_dir = "/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints"



convert_coco_to_yolo_pose(images_dir,
                              train_json,
                              val_json,
                              output_dir,
                              collapse_classes=True,
                              skip_unannotated=True)




# ACTUAL TRAINING##############################################################
from ultralytics import YOLO
from infer_yolo_pose import *


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

DATA = "/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints/dataset.yaml"

MODEL = "yolov8l-pose.pt"#"yolo26l-pose.pt"

IMAGE_SIZE = 1280

# Start conservatively with a 12 GB RTX 4070 Ti.
BATCH_SIZE = 8

EPOCHS = 300


# =============================================================================
#  Plot a few examples
# =============================================================================
view_yolo_pose_samples(
    DATA,
    split="train",
    indices=[0,15,28,27,83,99,77,100,150,160,170,180,190,200,210],
)



# ------------------------------------------------------------
# Load pretrained model
# ------------------------------------------------------------

model = YOLO(MODEL)


# ------------------------------------------------------------
# Train
# ------------------------------------------------------------

results = model.train(
    data=DATA,

    # ========================================================
    # Model / resolution
    # ========================================================

    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    # Learning rate
    #
    # 1e-5 is extremely conservative for YOLO training.
    # 1e-3 is a more typical starting point for fine-tuning.
    lr0=1e-3,

    # Optional final learning rate as a fraction of lr0.
    lrf=0.01,

    # 5 epochs of learning-rate warmup
    warmup_epochs=5.0,

    # ========================================================
    # Training duration
    # ========================================================

    epochs=EPOCHS,

    # ========================================================
    # GPU
    # ========================================================

    device=0,

    # Mixed precision
    amp=True,

    # ========================================================
    # Data loading
    # ========================================================

    workers=4,

    # Keep images on disk rather than caching them in RAM.
    cache=False,

    # ========================================================
    # Output
    # ========================================================

    project="runs/worm_pose",
    name="Heads_tails_yolo8l_1280",

    # ========================================================
    # Checkpoints
    # ========================================================

    save=True,
    save_period=10,

    # ========================================================
    # Validation
    # ========================================================

    val=True,

    # Stop if validation doesn't improve for 60 epochs.
    patience=60,

    # ========================================================
    # Augmentation
    # ========================================================

    # Conservative geometric augmentation
    degrees=2.0,
    translate=0.05,
    scale=0.20,

    # No shear/perspective initially
    shear=0.0,
    perspective=0.0,

    # Horizontal and vertical flips
    fliplr=0.5,
    flipud=0.5,

    # Disable mosaic initially.
    mosaic=0.0,

    # Disable mixup initially.
    mixup=0.0,

    # ========================================================
    # Image-level augmentation
    # ========================================================

    hsv_h=0.0,
    hsv_s=0.10,
    hsv_v=0.10,
)




print("\nTraining finished.")
print(f"Best model: {results.save_dir / 'weights' / 'best.pt'}")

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
    





