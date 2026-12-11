#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 12:35:27 2026

@author: wormulon
"""

from coco_to_yolo import *
from measurements import *
from annotation_tool_v14 import AnnotationTool
from merge_coco_datasets import merge_coco_datasets

# Merge json paths 


#joining all the subdatasets into a single COCO dataset 

im_path = "/media/my_device/training data/worm_outline_training_dat/images"
json_list = ["/media/my_device/training data/worm_outline_training_dat/raw jsons before training/OSM6G1.json",  
#"/media/my_device/training data/worm_outline_training_dat/raw jsons before training/annotations_areas.json",#this needs to be finished by flavia first...
"/media/my_device/training data/worm_outline_training_dat/raw jsons before training/larvae.json",
"/media/my_device/training data/worm_outline_training_dat/raw jsons before training/wt_N2_control.json"]
output_name = "/media/my_device/training data/worm_outline_training_dat/merged_sets.json"

merge_coco_datasets(
    image_folder=im_path,
    json_files=json_list,
    output_filename=output_name
)

coco_points = "/home/wormulon/models/worm_analytic_suite_lite/annotations_points.csv"
class_csv = "/home/wormulon/models/worm_analytic_suite/class_colors.csv"
tool = AnnotationTool(im_path,coco_points,output_name,class_csv)

#output_name = "/media/my_device/training data/worm_outline_training_dat/training_set1.json"
#tool = AnnotationTool(im_path,coco_points,output_name,class_csv)

# =============================================================================
#   Segmentation
# =============================================================================

json_file = "" 

train_json = ""
val_json =  ""

base_Dir_yolo_files = ""

# partition the COCO data set into training and validation data.
coco_train = '/media/my_device/training data/worm_outline_training_dat/split_dataset/train.json'
coco_val = '/media/my_device/training data/worm_outline_training_dat/split_dataset/val.json'

COCO_base = output_name

split_coco_annotations(
    COCO_base,
    coco_train,
    coco_val,
    train_ratio=0.9)




# clean the json files. 

inspect_and_verify_coco(
    coco_train,
    delete_invalid=False,
    shrink_keypoints=True)

inspect_and_verify_coco(
    coco_val,
    delete_invalid=False,
    shrink_keypoints=True)



coco_train_clean = "/media/my_device/training data/worm_outline_training_dat/split_dataset/train_verified.json"
coco_val_clean = "/media/my_device/training data/worm_outline_training_dat/split_dataset/train_verified.json"
# converting the COCO data set into a YOLO data set

yolo_base_path = "/media/my_device/training data/worm_outline_training_dat/Yolo dataset/"
baseDir_img = "/media/my_device/training data/worm_outline_training_dat/images"
baseDir = "/media/my_device/training data/worm_outline_training_dat/Yolo dataset"
convert_coco_json(
        src_img_dir = baseDir_img, 
        json_path=coco_train_clean,
        images_dir=yolo_base_path + "/images/train",
        output_dir=yolo_base_path + "/labels/train",
        base_dir=baseDir,
        use_segments=True,
        use_keypoints=False,
        label="train_")


convert_coco_json(
        src_img_dir = baseDir_img, 
        json_path=coco_val_clean,
        images_dir=yolo_base_path + "images/val",
        output_dir=yolo_base_path + "labels/val",
        base_dir=baseDir,
        use_segments=True,
        use_keypoints=False,
        label = "val_"
    )



# =============================================================================
#   K E Y P O I N T S
# =============================================================================



from coco_to_yolo import *
from measurements import *
from annotation_tool_v14 import AnnotationTool


images_dir = "/media/my_device/training data/worm_outline_training_dat/images"
train_json = "/media/my_device/training data/worm_outline_training_dat/split_dataset/train_verified.json"
val_json = "/media/my_device/training data/worm_outline_training_dat/split_dataset/val_verified.json"
output_dir = "/media/my_device/training data/worm_outline_training_dat/Yolo dataset keypoints"

#This balances out the 
class_mapping = {
    "head": "trash",
    "tail": "trash",
    "egg": "trash",
    "CE_old": "adult_w",
    "CE_adult": "adult_w",
    "CE_male_adult":"adult_male",
    "CE_L4_male": "adult_male",
    "CE_male_L": "larva2",
    "CE_L4": "larva2",
    "CE_L3": "larva2",
    "CE_L2": "larva1",
    "CE_dauer": "larva2",
    "CE_L1": "larva1",
    "CE_adult_t": "trash",
    "CE_larval_t": "trash",
    "PP_old": "trash",
    "PP_adult": "trash",
    "PP_male_adult": "trash",
    "PP_male_L": "trash",
    "PP_J4_male": "trash",
    "PP_J4": "trash",
    "PP_J3": "trash",
    "PP_J2": "trash",
    "PP_dauer": "trash",
    "PP_adult_t": "trash",
    "PP_larval_t": "trash",

}


convert_coco_to_yolo_pose(
    images_dir=images_dir,
    train_json=train_json,
    val_json=val_json,
    output_dir=output_dir,
    class_mapping=class_mapping,
)