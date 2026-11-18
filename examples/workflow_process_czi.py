#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 13:13:56 2026

@author: wormulon
"""
from pathlib import Path
from coco_to_yolo import *
from measurements import *
from CZI_slicer import Slicer,DetectorIO
from annotation_tool_v13 import AnnotationTool
from wormiformity import *
from json_proofreading import *

# =============================================================================
# # settings can also be read using settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
# =============================================================================

settings = {"orig_tile_size" : [5200,5200], #x and y 
            "target_tile_size": [1300,1300], #x and y
            "tiling_overlap": [0.1,0.1],#x and y
            "output_directory": "/home/wormulon/Downloads/temp",
            "exported_channels": [], # default is empty list means brightfield only, but could be something like  [0,1] for channels 0 and 1 for fluorescence channels.  
            "class_definition": "/home/wormulon/models/worm_analytic_suite/class_colors.csv",
            "keypoint_model" : "/home/wormulon/models/worm_analytic_suite/code/runs/pose/runs/worm_pose/yolo8m_1280-3/weights/best.pt",
            "segmentation_model": "/media/my_device/training data/worm_outline_training_dat/trained_models/worm_seg_YOLO8_III.pt",
            "confidence":0.1,
            "device":"cpu",
            }

czi_list = ["/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2.czi"]
#"/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep3.czi","/home/wormulon/Downloads/R3G3_H10Adults_310325rep2.czi"]
#["/home/wormulon/Downloads/C_NG_G3_T1_170725rep1.czi"]#["/home/wormulon/Downloads/C_0G_G3_T1_170725rep1.czi"]
#"/home/wormulon/Downloads/C_NG_G3_T1_170725rep1.czi"]


workflow = Slicer(czi_list, settings)
report = workflow.process(interactive_preview=True)


# =============================================================================
# #Interpolating the worms so that they are actually round.......................
# =============================================================================

json_path =  "/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2.json"


params = {
    "smoothing": {
        "enabled": True,
        "sigma": 0.8
    },
    "interpolation": {
        "mode": "dynamic_density",
        "base_density": 0.095,
        "scaling_coefficient": 0.42
    }
}

smooth_and_interpolate_coco(json_path, params)


# =============================================================================
# #Visualizing the predictions...................................................
# =============================================================================

image_path =  "/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2"
COCO_points = '/media/my_device/worm analytic suite/prediction labels/annotations_points.csv'
class_csv = '/home/wormulon/models/worm_analytic_suite/class_colors.csv'

tool = AnnotationTool(image_path,COCO_points,json_path,class_csv)

# =============================================================================
# Assining wormiformity coefficients...........................................
# =============================================================================

json_path =  "/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2.json"
a = calculate_wormiformity(json_path,debug=True)

#input can be a or a_annotated when loaded
a_annotated = annotate_wormiformity(a_annotated,save_path='/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2.npy')
a_annotated = read_wormiformity_data('/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2.npy')


# =============================================================================
# proofreading the overlap between instances
# =============================================================================

settings = {"min_overlap":0.95,"keep_rule":"area" }
proofread_annotations(json_path,settings)

