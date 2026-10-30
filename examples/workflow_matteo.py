#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar  4 15:04:15 2026

@author: wormulon
"""

from coco_to_yolo import *
from measurements import *
from annotation_tool_v11 import AnnotationTool
from json_tools import rename_coco_images
# Merge json paths 


#joining all the subdatasets into a single COCO dataset 

baseDir = '/media/my_device/worm analytic suite/from matteo'

organize_dataset(baseDir)

COCO_images = '/media/my_device/worm analytic suite/from matteo/images'
COCO_points = '/media/my_device/worm analytic suite/from matteo/labels/annotations_points.csv'
COCO_json = '/media/my_device/worm analytic suite/from matteo/labels/annotations_areas.json'
class_csv = '/home/wormulon/models/worm_analytic_suite/class_colors.csv'

# merge the datasets
settings = {"rim_score_cutoff":0.05,"debug":False,"use_classifier":True}
collect_annotations(settings,
    anno_dir='/media/my_device/worm analytic suite/from matteo/labels', # this is where there raw annoations go
    image_dir='/media/my_device/worm analytic suite/from matteo/images', # this is where the images are sitting
    color_csv=class_csv,
    output_dir='/media/my_device/worm analytic suite/from matteo/merged_labels' #This is where the joined labels go 
)


COCO_points = '/media/my_device/worm analytic suite/from matteo/merged_labels/annotations_points.csv'
COCO_json = '/media/my_device/worm analytic suite/from matteo/merged_labels/annotations_areas.json'

tool = AnnotationTool(COCO_images,COCO_points,COCO_json,class_csv)





#------------------------------------------------------------------------------
# F I X I N G - NAMES 
#------------------------------------------------------------------------------

COCO_images = '/media/my_device/space worms/matteo_analysis/images'
COCO_points = '/media/my_device/space worms/matteo_analysis/labels/annotations_points.csv'
COCO_json = '/media/my_device/space worms/matteo_analysis/labels/annotations_areas.json'
class_csv = '/home/wormulon/models/worm_analytic_suite/class_colors.csv'


#copy the dataset to a new location and run.... 

replacement_dict = {
    'ORO_C_': 'C_HS_CON_',
    'ORO_HS_': 'C_HS_TREATED_',
}

rename_coco_images(
    coco_json_path=COCO_json,
    images_dir=COCO_images,
    replacement_dict=replacement_dict,
    csv_path=COCO_points,
    csv_column_index=3,
    dry_run=False  # ALWAYS test first
)
tool = AnnotationTool(COCO_images,COCO_points,COCO_json,class_csv)





#------------------------------------------------------------------------------
# ANALYSIS  
#------------------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Point, Polygon
import pandas as pd
import cv2,copy,json
from measurements import *
from worm_plotter import worm_width_plot, df_to_grouped_array,plot_grouped_values,class_histogram
from classifiers import  classify,run_kmeans_and_show,label_coco_areas,coco_areas_calculation,train_classifier
from annotation_tool_v11 import AnnotationTool
from worm_plotter import *
from worm_statistics import * 

##---------------------------------------------------------------------------##
#
#                               S E T T I N G S
#
# Global settings for the analysis 
##---------------------------------------------------------------------------##
# global settings
settings = {"rim_score_cutoff":0.05, #cut-off for worms on the image edge
            "debug":True,           #displaying the control plots 
            "use_classifier":True,  #use classifier to eliminate the worm fragments
            "pixel_size":1.4571,        #global pixel size value
            "imsize":3120,
            "AWB":[True,0.05],
            "max_workers": 10}   #maxium a mount of workers in multithreading       


# settings for midline detection 
settings["midline_sttngs"] = {"n_poly":400, # the size of the worm shape polygone
                  "bb_size":100, # outputsize of the backbone
                  "show_plots":False, # show all the plots from parameter search
                  "skip_phase2":True, #skips the fine tuning if heads are a match.
    "coarse_params":  [{"num_start_points": 8}, # number of searches in phase 1
                        {"num_start_points": 6, "search_space": int(400/8)}
                        ],
    "branch_params": [{"num_start_points": 5, "end_points_each": 5, "search_space": 15},# number of searches in phase2
                     {"num_start_points": 5, "end_points_each": 5, "search_space": 3}
                     ],
    "metric_keys":["length",
                   "mean_smoothness",
                   "peak_bend",
                   "end_curvature_ratio",
                   "inside_fraction"
                   ],
    "weights":  {"length": 1.2,
                 "mean_smoothness": -1.1,
                 "peak_bend": 0.0,
                 "end_curvature_ratio": 0,
                 "inside_fraction": 1.0
                 },
    "end_smoothing":{"frac":0.08,        # fraction at each end
                     "window":51,        # strong smoothing window
                     "polyorder":4
                     }
    
    }




base_dir =  '/media/my_device/space worms/matteo_analysis/'
image_dir = '/media/my_device/space worms/matteo_analysis/images' # this is where the images are sitting
point_csv = '/media/my_device/space worms/matteo_analysis/labels/annotations_points.csv'
area_json = '/media/my_device/space worms/matteo_analysis/labels/annotations_areas.json'
color_csv = '/home/wormulon/models/worm_analytic_suite/class_colors.csv'
output_dir= '/media/my_device/space worms/matteo_analysis/output/'
plot_path = '/media/my_device/space worms/matteo_analysis/plots'
save_path = '/media/my_device/space worms/matteo_analysis/output/df.csv'
os.makedirs(plot_path,exist_ok=True)
tool = AnnotationTool(image_dir,point_csv,area_json,color_csv)
##---------------------------------------------------------------------------##
#              M E R G E    T H E    A N N O T A T I O N S
#
# These lines of code pool all the annotations and images into a single 
# locations (output_dir, image_dir). And also pools all the annotations into 
# single annotation files.
# this scans the entire directory tree and puts all the files together 
# be cautious of doubling entries 
##---------------------------------------------------------------------------##


# ## this copies all the files together into a single image directory 
# ## and a single labels directory (output)
# before running this piece of code make sure to have all the images and label files on a single folder. This code line will sort them into their respective folders.
#organize_dataset(base_dir)




##---------------------------------------------------------------------------##
#             A N A L Y Z E    T H E    S H A P E S
##---------------------------------------------------------------------------##

df = analyze_annotations(
    areas_json=area_json,
    points_csv=point_csv,
    image_dir=image_dir,
    settings=settings,
    analysis_func=analyze_thickness
)



##---------------------------------------------------------------------------##
#
#             A N A L Y Z E    C O L O R    C H A N N E L S
# 
# This performs a color deconvolution of the images and 
# quantifies the color in the annotation 
# it also exports the images of straightened animals. The quantification 
# however is performed on the original curved animal (original label, 
# original image) 
##---------------------------------------------------------------------------##

color_matrix = np.array([
    [0.367, 0.697, 0.616],  # R
    [0.604, 0.600, 0.524],  # G
    [0.010, 0.325, 0.945]   # B
])

color_matrix = color_matrix.transpose()


df = analyze_staining_from_json(area_json,
    image_dir,color_matrix,settings,
    output_dir = output_dir,
    df=df)

# color_matrix = color_matrix.transpose()


# df = analyze_staining_from_json(area_json,
#     image_dir,color_matrix,settings,
#     output_dir = output_dir,
#     df=df)


df.to_csv(save_path)
##---------------------------------------------------------------------------##
#            A S S I G N I N G   C O N D I T I O N   L A B E L S 
##---------------------------------------------------------------------------##
df = pd.read_csv(save_path)



df = assign_conditions(df,col_name ="image_name_y",naming_func=check_cond_controls,bin_size=20)
df = create_group_labels_controls(df)

#-----------------------------------------------------------------------------#
#
#' SAVE/LOAD  THE DATAFRAME
# 
#-----------------------------------------------------------------------------#

#df.to_csv(save_path)
df = pd.read_csv(save_path)
cols = ['percent_0.05', 'percent_0.1', 'percent_0.15', 'percent_0.2',
       'percent_0.25', 'percent_0.3', 'percent_0.35', 'percent_0.4',
       'percent_0.45', 'percent_0.5', 'percent_0.55', 'percent_0.6',
       'percent_0.65', 'percent_0.7', 'percent_0.75', 'percent_0.8',
       'percent_0.85', 'percent_0.9', 'percent_0.95',]

percents = np.arange(0.05,1,0.05)



#-----------------------------------------------------------------------------#
# Applying pixel size to calibrate the measurements
#-----------------------------------------------------------------------------#
df_backup = copy.deepcopy(df)
for i in cols :
    df[i] = df[i]/settings["pixel_size"] 
df["length"] = df["length"]/settings["pixel_size"]
df["area"] = df["area"]/settings["pixel_size"]**2





##---------------------------------------------------------------------------##
#                 Plotting worm with graphs.... 
##---------------------------------------------------------------------------##
group_colors = np.array([[0.15,0.45,0.95],[0.95,0.24,0.08],[0.6,0.6,0.6]])

#0g - LH - NG)
# worm width plot------------------------------------------------------------##

df_hs_con = filter_dataframe(df, ["is_heatshock","is_control","label_id"], [1,1,[4,5]])
df_hs_treated = filter_dataframe(df, ["is_heatshock","is_treated","label_id"], [1,1,[4,5]])



#0G 
df_list = [df_hs_con,df_hs_con]
flips = [False,True]
colors = group_colors[[0,0],:]
axObj = worm_width_plot(df_list, cols, percents,'length', figsize=(6,1),colors=colors,flip=flips,w_ratio=1.5,scale_by_length=True)
save_plot(axObj[0],"worm_width_HS_con",plot_path)

#LH 
df_list = [df_hs_treated,df_hs_treated]
flips = [False,True]
colors = group_colors[[1,1],:]
axObj = worm_width_plot(df_list, cols, percents,'length', figsize=(6,1),colors=colors,flip=flips,w_ratio=1.5,scale_by_length=True)
save_plot(axObj[0],"worm_width_HS_treated",plot_path)


#overall comparisons 
df_list = [df_hs_con,df_hs_treated]
colors = group_colors[[0,1],:]
flips = [False,True]
axObj =worm_width_plot(df_list, cols, percents,'length', figsize=(6,1),colors=colors,flip=flips,w_ratio=1.5,scale_by_length=True)
save_plot(axObj[0],"worm_width_HS_scaled",plot_path)
flips = [False,False]
axObj =worm_width_plot(df_list, cols, percents,'length', figsize=(6,1),colors=colors,flip=flips,w_ratio=1.5,scale_by_length=False)
save_plot(axObj[0],"worm_width_HS",plot_path)

#HEATSHOCK




# metric plots ----------------------------------------------------------------
#
#------------------------------------------------------------------------------




#df_adult = df[df["label_id"]==4]
s=df.loc[:,['percent_0.5','percent_0.55','percent_0.6', 'percent_0.65','percent_0.7','percent_0.75']]
df["width_average"] = s.mean(axis=1)

group_colors = np.array([[0.15,0.45,0.95],[0.95,0.24,0.08],[0.6,0.6,0.6]])
metrics = ["area","length","intensity","width_average"]
cond_labels = ["is_con","is_treated"]
conds = ["control","treated"]
props = [{"xlim":"AUTO","ylim":"AUTO","xlabel":'',"ylabel":'Area (µm2)'}, #area
         {"xlim":"AUTO","ylim":"AUTO","xlabel":'',"ylabel":'Length (µm)'}, #length
         {"xlim":"AUTO","ylim":"AUTO","xlabel":'',"ylabel":'Intensity (a.u.)'}, #intensity
         {"ylim":[0,100],"xlim":"AUTO","xlabel":'',"ylabel":'Width (µm)'},]#width_average

    
df_hs = filter_dataframe(df, ["is_heatshock","label_id"], [1,[5]])
for mDx,i in enumerate(metrics): 
    prop = props[mDx]
    #df_adult = df[df["label_id"]=4]
    data,grps  = df_to_grouped_array(df_hs,"group_identifier",i)
    axObj = plot_grouped_values(data, grps,figsize=[3.5,6],colors=group_colors,plot_props=prop)
    name = i + "_heatshock_comparison"
    save_plot(axObj[0],name,plot_path)
    if i == "intensity":
        axObj = plot_grouped_values(data, grps,figsize=[3.5,6],colors=group_colors,logY=True,plot_props=prop)
        name = i + "_heatshock_comparison_logY"
        save_plot(axObj[0],name,plot_path)

    


# Larval and life stage distributions -----------------------------------------
#
#------------------------------------------------------------------------------

stat_headers= ["Stage","comparison","group1","group2","x1","x2","n1","n2","p-value","q-value"]
design_mat = [[0,1]]
stats = pd.DataFrame(columns=stat_headers)
larval_stats = pd.DataFrame(columns=stat_headers)

#loading the class labels
clss = pd.read_csv(color_csv,header=None)
cond_labels = ["HS_con","HS_treat"]
conds = ["CON","HS"]
group_colors = np.array([[0.95,0.24,0.08],[0.15,0.45,0.95],[0.6,0.6,0.6]])
display_classes =  clss.iloc[3:13,:]

disp_clss = display_classes
disp_clss = disp_clss.drop(6)

if 'summary_table' in locals():
    del summary_table

for idx, container in enumerate(zip(conds,cond_labels)):
    label = container[0]
    selector = container[1]
    #overall
    df_cond = df[df["group_identifier"]==selector]
    data = df_cond["label_id"]
    axObj,df_stats = class_histogram(data,clss,show_counts=True,color = group_colors[idx,:],normalize=True,ax_labels=disp_clss)
    df_stats["group"].iloc[0] = label
    if 'summary_table' in locals():
        summary_table = pd.concat([summary_table, df_stats], axis=0, ignore_index=True)
    else:
        summary_table = df_stats
    name = "life_stage_histogram_" + label + "overall"
    save_plot(axObj[0],name,plot_path)
    

larval_stats_path = '/media/my_device/space worms/matteo_analysis/output/larval_stats.csv'
larval_stats = proportionality_stats_from_df(summary_table, design_mat, larval_stats, comparison_name="overall")
larval_stats = apply_bh_fdr(larval_stats)
larval_stats.to_csv(larval_stats_path)




# How to overlay the histograms: 
    
    
l_path = '/media/my_device/space worms/matteo_analysis/plots/'

name1 = "life_stage_histogram_CONoverall"
name2 = "life_stage_histogram_HSoverall"

merge_pickled_barplots_over_ax1(name1, name2, l_path)



fig,ax = load_plot("area_0G_over_generations_single_condition",l_path)

add_mean_std_lines(fig, ax, 120000, 5000,["area_0G_over_generations_single_condition",l_path])









