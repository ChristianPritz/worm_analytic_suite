"""Minimal example: run with `conda run -n was python code/kpt_segmentation/workflow_outline_keypoints.py`."""

from pathlib import Path
import numpy as np
from outline_keypoints import load_annotation, predict, train
import matplotlib.pyplot as plt

#this is a 1d convolution so for hyperparameter optimization, it is imperative 
# that the size of the convolutional kernels match the number of the vertices!
# if the number of the vertices is large and the largest kernels a comparatively
# small the network will hardly attend to large features of the worm silhouette
 


# json_path = Path("/media/my_device/training data/worm_outline_training_dat/training_set1.json")
# settings = {
#     "split_ratio": (0.7, 0.15, 0.15),  # train, validation, test; balance by category and annotation count, group by image_id
#     "savepath": "/media/my_device/training data/worm_outline_training_dat/trained_models/test1/worm_keypoints_outside_loss_mean_error.pt",
#     "num_vertices": 256,  # uniform contour points; multiple of 16
#     "shift_start": True,  # shift segmentation only
#     "reverse_contour": True,  # reverse segmentation only
#     "rotate": True,  # rotate both outline and keypoints
#     "scale": True,  # scale both outline and keypoints
#     "epochs": 60000,
#     "batch_size": 128,
#     "optimizer": "adamw",  # options: "adamw", "adam", "sgd"
#     "base_learning_rate": 1.5e-4,  # optimizer's initial learning rate
#     "weight_decay": 5e-5,  # optimizer regularization
#     "outside_polygon_weight": 8,  # squared distance outside outline; zero penalty inside
#     "selection_metric": "nll",  # alternatives: "median_error_rms", "objective", "nll"
#     # "momentum": 0.9,  # used for SGD only
#     "seed": 42,
#     "confidence_radius": 0.1,  # probability of true point within this fraction of RMS radius
#     # "base_channels": 64,  # supplied backbone width; smaller values train faster
#     "device": "cuda",  # by default, use CUDA when available, otherwise CPU
# }


# report1 = train(json_path, settings)
# for i in np.arange(start=0,stop=50,step=1):
#     try: 
#         outline, actual_keypoints = load_annotation(json_path, i, settings["num_vertices"])
#         predicted_keypoints, probabilities = predict(
#             outline, report1["model_path"], plot=True, actual_keypoints=actual_keypoints)
#     except: 
#         print("Nitwit " + str(i) + " has no keypoints")
# print("Actual head and tail:\n", actual_keypoints)
# print("Predicted head and tail:\n", predicted_keypoints)
# print("Probabilities:\n", probabilities)

# plt.plot()
# plt.plot()
# plt.plot()


# This is much better(er)!!!!!!!
json_path = Path("/media/my_device/training data/worm_outline_training_dat/training_set1.json")
settings = {
    "split_ratio": (0.7, 0.15, 0.15),  # train, validation, test; balance by category and annotation count, group by image_id
    "savepath": "/media/my_device/training data/worm_outline_training_dat/outline_keypoints/trained_models/worm_keypoints_outside_loss_mean_error.pt",
    "num_vertices": 256,  # uniform contour points; multiple of 16
    "shift_start": True,  # shift segmentation only
    "reverse_contour": True,  # reverse segmentation only
    "rotate": True,  # rotate both outline and keypoints
    "scale": True,  # scale both outline and keypoints
    "epochs": 100000,
    "batch_size": 256,
    "optimizer": "adamw",  # options: "adamw", "adam", "sgd"
    "base_learning_rate": 1.5e-4,  # optimizer's initial learning rate
    "weight_decay": 5e-5,  # optimizer regularization
    "outside_polygon_weight": 8,  # squared distance outside outline; zero penalty inside
    "selection_metric": "median_error_rms",  # alternatives: "median_error_rms", "objective", "nll"
    # "momentum": 0.9,  # used for SGD only
    "seed": 42,
    "confidence_radius": 0.1,  # probability of true point within this fraction of RMS radius
    # "base_channels": 64,  # supplied backbone width; smaller values train faster
    "device": "cuda",  # by default, use CUDA when available, otherwise CPU
}


report_final = train(json_path, settings)
json_path2 = "/media/my_device/training data/worm_outline_training_dat/raw jsons before training/annotations_areas.json"
for i in np.arange(start=0,stop=50,step=1):
    try: 
        outline, actual_keypoints = load_annotation(json_path, i, settings["num_vertices"])
        predicted_keypoints, probabilities = predict(
            outline, report_final["model_path"], plot=True, actual_keypoints=actual_keypoints)
    except: 
        print("Nitwit " + str(i) + " has no keypoints")
        
print("Actual head and tail:\n", actual_keypoints)
print("Predicted head and tail:\n", predicted_keypoints)
print("Probabilities:\n", probabilities)


