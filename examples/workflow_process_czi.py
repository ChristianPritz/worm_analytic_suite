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
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def perform_pca(X, normalize=False, n_components=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D matrix.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values.")
    if normalize:
        X = StandardScaler().fit_transform(X)
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X)
    PCs = pca.components_
    variance_explained = pca.explained_variance_ratio_ * 100

    return scores, PCs, variance_explained


def gscatter(
    X,
    labels,
    alpha=1.0,
    color_metric=None,
    symbol="o",
    point_size=20,
    figsize=(8, 6),
    legend=True
):
    """
    Group scatter plot in 2D or 3D.

    Parameters
    ----------
    X : np.ndarray
        Coordinates, shape (N, 2) or (N, 3).

    labels : np.ndarray
        Group labels, shape (N,) or (N, 1).

    alpha : float or np.ndarray
        Constant transparency (0-1), or per-point alpha (N,).

    color_metric : np.ndarray or None
        RGB colors, either:
          (N, 3)       -> individual RGB color per point
          (n_groups, 3) -> one RGB color per group

        If None, colors are generated automatically.

    symbol : str or dict
        Matplotlib marker symbol, e.g. "o", "^", "s".
        Alternatively, dictionary mapping group labels to symbols.

    point_size : float
        Scatter marker size.

    figsize : tuple
        Figure dimensions.

    legend : bool
        Whether to display group legend.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """

    X = np.asarray(X)
    labels = np.asarray(labels).reshape(-1)

    # --------------------------------------------------
    # Validate input
    # --------------------------------------------------

    if X.ndim != 2 or X.shape[1] not in (2, 3):
        raise ValueError("X must have shape (N,2) or (N,3).")

    N, dimensions = X.shape

    if len(labels) != N:
        raise ValueError("X and labels must have the same N.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite coordinates.")

    if not np.all(np.isfinite(labels)):
        raise ValueError("labels contain NaN or infinite values.")

    unique_labels = np.unique(labels)
    n_groups = len(unique_labels)

    if n_groups == 0:
        raise ValueError("No groups found.")

    # --------------------------------------------------
    # Handle alpha
    # --------------------------------------------------

    alpha = np.asarray(alpha, dtype=float)

    if alpha.ndim == 0:
        alpha = np.full(N, float(alpha))

    else:
        alpha = alpha.reshape(-1)

        if len(alpha) != N:
            raise ValueError("Alpha must be scalar or length N.")

    if not np.all(np.isfinite(alpha)):
        raise ValueError("Alpha must contain finite values.")

    if np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("Alpha values must be between 0 and 1.")

    # --------------------------------------------------
    # Handle colors
    # --------------------------------------------------

    if color_metric is None:

        cmap = plt.get_cmap("tab10", max(n_groups, 1))

        group_colors = np.array([
            cmap(i)[:3] for i in range(n_groups)
        ])

        point_colors = None

    else:

        color_metric = np.asarray(color_metric, dtype=float)

        if color_metric.shape == (N, 3):

            if not np.all(np.isfinite(color_metric)):
                raise ValueError("RGB colors must be finite.")

            point_colors = color_metric
            group_colors = None

        elif color_metric.shape == (n_groups, 3):

            if not np.all(np.isfinite(color_metric)):
                raise ValueError("RGB colors must be finite.")

            group_colors = color_metric
            point_colors = None

        else:
            raise ValueError(
                "color_metric must have shape (N,3) "
                "or (n_groups,3)."
            )

        colors_to_check = (
            point_colors if point_colors is not None
            else group_colors
        )

        if np.any((colors_to_check < 0) | (colors_to_check > 1)):
            raise ValueError("RGB values must be between 0 and 1.")

    # --------------------------------------------------
    # Handle marker symbols
    # --------------------------------------------------

    if isinstance(symbol, dict):

        missing = [
            label for label in unique_labels
            if label not in symbol
        ]

        if missing:
            raise ValueError(
                f"Missing marker symbols for groups: {missing}"
            )

        group_symbols = {
            label: symbol[label] for label in unique_labels
        }

    else:

        group_symbols = {
            label: symbol for label in unique_labels
        }

    # --------------------------------------------------
    # Create figure and axes
    # --------------------------------------------------

    if dimensions == 2:

        fig, ax = plt.subplots(figsize=figsize)

    else:

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")

    # --------------------------------------------------
    # Plot each group
    # --------------------------------------------------

    for i, group in enumerate(unique_labels):

        mask = labels == group

        if point_colors is not None:
            colors = point_colors[mask]
        else:
            colors = group_colors[i]

        # Combine RGB and alpha into RGBA.
        if np.ndim(colors) == 1:

            colors = np.tile(colors, (np.sum(mask), 1))

        rgba = np.column_stack((
            colors,
            alpha[mask]
        ))

        if dimensions == 2:

            ax.scatter(
                X[mask, 0],
                X[mask, 1],
                c=rgba,
                marker=group_symbols[group],
                s=point_size,
                label=str(group),
                edgecolors="none"
            )

        else:

            ax.scatter(
                X[mask, 0],
                X[mask, 1],
                X[mask, 2],
                c=rgba,
                marker=group_symbols[group],
                s=point_size,
                label=str(group),
                depthshade=False,
                edgecolors="none"
            )

    # --------------------------------------------------
    # Formatting
    # --------------------------------------------------

    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    if dimensions == 3:
        ax.set_zlabel("Z")

    if legend:
        ax.legend(title="Groups", loc="best")

    ax.grid(True)
    fig.tight_layout()

    return fig, ax



# =============================================================================
# # settings can also be read using settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
# =============================================================================

settings = {"orig_tile_size" : [5200,5200], #x and y 
            "target_tile_size": [1300,1300], #x and y
            "tiling_overlap": [0.1,0.1],#x and y
            "output_directory": "/home/wormulon/Downloads/temp",
            "exported_channels": [], # default is empty list means brightfield only, but could be something like  [0,1] for channels 0 and 1 for fluorescence channels.  
            "class_definition": "/home/wormulon/models/worm_analytic_suite/class_colors.csv",
            "keypoint_model" : "/media/my_device/training data/worm_outline_training_dat/trained_models/worm_keypoints.pt",
            "segmentation_model": "/media/my_device/training data/worm_outline_training_dat/trained_models/worm_seg_YOLO8_V.pt",
            "artifact_suppression_model":"/media/my_device/training data/worm_outline_training_dat/trained_models/artifact_classifier.joblib",
            "confidence":0.1,
            "device":"cpu",
            "permitted_classes":[1,2],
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
image_path = "/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2/"

#calculate wormiformity is only for analytics to train the artifact suppression classifier
a = calculate_wormiformity(json_path,debug=True,image_path=image_path)

#input can be a or a_annotated when loaded

a_annotated = annotate_wormiformity(a,
                                    '/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2.npy',
                                    np.array([0,1,2,3]))
a_annotated = read_wormiformity_data('/home/wormulon/Downloads/temp/OSM6_NG_R2_T1_070526_rep2.npy')

idx = ~np.isnan(a_annotated[4])
labels = a_annotated[4][idx]
data = a_annotated[1][idx,:]


scores,pcs,var = perform_pca(data, normalize=True)


a = 11
b = 7
c = 3

colors = np.array([
    [1, 0, 0],    # Red
    [0, 0.7, 0],  # Green
    #[0, 0, 1]     # Blue
])

fig, ax = gscatter(
    data[:, [a,b,c]],
    labels,
    color_metric=colors,
    alpha=0.8,
    symbol="o"
)
ax.set_xlabel('latent_var ' + str(a))
ax.set_ylabel('latent_var ' + str(b))
ax.set_zlabel('latent_var ' + str(c))
ax.legend(legendList)
plt.show()



fig, ax = gscatter(
    input_mat[:, [0,1]],
    labs[:,label_col],
    color_metric=colors,
    alpha=alpha,
    symbol="o"
)
ax.set_xlabel('latent_var ' + str(a))
ax.set_ylabel('latent_var ' + str(b))
ax.legend(legendList)
plt.show()


fig, ax = gscatter(
    input_mat[:, [1,2]],
    labs[:,label_col],
    color_metric=colors,
    alpha=alpha,
    symbol="o"
)
ax.set_xlabel('latent_var ' + str(b))
ax.set_ylabel('latent_var ' + str(c))
ax.legend(legendList)
plt.show()


# =============================================================================
#  Artifact suppression
# =============================================================================
suppression_report = suppress_artifacts(json_path, settings)
print("Artifact suppression:", suppression_report)

# =============================================================================
# proofreading the overlap between instances
# =============================================================================

settings = {"min_overlap":0.95,"keep_rule":"worm_probability" }
proofread_annotations(json_path,settings)

#verifying the changes
tool = AnnotationTool(image_path,COCO_points,json_path,class_csv)
