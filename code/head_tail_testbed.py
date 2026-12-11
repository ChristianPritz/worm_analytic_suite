#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 14:14:10 2026

@author: wormulon
"""

import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

from shapely.geometry import Polygon, LineString, MultiLineString, GeometryCollection


# ============================================================
# 1. GEOMETRY HELPERS
# ============================================================

def get_largest_polygon(segmentation):
    """
    Convert a COCO polygon segmentation into a Shapely Polygon.
    If multiple polygons exist, retain the largest component.
    """

    if not isinstance(segmentation, list) or len(segmentation) == 0:
        raise ValueError("Expected COCO polygon segmentation, not RLE.")

    polygons = []

    for seg in segmentation:
        if len(seg) < 6:
            continue

        coords = np.asarray(seg, dtype=float).reshape(-1, 2)

        poly = Polygon(coords)

        if not poly.is_valid:
            poly = poly.buffer(0)

        if poly.geom_type == "Polygon" and not poly.is_empty:
            polygons.append(poly)

        elif poly.geom_type == "MultiPolygon":
            polygons.extend(list(poly.geoms))

    if not polygons:
        raise ValueError("No valid polygon found.")

    return max(polygons, key=lambda p: p.area)


def get_contour(poly):
    """
    Extract an ordered OpenCV contour from a Shapely polygon.
    """

    coords = np.asarray(poly.exterior.coords[:-1], dtype=np.float32)

    contour = coords.reshape(-1, 1, 2)

    return contour[:, 0, :]


def transform_to_pca(coords):
    """
    Rotate polygon coordinates into their PCA coordinate system.

    x = longitudinal axis
    y = transverse axis
    """

    center = coords.mean(axis=0)

    centered = coords - center

    cov = np.cov(centered.T)

    eigvals, eigvecs = np.linalg.eigh(cov)

    order = np.argsort(eigvals)[::-1]

    eigvecs = eigvecs[:, order]

    # Ensure a consistent right-handed coordinate system
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 1] *= -1

    transformed = centered @ eigvecs

    return transformed, center, eigvecs


def extract_line_lengths(geom):
    """
    Recursively extract lengths of line components
    from a Shapely intersection.
    """

    if geom.is_empty:
        return []

    if geom.geom_type == "LineString":
        return [geom.length]

    if geom.geom_type in ("MultiLineString", "GeometryCollection"):
        lengths = []

        for g in geom.geoms:
            lengths.extend(extract_line_lengths(g))

        return lengths

    return []


def cross_section_width(poly, x, ymin, ymax):
    """
    Calculate the polygon width perpendicular to its PCA axis
    at longitudinal position x.
    """

    line = LineString([(x, ymin), (x, ymax)])

    intersection = poly.intersection(line)

    lengths = extract_line_lengths(intersection)

    return sum(lengths) if lengths else 0.0


# ============================================================
# 2. METRIC 1: LOCAL CAP ROUNDNESS
# ============================================================

def cap_roundness(coords, end, length, local_width):
    """
    Algebraic circle fit to the local contour around an endpoint.

    Larger normalized radius = more rounded cap.
    """

    if local_width <= 0:
        return 0.0

    x = coords[:, 0]

    if end == "left":
        cap = coords[x < x.min() + 0.12 * length]
    else:
        cap = coords[x > x.max() - 0.12 * length]

    if len(cap) < 6:
        return 0.0

    px = cap[:, 0]
    py = cap[:, 1]

    # Algebraic circle fitting:
    # x² + y² + D*x + E*y + F = 0

    A = np.column_stack((px, py, np.ones(len(px))))

    b = -(px**2 + py**2)

    try:
        D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]

        radius_sq = (D**2 + E**2) / 4 - F

        if radius_sq <= 0:
            return 0.0

        radius = np.sqrt(radius_sq)

        return radius / local_width

    except np.linalg.LinAlgError:
        return 0.0


# ============================================================
# 3. METRIC 2: TAPER EXPONENT
# ============================================================

def taper_exponent(poly, end, length, ymin, ymax):
    """
    Fit width = a * distance**p.

    A high exponent indicates a sharper, more pointed endpoint.

    A lower exponent indicates a more gradual, rounded endpoint.
    """

    distances = np.linspace(
        0.04 * length,
        0.25 * length,
        12
    )

    widths = []

    for d in distances:

        if end == "left":
            x = poly.bounds[0] + d
        else:
            x = poly.bounds[2] - d

        w = cross_section_width(poly, x, ymin, ymax)

        widths.append(w)

    distances = np.asarray(distances)
    widths = np.asarray(widths)

    valid = widths > 0

    if valid.sum() < 5:
        return np.nan

    # Log-log regression
    slope, intercept = np.polyfit(
        np.log(distances[valid]),
        np.log(widths[valid]),
        1
    )

    return float(slope)


# ============================================================
# 4. METRIC 3: ENDPOINT OPENING ANGLE
# ============================================================

def endpoint_angle(coords, end):
    """
    Calculate the angle between the two contour flanks
    surrounding the endpoint.

    Larger angle = more rounded endpoint.
    """

    # Identify the contour vertex at the extreme x position
    if end == "left":
        idx = np.argmin(coords[:, 0])
    else:
        idx = np.argmax(coords[:, 0])

    n = len(coords)

    # Select contour points on either side of the tip.
    # A proportional window makes this less dependent on
    # polygon resolution.
    k = max(3, int(0.035 * n))

    tip = coords[idx]

    p1 = coords[(idx - k) % n]
    p2 = coords[(idx + k) % n]

    v1 = p1 - tip
    v2 = p2 - tip

    norm = np.linalg.norm(v1) * np.linalg.norm(v2)

    if norm == 0:
        return 0.0

    cosine = np.dot(v1, v2) / norm

    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


# ============================================================
# 5. NORMALIZE TWO ENDPOINTS
# ============================================================

def pairwise_normalize(v1, v2, higher_is_head=True):
    """
    Normalize a metric between two endpoints.

    Returns values between 0 and 1.

    1 = stronger head-like characteristic.
    0 = stronger tail-like characteristic.
    """

    if not np.isfinite(v1) or not np.isfinite(v2):
        return 0.5, 0.5

    diff = v1 - v2

    if abs(diff) < 1e-8:
        return 0.5, 0.5

    if higher_is_head:
        if diff > 0:
            return 1.0, 0.0
        else:
            return 0.0, 1.0

    else:
        if diff < 0:
            return 1.0, 0.0
        else:
            return 0.0, 1.0


# ============================================================
# 6. CORE FUNCTION: ID_HEAD_TAIL
# ============================================================

def id_head_tail(segmentation, weights=(0.40, 0.35, 0.25)):
    """
    Identify head and tail based exclusively on polygon geometry.

    Metrics:
        1. Local cap roundness
        2. Taper exponent
        3. Endpoint opening angle

    Returns:
        head, tail: endpoint coordinates in original image space
        scores: weighted head scores
        metrics: raw geometric measurements
    """

    poly_original = get_largest_polygon(segmentation)

    coords_original = get_contour(poly_original)

    # PCA transformation
    coords, center, basis = transform_to_pca(coords_original)

    # Construct transformed Shapely polygon
    poly = Polygon(coords)

    xmin, ymin, xmax, ymax = poly.bounds

    length = xmax - xmin

    if length <= 0:
        raise ValueError("Invalid worm longitudinal axis.")

    # Candidate endpoints
    endpoints = {
        "left": np.array([
            xmin + 0.015 * length,
            np.mean(coords[coords[:, 0] < xmin + 0.03 * length, 1])
        ]),
        "right": np.array([
            xmax - 0.015 * length,
            np.mean(coords[coords[:, 0] > xmax - 0.03 * length, 1])
        ])
    }

    # Local widths for roundness normalization
    width_left = cross_section_width(
        poly, xmin + 0.12 * length, ymin - length, ymax + length
    )

    width_right = cross_section_width(
        poly, xmax - 0.12 * length, ymin - length, ymax + length
    )

    # Calculate raw metrics
    metrics = {}

    for end in ("left", "right"):

        if end == "left":
            local_width = width_left
        else:
            local_width = width_right

        metrics[end] = {
            "roundness": cap_roundness(
                coords, end, length, local_width
            ),

            "taper": taper_exponent(
                poly, end, length, ymin - length, ymax + length
            ),

            "angle": endpoint_angle(coords, end)
        }

    # Normalize each metric:
    # Roundness: higher = head
    # Taper: lower exponent = head
    # Angle: higher = head

    R_left, R_right = pairwise_normalize(
        metrics["left"]["roundness"],
        metrics["right"]["roundness"],
        higher_is_head=True
    )

    T_left, T_right = pairwise_normalize(
        metrics["left"]["taper"],
        metrics["right"]["taper"],
        higher_is_head=False
    )

    A_left, A_right = pairwise_normalize(
        metrics["left"]["angle"],
        metrics["right"]["angle"],
        higher_is_head=True
    )

    # Weighted scores
    wR, wT, wA = weights

    score_left = wR * R_left + wT * T_left + wA * A_left

    score_right = wR * R_right + wT * T_right + wA * A_right

    scores = {
        "left": float(score_left),
        "right": float(score_right)
    }

    # Assign identities
    head_side = max(scores, key=scores.get)

    tail_side = "right" if head_side == "left" else "left"

    # Transform endpoint coordinates back into original image space
    head = center + endpoints[head_side] @ basis.T

    tail = center + endpoints[tail_side] @ basis.T

    result = {
        "head": head,
        "tail": tail,
        "head_side": head_side,
        "tail_side": tail_side,
        "scores": scores,
        "metrics": metrics,
        "polygon": poly_original
    }

    return result


# ============================================================
# 7. COCO PROCESSING + VISUALIZATION
# ============================================================

def analyse_coco_worms(json_path, indices, weights=(0.40, 0.35, 0.25)):
    """
    Process selected COCO annotation indices.

    Parameters
    ----------
    json_path : str
        Path to COCO JSON file.

    indices : list
        Indices of annotations to analyse.

    weights : tuple
        Weights for roundness, taper and angle.

    Returns
    -------
    results : dict
        Results indexed by annotation index.
    """

    with open(json_path, "r") as f:
        coco = json.load(f)

    annotations = coco["annotations"]

    results = {}

    n = len(indices)

    fig, axes = plt.subplots(
        n, 1,
        figsize=(8, 5 * n),
        squeeze=False
    )

    for plot_idx, ann_idx in enumerate(indices):

        ax = axes[plot_idx, 0]

        annotation = annotations[ann_idx]

        segmentation = annotation["segmentation"]

        try:

            result = id_head_tail(
                segmentation,
                weights=weights
            )

            poly = result["polygon"]

            x, y = poly.exterior.xy

            # Worm outline
            ax.plot(x, y, color="black", linewidth=1.5)

            # Head
            head = result["head"]

            ax.scatter(
                head[0], head[1],
                marker="+",
                s=180,
                linewidths=3,
                color="red",
                label="Head"
            )

            # Tail
            tail = result["tail"]

            ax.scatter(
                tail[0], tail[1],
                marker="o",
                s=90,
                facecolors="none",
                edgecolors="blue",
                linewidths=2,
                label="Tail"
            )

            ax.set_title(
                f"Annotation {ann_idx} | "
                f"Head: {result['head_side']} | "
                f"Scores: {result['scores']}"
            )

            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.legend()
            ax.grid(alpha=0.2)

            results[ann_idx] = result

            print(f"\nAnnotation {ann_idx}")
            print("Head score:", result["scores"])
            print("Metrics:", result["metrics"])
            print("Head:", result["head"])
            print("Tail:", result["tail"])

        except Exception as e:

            print(f"Annotation {ann_idx} failed: {e}")

            ax.set_title(f"Annotation {ann_idx} - FAILED")

    plt.tight_layout()
    plt.show()

    return results
