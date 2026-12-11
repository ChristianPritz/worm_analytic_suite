"""Train and use a 1D CNN to locate head and tail from COCO polygon outlines.

Coordinates returned by ``load_annotation`` and ``predict`` are in the input
polygon's coordinate system. A probability is the estimated chance that the
true keypoint lies within ``confidence_radius`` times the outline RMS radius
of the predicted point, assuming an isotropic Gaussian prediction error.
"""

import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def _polygon_from_annotation(annotation):
    """Return the largest external COCO polygon, ignoring disconnected islands."""
    polygons = annotation.get("segmentation")
    if not isinstance(polygons, list) or not polygons:
        raise ValueError("Expected a nonempty COCO polygon segmentation")
    candidates = []
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float64)
        if points.ndim == 1:
            if points.size % 2:
                continue
            points = points.reshape(-1, 2)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            continue
        if not np.isfinite(points).all():
            continue
        area = abs(np.sum(points[:, 0] * np.roll(points[:, 1], -1) -
                          points[:, 1] * np.roll(points[:, 0], -1))) / 2
        if area > 0:
            candidates.append((area, points))
    if not candidates:
        raise ValueError("No valid polygon with positive area")
    return max(candidates, key=lambda item: item[0])[1]


def _resample(points, num_vertices):
    if num_vertices < 16 or num_vertices % 16:
        raise ValueError("num_vertices must be at least 16 and divisible by 16")
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("segmentation must be an n x 2 polygon")
    if not np.isfinite(points).all():
        raise ValueError("segmentation has nonfinite coordinates")
    # Remove repeated vertices, including an explicitly repeated closing point.
    lengths = np.linalg.norm(np.diff(np.vstack((points, points[0])), axis=0), axis=1)
    keep = lengths > 1e-10
    points = points[keep]
    if len(points) < 3:
        raise ValueError("segmentation has fewer than three distinct vertices")
    lengths = np.linalg.norm(np.diff(np.vstack((points, points[0])), axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if cumulative[-1] <= 1e-10:
        raise ValueError("segmentation has zero perimeter")
    positions = np.linspace(0, cumulative[-1], num_vertices, endpoint=False)
    closed = np.vstack((points, points[0]))
    return np.column_stack([np.interp(positions, cumulative, closed[:, axis])
                            for axis in range(2)])


def _keypoints(annotation):
    values = np.asarray(annotation.get("keypoints", []), dtype=np.float64)
    if values.size != 6 or not np.isfinite(values).all():
        raise ValueError("Expected exactly two finite COCO x,y,v keypoints")
    values = values.reshape(2, 3)
    if np.any(values[:, 2] <= 0):
        raise ValueError("Both head and tail must be labeled (v > 0)")
    return values[:, :2]


def load_annotation(json_path, annotation_index, num_vertices=512):
    """Load one zero-based annotation; return (outline[N,2], keypoints[2,2])."""
    with open(json_path, encoding="utf-8") as file:
        annotations = json.load(file)["annotations"]
    annotation = annotations[annotation_index]
    return _resample(_polygon_from_annotation(annotation), num_vertices), _keypoints(annotation)


def _frame(points):
    """Return normalized contour and the invertible frame (center, axes, scale)."""
    center = points.mean(axis=0)
    centered = points - center
    covariance = centered.T @ centered / len(points)
    values, vectors = np.linalg.eigh(covariance)
    if values[-1] <= 1e-12:
        raise ValueError("Degenerate outline")
    major = vectors[:, -1]
    # Stable sign for the PCA axis in image coordinates. Rotation augmentation
    # comes after this alignment, so it cannot change the labels' frame.
    if major[np.argmax(np.abs(major))] < 0:
        major = -major
    minor = np.array([-major[1], major[0]])
    axes = np.column_stack((major, minor))
    scale = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
    return centered @ axes / scale, center, axes, scale


class ConvBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=7):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(out_channels), nn.GELU(),
            nn.Conv1d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels), nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock1D(in_channels, out_channels)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        features = self.conv(x)
        return features, self.pool(features)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock1D(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        return self.conv(torch.cat((x, skip), dim=1))


class WormCNN(nn.Module):
    """The supplied encoder/decoder, with a global direct regression head."""
    def __init__(self, in_channels=2, base_channels=64):
        super().__init__()
        c = base_channels
        self.enc1 = EncoderBlock(in_channels, c)
        self.enc2 = EncoderBlock(c, 2*c)
        self.enc3 = EncoderBlock(2*c, 4*c)
        self.enc4 = EncoderBlock(4*c, 8*c)
        self.bottleneck = ConvBlock1D(8*c, 8*c)
        self.dec4 = DecoderBlock(8*c, 8*c, 4*c)
        self.dec3 = DecoderBlock(4*c, 4*c, 2*c)
        self.dec2 = DecoderBlock(2*c, 2*c, c)
        self.dec1 = DecoderBlock(c, c, c)
        # A 1D position map is unsuitable for direct (x,y) regression. Pool
        # globally to make the output insensitive to contour start and winding.
        self.output = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                    nn.Linear(c, 4*c), nn.GELU(), nn.Linear(4*c, 6))

    def forward(self, x):
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)
        s4, x = self.enc4(x)
        x = self.bottleneck(x)
        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        prediction = self.output(x)
        return prediction[:, :4].reshape(-1, 2, 2), prediction[:, 4:].clamp(-4, 2)


class _OutlineDataset(Dataset):
    def __init__(self, records, augment, seed):
        self.records = records
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        outline, keypoints = self.records[index][:2]
        outline = outline.copy()
        keypoints = keypoints.copy()
        if self.augment.get("shift_start", False):
            outline = np.roll(outline, self.rng.integers(len(outline)), axis=0)
        if self.augment.get("reverse_contour", False) and self.rng.random() < 0.5:
            outline = outline[::-1].copy()
        if self.augment.get("rotate", False):
            angle = self.rng.uniform(-np.pi, np.pi)
            matrix = np.array([[np.cos(angle), -np.sin(angle)],
                               [np.sin(angle), np.cos(angle)]])
            outline = outline @ matrix.T
            keypoints = keypoints @ matrix.T
        if self.augment.get("scale", False):
            factor = self.rng.uniform(0.8, 1.2)
            outline *= factor
            keypoints *= factor
        return torch.from_numpy(outline.T.copy().astype(np.float32)), torch.from_numpy(keypoints.astype(np.float32))


def _split_indices(records, ratio, seed):
    if isinstance(ratio, dict):
        ratio = [ratio[key] for key in ("train", "val", "test")]
    ratio = np.asarray(ratio, dtype=float)
    if ratio.shape != (3,) or np.any(ratio <= 0) or not np.isclose(ratio.sum(), 1):
        raise ValueError("split_ratio must be three positive train/val/test fractions summing to 1")
    # Group by image to avoid leakage from multiple worms in the same frame.
    groups = list(dict.fromkeys(record[2] for record in records))
    if len(groups) < 3:
        raise ValueError("At least three distinct image_id values are needed")
    cuts = np.cumsum(ratio)[:2] * len(groups)
    n_train = max(1, min(len(groups)-2, round(cuts[0])))
    n_val_end = max(n_train+1, min(len(groups)-1, round(cuts[1])))
    categories = sorted({record[4] for record in records})
    category_index = {category: index for index, category in enumerate(categories)}
    group_counts = np.zeros((len(groups), len(categories)), dtype=np.int64)
    group_index = {group: index for index, group in enumerate(groups)}
    for record in records:
        group_counts[group_index[record[2]], category_index[record[4]]] += 1
    overall_mix = group_counts.sum(axis=0) / len(records)
    target_counts = ratio * len(records)
    rng = np.random.default_rng(seed)
    best_score = float("inf")
    best_order = None
    # Search reproducibly for image-disjoint splits with similar annotation
    # counts and category mixes. Large groups make exact stratification impossible.
    for _ in range(2000):
        order = rng.permutation(len(groups))
        counts = np.array([group_counts[part].sum(axis=0) for part in
                           (order[:n_train], order[n_train:n_val_end], order[n_val_end:])])
        totals = counts.sum(axis=1)
        count_error = np.mean(np.abs(totals / target_counts - 1))
        mix_error = np.mean(np.abs(counts / totals[:, None] - overall_mix).sum(axis=1))
        score = count_error + mix_error
        if score < best_score:
            best_score, best_order = score, order
    ordered_groups = [groups[index] for index in best_order]
    group_sets = [set(ordered_groups[:n_train]), set(ordered_groups[n_train:n_val_end]),
                  set(ordered_groups[n_val_end:])]
    return [[record for record in records if record[2] in subset] for subset in group_sets]


def _make_optimizer(model, name, learning_rate, weight_decay, momentum):
    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay,
                               momentum=momentum)
    raise ValueError("optimizer must be 'adamw', 'adam', or 'sgd'")


def _save_checkpoint(checkpoint, savepath):
    """Replace the checkpoint atomically so an interrupted write leaves the old best intact."""
    with tempfile.NamedTemporaryFile(dir=savepath.parent, prefix=f".{savepath.name}.",
                                     suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, savepath)
    finally:
        temporary.unlink(missing_ok=True)


def _loss(mean, log_sigma, target):
    sigma2 = torch.exp(2 * log_sigma)
    squared_error = ((mean - target) ** 2).sum(dim=-1)
    return (squared_error / (2 * sigma2) + 2 * log_sigma).mean()


def _outside_polygon_squared_distance(points, contours):
    """Squared distance to the boundary outside the polygon; zero inside.

    ``points`` has shape (batch, 2 keypoints, xy) and ``contours`` has shape
    (batch, xy, vertices). The even-odd rule handles concave polygons and is
    independent of contour direction. Segment distance supplies the gradient.
    """
    vertices = contours.transpose(1, 2)
    start = vertices[:, None, :, :]
    end = torch.roll(start, shifts=-1, dims=2)
    edge = end - start
    point = points[:, :, None, :]

    fraction = ((point - start) * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-12)
    closest = start + fraction.clamp(0.0, 1.0)[..., None] * edge
    distance_squared = (point - closest).square().sum(-1).min(dim=-1).values

    start_x, start_y = start[..., 0], start[..., 1]
    end_x, end_y = end[..., 0], end[..., 1]
    point_x, point_y = point[..., 0], point[..., 1]
    delta_y = end_y - start_y
    safe_delta_y = torch.where(delta_y == 0, torch.ones_like(delta_y), delta_y)
    crossing_x = start_x + (point_y - start_y) * (end_x - start_x) / safe_delta_y
    crossings = ((start_y > point_y) != (end_y > point_y)) & (point_x < crossing_x)
    inside = crossings.sum(dim=-1).remainder(2).bool()
    return torch.where(inside, torch.zeros_like(distance_squared), distance_squared)


def _evaluate(model, loader, device):
    model.eval()
    errors, sigmas, outside_squared = [], [], []
    with torch.no_grad():
        for contours, targets in loader:
            contours = contours.to(device)
            mean, log_sigma = model(contours)
            error = torch.linalg.vector_norm(mean.cpu() - targets, dim=-1).numpy()
            errors.append(error)
            sigmas.append(log_sigma.exp().cpu().numpy())
            outside_squared.append(_outside_polygon_squared_distance(mean, contours).cpu().numpy())
    return np.concatenate(errors), np.concatenate(sigmas), np.concatenate(outside_squared)


def _selection_score(metric, nll, objective, errors):
    """Return the scalar minimized when choosing the saved checkpoint."""
    if metric == "objective":
        return objective
    if metric == "nll":
        return nll
    if metric == "mean_error_rms":
        return float(np.mean(errors))
    if metric == "median_error_rms":
        return float(np.median(errors))
    raise ValueError("selection_metric must be 'objective', 'nll', "
                     "'mean_error_rms', or 'median_error_rms'")


def train(json_path, settings):
    """Train, save best validation model, evaluate held-out test, print and return report.

    Required settings: ``split_ratio`` and ``savepath``. Optional settings:
    ``num_vertices``, ``epochs``, ``batch_size``, ``base_learning_rate`` (or
    legacy ``learning_rate``), ``optimizer``, ``weight_decay``, ``momentum``,
    ``seed``, ``device``, ``base_channels``, ``confidence_radius``,
    ``outside_polygon_weight`` (default 2.0), ``selection_metric`` (default
    ``objective``), and
    augmentation booleans ``shift_start``, ``reverse_contour``, ``rotate``,
    ``scale``. The lowest chosen validation metric is saved after every
    improving epoch. The training objective is Gaussian NLL plus weighted
    squared distance outside the polygon. The coordinate error metrics are
    Euclidean distances averaged or medianed over both keypoints and all
    validation annotations, measured in normalized outline RMS units.
    """
    settings = dict(settings)
    if "savepath" not in settings:
        raise ValueError("settings must include savepath")
    num_vertices = int(settings.get("num_vertices", 512))
    _resample(np.array([[0, 0], [1, 0], [0, 1]]), num_vertices)
    confidence_radius = float(settings.get("confidence_radius", 0.1))
    if not np.isfinite(confidence_radius) or confidence_radius <= 0:
        raise ValueError("confidence_radius must be positive and finite")
    outside_polygon_weight = float(settings.get("outside_polygon_weight", 2.0))
    if not np.isfinite(outside_polygon_weight) or outside_polygon_weight < 0:
        raise ValueError("outside_polygon_weight must be nonnegative and finite")
    selection_metric = str(settings.get("selection_metric", "objective")).lower()
    if selection_metric not in {"objective", "nll", "mean_error_rms", "median_error_rms"}:
        raise ValueError("selection_metric must be 'objective', 'nll', "
                         "'mean_error_rms', or 'median_error_rms'")
    seed = int(settings.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    with open(json_path, encoding="utf-8") as file:
        annotations = json.load(file)["annotations"]
    records = []
    skipped = 0
    for index, annotation in enumerate(annotations):
        try:
            outline = _resample(_polygon_from_annotation(annotation), num_vertices)
            keypoints = _keypoints(annotation)
            normalized, center, axes, scale = _frame(outline)
            targets = (keypoints - center) @ axes / scale
            records.append((normalized, targets, annotation.get("image_id", index), scale,
                            annotation.get("category_id", -1)))
        except ValueError:
            skipped += 1
    train_records, val_records, test_records = _split_indices(records, settings.get("split_ratio", (0.7, 0.15, 0.15)), seed)
    augmentation = {key: bool(settings.get(key, True)) for key in
                    ("shift_start", "reverse_contour", "rotate", "scale")}
    batch_size = int(settings.get("batch_size", 32))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    train_loader = DataLoader(_OutlineDataset(train_records, augmentation, seed), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_OutlineDataset(val_records, {}, seed), batch_size=batch_size)
    test_loader = DataLoader(_OutlineDataset(test_records, {}, seed), batch_size=batch_size)
    requested_device = settings.get("device")
    device = torch.device(requested_device if requested_device is not None else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    base_channels = int(settings.get("base_channels", 64))
    model = WormCNN(base_channels=base_channels).to(device)
    optimizer_name = str(settings.get("optimizer", "adamw")).lower()
    learning_rate = float(settings.get("base_learning_rate", settings.get("learning_rate", 3e-4)))
    weight_decay = float(settings.get("weight_decay", 1e-4))
    momentum = float(settings.get("momentum", 0.9))
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("base_learning_rate must be positive and finite")
    if not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite")
    if not np.isfinite(momentum) or not 0 <= momentum < 1:
        raise ValueError("momentum must be in [0, 1)")
    optimizer = _make_optimizer(model, optimizer_name, learning_rate, weight_decay, momentum)
    epochs = int(settings.get("epochs", 30))
    if epochs < 1:
        raise ValueError("epochs must be positive")
    savepath = Path(settings["savepath"]).expanduser().resolve()
    savepath.parent.mkdir(parents=True, exist_ok=True)
    print(f"Best checkpoint path: {savepath}")
    best_score = float("inf")
    best_objective = float("inf")
    best_nll = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, train_nll_total = 0.0, 0.0
        for contours, targets in train_loader:
            contours, targets = contours.to(device), targets.to(device)
            optimizer.zero_grad()
            mean, log_sigma = model(contours)
            nll = _loss(mean, log_sigma, targets)
            outside_squared = _outside_polygon_squared_distance(mean, contours).mean()
            loss = nll + outside_polygon_weight * outside_squared
            loss.backward()
            optimizer.step()
            total += loss.item() * len(contours)
            train_nll_total += nll.item() * len(contours)
        model.eval()
        validation_total, validation_nll_total, validation_outside_total = 0.0, 0.0, 0.0
        validation_errors = []
        with torch.no_grad():
            for contours, targets in val_loader:
                contours, targets = contours.to(device), targets.to(device)
                mean, log_sigma = model(contours)
                nll = _loss(mean, log_sigma, targets)
                outside_squared = _outside_polygon_squared_distance(mean, contours).mean()
                validation_nll_total += nll.item() * len(contours)
                validation_outside_total += outside_squared.item() * len(contours)
                validation_total += (nll + outside_polygon_weight * outside_squared).item() * len(contours)
                validation_errors.append(torch.linalg.vector_norm(mean - targets, dim=-1).cpu().numpy())
        validation_objective = validation_total / len(val_records)
        validation_nll = validation_nll_total / len(val_records)
        validation_outside = validation_outside_total / len(val_records)
        validation_errors = np.concatenate(validation_errors)
        validation_mean_error = float(validation_errors.mean())
        validation_median_error = float(np.median(validation_errors))
        selection_score = _selection_score(selection_metric, validation_nll,
                                           validation_objective, validation_errors)
        print(f"Epoch {epoch}/{epochs}: train_objective={total/len(train_records):.4f} "
              f"train_nll={train_nll_total/len(train_records):.4f} "
              f"val_objective={validation_objective:.4f} val_nll={validation_nll:.4f} "
              f"val_outside_mse={validation_outside:.4f} "
              f"val_mean_error_rms={validation_mean_error:.4f} "
              f"val_median_error_rms={validation_median_error:.4f} "
              f"selection_score={selection_score:.4f}")
        if not np.isfinite(selection_score) or not np.isfinite(validation_objective):
            raise FloatingPointError(f"Validation metric became nonfinite at epoch {epoch}")
        if selection_score < best_score:
            best_score, best_objective, best_nll, best_epoch = (
                selection_score, validation_objective, validation_nll, epoch)
            _save_checkpoint({"model_state": model.state_dict(), "num_vertices": num_vertices,
                              "base_channels": base_channels, "confidence_radius": confidence_radius,
                              "calibration": 1.0, "best_epoch": epoch,
                              "validation_nll": validation_nll,
                              "validation_objective": validation_objective,
                              "selection_metric": selection_metric,
                              "best_validation_score": selection_score,
                              "outside_polygon_weight": outside_polygon_weight,
                              "optimizer": optimizer_name, "base_learning_rate": learning_rate}, savepath)
    checkpoint = torch.load(savepath, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    val_error, val_sigma, val_outside_squared = _evaluate(model, val_loader, device)
    val_input_error = val_error * np.asarray([record[3] for record in val_records])[:, None]
    # A single scalar variance correction fitted on validation only.
    calibration = float(np.sqrt(np.mean((val_error / val_sigma) ** 2) / 2))
    calibration = max(calibration, 1e-6)
    checkpoint["calibration"] = calibration
    _save_checkpoint(checkpoint, savepath)
    test_error, test_sigma, test_outside_squared = _evaluate(model, test_loader, device)
    test_pixel_error = test_error * np.asarray([record[3] for record in test_records])[:, None]
    radius = checkpoint["confidence_radius"]
    probabilities = -np.expm1(-radius**2 / (2 * (calibration * test_sigma)**2))
    categories = sorted(set(record[4] for record in records))
    split_categories = {
        name: {str(category): sum(record[4] == category for record in split)
               for category in categories}
        for name, split in (("train", train_records), ("val", val_records),
                            ("test", test_records))
    }
    report = {
        "model_path": str(savepath), "annotations_total": len(annotations),
        "annotations_skipped": skipped,
        "optimizer": optimizer_name, "base_learning_rate": learning_rate,
        "outside_polygon_weight": outside_polygon_weight,
        "selection_metric": selection_metric, "best_validation_score": best_score,
        "split_annotations": {"train": len(train_records), "val": len(val_records), "test": len(test_records)},
        "split_images": {"train": len(set(r[2] for r in train_records)),
                         "val": len(set(r[2] for r in val_records)),
                         "test": len(set(r[2] for r in test_records))},
        "split_categories": split_categories,
        "best_epoch": best_epoch, "validation_nll": best_nll,
        "validation_objective": best_objective,
        "validation_outside_fraction": (val_outside_squared > 1e-10).mean(axis=0).tolist(),
        "validation_mean_outside_distance_rms_units": np.sqrt(val_outside_squared).mean(axis=0).tolist(),
        "validation_mean_error_rms_units": val_error.mean(axis=0).tolist(),
        "validation_median_error_rms_units": np.median(val_error, axis=0).tolist(),
        "validation_mean_error_input_units": val_input_error.mean(axis=0).tolist(),
        "validation_median_error_input_units": np.median(val_input_error, axis=0).tolist(),
        "test_mean_error_rms_units": test_error.mean(axis=0).tolist(),
        "test_median_error_rms_units": np.median(test_error, axis=0).tolist(),
        "test_mean_error_input_units": test_pixel_error.mean(axis=0).tolist(),
        "test_median_error_input_units": np.median(test_pixel_error, axis=0).tolist(),
        "test_outside_fraction": (test_outside_squared > 1e-10).mean(axis=0).tolist(),
        "test_mean_outside_distance_rms_units": np.sqrt(test_outside_squared).mean(axis=0).tolist(),
        "test_within_confidence_radius": (test_error <= radius).mean(axis=0).tolist(),
        "test_mean_predicted_probability": probabilities.mean(axis=0).tolist(),
        "confidence_radius_rms_units": radius,
    }
    print(json.dumps(report, indent=2))
    return report


class OutlineKeypointPredictor:
    """Reuse a trained checkpoint across many polygon predictions."""

    def __init__(self, model_path, device="cpu"):
        self.device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        self.num_vertices = checkpoint["num_vertices"]
        self.calibration = checkpoint["calibration"]
        self.confidence_radius = checkpoint["confidence_radius"]
        self.model = WormCNN(base_channels=checkpoint["base_channels"]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def predict(self, segmentation):
        """Return (head/tail coordinates[2,2], calibrated probabilities[2])."""
        outline = _resample(segmentation, self.num_vertices)
        normalized, center, axes, scale = _frame(outline)
        tensor = torch.from_numpy(normalized.T.copy().astype(np.float32))[None].to(self.device)
        with torch.inference_mode():
            mean, log_sigma = self.model(tensor)
        keypoints = mean[0].cpu().numpy().astype(np.float64) * scale @ axes.T + center
        sigma = log_sigma[0].exp().cpu().numpy() * self.calibration
        probabilities = -np.expm1(-self.confidence_radius**2 / (2 * sigma**2))
        return keypoints, probabilities


def predict(segmentation, model_path, plot=False, actual_keypoints=None):
    """Return (keypoints[2,2], probabilities[2]) in the input coordinates.

    If ``plot`` is true, optionally overlay ``actual_keypoints`` as a (2, 2)
    array with the same head/tail markers at 0.7 opacity.
    """
    keypoints, probabilities = OutlineKeypointPredictor(model_path).predict(segmentation)
    if plot:
        import matplotlib.pyplot as plt
        if actual_keypoints is not None:
            actual_keypoints = np.asarray(actual_keypoints, dtype=np.float64)
            if actual_keypoints.shape != (2, 2) or not np.isfinite(actual_keypoints).all():
                raise ValueError("actual_keypoints must be a finite 2 x 2 array")
        polygon = np.asarray(segmentation)
        closed = np.vstack((polygon, polygon[0]))
        plt.figure()
        plt.plot(closed[:, 0], closed[:, 1], "k-")
        plt.plot(*keypoints[0], "+", color="red", markersize=12, label="predicted head")
        plt.plot(*keypoints[1], "o", color="blue", fillstyle="none", markersize=9,
                 label="predicted tail")
        if actual_keypoints is not None:
            plt.plot(*actual_keypoints[0], "+", color="red", markersize=16,
                     alpha=0.7, label="actual head")
            plt.plot(*actual_keypoints[1], "o", color="blue", fillstyle="none",
                     markersize=12, alpha=0.7, label="actual tail")
        plt.gca().set_aspect("equal", adjustable="box")
        plt.gca().invert_yaxis()
        plt.legend()
        plt.show()
    return keypoints, probabilities
