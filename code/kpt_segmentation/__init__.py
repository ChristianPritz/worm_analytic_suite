"""Outline based head and tail detection."""

from .outline_keypoints import OutlineKeypointPredictor, WormCNN, load_annotation, predict, train

__all__ = ["OutlineKeypointPredictor", "WormCNN", "load_annotation", "predict", "train"]
