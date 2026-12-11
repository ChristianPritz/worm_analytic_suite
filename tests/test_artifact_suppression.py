"""Focused checks for classifier-based COCO filtering."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from wormiformity import suppress_artifacts
from json_proofreading import GlobalInstance, _keep_index, _validate_settings, proofread_annotations
from shapely.geometry import Polygon


class FixedClassifier:
    classes_ = np.array([0, 1, 2, 3])

    def predict(self, features):
        assert features.shape == (3, 14)
        return np.array([1, 2, 1])

    def predict_proba(self, features):
        assert features.shape == (3, 14)
        return np.array([[0.05, 0.85, 0.05, 0.05],
                         [0.02, 0.03, 0.90, 0.05],
                         [0.10, 0.80, 0.05, 0.05]])


class SuppressionTests(unittest.TestCase):
    def test_filters_and_renumbers_without_changing_image_links(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.json"
            polygon = [[2, 2, 12, 2, 12, 12, 2, 12]]
            original = {
                "images": [{"id": 10, "width": 20, "height": 20},
                           {"id": 20, "width": 20, "height": 20}],
                "annotations": [
                    {"id": 7, "image_id": 10, "segmentation": polygon, "wormiformity": 0.3},
                    {"id": 8, "image_id": 20, "segmentation": polygon},
                    {"id": 12, "image_id": 20, "segmentation": polygon},
                ],
            }
            path.write_text(json.dumps(original), encoding="utf-8")
            with patch("artifact_classification.artifact_classifier.load_classifier",
                       return_value=FixedClassifier()):
                report = suppress_artifacts(str(path), {
                    "artifact_suppression_model": "unused.joblib", "permitted_classes": [1]
                })
            result = json.loads(path.read_text(encoding="utf-8"))
            annotations = result["annotations"]
            self.assertEqual(report["removed"], 1)
            self.assertEqual([ann["id"] for ann in annotations], [1, 2])
            self.assertEqual([ann["image_id"] for ann in annotations], [10, 20])
            self.assertEqual([ann["artifact_class"] for ann in annotations], [1, 1])
            self.assertEqual([ann["worm_probability"] for ann in annotations], [0.85, 0.8])
            self.assertTrue(all(len(ann["shape_vector"]) == 14 for ann in annotations))
            self.assertTrue(all("wormiformity" not in ann for ann in annotations))

    def test_bad_image_reference_does_not_change_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.json"
            original = {"images": [], "annotations": [{"id": 1, "image_id": 99,
                         "segmentation": [[0, 0, 5, 0, 5, 5]]}]}
            path.write_text(json.dumps(original), encoding="utf-8")
            with patch("artifact_classification.artifact_classifier.load_classifier",
                       return_value=FixedClassifier()):
                with self.assertRaisesRegex(ValueError, "missing image"):
                    suppress_artifacts(str(path), {
                        "artifact_suppression_model": "unused.joblib", "permitted_classes": [1]
                    })
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), original)

    def test_proofreading_ranks_by_worm_probability(self):
        geometry = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])
        instances = [GlobalInstance({"id": 1, "worm_probability": 0.3}, {}, geometry,
                                    (1, 1), 1),
                     GlobalInstance({"id": 2, "worm_probability": 0.9}, {}, geometry,
                                    (1, 1), 1)]
        rule = _validate_settings({})["keep_rule"]
        self.assertEqual(rule, "worm_probability")
        self.assertEqual(_keep_index([0, 1], instances, rule), 1)

    def test_proofreading_renumbers_after_overlap_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.json"
            images = [{"id": image_id, "width": 20, "height": 20,
                       "orig_image_position": position, "orig_czi_name": "source.czi",
                       "channel": 0}
                      for image_id, position in ((10, [0, 0, 20, 20]),
                                                 (20, [0, 0, 20, 20]),
                                                 (30, [100, 0, 20, 20]))]
            annotations = [{"id": annotation_id, "image_id": image_id,
                            "category_id": 1, "segmentation": [[2, 2, 12, 2, 12, 12, 2, 12]],
                            "worm_probability": probability}
                           for annotation_id, image_id, probability in
                           ((7, 10, 0.9), (8, 20, 0.3), (12, 30, 0.8))]
            path.write_text(json.dumps({"images": images, "annotations": annotations}),
                            encoding="utf-8")
            report = proofread_annotations(path, {"min_overlap": 0.95})
            retained = json.loads(path.read_text(encoding="utf-8"))["annotations"]
            self.assertEqual(report["removed_annotation_ids"], [8])
            self.assertEqual(report["annotation_id_map"], {7: 1, 12: 2})
            self.assertEqual([ann["id"] for ann in retained], [1, 2])
            self.assertEqual([ann["image_id"] for ann in retained], [10, 30])


if __name__ == "__main__":
    unittest.main()
