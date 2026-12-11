from pathlib import Path
from types import SimpleNamespace

import numpy as np

from CZI_slicer import DetectorIO, Slicer, load_class_definition, yolo_to_coco_adapter_complete


def _result(with_detection=True):
    count = 1 if with_detection else 0
    boxes = SimpleNamespace(
        xyxy=np.array([[10, 20, 50, 80]], dtype=float) if count else np.empty((0, 4)),
        cls=np.array([3], dtype=float) if count else np.empty((0,)),
        conf=np.array([0.9], dtype=float) if count else np.empty((0,)),
    )
    masks = SimpleNamespace(xy=[np.array([[10, 20], [50, 20], [50, 80]], dtype=float)]) if count else None
    return SimpleNamespace(
        boxes=boxes, masks=masks, keypoints=None, orig_shape=(100, 200), names={3: "CE_old"}
    )


def test_adapter_accepts_predict_list_and_maps_global_category_id():
    categories = load_class_definition(Path(__file__).parents[1] / "class_colors.csv")
    fragment = yolo_to_coco_adapter_complete("tile.png", [_result()], categories=categories)

    assert len(fragment["annotations"]) == 1
    assert fragment["annotations"][0]["category_id"] == 4
    assert fragment["annotations"][0]["segmentation"]
    assert len(fragment["categories"]) == 26


def test_empty_prediction_still_emits_configured_categories():
    categories = load_class_definition(Path(__file__).parents[1] / "class_colors.csv")
    fragment = yolo_to_coco_adapter_complete("empty.png", _result(False), categories=categories)

    assert fragment["annotations"] == []
    assert len(fragment["categories"]) == 26


def test_adapter_keeps_only_largest_connected_mask_component():
    mask = np.zeros((100, 200), dtype=float)
    mask[20:80, 10:50] = 1.0       # main worm component
    mask[5:10, 150:160] = 1.0      # disconnected artifact
    result = _result()
    result.masks = SimpleNamespace(
        data=np.array([mask]),
        xy=[np.array([[10, 20], [50, 20], [50, 80], [150, 5], [160, 10]])],
    )

    cleaned = yolo_to_coco_adapter_complete(
        "tile.png", result, largest_component=True
    )
    original = yolo_to_coco_adapter_complete(
        "tile.png", result, largest_component=False
    )

    cleaned_polygon = cleaned["annotations"][0]["segmentation"][0]
    original_polygon = original["annotations"][0]["segmentation"][0]
    assert max(cleaned_polygon[0::2]) < 100
    assert max(original_polygon[0::2]) == 160


def test_merge_assigns_coco_image_and_annotation_ids():
    categories = load_class_definition(Path(__file__).parents[1] / "class_colors.csv")
    fragment = yolo_to_coco_adapter_complete("tile.png", _result(), categories=categories)
    coco = {"images": [], "annotations": [], "categories": []}

    Slicer._merge_fragment(coco, fragment)

    assert coco["images"][0]["id"] == 1
    assert coco["annotations"][0]["id"] == 1
    assert coco["annotations"][0]["image_id"] == 1
    assert coco["annotations"][0]["category_id"] == 4


def test_detector_passes_path_to_yolo_and_attaches_cnn_points():
    class RecordingModel:
        def __init__(self):
            self.source = None

        def predict(self, source, **kwargs):
            self.source = source
            result = _result()
            result.boxes.xyxy = np.array([[10, 20, 50, 80], [100, 20, 140, 80]], dtype=float)
            result.boxes.cls = np.array([3, 3], dtype=float)
            result.boxes.conf = np.array([0.9, 0.8], dtype=float)
            result.masks.xy.append(np.array([[100, 20], [140, 20], [140, 80]], dtype=float))
            return [result]

    class RecordingKeypoints:
        def __init__(self):
            self.outlines = []

        def predict(self, outline):
            self.outlines.append(outline.copy())
            x_offset = outline[:, 0].min()
            return np.array([[x_offset + 10, 30], [x_offset + 30, 70]]), np.array([0.8, 0.9])

    segmentation = RecordingModel()
    keypoints = RecordingKeypoints()
    detector = DetectorIO(segmentation, keypoints)

    fragment = detector.predict_coco(Path("saved-tile.png"))

    assert segmentation.source == "saved-tile.png"
    assert len(keypoints.outlines) == 2
    assert fragment["annotations"][0]["keypoints"] == [20, 30, 2, 40, 70, 2]
    assert fragment["annotations"][0]["num_keypoints"] == 2
    assert fragment["annotations"][1]["keypoints"] == [110, 30, 2, 130, 70, 2]
