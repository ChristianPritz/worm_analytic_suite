import json

from coco_to_yolo import smooth_and_interpolate_coco


def _square(side, annotation_id):
    return {
        "id": annotation_id,
        "image_id": 1,
        "category_id": 1,
        "segmentation": [[0, 0, side, 0, side, side, 0, side]],
    }


def test_dynamic_density_increases_vertex_density_for_smaller_areas(tmp_path):
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(
        json.dumps({"annotations": [_square(10, 1), _square(20, 2), _square(30, 3)]}),
        encoding="utf-8",
    )
    params = {
        "smoothing": {"enabled": False},
        "interpolation": {
            "mode": "dynamic_density",
            "base_density": 0.075,
            "scaling_coefficient": 1,
        },
    }

    smooth_and_interpolate_coco(coco_path, params)

    result = json.loads(coco_path.read_text(encoding="utf-8"))
    point_counts = [len(ann["segmentation"][0]) // 2 for ann in result["annotations"]]
    # Areas are 100, 400, 900; their 95th percentile is 850.
    assert point_counts == [25, 12, 10]


def test_zero_scaling_coefficient_uses_base_density_for_every_area(tmp_path):
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(
        json.dumps({"annotations": [_square(10, 1), _square(30, 2)]}),
        encoding="utf-8",
    )
    params = {
        "smoothing": {"enabled": False},
        "interpolation": {
            "mode": "dynamic_density",
            "base_density": 0.2,
            "scaling_coefficient": 0,
        },
    }

    smooth_and_interpolate_coco(coco_path, params)

    result = json.loads(coco_path.read_text(encoding="utf-8"))
    point_counts = [len(ann["segmentation"][0]) // 2 for ann in result["annotations"]]
    assert point_counts == [10, 24]
