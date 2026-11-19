import builtins

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from code.wormiformity import annotate_wormiformity, read_wormiformity_data


def _annotation_data(count=2):
    polygon = np.asarray([[0, 0], [3, 0], [3, 3], [0, 3]], dtype=float)
    return [
        list(range(count)),
        [np.zeros(14) for _ in range(count)],
        [[polygon] for _ in range(count)],
    ]


def test_custom_numeric_labels_and_backtracking(tmp_path, monkeypatch):
    answers = iter(["1", "b", "2", "1"])
    monkeypatch.setattr(builtins, "input", lambda _prompt: next(answers))
    monkeypatch.setattr("matplotlib.pyplot.show", lambda **_kwargs: None)

    path = tmp_path / "labels.npy"
    result = annotate_wormiformity(
        _annotation_data(), path, numeric_labels=np.asarray([1, 2])
    )

    np.testing.assert_array_equal(result[4], [2, 1])
    np.testing.assert_array_equal(read_wormiformity_data(path)[4], [2, 1])


def test_numeric_labels_must_be_numpy_array(tmp_path):
    with pytest.raises(TypeError, match="numpy array"):
        annotate_wormiformity(_annotation_data(), tmp_path / "labels.npy", [0, 1])
