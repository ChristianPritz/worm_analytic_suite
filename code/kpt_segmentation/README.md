# Outline keypoints

Run the example from the repository root in the `was` environment:

```bash
conda run -n was python code/kpt_segmentation/workflow_outline_keypoints.py
```

The workflow defines the COCO file path, model save path, split fractions, all four augmentation switches, and optional training settings. The trainer prints and returns a report on images held out from training and validation. Annotations without both labeled keypoints are counted and skipped. Splits are grouped by `image_id`; a reproducible search also balances annotation counts and category proportions across the splits.

The default optimizer is AdamW with `base_learning_rate=3e-4` and `weight_decay=1e-4`. Set `optimizer` to `"adam"` or `"sgd"` to compare them; SGD also accepts `momentum` (default `0.9`). The previous `learning_rate` setting remains an alias if `base_learning_rate` is absent. The trainer writes the best validation checkpoint after every improvement and returns its absolute path in the report. A completed run adds validation based uncertainty calibration to that same best checkpoint.

`outside_polygon_weight` defaults to `2.0`. The added loss is the mean squared distance of predicted keypoints from the polygon boundary **only when they are outside** the polygon. It is zero for points inside, including points away from the boundary. The training objective is Gaussian NLL plus this weighted penalty. Set the weight to `0.0` to reproduce the original loss. Inference uses the model's raw coordinate predictions without snapping or projecting them.

`selection_metric` chooses which validation score saves the checkpoint: `"objective"` (default, NLL plus outside penalty), `"nll"`, `"mean_error_rms"`, or `"median_error_rms"`. The error options use Euclidean distance in normalized outline RMS units, averaged or medianed over both keypoints and all validation annotations. The example workflow selects `"mean_error_rms"`; the training loss still uses NLL plus the outside penalty. The report includes the selected metric and best score.

```python
from code.kpt_segmentation import load_annotation, predict, train

report = train(json_path, settings)
outline, labels = load_annotation(json_path, annotation_index=0, num_vertices=512)
points, probabilities = predict(outline, report["model_path"], plot=True,
                                actual_keypoints=labels)
```

`points[0]` is the head and `points[1]` is the tail. Both are in the input outline's coordinate space. `probabilities[i]` estimates the chance that the true point lies within `confidence_radius` times the outline's RMS radius of `points[i]`. The model learns an isotropic Gaussian uncertainty for each keypoint and calibrates its scale on the validation split. These probabilities describe positional accuracy at that tolerance; they are not keypoint visibility scores. The test report includes errors in both normalized RMS units and the input coordinate units.

The supplied 1D encoder and decoder are retained. Their per-vertex output is pooled before a direct coordinate and uncertainty regression head. Contours are uniformly resampled, centered, PCA aligned, and scaled to unit RMS radius. The inverse transform returns predictions to the original coordinates. For COCO annotations with multiple disconnected polygons, the largest exterior polygon is used.
