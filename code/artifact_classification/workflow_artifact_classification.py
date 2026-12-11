"""Example training, validation, held-out testing, and later inference.

Run from any directory: python code/artifact_classification/workflow_artifact_classification.py
"""

from pathlib import Path

from artifact_classifier import load_classifier, load_data, predict, train_and_evaluate


HERE = Path(__file__).resolve().parent
DATA = HERE / "OSM6_NG_R2_T1_070526_rep2.npy"
MODEL = HERE / "artifact_classifier.joblib"
REPORT = HERE / "classification_report.json"


if __name__ == "__main__":
    report = train_and_evaluate(DATA, MODEL, REPORT, seed=42)
    print("Selected model:", report["selected_model"])
    print("Validation scores:", report["validation_candidates"])
    print("Held-out test accuracy:", report["test"]["accuracy"])
    print("Held-out test macro F1:", report["test"]["macro_f1"])
    print("Held-out test weighted F1:", report["test"]["weighted_f1"])
    print("Held-out test per-class F1:",
          {label: report["test"]["per_class"][str(label)]["f1-score"]
           for label in range(4)})
    print("Confusion matrix (rows=true, columns=predicted):",
          report["test"]["confusion_matrix"])

    # In a new dataset, supply its own (n, 14) metric matrix here.
    model = load_classifier(MODEL)
    example_metrics, _ = load_data(DATA)
    print("Example inference for five rows:", predict(example_metrics[:5], model).tolist())
