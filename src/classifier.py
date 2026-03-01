"""k-NN training, feature scaling, and multiclass evaluation."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, label_binarize


def evaluate_feature_sets(
    feature_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    y_train: np.ndarray,
    y_test: np.ndarray,
    k_values: List[int],
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """
    Scales each feature set, trains k-NN for each k in k_values, and computes
    accuracy, weighted F1, macro ROC-AUC, and macro Average Precision.
    """
    classes = np.unique(y_test)
    y_test_bin = label_binarize(y_test, classes=classes)

    rows = []
    fusion_artifacts = {}

    for feat_name, (x_tr, x_te) in feature_sets.items():
        scaler = StandardScaler()
        x_tr_scaled = scaler.fit_transform(x_tr)
        x_te_scaled = scaler.transform(x_te)

        for k in k_values:
            model = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
            model.fit(x_tr_scaled, y_train)

            y_pred = model.predict(x_te_scaled)
            y_probas = model.predict_proba(x_te_scaled)

            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="weighted")
            macro_auc = roc_auc_score(y_test_bin, y_probas, average="macro", multi_class="ovr")
            macro_ap = average_precision_score(y_test_bin, y_probas, average="macro")

            rows.append(
                {
                    "feature_set": feat_name,
                    "n_features": x_tr.shape[1],
                    "k": k,
                    "accuracy": round(float(acc), 4),
                    "f1_weighted": round(float(f1), 4),
                    "macro_roc_auc": round(float(macro_auc), 4),
                    "macro_ap": round(float(macro_ap), 4),
                }
            )
            print(
                f"[{feat_name:9s} | dim={x_tr.shape[1]:3d} | k={k}] "
                f"Acc={acc:.4f}  F1={f1:.4f}  AUC={macro_auc:.4f}  AP={macro_ap:.4f}"
            )

            if feat_name == "HOG + LBP":
                fusion_artifacts[k] = {"y_pred": y_pred, "y_probas": y_probas}

    return pd.DataFrame(rows), fusion_artifacts
