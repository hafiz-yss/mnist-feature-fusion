"""k-NN training and multiclass evaluation."""

from typing import List
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier


def train_and_evaluate(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    k_values: List[int],
) -> None:
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        print(f"[k={k}] Acc={acc:.4f}  F1={f1:.4f}")
