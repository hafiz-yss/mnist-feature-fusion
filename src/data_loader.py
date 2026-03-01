"""MNIST loading and stratified 90/10 repartitioning."""

from typing import Tuple
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_and_partition_mnist(
    test_split: float = 0.1,
    random_state: int = 42,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Fetches the full 70,000-image MNIST dataset from OpenML, reshapes to 28x28,
    and performs a stratified train/test split (default 90/10).
    """
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    x_all = mnist.data.astype(np.float32).reshape(-1, 28, 28) / 255.0
    y_all = mnist.target.astype(np.int64)

    x_train, x_test, y_train, y_test = train_test_split(
        x_all,
        y_all,
        test_size=test_split,
        random_state=random_state,
        stratify=y_all,
    )
    return (x_train, y_train), (x_test, y_test)
