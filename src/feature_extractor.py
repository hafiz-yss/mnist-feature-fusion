"""Handcrafted HOG and Uniform LBP feature extraction for 28x28 grayscale images."""

import numpy as np
from skimage.feature import hog, local_binary_pattern


def extract_hog(
    images: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: tuple = (8, 8),
    cells_per_block: tuple = (2, 2),
) -> np.ndarray:
    """Extracts Histogram of Oriented Gradients (HOG) descriptors."""
    features = [
        hog(
            image,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm="L2-Hys",
            visualize=False,
        )
        for image in images
    ]
    return np.asarray(features, dtype=np.float32)


def extract_lbp(images: np.ndarray, radius: int = 1, n_points: int = 8) -> np.ndarray:
    """Extracts normalized Uniform Local Binary Pattern (LBP) histograms."""
    n_bins = n_points + 2
    lbp_features = np.empty((len(images), n_bins), dtype=np.float32)

    for idx, image in enumerate(images):
        # Convert normalized float [0,1] to uint8 to avoid floating-point warnings in LBP
        img_u8 = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        lbp = local_binary_pattern(img_u8, n_points, radius, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
        hist = hist.astype(np.float32)
        hist /= hist.sum() + 1e-6
        lbp_features[idx] = hist

    return lbp_features


def concatenate_features(hog_features: np.ndarray, lbp_features: np.ndarray) -> np.ndarray:
    """Concatenates HOG and LBP feature arrays along the feature axis."""
    return np.concatenate([hog_features, lbp_features], axis=1)
