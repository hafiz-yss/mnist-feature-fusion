"""Entry point for the MNIST HOG + LBP feature fusion benchmark."""

from src.data_loader import load_and_partition_mnist
from src.feature_extractor import concatenate_features, extract_hog, extract_lbp


def main() -> None:
    print("Loading and partitioning MNIST (90/10 stratified split)...")
    (x_train, y_train), (x_test, y_test) = load_and_partition_mnist(
        test_split=0.1,
        random_state=42,
    )
    print(f"Train: {x_train.shape} | Test: {x_test.shape}")

    x_train_hog = extract_hog(x_train)
    x_test_hog = extract_hog(x_test)
    x_train_lbp = extract_lbp(x_train)
    x_test_lbp = extract_lbp(x_test)

    x_train_fused = concatenate_features(x_train_hog, x_train_lbp)
    x_test_fused = concatenate_features(x_test_hog, x_test_lbp)
    print(f"Fused feature shape: {x_train_fused.shape} / {x_test_fused.shape}")


if __name__ == "__main__":
    main()
