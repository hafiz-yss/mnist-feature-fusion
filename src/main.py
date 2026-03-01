"""Entry point for the MNIST HOG + LBP feature fusion benchmark."""

from src.classifier import train_and_evaluate
from src.data_loader import load_and_partition_mnist
from src.feature_extractor import concatenate_features, extract_hog, extract_lbp


def main() -> None:
    k_values = [1, 3, 5]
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

    train_and_evaluate(x_train_fused, y_train, x_test_fused, y_test, k_values)


if __name__ == "__main__":
    main()
