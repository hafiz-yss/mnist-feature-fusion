"""Entry point for the MNIST HOG + LBP feature fusion benchmark."""

from src.data_loader import load_and_partition_mnist


def main() -> None:
    print("Loading and partitioning MNIST (90/10 stratified split)...")
    (x_train, y_train), (x_test, y_test) = load_and_partition_mnist(
        test_split=0.1,
        random_state=42,
    )
    print(f"Train: {x_train.shape} | Test: {x_test.shape}")


if __name__ == "__main__":
    main()
