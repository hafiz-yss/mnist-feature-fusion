"""Entry point for the MNIST HOG + LBP feature fusion benchmark."""

from pathlib import Path
from src.classifier import evaluate_feature_sets
from src.data_loader import load_and_partition_mnist
from src.feature_extractor import concatenate_features, extract_hog, extract_lbp
from src.plotting import plot_ablation_comparison, plot_confusion_matrix, plot_roc_pr_curves


def main() -> None:
    test_split = 0.1
    k_values = [1, 3, 5]
    random_state = 42
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    print("Loading and partitioning MNIST (90/10 stratified split)...")
    (x_train, y_train), (x_test, y_test) = load_and_partition_mnist(
        test_split=test_split,
        random_state=random_state,
    )
    print(f"Train: {x_train.shape} | Test: {x_test.shape}")

    print("Extracting HOG features (8x8 cells, 2x2 blocks, 9 orientations)...")
    x_train_hog = extract_hog(x_train)
    x_test_hog = extract_hog(x_test)

    print("Extracting Uniform LBP histograms (R=1, P=8)...")
    x_train_lbp = extract_lbp(x_train)
    x_test_lbp = extract_lbp(x_test)

    x_train_fused = concatenate_features(x_train_hog, x_train_lbp)
    x_test_fused = concatenate_features(x_test_hog, x_test_lbp)

    feature_sets = {
        "LBP Only": (x_train_lbp, x_test_lbp),
        "HOG Only": (x_train_hog, x_test_hog),
        "HOG + LBP": (x_train_fused, x_test_fused),
    }

    print("\nRunning k-NN evaluation...")
    metrics_df, fusion_artifacts = evaluate_feature_sets(feature_sets, y_train, y_test, k_values)

    csv_path = results_dir / "metrics.csv"
    metrics_df.to_csv(csv_path, index=False)
    print(f"\nSaved metrics table to {csv_path}")

    plot_ablation_comparison(metrics_df, results_dir / "feature_ablation.png")

    # k=5 gives the best calibrated probability estimates for ROC/PR curves
    k_plot = 5
    plot_roc_pr_curves(y_test, fusion_artifacts[k_plot]["y_probas"], k_plot, results_dir / "roc_pr_curves_k5.png")
    plot_confusion_matrix(y_test, fusion_artifacts[k_plot]["y_pred"], k_plot, results_dir / "confusion_matrix_k5.png")
    print("Done.")


if __name__ == "__main__":
    main()
