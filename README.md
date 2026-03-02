# MNIST Feature Fusion (HOG + LBP + k-NN)

Classical computer vision experiment evaluating handcrafted feature fusion on the full 70,000-image MNIST dataset using a non-parametric **k-Nearest Neighbors** classifier (`k = 1, 3, 5`).

Instead of feeding raw 784-pixel vectors or training a neural network, each `28×28` digit image is represented by concatenating:
- **HOG (144 dims)**: Histogram of Oriented Gradients (`9` orientation bins, `8×8` cells, `2×2` blocks, `L2-Hys` norm) to capture spatial stroke geometry.
- **Uniform LBP (10 dims)**: Normalized histogram of rotation-invariant uniform Local Binary Patterns (`R = 1`, `P = 8`) to capture local edge/micro-texture statistics.

Both descriptors are standardized with `StandardScaler` (fit on the training split only) so Euclidean distance in k-NN isn't dominated by feature scale differences.

## Project Structure

```text
.
├── requirements.txt
├── results/
│   ├── metrics.csv
│   ├── feature_ablation.png
│   ├── roc_pr_curves_k5.png
│   └── confusion_matrix_k5.png
└── src/
    ├── main.py                # End-to-end pipeline & ablation runner
    ├── data_loader.py         # OpenML MNIST loader + stratified 90/10 split
    ├── feature_extractor.py   # HOG, Uniform LBP, and concatenation helpers
    ├── classifier.py          # StandardScaler + k-NN evaluation (Acc, F1, AUC, AP)
    └── plotting.py            # Ablation, 10-class ROC/PR, and confusion matrix plots
```

## Running Locally

```bash
pip install -r requirements.txt
python -m src.main
```

On the first run, `scikit-learn` downloads `mnist_784` from OpenML and caches it locally. Feature extraction + k-NN evaluation across all 9 configurations takes roughly 2–3 minutes on CPU.

## Results (90/10 Stratified Split: 63,000 Train / 7,000 Test)

| Feature Set | Dims | k | Accuracy | Weighted F1 | Macro ROC-AUC | Macro AP |
|---|---:|---:|---:|---:|---:|---:|
| LBP Only | 10 | 1 | 33.20% | 0.3323 | 0.6242 | 0.2204 |
| LBP Only | 10 | 3 | 34.93% | 0.3404 | 0.6948 | 0.2821 |
| LBP Only | 10 | 5 | 37.23% | 0.3648 | 0.7299 | 0.3126 |
| HOG Only | 144 | 1 | 93.87% | 0.9390 | 0.9657 | 0.8884 |
| HOG Only | 144 | 3 | 94.79% | 0.9479 | 0.9877 | 0.9597 |
| HOG Only | 144 | 5 | 95.14% | 0.9516 | 0.9917 | 0.9713 |
| **HOG + LBP** | **154** | **1** | **94.54%** | **0.9456** | **0.9695** | **0.9002** |
| **HOG + LBP** | **154** | **3** | **95.14%** | **0.9515** | **0.9895** | **0.9647** |
| **HOG + LBP** | **154** | **5** | **95.64%** | **0.9565** | **0.9928** | **0.9749** |

![Feature Ablation](results/feature_ablation.png)

![10-Class ROC and PR Curves](results/roc_pr_curves_k5.png)

![Confusion Matrix at k=5](results/confusion_matrix_k5.png)

## Key Observations

- **Global LBP alone isn't enough for digits**: A 10-bin global histogram discards spatial layout, so LBP alone tops out at **37.23%** accuracy (`k = 5`).
- **Fusion consistently beats HOG alone**: Adding the 10 standardized LBP features to the 144-dim HOG vector improves every metric at every `k`, lifting `k = 5` accuracy from **95.14% → 95.64%** (~10.3% relative error reduction) and Macro AP from **0.9713 → 0.9749**.
- **Higher `k` smooths k-NN probability estimates**: Moving from `k = 1` to `k = 5` boosts both accuracy (`94.54% → 95.64%`) and Macro ROC-AUC (`0.9695 → 0.9928`) because 1-NN only emits hard `{0, 1}` probabilities.
- **Error concentration**: On the 7,000-image test set (`k = 5`), the most frequent confusions are visually similar loops and strokes — `4 → 9` (30), `7 → 9` (27), and `2 → 3` (27) — which explains why digit `9` has the lowest Average Precision (`0.954`) while digits `6` (`0.994`) and `0` (`0.990`) separate almost cleanly.
