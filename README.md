# Heart Disease Prediction with Machine Learning

Can patient health measurements predict whether a patient has heart disease?

This project compares **Logistic Regression** and a **Decision Tree Classifier** on the Cleveland subset of the UCI Heart Disease dataset. It was completed for CS 320 at California State University San Marcos (Fall 2026).

## Results

Both models were tuned with 5-fold cross-validation on an 80% training split and then evaluated once on a held-out test set of 60 patients.

| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (majority class) | 54.01% | 53.33% | 0.000 | 0.000 | 0.000 |
| **Logistic Regression** (C = 1) | 84.41% | **90.00%** | 0.893 | 0.893 | 0.893 |
| Decision Tree (max depth = 1) | 77.18% | 68.33% | 0.667 | 0.643 | 0.655 |

Logistic Regression was the stronger model on every metric. It correctly classified 54 of 60 test patients and caught 25 of the 28 patients with heart disease (3 false negatives, versus 10 for the Decision Tree).

## Approach

1. **Cleaning:** Removed 6 of 303 records with missing values, leaving 297 patients with no duplicates. Outliers (IQR method) were kept because they may reflect real patient conditions.
2. **Target:** Converted the original 0-4 severity label into binary (0 = no disease, 1 = disease present). Classes are fairly balanced (160 vs 137).
3. **Preprocessing:** Standardized the 5 continuous features and one-hot encoded the 8 categorical features in a scikit-learn pipeline.
4. **Model selection:** Grid search with stratified 5-fold cross-validation (regularization strength for Logistic Regression, max depth for the Decision Tree).
5. **Evaluation:** Accuracy, precision, recall, F1, and confusion matrices on a stratified 80/20 split (`random_state=320`).

## Limitations

- Only 297 patients from a single dataset, so results may not generalize to other populations.
- The test set has just 60 patients, so the metrics are noisy.
- Dropping incomplete records could introduce bias.
- The data shows associations, not causes. These models are a class project and must not be used for medical diagnosis.

## Repository contents

| Path | Description |
|---|---|
| `heart_disease_analysis.ipynb` | Full analysis: cleaning, EDA, modeling, evaluation |
| `processed.cleveland.data` | Processed Cleveland data used by the notebook |
| `original_uci_data/` | Original UCI files and documentation |
| `requirements.txt` | Python dependencies |

## Running it

```bash
git clone https://github.com/joshuaarmand-dev/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
jupyter notebook heart_disease_analysis.ipynb
```

## Data source

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

## Author

Joshua Armand Escalante, Software Engineering B.S. student at CSUSM. [GitHub](https://github.com/joshuaarmand-dev)

## License

Code is released under the MIT License (see `LICENSE`). The dataset belongs to its original authors and is distributed under the UCI Machine Learning Repository's terms.
