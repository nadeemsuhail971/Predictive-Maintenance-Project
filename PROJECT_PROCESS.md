# Predictive Maintenance Project Process

1. **Load the data** — read `data/ai4i2020.csv` and check its dimensions, column types, missing values, and target balance.
2. **Prepare the prediction features** — predict `Machine failure` using product type, air/process temperature, rotational speed, torque, and tool wear. Exclude row/product IDs and failure-mode columns to avoid identifiers and target leakage.
3. **Split the data** — use a stratified 80/20 train/test split so the rare failure class is represented in both sets.
4. **Preprocess features** — one-hot encode the categorical product type and standardize the numeric sensor values inside each model pipeline.
5. **Train candidate models** — fit class-balanced Logistic Regression and Random Forest models.
6. **Compare models** — use 5-fold stratified cross-validation and F1-score on the training data to select the model.
7. **Evaluate once on held-out data** — report accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix on the test set.
8. **Save results** — write the selected model, metrics, and charts to `outputs/`.
9. **Generate deliverables** — create the notebook and Markdown, PDF, and Word project reports.

## Result from the current run

- Selected model: Random Forest
- Accuracy: 97.90%
- Precision: 70.31%
- Recall: 66.18%
- F1-score: 68.18%
- ROC-AUC: 96.99%

The dataset is imbalanced, so accuracy alone is not sufficient. In this application, monitor failure recall and precision, and use model alerts to prioritize human maintenance inspections rather than replace them.

## Re-run

Install dependencies with `python -m pip install -r requirements.txt`, then run `python predictive_maintenance_project.py` from the project folder.
