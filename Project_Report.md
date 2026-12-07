# Predictive Maintenance for Manufacturing Equipment

## Project Summary
This project builds a supervised machine-learning system that predicts whether manufacturing equipment will fail. It uses the public AI4I 2020 Predictive Maintenance Dataset because no project-specific data file was supplied.

## Problem and Goal
Unplanned failures interrupt production and increase cost and safety risks. The goal is to classify each machine observation as **Failure (1)** or **No failure (0)** using sensor and operating-condition data.

## Dataset
- Records: **10,000**
- Failure observations: **339**
- Non-failure observations: **9,661**
- Target: `Machine failure`
- Predictors: Type, air temperature, process temperature, rotational speed, torque, and tool wear

`UDI`, `Product ID`, and the individual failure-type columns were excluded. The identifier fields provide no physical prediction signal, while the failure-type fields could leak the target.

## Methodology
1. Inspected data types and missing values.
2. Split the data into an 80% training set and 20% stratified test set.
3. One-hot encoded machine Type and standardized numeric features.
4. Compared Logistic Regression and Random Forest using balanced class weights.
5. Used cross-validation on the training set and measured final performance on unseen test data.

## Model Selection
The selected model is **Random Forest**.

| Model | CV F1 |
|---|---:|
| Logistic Regression | 0.2346 |
| Random Forest | 0.6575 |

## Test Results
| Metric | Score |
|---|---:|
| Accuracy | 0.9790 |
| Precision | 0.7031 |
| Recall | 0.6618 |
| F1-score | 0.6818 |
| ROC-AUC | 0.9699 |

Confusion matrix for Random Forest: `[[TN, FP], [FN, TP]] = [[1913, 19], [23, 45]]`

![Confusion matrix](outputs/random_forest_confusion_matrix.png)

## Feature Importance
The feature-importance chart shows the relative contribution of the sensor variables to the Random Forest model.

![Feature importance](outputs/feature_importance.png)

## Industrial Use
The system can prioritize machines for inspection when a high failure probability is produced. Recall is particularly important because an unnoticed failure can cause downtime and safety risk. The model should support, not replace, human maintenance decisions. It should be retrained periodically and monitored for sensor drift, data quality issues, and changes in operating conditions.

## Reproducing the Work
Run:

```bash
python predictive_maintenance_project.py
```

Open `Predictive_Maintenance_Project.ipynb` in Jupyter or VS Code.
