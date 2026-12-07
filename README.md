# Predictive Maintenance for Manufacturing Equipment

This project uses supervised learning to predict machine failure from manufacturing sensor data.

## Files
- `Predictive_Maintenance_Project.ipynb` - Python analysis notebook
- `predictive_maintenance_project.py` - reproducible training and report script
- `Project_Report.md`, `Project_Report.pdf`, `Project_Report.docx` - project reports
- `data/ai4i2020.csv` - source dataset
- `outputs/best_model.joblib` - selected trained model pipeline
- `outputs/results.json` - machine-readable results
- `outputs/*.png` - charts and confusion matrices

## Run
```bash
python predictive_maintenance_project.py
```

The script compares Logistic Regression and Random Forest, selects the stronger model using cross-validation F1, evaluates it on a held-out test set, and generates reports and charts.

Install dependencies first:

```bash
python -m pip install -r requirements.txt
```
