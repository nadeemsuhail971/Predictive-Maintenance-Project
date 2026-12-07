from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import seaborn as sns
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ai4i2020.csv"
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)


def load_data():
    df = pd.read_csv(DATA)
    features = [
        "Type", "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
    ]
    X = df[features].copy()
    y = df["Machine failure"].copy()
    return df, X, y


def make_pipeline(model):
    numeric_features = [
        "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
    ]
    categorical_features = ["Type"]
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numeric", StandardScaler(), numeric_features),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, predictions)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
    }


def save_confusion_matrix(cm, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(title)
    ax.set_xticklabels(["No failure", "Failure"])
    ax.set_yticklabels(["No failure", "Failure"], rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_notebook(df, metrics):
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    }
    cells = [
        nbf.v4.new_markdown_cell("# Predictive Maintenance for Manufacturing Equipment"),
        nbf.v4.new_markdown_cell(
            "This notebook applies supervised machine-learning classification to predict machine failure. "
            "The AI4I 2020 public benchmark dataset is used because no project-specific dataset was supplied."
        ),
        nbf.v4.new_code_cell(
            "%matplotlib inline\n"
            "from pathlib import Path\n"
            "import joblib\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import seaborn as sns\n"
            "import matplotlib.pyplot as plt\n"
            "from sklearn.compose import ColumnTransformer\n"
            "from sklearn.ensemble import RandomForestClassifier\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score\n"
            "from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
            "\n"
            "data_path = Path('data/ai4i2020.csv')\n"
            "df = pd.read_csv(data_path)\n"
            "df.shape"
        ),
        nbf.v4.new_markdown_cell("## 1. Dataset overview"),
        nbf.v4.new_code_cell("df.head()"),
        nbf.v4.new_code_cell(
            "print('Shape:', df.shape)\n"
            "print('Missing values:', int(df.isna().sum().sum()))\n"
            "df.info()"
        ),
        nbf.v4.new_code_cell(
            "target_counts = df['Machine failure'].value_counts().rename({0: 'No failure', 1: 'Failure'})\n"
            "target_counts"
        ),
        nbf.v4.new_code_cell(
            "target_counts.plot(kind='bar', color=['steelblue', 'tomato'], figsize=(6, 4))\n"
            "plt.title('Machine Failure Class Distribution')\n"
            "plt.ylabel('Number of observations')\n"
            "plt.xticks(rotation=0)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Preprocessing and train/test split\n"
            "UDI and Product ID are identifiers. The five failure-mode columns describe known failure outcomes "
            "and are excluded to prevent target leakage. The model therefore uses operating-condition features."
        ),
        nbf.v4.new_code_cell(
            "features = ['Type', 'Air temperature [K]', 'Process temperature [K]', "
            "'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']\n"
            "X = df[features].copy()\n"
            "y = df['Machine failure'].copy()\n"
            "numeric_features = ['Air temperature [K]', 'Process temperature [K]', "
            "'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']"
        ),
        nbf.v4.new_code_cell(
            "X_train, X_test, y_train, y_test = train_test_split("
            "X, y, test_size=0.2, random_state=42, stratify=y)\n"
            "print('Training rows:', len(X_train))\n"
            "print('Test rows:', len(X_test))"
        ),
        nbf.v4.new_code_cell(
            "preprocessor = ColumnTransformer([\n"
            "    ('categorical', OneHotEncoder(handle_unknown='ignore'), ['Type']),\n"
            "    ('numeric', StandardScaler(), numeric_features)\n"
            "])"
        ),
        nbf.v4.new_markdown_cell("## 3. Candidate models"),
        nbf.v4.new_code_cell(
            "logistic = Pipeline([\n"
            "    ('preprocessor', preprocessor),\n"
            "    ('model', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))\n"
            "])\n"
            "forest = Pipeline([\n"
            "    ('preprocessor', preprocessor),\n"
            "    ('model', RandomForestClassifier("
            "n_estimators=300, class_weight='balanced', random_state=42, n_jobs=-1))\n"
            "])\n"
            "models = {'Logistic Regression': logistic, 'Random Forest': forest}"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Cross-validation and model selection\n"
            "Five-fold stratified cross-validation uses F1-score because failure is the rare, important class."
        ),
        nbf.v4.new_code_cell(
            "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
            "cv_results = {}\n"
            "fitted_models = {}\n"
            "for name, model in models.items():\n"
            "    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1', n_jobs=-1)\n"
            "    cv_results[name] = scores.mean()\n"
            "    print(f'{name}: mean CV F1 = {scores.mean():.4f}, folds = {np.round(scores, 4)}')\n"
            "    model.fit(X_train, y_train)\n"
            "    fitted_models[name] = model\n"
            "best_name = max(cv_results, key=cv_results.get)\n"
            "best_model = fitted_models[best_name]\n"
            "print('\\nSelected model:', best_name)"
        ),
        nbf.v4.new_markdown_cell("## 5. Held-out test evaluation"),
        nbf.v4.new_code_cell(
            "test_metrics = []\n"
            "for name, model in fitted_models.items():\n"
            "    pred = model.predict(X_test)\n"
            "    probabilities = model.predict_proba(X_test)[:, 1]\n"
            "    test_metrics.append({\n"
            "        'Model': name,\n"
            "        'Accuracy': accuracy_score(y_test, pred),\n"
            "        'Precision': precision_score(y_test, pred, zero_division=0),\n"
            "        'Recall': recall_score(y_test, pred, zero_division=0),\n"
            "        'F1': f1_score(y_test, pred, zero_division=0),\n"
            "        'ROC-AUC': roc_auc_score(y_test, probabilities),\n"
            "    })\n"
            "pd.DataFrame(test_metrics).set_index('Model').round(4)"
        ),
        nbf.v4.new_code_cell(
            "for name, model in fitted_models.items():\n"
            "    pred = model.predict(X_test)\n"
            "    cm = confusion_matrix(y_test, pred)\n"
            "    fig, ax = plt.subplots(figsize=(5, 4))\n"
            "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)\n"
            "    ax.set_xlabel('Predicted label')\n"
            "    ax.set_ylabel('Actual label')\n"
            "    ax.set_xticklabels(['No failure', 'Failure'])\n"
            "    ax.set_yticklabels(['No failure', 'Failure'], rotation=0)\n"
            "    ax.set_title(f'{name} Confusion Matrix')\n"
            "    fig.tight_layout()\n"
            "    safe_name = name.lower().replace(' ', '_')\n"
            "    fig.savefig(Path('outputs') / f'{safe_name}_confusion_matrix.png', dpi=180, bbox_inches='tight')\n"
            "    plt.show()"
        ),
        nbf.v4.new_code_cell(
            "for name, model in fitted_models.items():\n"
            "    pred = model.predict(X_test)\n"
            "    print(f'--- {name} Classification Report ---')\n"
            "    print(classification_report(y_test, pred, target_names=['No failure', 'Failure']))"
        ),
        nbf.v4.new_markdown_cell("## 6. Random Forest feature importance"),
        nbf.v4.new_code_cell(
            "forest_preprocessor = fitted_models['Random Forest'].named_steps['preprocessor']\n"
            "forest_classifier = fitted_models['Random Forest'].named_steps['model']\n"
            "feature_names = forest_preprocessor.get_feature_names_out()\n"
            "importances = forest_classifier.feature_importances_\n"
            "order = np.argsort(importances)[-15:]\n"
            "fig, ax = plt.subplots(figsize=(8, 6))\n"
            "ax.barh(np.asarray(feature_names)[order], np.asarray(importances)[order])\n"
            "ax.set_title('Random Forest Feature Importance')\n"
            "ax.set_xlabel('Relative importance')\n"
            "fig.tight_layout()\n"
            "fig.savefig(Path('outputs') / 'feature_importance.png', dpi=180, bbox_inches='tight')\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell("## 7. Save the selected model"),
        nbf.v4.new_code_cell(
            "output_dir = Path('outputs')\n"
            "output_dir.mkdir(exist_ok=True)\n"
            "joblib.dump(best_model, output_dir / 'best_model.joblib')\n"
            "joblib.dump(fitted_models, output_dir / 'trained_models.joblib')\n"
            "print(f'Saved {best_name} to outputs/best_model.joblib')"
        ),
        nbf.v4.new_markdown_cell(
            "## 8. Industrial conclusion\n"
            "Recall is especially important because missed failures can cause downtime. "
            "This model should support, rather than replace, maintenance inspections and should be retrained "
            "as new sensor and failure records become available."
        ),
    ]
    nb["cells"] = cells
    (ROOT / "Predictive_Maintenance_Project.ipynb").write_text(
        nbf.writes(nb), encoding="utf-8"
    )


def make_report(df, X, y, cv_results, metrics, best_name):
    best = next(item for item in metrics if item["model"] == best_name)
    md = f"""# Predictive Maintenance for Manufacturing Equipment

## Project Summary
This project builds a supervised machine-learning system that predicts whether manufacturing equipment will fail. It uses the public AI4I 2020 Predictive Maintenance Dataset because no project-specific data file was supplied.

## Problem and Goal
Unplanned failures interrupt production and increase cost and safety risks. The goal is to classify each machine observation as **Failure (1)** or **No failure (0)** using sensor and operating-condition data.

## Dataset
- Records: **{len(df):,}**
- Failure observations: **{int(y.sum()):,}**
- Non-failure observations: **{int((1-y).sum()):,}**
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
The selected model is **{best_name}**.

| Model | CV F1 |
|---|---:|
"""
    for name, score in cv_results.items():
        md += f"| {name} | {score:.4f} |\n"

    md += f"""
## Test Results
| Metric | Score |
|---|---:|
| Accuracy | {best['accuracy']:.4f} |
| Precision | {best['precision']:.4f} |
| Recall | {best['recall']:.4f} |
| F1-score | {best['f1']:.4f} |
| ROC-AUC | {best['roc_auc']:.4f} |

Confusion matrix for {best_name}: `[[TN, FP], [FN, TP]] = {best['confusion_matrix']}`

![Confusion matrix](outputs/{best_name.lower().replace(' ', '_')}_confusion_matrix.png)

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
"""
    (ROOT / "Project_Report.md").write_text(md, encoding="utf-8")

    doc = Document()
    doc.add_heading("Predictive Maintenance for Manufacturing Equipment", 0)
    doc.add_heading("Machine Failure Prediction Project", 1)
    doc.add_heading("Summary", 2)
    doc.add_paragraph(
        "A supervised machine-learning project using the AI4I 2020 predictive-maintenance dataset "
        "to classify equipment as likely to fail or not likely to fail."
    )
    doc.add_heading("Methodology", 2)
    for item in [
        "Removed identifier and failure-type leakage fields.",
        "Split the data into 80% training and 20% stratified testing data.",
        "One-hot encoded machine Type and standardized numeric features.",
        "Compared Logistic Regression and Random Forest.",
    ]:
        doc.add_paragraph(item, style="List Bullet")
    doc.add_heading("Results", 2)
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "Score"
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        row = table.add_row()
        row.cells[0].text = metric.upper()
        row.cells[1].text = f"{best[metric]:.4f}"
    doc.add_heading("Conclusion", 2)
    doc.add_paragraph(
        f"The selected model is {best_name}. It should prioritize maintenance inspections and be retrained as new "
        "equipment and sensor data become available."
    )
    doc.save(ROOT / "Project_Report.docx")

    pdf = SimpleDocTemplate(str(ROOT / "Project_Report.pdf"), pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Predictive Maintenance for Manufacturing Equipment", styles["Title"]),
        Spacer(1, 12),
        Paragraph("Project Report", styles["Heading1"]),
        Paragraph(
            "A supervised machine-learning project using the AI4I 2020 predictive-maintenance dataset "
            "to classify equipment as likely to fail or not likely to fail.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Paragraph("Dataset and Methodology", styles["Heading2"]),
        Paragraph(
            f"The dataset contains {len(df):,} records, including {int(y.sum()):,} failure observations "
            f"and {int((1-y).sum()):,} non-failure observations.",
            styles["BodyText"],
        ),
        Paragraph(
            "The data was split with stratification, machine Type was one-hot encoded, numeric features "
            "were standardized, and Logistic Regression was compared with Random Forest.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Paragraph(f"Selected Model: {best_name}", styles["Heading2"]),
    ]
    table_data = [["Metric", "Score"]] + [[m.upper(), f"{best[m]:.4f}"] for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]]
    table = Table(table_data)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
    ]))
    story += [table, Spacer(1, 12), Paragraph("Industrial Conclusion", styles["Heading2"]),
              Paragraph(
                  "The model can support maintenance prioritization and should be retrained regularly as "
                  "new sensor data and operating conditions become available.",
                  styles["BodyText"])]
    pdf.build(story)


def main():
    df, X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    fitted = {}
    metrics = []

    for name, model in models.items():
        pipeline = make_pipeline(model)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        cv_results[name] = float(scores.mean())
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        metrics.append(evaluate(name, pipeline, X_test, y_test))

    best_name = max(cv_results, key=cv_results.get)
    best_model = fitted[best_name]
    joblib.dump(best_model, ROOT / "outputs" / "best_model.joblib")
    joblib.dump(fitted, ROOT / "outputs" / "trained_models.joblib")

    for result in metrics:
        safe_name = result["model"].lower().replace(" ", "_")
        save_confusion_matrix(
            np.array(result["confusion_matrix"]),
            f"{result['model']} Confusion Matrix",
            OUTPUT / f"{safe_name}_confusion_matrix.png",
        )

    forest_model = fitted["Random Forest"].named_steps["model"]
    preprocessor = fitted["Random Forest"].named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = forest_model.feature_importances_
    order = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.array(feature_names)[order], np.array(importances)[order])
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Relative importance")
    fig.tight_layout()
    fig.savefig(OUTPUT / "feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "dataset": {"path": str(DATA), "rows": len(df), "failures": int(y.sum())},
        "cross_validation_f1": cv_results,
        "test_results": metrics,
        "selected_model": best_name,
    }
    (ROOT / "outputs" / "results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    make_report(df, X, y, cv_results, metrics, best_name)
    make_notebook(df, metrics)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
