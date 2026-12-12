# MediLens AI
## End-to-End AI Diagnostic & Insight System

MediLens AI is an educational machine-learning prototype demonstrating a workflow for tabular risk prediction, medical image classification, NLP, explainability, and deployment.

> **Safety notice:** This project is for education and demonstration only. It is not a medical device, does not provide a diagnosis, and must not be used to make clinical or treatment decisions.

## Roadmap

1. **Data preparation and EDA** — inspect the Pima Indians Diabetes dataset, validate its schema, identify zero-coded measurements, and explore distributions.
2. **Tabular machine learning** — compare Logistic Regression and Random Forest with leakage-safe preprocessing and appropriate evaluation metrics.
3. **Computer vision** — explore Normal vs Pneumonia chest X-ray image classification.
4. **NLP and generative AI** — demonstrate text processing and carefully constrained language-model explanations.
5. **Explainability and deployment** — explore SHAP and a Streamlit educational demo.

## Repository structure

```text
MediLens-AI/
├── notebooks/
│   └── 01_Data_Exploration_EDA.ipynb
├── src/
├── data/
│   └── README.md
├── models/
├── reports/
├── requirements.txt
├── README.md
└── .gitignore
```

## Getting started

### Local setup

```bash
git clone https://github.com/vjakhil06/MediLens-AI.git
cd MediLens-AI
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
jupyter notebook
```

Open `notebooks/01_Data_Exploration_EDA.ipynb` and run the cells from top to bottom. It downloads the dataset when run; no patient dataset is committed to this repository.

## Dataset and limitations

The first notebook uses a public CSV mirror of the Pima Indians Diabetes dataset. The notebook validates the expected columns before proceeding. Some zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI may encode missing measurements; it reports these and creates a separate analysis copy without overwriting the raw data.

The dataset represents a specific population and has known limitations. Model performance on it must not be generalized to other populations or interpreted as clinical validity.

## Reproducibility and responsible use

- Split data before fitting preprocessing steps.
- Fit imputers, scalers, feature selection, and dimensionality reduction on training data only.
- Keep the test set untouched until final evaluation.
- Report precision, recall, F1-score, confusion matrix, and ROC-AUC where appropriate; do not rely on accuracy alone.
- Do not commit API keys, private patient data, large datasets, or model weights.
- Follow the terms of each dataset's original source.

## License

The repository includes an MIT license for project code. Dataset terms remain governed by their respective sources.


## Baseline tabular model

After running the EDA notebook (which creates `data/diabetes_raw.csv`), train two baseline classifiers:

```bash
python -m pip install -r requirements.txt
python -m src.train_tabular
```

You can specify paths with `--data`, `--output-dir`, and `--reports-dir`. The script uses a stratified holdout split and scikit-learn Pipelines so median imputation and scaling are fitted on training data only. It compares Logistic Regression and Random Forest and reports accuracy, precision, recall, F1, ROC-AUC, confusion matrices, and classification reports. The selected baseline is saved to `models/best_tabular_model.joblib`; metrics are written to `reports/tabular_baseline_metrics.json`.

Run unit tests with:

```bash
pytest -q
```

The model selection is a development benchmark on a small, limited dataset. Selecting the higher test ROC-AUC is not a substitute for cross-validation, external validation, fairness analysis, calibration, or clinical evaluation.
