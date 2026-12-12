# MediLens AI — Model Report
> Complete this report only after running experiments. Never invent metrics. Educational prototype; not clinically validated.

## 1. Objective and scope
Describe the tabular diabetes and chest X-ray tasks. State that outputs are not diagnoses.

## 2. Data provenance and preparation
- Dataset name, source URL, access date and licence:
- Number of rows/images and class distribution:
- Missing values, zero-coded measurements and preprocessing:
- Train/validation/test split and random seed:
- Privacy and de-identification:

## 3. Tabular model results
| Model | PCA | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | No | | | | | |
| Random Forest | No | | | | | |
| Logistic Regression | Yes | | | | | |
| Random Forest | Yes | | | | | |

Add confusion matrices and discuss false-positive/false-negative trade-offs.

## 4. Computer vision
Architecture, dataset provenance/licence, class counts, preprocessing, metrics, confusion matrix, limitations and external validation.

## 5. NLP and transformer
Describe TF-IDF categories, tiny demonstration training corpus, model/version and reviewed sample output.

## 6. Explainability
Describe SHAP or LIME method, background data, examples and limitations. Attribution is not causation.

## 7. Ethics and bias
Discuss representativeness, subgroup performance, privacy, security, transparency, human oversight and misuse risk.

## 8. Reproducibility
Python/package versions, commands, hardware, seeds and model artefact identifiers.

## 9. Conclusion
Summarise measured results only. Recommend independent validation and clinical governance before any real-world use.
