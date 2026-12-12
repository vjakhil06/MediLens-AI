"""Generate SHAP explanations for the trained tabular model.
Run: python -m src.explain_shap
"""
from pathlib import Path
import joblib
import pandas as pd
import shap
from src.train_tabular import FEATURES, load_dataset

def main():
    df=load_dataset("data/diabetes_raw.csv")
    model=joblib.load("models/best_tabular_model.joblib")
    X=df[FEATURES]
    # SHAP KernelExplainer is model-agnostic and works with the complete sklearn pipeline.
    background=X.sample(min(40,len(X)),random_state=42)
    sample=X.sample(min(80,len(X)),random_state=7)
    explainer=shap.KernelExplainer(model.predict_proba,background)
    values=explainer.shap_values(sample,nsamples=100)
    Path("reports").mkdir(exist_ok=True)
    shap.summary_plot(values[1] if isinstance(values,list) else values[:,:,1],sample,show=False)
    import matplotlib.pyplot as plt
    plt.tight_layout(); plt.savefig("reports/shap_summary.png",dpi=160); plt.close()
    print("Saved reports/shap_summary.png. Attribution is not causation or clinical evidence.")
if __name__=="__main__": main()
