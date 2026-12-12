"""Train baseline diabetes classifiers; educational use only."""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES=["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]
TARGET="Outcome"
ZERO_AS_MISSING=["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]

def load_dataset(path):
    df=pd.read_csv(path)
    missing=sorted(set(FEATURES+[TARGET])-set(df.columns))
    if missing: raise ValueError(f"Missing columns: {missing}")
    df=df[FEATURES+[TARGET]].apply(pd.to_numeric,errors="coerce").dropna(subset=[TARGET]).copy()
    if not set(df[TARGET].unique()).issubset({0,1}) or df[TARGET].nunique()!=2: raise ValueError("Outcome must contain both binary labels 0 and 1")
    df[ZERO_AS_MISSING]=df[ZERO_AS_MISSING].replace(0,np.nan)
    return df

def make_pipeline(kind,use_pca=False):
    steps=[("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]
    if use_pca: steps.append(("pca",PCA(n_components=0.95,random_state=42)))
    prep=Pipeline(steps)
    model=LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42) if kind=="logistic_regression" else RandomForestClassifier(n_estimators=350,min_samples_leaf=2,class_weight="balanced",random_state=42,n_jobs=-1)
    return Pipeline([("prep",prep),("model",model)])

def metrics(model,X,y):
    p=model.predict(X); prob=model.predict_proba(X)[:,1]
    return {"accuracy":float(accuracy_score(y,p)),"precision":float(precision_score(y,p,zero_division=0)),"recall":float(recall_score(y,p,zero_division=0)),"f1":float(f1_score(y,p,zero_division=0)),"roc_auc":float(roc_auc_score(y,prob)),"confusion_matrix":confusion_matrix(y,p).tolist(),"classification_report":classification_report(y,p,output_dict=True,zero_division=0)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/diabetes_raw.csv"); ap.add_argument("--output-dir",default="models"); ap.add_argument("--reports-dir",default="reports"); args=ap.parse_args()
    df=load_dataset(args.data); X=df[FEATURES]; y=df[TARGET].astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    out=Path(args.output_dir); rep=Path(args.reports_dir); out.mkdir(exist_ok=True,parents=True); rep.mkdir(exist_ok=True,parents=True)
    results={"dataset":args.data,"rows":len(df),"test_fraction":.2,"random_state":42,"models":{},"pca_comparison":{},"notice":"Educational benchmark only; not clinically validated."}
    best=None; best_auc=-1
    for name in ["logistic_regression","random_forest"]:
        m=make_pipeline(name); m.fit(Xtr,ytr); score=metrics(m,Xte,yte); results["models"][name]=score
        if score["roc_auc"]>best_auc: best,best_auc=m,score["roc_auc"]
    for name in ["logistic_regression","random_forest"]:
        m=make_pipeline(name,True); m.fit(Xtr,ytr); results["pca_comparison"][name]=metrics(m,Xte,yte)
    joblib.dump(best,out/"best_tabular_model.joblib")
    (rep/"tabular_baseline_metrics.json").write_text(json.dumps(results,indent=2))
    print("Saved baseline model and metrics. Educational use only.")
if __name__=="__main__": main()
