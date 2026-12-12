"""MediLens AI Streamlit demo. Educational prototype, not a medical device."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.train_tabular import FEATURES
from src.text_tools import classify_feedback,transformer_summary
st.set_page_config(page_title="MediLens AI",page_icon="🩺",layout="wide")
st.title("🩺 MediLens AI")
st.caption("End-to-end AI Diagnostic & Insight System — educational prototype")
st.warning("Not a medical device. Outputs are demonstrations, not diagnoses or treatment advice. Do not upload identifiable patient information.")
t1,t2,t3,t4=st.tabs(["Tabular model","X-ray model","Text insights","Ethics"])
with t1:
    st.subheader("Diabetes dataset demonstration")
    path=Path("models/best_tabular_model.joblib")
    if not path.exists(): st.info("Run the EDA notebook, then python -m src.train_tabular")
    else:
        model=joblib.load(path); defaults={"Pregnancies":2.,"Glucose":120.,"BloodPressure":70.,"SkinThickness":20.,"Insulin":80.,"BMI":28.,"DiabetesPedigreeFunction":.4,"Age":30.}
        cols=st.columns(4); vals={}
        for i,k in enumerate(FEATURES): vals[k]=cols[i%4].number_input(k,value=defaults[k],min_value=0.)
        if st.button("Run demonstration"):
            score=float(model.predict_proba(pd.DataFrame([vals]))[0,1]); st.metric("Model score (not a diagnosis)",f"{score:.1%}")
            st.caption("Not an individual's clinical probability. Do not use for care decisions.")
with t2:
    st.subheader("Chest X-ray demonstration")
    image=st.file_uploader("Upload a de-identified X-ray",type=["png","jpg","jpeg"])
    if image:
        from PIL import Image
        img=Image.open(image).convert("RGB"); st.image(img,width=350)
        path=Path("models/xray_mobilenet.keras")
        if path.exists():
            try:
                import tensorflow as tf
                model=tf.keras.models.load_model(path); arr=np.array(img.resize((224,224))).astype("float32")
                score=float(model.predict(arr[None,...],verbose=0)[0][0]); st.metric("Pneumonia class score",f"{score:.1%}")
                st.caption("Research demonstration only; not clinically validated.")
            except Exception as exc: st.error(f"Could not load model: {exc}")
        else: st.info("Train the CNN using python -m src.train_xray after arranging the dataset as described in README.")
with t3:
    text=st.text_area("Synthetic patient feedback only")
    if st.button("Categorise feedback"): 
        r=classify_feedback(text); st.write(f"Category: {r['label']} — confidence {r['confidence']:.1%}")
    prompt=st.text_area("Optional technical output for plain-English transformer explanation")
    if st.button("Generate explanation") and prompt:
        with st.spinner("Generating"): st.write(transformer_summary(prompt))
with t4:
    st.markdown("""- Dataset representativeness and subgroup bias must be assessed.
- SHAP explanations show model associations, not causation.
- Never upload identifiable health data.
- Require human oversight and external validation.
- Do not use outputs for diagnosis, triage, medication or treatment.
- The prototype is coursework only, not a medical device.""")
    report=Path("reports/tabular_baseline_metrics.json")
    if report.exists(): st.json(json.loads(report.read_text()))
