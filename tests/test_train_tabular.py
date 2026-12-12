import pandas as pd
import pytest
from src.train_tabular import FEATURES, TARGET, load_dataset, make_pipeline

def sample_data():
    rows=[]
    for i in range(40):
        row={c:float(i+1) for c in FEATURES}
        row["Glucose"]=0.0 if i==0 else float(80+i)
        row[TARGET]=i%2
        rows.append(row)
    return pd.DataFrame(rows)

def test_zero_coded_measurement_becomes_missing(tmp_path):
    p=tmp_path/"sample.csv"; sample_data().to_csv(p,index=False)
    result=load_dataset(p)
    assert pd.isna(result.loc[0,"Glucose"])
    assert result.loc[0,"Pregnancies"]==1.0

def test_logistic_pipeline_fits_with_missing_values():
    df=sample_data(); df.loc[0,"BMI"]=float("nan")
    model=make_pipeline("logistic_regression"); model.fit(df[FEATURES],df[TARGET])
    assert len(model.predict(df[FEATURES]))==len(df)

def test_invalid_target_rejected(tmp_path):
    df=sample_data(); df.loc[0,TARGET]=2
    p=tmp_path/"bad.csv"; df.to_csv(p,index=False)
    with pytest.raises(ValueError): load_dataset(p)
