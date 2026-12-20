from pathlib import Path
import pandas as pd
from functools import lru_cache
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ml_training_data.csv"
FEATURES = ["skill_match", "domain_match", "degree_match", "year_match", "experience_match"]

def load_training_data():
    if not DATA_PATH.exists(): raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    data=pd.read_csv(DATA_PATH)
    required=FEATURES+["suitable"]
    missing=[c for c in required if c not in data.columns]
    if missing: raise ValueError(f"Missing columns: {missing}")
    if data[required].isnull().any().any(): raise ValueError("Dataset contains missing values")
    if data.suitable.nunique()<2: raise ValueError("Target must contain both classes")
    return data

@lru_cache(maxsize=1)
def train_model():
    data=load_training_data(); X=data[FEATURES].copy(); X["domain_match"]=X["domain_match"].astype(float)
    y=data["suitable"].astype(int)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
    model=LogisticRegression(max_iter=1000,random_state=42)
    model.fit(X_train,y_train); pred=model.predict(X_test)
    return model,accuracy_score(y_test,pred),classification_report(y_test,pred,zero_division=0)

def predict_suitability(skill_match,domain_match,degree_match,year_match,experience_match):
    model,accuracy,report=train_model()
    if domain_match>1: domain_match=domain_match/100
    row=pd.DataFrame([{"skill_match":skill_match,"domain_match":domain_match,"degree_match":degree_match,"year_match":year_match,"experience_match":experience_match}],columns=FEATURES)
    prediction=int(model.predict(row)[0]); probability=float(model.predict_proba(row)[0][1])
    return {"prediction":prediction,"probability":round(probability*100,2),"accuracy":round(accuracy*100,2),"report":report}

if __name__ == "__main__":
    model,accuracy,report=train_model(); print(f"Demo test accuracy: {accuracy:.3f}"); print(report)
