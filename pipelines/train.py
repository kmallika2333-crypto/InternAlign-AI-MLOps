import json, os
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ml_training_data.csv"
MODEL = ROOT / "models" / "internalign_model.joblib"
METRICS = ROOT / "artifacts" / "latest_metrics.json"
FEATURES = ["skill_match", "domain_match", "degree_match", "year_match", "experience_match"]

def validate_data(df):
    required = FEATURES + ["suitable"]
    missing = [c for c in required if c not in df.columns]
    if missing: raise ValueError(f"Missing required columns: {missing}")
    if df[required].isnull().any().any(): raise ValueError("Training data contains missing values")
    if df["suitable"].nunique() != 2: raise ValueError("Target must contain both classes 0 and 1")
    if not set(df["suitable"].unique()).issubset({0,1}): raise ValueError("Target must be binary 0/1")
    return True

def main():
    df = pd.read_csv(DATA); validate_data(df)
    X, y = df[FEATURES], df["suitable"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
    model = Pipeline([("scale",StandardScaler()),("classifier",LogisticRegression(max_iter=1000,random_state=42))])
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI","http://127.0.0.1:5000"))
    mlflow.set_experiment("InternAlign_AI_Suitability")
    with mlflow.start_run() as run:
        model.fit(X_train,y_train); pred=model.predict(X_test); prob=model.predict_proba(X_test)[:,1]
        metrics={"accuracy":float(accuracy_score(y_test,pred)),"precision":float(precision_score(y_test,pred,zero_division=0)),"recall":float(recall_score(y_test,pred,zero_division=0)),"f1":float(f1_score(y_test,pred,zero_division=0)),"roc_auc":float(roc_auc_score(y_test,prob))}
        mlflow.log_params({"model":"LogisticRegression","test_size":0.25,"random_state":42,"features":len(FEATURES),"dataset_rows":len(df)})
        mlflow.log_metrics(metrics); mlflow.log_dict({"features":FEATURES,"synthetic_data":True},"data_info.json")
        mlflow.sklearn.log_model(model, "model")
        # Register only when the tracking server supports a model registry.
        # A modest F1 gate is used for this synthetic classroom demonstration.
        if metrics["f1"] >= float(os.getenv("MODEL_F1_GATE", "0.50")):
            try:
                registered = mlflow.register_model(f"runs:/{run.info.run_id}/model", "InternAlignSuitability")
                client = MlflowClient()
                client.set_model_version_tag("InternAlignSuitability", registered.version, "validation", "passed")
                print(f"Registered model version: {registered.version}")
            except Exception as exc:
                print(f"Model Registry registration skipped: {exc}")
        else:
            print("Model did not pass the configured F1 gate; it was not registered.")
        MODEL.parent.mkdir(exist_ok=True); joblib.dump(model,MODEL)
        METRICS.parent.mkdir(exist_ok=True); METRICS.write_text(json.dumps({**metrics,"run_id":run.info.run_id,"rows":len(df),"synthetic_data":True},indent=2))
        print("Training complete. Metrics:",json.dumps(metrics,indent=2)); print("Model:",MODEL); print("MLflow run:",run.info.run_id)
if __name__ == "__main__": main()
