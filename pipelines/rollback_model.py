"""Copy a chosen MLflow run artifact into the API's stable model path."""
import argparse, os
from pathlib import Path
import mlflow
import joblib

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run-id", required=True); args = parser.parse_args()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    model = mlflow.sklearn.load_model(f"runs:/{args.run_id}/model")
    target = Path(__file__).resolve().parents[1] / "models" / "internalign_model.joblib"
    target.parent.mkdir(exist_ok=True); joblib.dump(model, target)
    print(f"Restored model from run {args.run_id} to {target}")
if __name__ == "__main__": main()
