"""Inspect registered versions and set the Champion alias after validation."""
import os
import mlflow
from mlflow.tracking import MlflowClient

TRACKING = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
NAME = "InternAlignSuitability"
def main():
    mlflow.set_tracking_uri(TRACKING); client = MlflowClient()
    try:
        versions = client.search_model_versions(f"name='{NAME}'")
    except Exception as exc:
        print(f"Registry unavailable: {exc}"); return
    if not versions:
        print("No registered versions yet. Run the training pipeline first."); return
    for v in versions:
        print(f"Version={v.version} | stage={v.current_stage} | status={v.status} | run={v.run_id}")
    # Explicitly choose the latest version for this local demonstration.
    latest = max(versions, key=lambda x: int(x.version))
    client.set_registered_model_alias(NAME, "champion", latest.version)
    print(f"Alias 'champion' now points to version {latest.version}")
if __name__ == "__main__": main()
