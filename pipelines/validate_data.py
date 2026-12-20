from pathlib import Path
import json
import pandas as pd
from pipelines.train import validate_data, FEATURES, DATA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "data_validation.json"
def main():
    df = pd.read_csv(DATA)
    validate_data(df)
    report = {"status": "passed", "rows": int(len(df)), "columns": list(df.columns), "missing_values": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum()), "synthetic_demo_data": True}
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(report, indent=2)); print(json.dumps(report, indent=2))
if __name__ == "__main__": main()
