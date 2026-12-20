from pathlib import Path
import pandas as pd
from pipelines.train import validate_data, FEATURES

def test_data_validation_accepts_project_dataset():
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root / "data" / "ml_training_data.csv")
    assert validate_data(df) is True

def test_feature_columns_are_unique():
    assert len(FEATURES) == len(set(FEATURES))

def test_api_metrics_endpoint_imports():
    from api.main import app
    assert app.title == "InternAlign AI Model API"
