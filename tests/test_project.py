from modules.ml_model import load_training_data, predict_suitability
from modules.recommendation_engine import calculate_match

def test_training_data_schema():
    df=load_training_data(); assert len(df)>100; assert {"suitable","skill_match"}.issubset(df.columns)
def test_training_data_has_both_labels():
    assert set(load_training_data()["suitable"].unique())=={0,1}
def test_prediction_contract():
    result=predict_suitability(80,0.8,1,1,1)
    assert result["prediction"] in (0,1); assert 0<=result["probability"]<=100
def test_skill_synonym_matching():
    result=calculate_match(["Python","ML","SQL"],["Python","Machine Learning","SQL"])
    assert result["match_percentage"]==100
