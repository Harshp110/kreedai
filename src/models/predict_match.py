import joblib
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "src", "models", "match_winner_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "processed")

def predict_sample_match():
    model = joblib.load(MODEL_PATH)

    # Load feature structure
    df = pd.read_csv(os.path.join(DATA_PATH, "match_features.csv"))
    sample = df.drop("winner", axis=1).iloc[0:1]

    prediction = model.predict(sample)

    print("Prediction output:", prediction)

if __name__ == "__main__":
    predict_sample_match()
