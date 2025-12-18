import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed")
ENCODER_PATH = os.path.join(BASE_DIR, "src", "models")

def prepare_match_features():
    df = pd.read_csv(os.path.join(RAW_PATH, "matches.csv"))

    df = df[
        [
            "team1",
            "team2",
            "venue",
            "toss_winner",
            "toss_decision",
            "winner"
        ]
    ]

    df = df.dropna()

    encoders = {}

    for col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    df.to_csv(os.path.join(PROCESSED_PATH, "match_features.csv"), index=False)

    joblib.dump(encoders, os.path.join(ENCODER_PATH, "label_encoders.pkl"))

    print("match_features.csv and label_encoders.pkl generated")

if __name__ == "__main__":
    prepare_match_features()
