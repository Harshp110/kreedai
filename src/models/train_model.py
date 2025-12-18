import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed")
MODEL_PATH = os.path.join(BASE_DIR, "src", "models")

def train_model():
    df = pd.read_csv(os.path.join(DATA_PATH, "match_features.csv"))

    X = df.drop("winner", axis=1)
    y = df["winner"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    joblib.dump(model, os.path.join(MODEL_PATH, "match_winner_model.pkl"))

    print("Model trained successfully")
    print("Accuracy:", round(acc * 100, 2), "%")

if __name__ == "__main__":
    train_model()
