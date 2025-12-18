import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw")

def load_matches():
    return pd.read_csv(os.path.join(DATA_PATH, "matches.csv"))

def load_deliveries():
    return pd.read_csv(os.path.join(DATA_PATH, "deliveries.csv"))

if __name__ == "__main__":
    matches = load_matches()
    deliveries = load_deliveries()

    print("Matches shape:", matches.shape)
    print("Deliveries shape:", deliveries.shape)
