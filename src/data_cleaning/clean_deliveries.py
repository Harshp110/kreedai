import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed")

def clean_deliveries():
    df = pd.read_csv(os.path.join(RAW_PATH, "deliveries.csv"))

    # Select only meaningful columns for analytics
    df = df[
        [
            "matchId",
            "inning",
            "over",
            "ball",
            "batting_team",
            "bowling_team",
            "batsman",
            "bowler",
            "batsman_runs",
            "extras",
            "dismissal_kind",
            "player_dismissed"
        ]
    ]

    # Handle missing values
    df["player_dismissed"] = df["player_dismissed"].fillna("None")
    df["dismissal_kind"] = df["dismissal_kind"].fillna("None")
    df["extras"] = df["extras"].fillna(0)

    return df

if __name__ == "__main__":
    cleaned_df = clean_deliveries()

    output_file = os.path.join(PROCESSED_PATH, "deliveries_cleaned.csv")
    cleaned_df.to_csv(output_file, index=False)

    print("✅ deliveries_cleaned.csv saved successfully")
    print("Shape:", cleaned_df.shape)
