import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed")

def rank_players():
    df = pd.read_csv(os.path.join(DATA_PATH, "player_impact.csv"))

    ranked = (
        df.groupby("player")["total_impact"]
        .sum()
        .reset_index()
        .sort_values(by="total_impact", ascending=False)
    )

    return ranked

if __name__ == "__main__":
    ranked_players = rank_players()
    ranked_players.to_csv(
        os.path.join(DATA_PATH, "player_rankings.csv"),
        index=False
    )

    print("player_rankings.csv generated")
    print(ranked_players.head(10))
