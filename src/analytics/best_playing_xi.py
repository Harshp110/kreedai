import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed")

def select_best_xi():
    rankings = pd.read_csv(os.path.join(DATA_PATH, "player_rankings.csv"))

    best_xi = rankings.head(11).copy()
    best_xi["rank"] = range(1, 12)

    return best_xi[["rank", "player", "total_impact"]]

if __name__ == "__main__":
    xi = select_best_xi()

    xi.to_csv(
        os.path.join(DATA_PATH, "best_playing_xi.csv"),
        index=False
    )

    print("best_playing_xi.csv generated")
    print(xi)
