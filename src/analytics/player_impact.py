import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed")

def get_phase(over):
    if over <= 6:
        return 1.2   # Powerplay
    elif over <= 15:
        return 1.0   # Middle overs
    else:
        return 1.5   # Death overs

def calculate_player_impact():
    df = pd.read_csv(os.path.join(DATA_PATH, "deliveries_cleaned.csv"))

    # Batting impact
    df["phase_weight"] = df["over"].apply(get_phase)
    df["batting_impact"] = df["batsman_runs"] * df["phase_weight"]

    batting = (
        df.groupby(["matchId", "batsman"])["batting_impact"]
        .sum()
        .reset_index()
    )

    # Bowling impact (wickets)
    wickets = df[df["player_dismissed"] != "None"]
    bowling = (
        wickets.groupby(["matchId", "bowler"])
        .size()
        .reset_index(name="wickets")
    )
    bowling["bowling_impact"] = bowling["wickets"] * 20

    # Merge batting & bowling
    impact = batting.merge(
        bowling,
        left_on=["matchId", "batsman"],
        right_on=["matchId", "bowler"],
        how="outer"
    )

    impact["batting_impact"] = impact["batting_impact"].fillna(0)
    impact["bowling_impact"] = impact["bowling_impact"].fillna(0)

    impact["total_impact"] = (
        impact["batting_impact"] + impact["bowling_impact"]
    )

    impact = impact[
        ["matchId", "batsman", "batting_impact", "bowling_impact", "total_impact"]
    ].rename(columns={"batsman": "player"})

    return impact

if __name__ == "__main__":
    impact_df = calculate_player_impact()
    impact_df.to_csv(
        os.path.join(DATA_PATH, "player_impact.csv"),
        index=False
    )

    print("✅ player_impact.csv generated")
    print(impact_df.head())
