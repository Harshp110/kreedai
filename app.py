import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

# ================= PATHS =================
BASE_DIR = os.path.dirname(__file__)
RAW_PATH = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed")
MODEL_PATH = os.path.join(BASE_DIR, "src", "models", "match_winner_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "src", "models", "label_encoders.pkl")

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="KreedAi",
    page_icon="🏏",
    layout="centered"
)

# ================= STYLE =================
st.markdown("""
<style>
.main {background-color:#f5f7f6;padding:20px;border-radius:10px;}
h1 {text-align:center;color:#1b5e20;}
h2 {color:#2e7d32;}
.stTabs [data-baseweb="tab"] {font-size:16px;font-weight:600;}
.metric-box {
    background:#ffffff;
    padding:15px;
    border-radius:10px;
    box-shadow:0px 2px 6px rgba(0,0,0,0.1);
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

# ================= TITLE =================
st.title("KreedAi")
st.subheader("AI-Powered Cricket Match Intelligence")

# ================= LOAD DATA =================
@st.cache_data
def load_reference_data():
    players = pd.read_csv(os.path.join(RAW_PATH, "players.csv"))
    squads = pd.read_csv(os.path.join(RAW_PATH, "team_squads.csv"))
    matches = pd.read_csv(os.path.join(RAW_PATH, "matches.csv"))
    return players, squads, matches

@st.cache_data
def load_impact():
    impact = pd.read_csv(os.path.join(PROCESSED_PATH, "player_impact.csv"))
    impact = impact.groupby("player", as_index=False)["total_impact"].sum()
    return impact

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODER_PATH)
    return model, encoders

players, squads, matches = load_reference_data()
impact_df = load_impact()
model, encoders = load_model()

CURRENT_SEASON = squads["season"].max()

# ================= CORE FUNCTIONS =================
def get_team_squad(team):
    squad_ids = squads[
        (squads["team"] == team) &
        (squads["season"] == CURRENT_SEASON)
    ]["player_id"]
    return players[players["player_id"].isin(squad_ids)]

def select_best_xi(team1, team2):
    squad1 = get_team_squad(team1)
    squad2 = get_team_squad(team2)

    pool = pd.concat([squad1, squad2]).drop_duplicates(subset=["player_id"])

    merged = pool.merge(
        impact_df,
        left_on="player_name",
        right_on="player",
        how="left"
    )

    merged["total_impact"] = merged["total_impact"].fillna(0)

    xi = merged.sort_values("total_impact", ascending=False).head(11)
    xi = xi.reset_index(drop=True)
    xi["rank"] = xi.index + 1

    return xi[["rank", "player_name", "total_impact"]]

# ================= UI =================
teams = sorted(squads["team"].unique())

tab1, tab2, tab3 = st.tabs([
    "Match Prediction",
    "Best Playing XI",
    "Team Squads"
])

# ---------- TAB 1: MATCH PREDICTION ----------
with tab1:
    st.header("Match Setup")

    team1 = st.selectbox("Team 1", teams)
    team2 = st.selectbox("Team 2", [t for t in teams if t != team1])

    venue = st.selectbox(
        "Venue",
        sorted(matches["venue"].dropna().unique())
    )

    toss_winner = st.selectbox("Toss Winner", [team1, team2])
    toss_decision = st.selectbox("Toss Decision", ["bat", "field"])

    if st.button("Predict Match"):
        st.markdown("### Match Summary")
        st.info(
            f"**{team1} vs {team2}**  \n"
            f"Venue: **{venue}**  \n"
            f"Toss: **{toss_winner} chose to {toss_decision}**"
        )

        X = pd.DataFrame([{
            "team1": encoders["team1"].transform([team1])[0],
            "team2": encoders["team2"].transform([team2])[0],
            "venue": encoders["venue"].transform([venue])[0],
            "toss_winner": encoders["toss_winner"].transform([toss_winner])[0],
            "toss_decision": encoders["toss_decision"].transform([toss_decision])[0],
        }])

        probs = model.predict_proba(X)[0]
        pred = np.argmax(probs)
        winner = encoders["winner"].inverse_transform([pred])[0]
        win_prob = int(max(probs) * 100)

        confidence = (
            "High" if win_prob > 70 else
            "Medium" if win_prob > 55 else
            "Low"
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Predicted Winner", winner)
        with c2:
            st.metric("Win Probability", f"{win_prob}%")
        with c3:
            st.metric("Confidence", confidence)

        st.markdown("### Key Insights")
        st.write(f"- **{winner}** has higher overall squad impact")
        st.write(f"- Toss advantage favours **{toss_winner}**")
        st.write("- Historical performance patterns considered")

# ---------- TAB 2: BEST XI ----------
with tab2:
    st.header("Best Playing XI (Current Season)")

    xi_team1 = st.selectbox("Team 1", teams, key="xi1")
    xi_team2 = st.selectbox(
        "Team 2",
        [t for t in teams if t != xi_team1],
        key="xi2"
    )

    xi = select_best_xi(xi_team1, xi_team2)
    st.dataframe(xi, use_container_width=True)

    st.download_button(
        "Download Best XI",
        xi.to_csv(index=False),
        file_name="best_playing_xi.csv"
    )

# ---------- TAB 3: TEAM SQUADS ----------
with tab3:
    st.header("Team Squads")

    selected_team = st.selectbox("Select Team", teams)
    squad = get_team_squad(selected_team)

    st.write(f"Season {CURRENT_SEASON} Squad")
    st.dataframe(
        squad[["player_id", "player_name"]],
        use_container_width=True
    )

# ================= FOOTER =================
st.markdown("---")
st.caption("KreedAi · IPL Analytics Project · Built by Harsh Pandav")
