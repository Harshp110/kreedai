🏏 KreedAi – AI-Powered Cricket Match Intelligence

KreedAi is an end-to-end IPL cricket analytics and match prediction system built using Python, Machine Learning, and Streamlit.
It predicts match outcomes, generates the best playing XI, and provides team-wise squad insights based on curated season data.

🔗 Live App: https://kreedai-vbaggixxhxgkgtcrer5kam.streamlit.app/

🚀 Features

🔮 Match Outcome Prediction

Uses a trained ML model to predict match winners

Displays win probability and confidence level

🧠 Best Playing XI Generator

Selects an optimal XI based on player impact scores

Ensures no duplicate players and season-wise team validity

📋 Team Squads Viewer

Shows complete squads for all IPL teams (season-bound)

Eliminates historical ambiguity of players switching teams

🎯 Clean & Interactive UI

Match summary cards

Tabs for Prediction, Best XI, and Team Squads

Downloadable Best XI as CSV

🏗️ Project Architecture
kreedai/
│
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md
│
├── data/
│   ├── raw/
│   │   ├── players.csv       # Canonical player master
│   │   ├── team_squads.csv   # Season-wise team squads
│   │   └── matches.csv
│   │
│   └── processed/
│       └── player_impact.csv # Aggregated player impact scores
│
└── src/
    └── models/
        ├── match_winner_model.pkl
        └── label_encoders.pkl

🧠 Data Modeling Highlights

players.csv → Single source of truth for player identities

team_squads.csv → Enforces one team per player per season

player_impact.csv → Aggregated impact scores (one row per player)

This design removes:

Player duplication

Historical team ambiguity

Inconsistent XI selection

🛠️ Tech Stack

Python

Pandas & NumPy – data processing

scikit-learn – machine learning

Streamlit – frontend & deployment

Joblib – model serialization

▶️ How to Run Locally
git clone https://github.com/Harshp110/kreedai.git
cd kreedai
pip install -r requirements.txt
streamlit run app.py

🌐 Deployment

The app is deployed using Streamlit Cloud.

Repository: GitHub

Main file path: app.py

Auto-deploys on every push to main branch

📌 Future Enhancements

Role-based XI selection (Batter / Bowler / All-rounder)

Player comparison analytics

Venue-specific performance insights

Live data integration via APIs

👤 Author

Harsh Pandav
B.E. Computer Engineering
Passionate about Data Engineering, ML, and Sports Analytics

📫 GitHub: https://github.com/Harshp110
