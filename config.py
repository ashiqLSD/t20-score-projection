"""Central configuration for the T20 Score Projection ML project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

MATCHES_CSV = DATA_DIR / "t20_matches.csv"
SNAPSHOTS_CSV = DATA_DIR / "t20_innings_snapshots.csv"
MODEL_ARTIFACT_PATH = MODELS_DIR / "ensemble_model.json"
METRICS_ARTIFACT_PATH = MODELS_DIR / "metrics.json"
SAMPLE_MATCHES_PATH = MODELS_DIR / "sample_matches.json"

RANDOM_SEED = 42
NUM_MATCHES = 360
TEST_RATIO = 0.20

# Team relative batting and bowling ratings (0.0 = league average, higher batting = stronger batting,
# higher bowling = tighter bowling economy / higher wicket-taking threat).
TEAMS = {
    "India": {"code": "IND", "batting": 0.92, "bowling": 0.78, "color": "#2563eb"},
    "Australia": {"code": "AUS", "batting": 0.88, "bowling": 0.80, "color": "#eab308"},
    "England": {"code": "ENG", "batting": 0.86, "bowling": 0.65, "color": "#ef4444"},
    "South Africa": {"code": "SA", "batting": 0.80, "bowling": 0.76, "color": "#16a34a"},
    "New Zealand": {"code": "NZ", "batting": 0.72, "bowling": 0.74, "color": "#64748b"},
    "Pakistan": {"code": "PAK", "batting": 0.68, "bowling": 0.79, "color": "#059669"},
    "West Indies": {"code": "WI", "batting": 0.82, "bowling": 0.56, "color": "#9f1239"},
    "Sri Lanka": {"code": "SL", "batting": 0.62, "bowling": 0.66, "color": "#1d4ed8"},
    "Bangladesh": {"code": "BAN", "batting": 0.54, "bowling": 0.62, "color": "#047857"},
    "Afghanistan": {"code": "AFG", "batting": 0.58, "bowling": 0.75, "color": "#0284c7"},
    "Ireland": {"code": "IRE", "batting": 0.48, "bowling": 0.45, "color": "#22c55e"},
    "Netherlands": {"code": "NED", "batting": 0.46, "bowling": 0.44, "color": "#f97316"},
}

# Venue par first-innings totals and surface characteristics.
VENUES = {
    "Wankhede Stadium, Mumbai": {"par_score": 182, "pace_bias": 0.15, "dew_prob": 0.65, "country": "India"},
    "M. Chinnaswamy Stadium, Bengaluru": {"par_score": 191, "pace_bias": 0.05, "dew_prob": 0.50, "country": "India"},
    "Eden Gardens, Kolkata": {"par_score": 176, "pace_bias": 0.00, "dew_prob": 0.60, "country": "India"},
    "MCG, Melbourne": {"par_score": 166, "pace_bias": 0.30, "dew_prob": 0.20, "country": "Australia"},
    "SCG, Sydney": {"par_score": 170, "pace_bias": 0.10, "dew_prob": 0.25, "country": "Australia"},
    "Lord's, London": {"par_score": 164, "pace_bias": 0.35, "dew_prob": 0.15, "country": "England"},
    "Dubai International Stadium": {"par_score": 160, "pace_bias": 0.05, "dew_prob": 0.70, "country": "UAE"},
    "R. Premadasa Stadium, Colombo": {"par_score": 156, "pace_bias": -0.20, "dew_prob": 0.45, "country": "Sri Lanka"},
    "Sher-e-Bangla Stadium, Mirpur": {"par_score": 150, "pace_bias": -0.35, "dew_prob": 0.55, "country": "Bangladesh"},
    "Kensington Oval, Barbados": {"par_score": 168, "pace_bias": 0.25, "dew_prob": 0.30, "country": "West Indies"},
}

# Pitch surface adjustments to expected run rate and wicket probability.
PITCH_TYPES = {
    "Batting Friendly": {"score_delta": 14, "wicket_mult": 0.86, "description": "True bounce, fast outfield"},
    "Balanced": {"score_delta": 0, "wicket_mult": 1.00, "description": "Even contest for bat and ball"},
    "Seaming": {"score_delta": -9, "wicket_mult": 1.15, "description": "Lateral movement with new ball"},
    "Spin Friendly": {"score_delta": -13, "wicket_mult": 1.14, "description": "Turn and grip in middle overs"},
    "Slow / Two-Paced": {"score_delta": -18, "wicket_mult": 1.18, "description": "Variable bounce, hard to time"},
}

# DLS-inspired remaining batting resource percentage by wickets lost (0..10)
# is approximated continuously in features.py; these constants anchor the phase curves.
TOTAL_BALLS = 120
POWERPLAY_END_BALL = 36
MIDDLE_END_BALL = 90

# Default HTTP server settings
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8050

# Training hyperparameters for pure-Python ML models
MODEL_CONFIG = {
    "ridge": {"alpha": 8.0},
    "random_forest": {
        "n_estimators": 22,
        "max_depth": 7,
        "min_samples_leaf": 14,
        "max_features_ratio": 0.55,
        "sample_ratio": 0.28,
    },
    "gradient_boosting": {
        "n_estimators": 32,
        "learning_rate": 0.16,
        "max_depth": 4,
        "min_samples_leaf": 20,
        "subsample": 0.38,
    },
}
