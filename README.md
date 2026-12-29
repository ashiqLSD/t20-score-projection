# T20 Score Projection Studio (ML Project & Web App)

An end-to-end **zero-dependency** machine learning project and interactive web application for predicting final T20 cricket scores in real time.

Built cleanly with standard-library Python (`ml/`, `backend/`, `data/`) and crisp HTML/CSS/SVG charts (`frontend/`), so it runs instantly on Python 3.10–3.14+ with zero package installation issues.

## Project Structure

```text
T-20 schore projection/
├── config.py                     # Teams, venues, pitches, hyperparameters
├── run_all.py                    # One-command pipeline: generate -> train -> serve
├── requirements.txt              # Zero required deps (+ optional libs)
├── data/
│   ├── generate_dataset.py       # Reproducible ball-by-ball T20 simulator
│   ├── README.md                 # Schema & instructions for Cricsheet CSV drop-in
│   ├── t20_matches.csv           # Generated match-level records
│   └── t20_innings_snapshots.csv # Over-by-over ML training snapshots
├── ml/
│   ├── features.py               # 25 cricket domain features + DLS resource curve
│   ├── models.py                 # Pure-Python Ridge, CART, Random Forest & GBR
│   ├── train.py                  # Leak-free match_id split, evaluation & export
│   └── predict.py                # Ensemble inference, intervals, win prob & curve
├── models/
│   ├── ensemble_model.json       # Serialized trained ML models & weights
│   ├── metrics.json              # Held-out MAE, RMSE, R², phase breakdown
│   └── sample_matches.json       # Out-of-sample innings timelines for replay
├── backend/
│   └── app.py                    # Threading REST API + static file server
├── frontend/
│   ├── index.html                # Live Predictor, Evaluation & Replay views
│   ├── styles.css                # Stadium analytics dark UI design system
│   └── app.js                    # Interactive controls & SVG charts
└── tests/
    └── test_pipeline.py          # Feature, model, monotonicity & API tests
```

## Quick Start

```bash
# Run everything (generates data & trains if missing, then launches web app)
python run_all.py

# Force regenerate dataset and retrain all models
python run_all.py --retrain

# Run automated tests
python -m unittest discover -s tests -v
```

Open **http://127.0.0.1:8050** in your browser.

## ML Methodology

- **Target formulation:** Models predict `remaining_runs = final_score - current_score`, then reconstruct `projected_final = current_score + max(0, pred_remaining)`. This guarantees monotonic, realistic convergence at over 20.0.
- **Zero-leakage split:** 80% / 20% train/test split grouped strictly by `match_id` so snapshots from the same match never appear in both sets.
- **25 engineered features:** Balls bowled/remaining, wickets lost/in hand, current run rate, last-5-over runs/wickets, momentum delta, smooth DLS-inspired remaining resource %, batting/bowling matchup edge, venue par, pitch run delta & wicket multiplier, dew × 2nd-innings interaction, phase indicators, and required-run-rate gap.
- **Models compared:**
  1. **Weighted Ensemble** (inverse RMSE² combination of the 3 ML models)
  2. **Gradient Boosting Regressor** (sequential residual CART trees)
  3. **Random Forest Regressor** (bagged trees with feature subsampling)
  4. **Ridge Regression** (standardized closed-form L2 normal equations)
  5. **Current Run Rate (CRR) Baseline**

## REST API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Service status and trained model version |
| `GET` | `/api/metadata` | Teams, venues, pitches, and ensemble weights |
| `GET` | `/api/metrics` | Held-out evaluation metrics, phase error, importances |
| `GET` | `/api/sample-matches` | Out-of-sample innings timelines for replay |
| `POST` | `/api/predict` | Live score projection, intervals, win prob & curve |

## Using Real Cricsheet / Kaggle T20 Data

Replace `data/t20_innings_snapshots.csv` using the schema documented in [data/README.md](data/README.md), then run `python -m ml.train`.
