# Dataset Directory

This directory contains the generated T20 dataset used to train and evaluate the score projection models:

- `t20_matches.csv` — Match-level metadata (teams, venue, pitch type, dew, 1st and 2nd innings totals, winner).
- `t20_innings_snapshots.csv` — Over-by-over match-state snapshots extracted from simulated ball-by-ball innings (one row per completed over per innings, plus selected mid-over states).

## Using Real Cricsheet / Kaggle Data

To plug in real T20I / IPL ball-by-ball data later, export snapshots matching the header of `t20_innings_snapshots.csv`:

```text
match_id,innings,batting_team,bowling_team,venue,pitch_type,dew,target,
balls_bowled,current_score,wickets_lost,runs_last_30,wickets_last_30,
phase,venue_par,final_score
```

Then rerun:

```bash
python -m ml.train
```

The training script automatically splits by `match_id` (preventing train/test data leakage) and updates `models/ensemble_model.json` and `models/metrics.json`.
