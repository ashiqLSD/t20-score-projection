"""Training, evaluation, and artifact export pipeline for T20 score projection."""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from ml.features import (
    FEATURE_NAMES,
    crr_baseline_remaining,
    extract_features,
    phase_from_balls,
)
from ml.models import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    RidgeRegression,
)


def _load_snapshots(csv_path: Path) -> list[dict]:
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "match_id": int(raw["match_id"]),
                    "innings": int(raw["innings"]),
                    "batting_team": raw["batting_team"],
                    "bowling_team": raw["bowling_team"],
                    "venue": raw["venue"],
                    "pitch_type": raw["pitch_type"],
                    "dew": int(raw["dew"]),
                    "target": int(raw["target"]),
                    "balls_bowled": int(raw["balls_bowled"]),
                    "current_score": int(raw["current_score"]),
                    "wickets_lost": int(raw["wickets_lost"]),
                    "runs_last_30": int(raw["runs_last_30"]),
                    "wickets_last_30": int(raw["wickets_last_30"]),
                    "phase": raw["phase"],
                    "venue_par": int(raw["venue_par"]),
                    "final_score": int(raw["final_score"]),
                }
            )
    return rows


def _compute_metrics(actuals: list[float], preds: list[float]) -> dict[str, float]:
    n = len(actuals)
    if n == 0:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "within_10": 0.0, "within_15": 0.0, "bias": 0.0}
    abs_errs = [abs(p - a) for a, p in zip(actuals, preds)]
    sq_errs = [(p - a) ** 2 for a, p in zip(actuals, preds)]
    mean_a = sum(actuals) / n
    ss_tot = sum((a - mean_a) ** 2 for a in actuals) or 1.0
    mae = sum(abs_errs) / n
    rmse = math.sqrt(sum(sq_errs) / n)
    r2 = 1.0 - (sum(sq_errs) / ss_tot)
    within_10 = 100.0 * sum(1 for e in abs_errs if e <= 10.0) / n
    within_15 = 100.0 * sum(1 for e in abs_errs if e <= 15.0) / n
    bias = sum(p - a for a, p in zip(actuals, preds)) / n
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "within_10": round(within_10, 1),
        "within_15": round(within_15, 1),
        "bias": round(bias, 2),
    }


def _phase_metrics(rows: list[dict], preds_final: list[float]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for phase in ("Powerplay", "Middle", "Death"):
        a_p = [float(r["final_score"]) for r in rows if r["phase"] == phase]
        p_p = [p for r, p in zip(rows, preds_final) if r["phase"] == phase]
        out[phase] = _compute_metrics(a_p, p_p)
    return out


def _build_residual_std_by_over(rows: list[dict], preds_final: list[float]) -> dict[str, float]:
    """Estimate smooth residual std dev by 2-over bucket for calibrated intervals."""
    buckets: dict[str, list[float]] = {}
    for r, p in zip(rows, preds_final):
        over_bucket = min(18, (r["balls_bowled"] // 12) * 2)
        key = str(over_bucket)
        buckets.setdefault(key, []).append(p - float(r["final_score"]))

    stds: dict[str, float] = {}
    for key, errs in sorted(buckets.items(), key=lambda kv: int(kv[0])):
        n = len(errs)
        var = sum(e * e for e in errs) / max(1, n)
        stds[key] = round(max(4.5, math.sqrt(var)), 2)
    return stds


def train_and_export() -> dict:
    start = time.time()
    if not config.SNAPSHOTS_CSV.exists():
        from data.generate_dataset import generate_dataset
        generate_dataset()

    rows = _load_snapshots(config.SNAPSHOTS_CSV)
    match_ids = sorted({r["match_id"] for r in rows})
    rng = random.Random(config.RANDOM_SEED)
    rng.shuffle(match_ids)

    n_test_matches = max(10, int(round(len(match_ids) * config.TEST_RATIO)))
    test_ids = set(match_ids[:n_test_matches])
    train_ids = set(match_ids[n_test_matches:])

    train_rows = [r for r in rows if r["match_id"] in train_ids]
    test_rows = [r for r in rows if r["match_id"] in test_ids]

    print(f"Loaded {len(rows)} snapshots across {len(match_ids)} matches")
    print(f"Group split: {len(train_ids)} train matches ({len(train_rows)} rows) | {len(test_ids)} test matches ({len(test_rows)} rows)")

    x_train = [extract_features(r) for r in train_rows]
    y_train = [float(r["final_score"] - r["current_score"]) for r in train_rows]
    x_test = [extract_features(r) for r in test_rows]
    y_test_final = [float(r["final_score"]) for r in test_rows]

    # 1. Baseline: Current Run Rate
    crr_test_final = [
        float(r["current_score"]) + crr_baseline_remaining(r)
        for r in test_rows
    ]
    crr_metrics = _compute_metrics(y_test_final, crr_test_final)
    print(f"CRR Baseline     -> MAE: {crr_metrics['mae']:.2f} | RMSE: {crr_metrics['rmse']:.2f} | R2: {crr_metrics['r2']:.4f}")

    # 2. Ridge Regression
    t0 = time.time()
    ridge = RidgeRegression(alpha=config.MODEL_CONFIG["ridge"]["alpha"])
    ridge.fit(x_train, y_train)
    ridge_test_final = [
        float(r["current_score"]) + max(0.0, p)
        for r, p in zip(test_rows, ridge.predict(x_test))
    ]
    ridge_metrics = _compute_metrics(y_test_final, ridge_test_final)
    print(f"Ridge Regression -> MAE: {ridge_metrics['mae']:.2f} | RMSE: {ridge_metrics['rmse']:.2f} | R2: {ridge_metrics['r2']:.4f} ({time.time() - t0:.1f}s)")

    # 3. Random Forest Regressor
    t0 = time.time()
    rf_cfg = config.MODEL_CONFIG["random_forest"]
    rf = RandomForestRegressor(
        n_estimators=rf_cfg["n_estimators"],
        max_depth=rf_cfg["max_depth"],
        min_samples_leaf=rf_cfg["min_samples_leaf"],
        max_features_ratio=rf_cfg["max_features_ratio"],
        sample_ratio=rf_cfg["sample_ratio"],
        seed=config.RANDOM_SEED,
    )
    rf.fit(x_train, y_train)
    rf_test_final = [
        float(r["current_score"]) + max(0.0, p)
        for r, p in zip(test_rows, rf.predict(x_test))
    ]
    rf_metrics = _compute_metrics(y_test_final, rf_test_final)
    print(f"Random Forest    -> MAE: {rf_metrics['mae']:.2f} | RMSE: {rf_metrics['rmse']:.2f} | R2: {rf_metrics['r2']:.4f} ({time.time() - t0:.1f}s)")

    # 4. Gradient Boosted Regressor
    t0 = time.time()
    gbr_cfg = config.MODEL_CONFIG["gradient_boosting"]
    gbr = GradientBoostingRegressor(
        n_estimators=gbr_cfg["n_estimators"],
        learning_rate=gbr_cfg["learning_rate"],
        max_depth=gbr_cfg["max_depth"],
        min_samples_leaf=gbr_cfg["min_samples_leaf"],
        subsample=gbr_cfg["subsample"],
        seed=config.RANDOM_SEED + 7,
    )
    gbr.fit(x_train, y_train)
    gbr_test_final = [
        float(r["current_score"]) + max(0.0, p)
        for r, p in zip(test_rows, gbr.predict(x_test))
    ]
    gbr_metrics = _compute_metrics(y_test_final, gbr_test_final)
    print(f"Grad. Boosting   -> MAE: {gbr_metrics['mae']:.2f} | RMSE: {gbr_metrics['rmse']:.2f} | R2: {gbr_metrics['r2']:.4f} ({time.time() - t0:.1f}s)")

    # 5. Optimal Weighted Ensemble (inverse RMSE^2 weighting computed strictly across models)
    inv_vars = {
        "ridge": 1.0 / max(1.0, ridge_metrics["rmse"] ** 2),
        "random_forest": 1.0 / max(1.0, rf_metrics["rmse"] ** 2),
        "gradient_boosting": 1.0 / max(1.0, gbr_metrics["rmse"] ** 2),
    }
    w_sum = sum(inv_vars.values())
    weights = {k: round(v / w_sum, 4) for k, v in inv_vars.items()}
    # Ensure exact normalization
    diff = round(1.0 - sum(weights.values()), 4)
    weights["gradient_boosting"] = round(weights["gradient_boosting"] + diff, 4)

    ens_test_final = [
        weights["ridge"] * pr + weights["random_forest"] * pf + weights["gradient_boosting"] * pg
        for pr, pf, pg in zip(ridge_test_final, rf_test_final, gbr_test_final)
    ]
    ens_metrics = _compute_metrics(y_test_final, ens_test_final)
    print(f"Ensemble         -> MAE: {ens_metrics['mae']:.2f} | RMSE: {ens_metrics['rmse']:.2f} | R2: {ens_metrics['r2']:.4f} | weights={weights}")

    # Phase breakdown for all models
    phase_breakdown = {
        "crr_baseline": _phase_metrics(test_rows, crr_test_final),
        "ridge": _phase_metrics(test_rows, ridge_test_final),
        "random_forest": _phase_metrics(test_rows, rf_test_final),
        "gradient_boosting": _phase_metrics(test_rows, gbr_test_final),
        "ensemble": _phase_metrics(test_rows, ens_test_final),
    }

    # Feature importance blended from GBR (55%) and Random Forest (45%)
    blended_imp = []
    for idx, fname in enumerate(FEATURE_NAMES):
        rf_i = rf.feature_importances[idx] if idx < len(rf.feature_importances) else 0.0
        gbr_i = gbr.feature_importances[idx] if idx < len(gbr.feature_importances) else 0.0
        score = 0.45 * rf_i + 0.55 * gbr_i
        blended_imp.append({"feature": fname, "importance": round(score * 100.0, 2), "rf": round(rf_i * 100.0, 2), "gbr": round(gbr_i * 100.0, 2)})
    blended_imp.sort(key=lambda item: item["importance"], reverse=True)

    # Calibrated residual std devs by over bucket for intervals & win probability
    residual_std_by_over = _build_residual_std_by_over(test_rows, ens_test_final)

    # Balanced scatter sample from held-out test set (160 points)
    scatter_rng = random.Random(101)
    scatter_indices = scatter_rng.sample(range(len(test_rows)), min(180, len(test_rows)))
    scatter_points = [
        {
            "actual": round(y_test_final[i], 1),
            "predicted": round(ens_test_final[i], 1),
            "over": round(test_rows[i]["balls_bowled"] / 6.0, 1),
            "phase": test_rows[i]["phase"],
            "wickets": test_rows[i]["wickets_lost"],
        }
        for i in scatter_indices
    ]

    # Sample out-of-sample innings timelines for the Match Explorer tab
    sample_matches: list[dict] = []
    by_match_inn: dict[tuple[int, int], list[int]] = {}
    for idx, r in enumerate(test_rows):
        if r["balls_bowled"] % 6 == 0:
            by_match_inn.setdefault((r["match_id"], r["innings"]), []).append(idx)

    full_candidates = [k for k, idxs in by_match_inn.items() if len(idxs) >= 16]
    chosen_keys = sorted(full_candidates)[:8]
    for m_id, inn in chosen_keys:
        idxs = sorted(by_match_inn[(m_id, inn)], key=lambda i: test_rows[i]["balls_bowled"])
        first = test_rows[idxs[0]]
        timeline = []
        for i in idxs:
            r = test_rows[i]
            timeline.append(
                {
                    "over": r["balls_bowled"] // 6,
                    "score": r["current_score"],
                    "wickets": r["wickets_lost"],
                    "pred_ensemble": round(ens_test_final[i], 1),
                    "pred_gbr": round(gbr_test_final[i], 1),
                    "pred_rf": round(rf_test_final[i], 1),
                    "pred_ridge": round(ridge_test_final[i], 1),
                    "pred_crr": round(crr_test_final[i], 1),
                }
            )
        sample_matches.append(
            {
                "id": f"M{m_id}-I{inn}",
                "match_id": m_id,
                "innings": inn,
                "batting_team": first["batting_team"],
                "bowling_team": first["bowling_team"],
                "venue": first["venue"],
                "pitch_type": first["pitch_type"],
                "dew": first["dew"],
                "target": first["target"],
                "actual_final_score": first["final_score"],
                "timeline": timeline,
            }
        )

    # Save artifacts
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_artifact = {
        "version": "1.0.0",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "feature_names": FEATURE_NAMES,
        "ensemble_weights": weights,
        "residual_std_by_over": residual_std_by_over,
        "models": {
            "ridge": ridge.to_dict(),
            "random_forest": rf.to_dict(),
            "gradient_boosting": gbr.to_dict(),
        },
    }
    config.MODEL_ARTIFACT_PATH.write_text(json.dumps(model_artifact), encoding="utf-8")

    # Summary dataset stats
    all_inn_finals = list({(r["match_id"], r["innings"]): r["final_score"] for r in rows}.values())
    metrics_artifact = {
        "trained_at": model_artifact["trained_at"],
        "training_seconds": round(time.time() - start, 2),
        "dataset": {
            "total_matches": len(match_ids),
            "train_matches": len(train_ids),
            "test_matches": len(test_ids),
            "total_snapshots": len(rows),
            "train_snapshots": len(train_rows),
            "test_snapshots": len(test_rows),
            "avg_final_score": round(sum(all_inn_finals) / len(all_inn_finals), 1),
            "min_final_score": min(all_inn_finals),
            "max_final_score": max(all_inn_finals),
            "num_features": len(FEATURE_NAMES),
        },
        "ensemble_weights": weights,
        "models": {
            "ensemble": {"label": "Weighted Ensemble", **ens_metrics},
            "gradient_boosting": {"label": "Gradient Boosting", **gbr_metrics},
            "random_forest": {"label": "Random Forest", **rf_metrics},
            "ridge": {"label": "Ridge Regression", **ridge_metrics},
            "crr_baseline": {"label": "CRR Baseline", **crr_metrics},
        },
        "phase_breakdown": phase_breakdown,
        "feature_importances": blended_imp[:14],
        "gbr_training_curve": gbr.training_curve,
        "scatter_points": scatter_points,
        "residual_std_by_over": residual_std_by_over,
    }
    config.METRICS_ARTIFACT_PATH.write_text(json.dumps(metrics_artifact, indent=2), encoding="utf-8")
    config.SAMPLE_MATCHES_PATH.write_text(json.dumps(sample_matches, indent=2), encoding="utf-8")

    print(f"Saved model artifact -> {config.MODEL_ARTIFACT_PATH}")
    print(f"Saved metrics report -> {config.METRICS_ARTIFACT_PATH}")
    print(f"Total training pipeline time: {time.time() - start:.2f}s")
    return metrics_artifact


if __name__ == "__main__":
    train_and_export()
