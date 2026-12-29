"""Inference engine for T20 score projection, intervals, win prob & trajectory."""

from __future__ import annotations

import json
import math
from typing import Any

import config
from ml.features import (
    balls_to_overs_str,
    crr_baseline_remaining,
    dls_resource_remaining,
    extract_features,
    overs_to_balls,
    phase_from_balls,
)
from ml.models import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    RidgeRegression,
)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


class T20ScorePredictor:
    """Loads the serialized pure-Python ML ensemble and serves live predictions."""

    def __init__(self, artifact_path=config.MODEL_ARTIFACT_PATH):
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {artifact_path}. Run `python -m ml.train` first."
            )
        data = json.loads(artifact_path.read_text(encoding="utf-8"))
        self.version = data.get("version", "1.0.0")
        self.trained_at = data.get("trained_at", "")
        self.weights: dict[str, float] = data["ensemble_weights"]
        self.residual_std_by_over: dict[str, float] = data.get("residual_std_by_over", {})
        self.ridge = RidgeRegression.from_dict(data["models"]["ridge"])
        self.rf = RandomForestRegressor.from_dict(data["models"]["random_forest"])
        self.gbr = GradientBoostingRegressor.from_dict(data["models"]["gradient_boosting"])

        self.metrics: dict[str, Any] = {}
        if config.METRICS_ARTIFACT_PATH.exists():
            self.metrics = json.loads(config.METRICS_ARTIFACT_PATH.read_text(encoding="utf-8"))

        self.sample_matches: list[dict[str, Any]] = []
        if config.SAMPLE_MATCHES_PATH.exists():
            self.sample_matches = json.loads(config.SAMPLE_MATCHES_PATH.read_text(encoding="utf-8"))

    def _uncertainty_std(self, balls_bowled: int, feat_vec: list[float], wickets_lost: int) -> float:
        balls_remaining = config.TOTAL_BALLS - balls_bowled
        if balls_remaining <= 0 or wickets_lost >= 10:
            return 0.0
        bucket = str(min(18, (balls_bowled // 12) * 2))
        base_std = float(self.residual_std_by_over.get(bucket, 18.0))
        # Blend empirical held-out residual std with forest tree disagreement.
        tree_std = self.rf.predict_std_one(feat_vec)
        return max(3.0, 0.72 * base_std + 0.28 * tree_std)

    def _raw_predict(self, state: dict[str, Any]) -> dict[str, float]:
        score = float(state["current_score"])
        balls_bowled = int(state["balls_bowled"])
        wickets = int(state["wickets_lost"])
        if balls_bowled >= config.TOTAL_BALLS or wickets >= 10:
            return {
                "ensemble": score,
                "gradient_boosting": score,
                "random_forest": score,
                "ridge": score,
                "crr_baseline": score,
            }

        x = extract_features(state)
        rem_ridge = max(0.0, self.ridge.predict_one(x))
        rem_rf = max(0.0, self.rf.predict_one(x))
        rem_gbr = max(0.0, self.gbr.predict_one(x))
        rem_crr = max(0.0, crr_baseline_remaining(state))

        rem_ens = (
            self.weights["ridge"] * rem_ridge
            + self.weights["random_forest"] * rem_rf
            + self.weights["gradient_boosting"] * rem_gbr
        )

        # Smoothly damp remaining score slightly if already near max legal ball
        return {
            "ridge": score + rem_ridge,
            "random_forest": score + rem_rf,
            "gradient_boosting": score + rem_gbr,
            "ensemble": score + rem_ens,
            "crr_baseline": score + rem_crr,
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate match input, run all models, compute intervals, win prob & curve."""
        batting_team = payload.get("batting_team", "India")
        if batting_team not in config.TEAMS:
            batting_team = "India"
        bowling_team = payload.get("bowling_team", "Australia")
        if bowling_team not in config.TEAMS:
            bowling_team = "Australia"
        venue = payload.get("venue", "Wankhede Stadium, Mumbai")
        if venue not in config.VENUES:
            venue = "Wankhede Stadium, Mumbai"
        pitch_type = payload.get("pitch_type", "Balanced")
        if pitch_type not in config.PITCH_TYPES:
            pitch_type = "Balanced"

        innings = 2 if int(payload.get("innings", 1)) == 2 else 1
        dew = 1 if bool(payload.get("dew", False)) else 0
        target = max(0, int(payload.get("target", 0) or 0)) if innings == 2 else 0

        if "balls_bowled" in payload and payload["balls_bowled"] is not None:
            balls_bowled = max(0, min(config.TOTAL_BALLS, int(payload["balls_bowled"])))
        else:
            balls_bowled = overs_to_balls(float(payload.get("overs", 10.0)))

        current_score = max(0, min(400, int(payload.get("current_score", 0))))
        wickets_lost = max(0, min(10, int(payload.get("wickets_lost", 0))))
        balls_remaining = config.TOTAL_BALLS - balls_bowled

        default_recent_runs = int(round((current_score / balls_bowled) * min(30, balls_bowled))) if balls_bowled > 0 else 0
        runs_last_30 = max(0, min(current_score, int(payload.get("runs_last_30", default_recent_runs))))
        default_recent_wkts = min(wickets_lost, 1 if wickets_lost >= 2 else 0)
        wickets_last_30 = max(0, min(wickets_lost, int(payload.get("wickets_last_30", default_recent_wkts))))

        selected_model = payload.get("model", "ensemble")
        if selected_model not in ("ensemble", "gradient_boosting", "random_forest", "ridge", "crr_baseline"):
            selected_model = "ensemble"

        state = {
            "innings": innings,
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "venue": venue,
            "pitch_type": pitch_type,
            "dew": dew,
            "target": target,
            "balls_bowled": balls_bowled,
            "current_score": current_score,
            "wickets_lost": wickets_lost,
            "runs_last_30": runs_last_30,
            "wickets_last_30": wickets_last_30,
            "venue_par": config.VENUES[venue]["par_score"],
        }

        preds = self._raw_predict(state)
        feat_vec = extract_features(state)
        std = self._uncertainty_std(balls_bowled, feat_vec, wickets_lost)
        active_pred = preds[selected_model]

        low_80 = max(float(current_score), active_pred - 1.28 * std)
        high_80 = max(low_80, active_pred + 1.28 * std)
        low_90 = max(float(current_score), active_pred - 1.645 * std)
        high_90 = max(low_90, active_pred + 1.645 * std)

        # Wicket sensitivity scenarios (instant what-if comparison)
        def _scenario_pred(extra_w: int, extra_r: int = 0, extra_b: int = 0) -> float:
            b2 = min(config.TOTAL_BALLS, balls_bowled + extra_b)
            w2 = min(10, wickets_lost + extra_w)
            s2 = dict(state)
            s2["balls_bowled"] = b2
            s2["wickets_lost"] = w2
            s2["current_score"] = current_score + extra_r
            s2["wickets_last_30"] = min(w2, wickets_last_30 + extra_w)
            s2["runs_last_30"] = min(s2["current_score"], runs_last_30 + extra_r)
            return self._raw_predict(s2)[selected_model]

        crr = (current_score * 6.0 / balls_bowled) if balls_bowled > 0 else 0.0
        projected_rr = (active_pred - current_score) * 6.0 / balls_remaining if balls_remaining > 0 else 0.0
        rrr = max(0.0, (target - current_score) * 6.0 / balls_remaining) if (innings == 2 and target > 0 and balls_remaining > 0) else None
        resource_pct = dls_resource_remaining(balls_remaining, wickets_lost)

        # Smooth win probability for 2nd innings chases using calibrated predictive std
        win_prob_batting = None
        if innings == 2 and target > 0:
            if current_score >= target:
                win_prob_batting = 100.0
            elif balls_remaining <= 0 or wickets_lost >= 10:
                win_prob_batting = 0.0
            else:
                margin = active_pred - (target - 0.5)
                win_prob_batting = round(100.0 * _normal_cdf(margin / max(4.5, std)), 1)

        # Build over-by-over projected trajectory from current over to 20.0
        trajectory = self._build_trajectory(
            state=state,
            final_pred=active_pred,
            low_80=low_80,
            high_80=high_80,
            low_wkt_final=max(active_pred + 4.0 if balls_remaining > 18 and wickets_lost < 8 else active_pred, _scenario_pred(0, 0, 0) + max(0.0, std * 0.55)),
            collapse_final=max(float(current_score), _scenario_pred(2, 0, 0)),
        )

        # Estimate death overs contribution (overs 16-20)
        death_runs = self._estimate_death_runs(trajectory, balls_bowled, current_score, active_pred)

        # Compute venue + pitch par score benchmark
        par_adjusted = (
            config.VENUES[venue]["par_score"]
            + config.PITCH_TYPES[pitch_type]["score_delta"]
            + (8 if (dew == 1 and innings == 2) else 0)
        )

        return {
            "selected_model": selected_model,
            "projected_score": round(active_pred),
            "projected_score_exact": round(active_pred, 1),
            "remaining_runs": round(max(0.0, active_pred - current_score), 1),
            "interval_80": [round(low_80), round(high_80)],
            "interval_90": [round(low_90), round(high_90)],
            "uncertainty_std": round(std, 1),
            "models": {k: round(v, 1) for k, v in preds.items()},
            "match_context": {
                "innings": innings,
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "venue": venue,
                "venue_par": config.VENUES[venue]["par_score"],
                "adjusted_par": par_adjusted,
                "pitch_type": pitch_type,
                "dew": bool(dew),
                "target": target,
                "overs_str": balls_to_overs_str(balls_bowled),
                "balls_bowled": balls_bowled,
                "balls_remaining": balls_remaining,
                "current_score": current_score,
                "wickets_lost": wickets_lost,
                "phase": phase_from_balls(balls_bowled),
                "crr": round(crr, 2),
                "projected_remaining_rr": round(projected_rr, 2),
                "rrr": round(rrr, 2) if rrr is not None else None,
                "resource_remaining_pct": round(resource_pct, 1),
                "win_probability_batting": win_prob_batting,
                "projected_death_runs": round(death_runs),
                "runs_vs_par": round(active_pred - par_adjusted, 1),
                "plus_one_wicket_impact": round(_scenario_pred(1, 0, 0) - active_pred, 1),
            },
            "trajectory": trajectory,
        }

    def _build_trajectory(
        self,
        state: dict[str, Any],
        final_pred: float,
        low_80: float,
        high_80: float,
        low_wkt_final: float,
        collapse_final: float,
    ) -> list[dict[str, Any]]:
        """Construct smooth over-by-over past curve + phase-weighted future projection."""
        balls_bowled = int(state["balls_bowled"])
        current_score = float(state["current_score"])
        current_over_f = balls_bowled / 6.0
        par = float(config.VENUES[state["venue"]]["par_score"] + config.PITCH_TYPES[state["pitch_type"]]["score_delta"])
        rem_runs = max(0.0, final_pred - current_score)
        rem_low = max(0.0, low_80 - current_score)
        rem_high = max(0.0, high_80 - current_score)
        rem_bull = max(0.0, low_wkt_final - current_score)
        rem_bear = max(0.0, collapse_final - current_score)

        # Phase weights per over for distributing remaining runs realistically.
        def _over_weight(ov: float) -> float:
            if ov <= 6.0:
                return 1.00
            if ov <= 15.0:
                return 0.90 + 0.015 * (ov - 6.0)
            return 1.24 + 0.075 * (ov - 15.0)

        points: list[dict[str, Any]] = []
        # Past curve up to current over (gentle phase-shaped estimate matching current_score)
        past_overs = [o for o in range(0, 21) if o < current_over_f - 1e-6]
        past_weights = [0.0]
        acc_pw = 0.0
        for o in range(1, max(1, int(math.ceil(current_over_f))) + 1):
            start_o = o - 1
            end_o = min(float(o), current_over_f)
            if end_o > start_o:
                acc_pw += _over_weight((start_o + end_o) / 2.0) * (end_o - start_o)
            past_weights.append(acc_pw)

        total_pw = acc_pw if acc_pw > 1e-6 else 1.0
        # Par curve total weight across 20 overs
        par_cum = [0.0]
        for o in range(1, 21):
            par_cum.append(par_cum[-1] + _over_weight(o - 0.5))
        par_total = par_cum[-1]

        for o in past_overs:
            est_past = current_score * (past_weights[o] / total_pw) if o > 0 else 0.0
            points.append(
                {
                    "over": o,
                    "over_label": str(o),
                    "is_current": False,
                    "is_future": False,
                    "projected": round(est_past, 1),
                    "actual_est": round(est_past, 1),
                    "low": round(est_past, 1),
                    "high": round(est_past, 1),
                    "bull": round(est_past, 1),
                    "bear": round(est_past, 1),
                    "par": round(par * par_cum[o] / par_total, 1),
                }
            )

        # Anchor point at exact current state
        par_at_cur = par * (par_cum[min(20, int(current_over_f))] + (par_cum[min(20, int(current_over_f) + 1)] - par_cum[min(20, int(current_over_f))]) * (current_over_f - int(current_over_f))) / par_total if current_over_f < 20 else par
        points.append(
            {
                "over": round(current_over_f, 2),
                "over_label": balls_to_overs_str(balls_bowled),
                "is_current": True,
                "is_future": False,
                "projected": round(current_score, 1),
                "actual_est": round(current_score, 1),
                "low": round(current_score, 1),
                "high": round(current_score, 1),
                "bull": round(current_score, 1),
                "bear": round(current_score, 1),
                "par": round(par_at_cur, 1),
            }
        )

        # Future points up to over 20
        future_overs = [o for o in range(0, 21) if o > current_over_f + 1e-6]
        if future_overs:
            fw_cum: list[float] = []
            acc_fw = 0.0
            prev = current_over_f
            for o in future_overs:
                seg_w = _over_weight((prev + o) / 2.0) * (o - prev)
                acc_fw += seg_w
                fw_cum.append(acc_fw)
                prev = float(o)
            total_fw = acc_fw if acc_fw > 1e-6 else 1.0
            for o, cw in zip(future_overs, fw_cum):
                frac = cw / total_fw
                spread_scale = math.sqrt(frac)
                p_val = current_score + rem_runs * frac
                points.append(
                    {
                        "over": o,
                        "over_label": str(o),
                        "is_current": False,
                        "is_future": True,
                        "projected": round(p_val, 1),
                        "actual_est": None,
                        "low": round(current_score + rem_low * spread_scale, 1),
                        "high": round(current_score + rem_high * spread_scale, 1),
                        "bull": round(current_score + rem_bull * frac, 1),
                        "bear": round(current_score + rem_bear * frac, 1),
                        "par": round(par * par_cum[o] / par_total, 1),
                    }
                )
        return points

    @staticmethod
    def _estimate_death_runs(
        trajectory: list[dict[str, Any]],
        balls_bowled: int,
        current_score: int,
        final_pred: float,
    ) -> float:
        score_15 = None
        for pt in trajectory:
            if abs(pt["over"] - 15.0) < 0.08:
                score_15 = pt["projected"]
                break
        if score_15 is not None:
            return max(0.0, final_pred - score_15)
        if balls_bowled >= 90:
            return max(0.0, final_pred - current_score)
        return max(0.0, (final_pred - current_score) * 0.34)
