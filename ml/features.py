"""Domain-specific feature engineering for T20 score projection."""

from __future__ import annotations

import math
from typing import Any

import config

FEATURE_NAMES: list[str] = [
    "balls_bowled",
    "balls_remaining",
    "wickets_lost",
    "wickets_in_hand",
    "current_score",
    "current_run_rate",
    "runs_last_30",
    "recent_run_rate",
    "wickets_last_30",
    "momentum_delta",
    "resource_remaining",
    "weighted_remaining_capacity",
    "phase_powerplay",
    "phase_middle",
    "phase_death",
    "batting_strength",
    "bowling_strength",
    "matchup_edge",
    "venue_par",
    "pitch_score_delta",
    "pitch_wicket_mult",
    "dew_second_innings",
    "is_chasing",
    "required_run_rate_gap",
    "crr_projection_remaining",
]


def dls_resource_remaining(balls_remaining: float, wickets_lost: float) -> float:
    """Smooth DLS-inspired batting resource percentage remaining (0.0 to 100.0)."""
    b = max(0.0, min(float(config.TOTAL_BALLS), balls_remaining))
    w = max(0.0, min(10.0, wickets_lost))
    if b <= 0.0 or w >= 10.0:
        return 0.0
    # Smooth concave decay in overs remaining and accelerating loss as wickets drop.
    over_factor = 1.0 - math.exp(-0.0175 * b)
    over_factor_norm = over_factor / (1.0 - math.exp(-0.0175 * 120.0))
    wicket_factor = (1.0 - (w / 10.0) ** 1.48) ** 0.72
    return round(100.0 * over_factor_norm * wicket_factor, 4)


def phase_from_balls(balls_bowled: int) -> str:
    if balls_bowled <= config.POWERPLAY_END_BALL:
        return "Powerplay"
    if balls_bowled <= config.MIDDLE_END_BALL:
        return "Middle"
    return "Death"


def overs_to_balls(overs_value: float) -> int:
    """Convert cricket overs notation (e.g. 12.4 -> 76 balls) accurately."""
    whole = int(math.floor(overs_value + 1e-9))
    frac = int(round((overs_value - whole) * 10))
    if frac >= 6:
        whole += frac // 6
        frac = frac % 6
    return max(0, min(config.TOTAL_BALLS, whole * 6 + frac))


def balls_to_overs_str(balls: int) -> str:
    b = max(0, min(config.TOTAL_BALLS, int(balls)))
    return f"{b // 6}.{b % 6}"


def extract_features(state: dict[str, Any]) -> list[float]:
    """Convert a match state dictionary into the ordered ML feature vector."""
    balls_bowled = max(0, min(config.TOTAL_BALLS, int(state["balls_bowled"])))
    balls_remaining = config.TOTAL_BALLS - balls_bowled
    wickets_lost = max(0, min(10, int(state["wickets_lost"])))
    wickets_in_hand = 10 - wickets_lost
    current_score = max(0.0, float(state["current_score"]))
    innings = int(state.get("innings", 1))
    is_chasing = 1.0 if innings == 2 else 0.0
    target = float(state.get("target", 0) or 0)
    dew = 1.0 if int(state.get("dew", 0)) == 1 else 0.0

    crr = (current_score * 6.0 / balls_bowled) if balls_bowled > 0 else 0.0
    recent_window = min(30, balls_bowled)
    runs_last_30 = max(0.0, float(state.get("runs_last_30", 0.0)))
    if recent_window > 0:
        recent_rr = runs_last_30 * 6.0 / recent_window
        runs_last_30_norm = runs_last_30 * (30.0 / recent_window) if recent_window < 30 else runs_last_30
    else:
        # Neutral pre-match prior
        recent_rr = float(config.VENUES.get(state["venue"], {"par_score": 168})["par_score"]) / 20.0
        runs_last_30_norm = recent_rr * 5.0

    wickets_last_30 = max(0.0, float(state.get("wickets_last_30", 0.0)))
    momentum_delta = recent_rr - crr if balls_bowled > 0 else 0.0

    resource = dls_resource_remaining(balls_remaining, wickets_lost)
    team_bat = config.TEAMS.get(state["batting_team"], {"batting": 0.70})
    team_bowl = config.TEAMS.get(state["bowling_team"], {"bowling": 0.68})
    venue_info = config.VENUES.get(state["venue"], {"par_score": 168})
    pitch_info = config.PITCH_TYPES.get(state["pitch_type"], {"score_delta": 0, "wicket_mult": 1.0})

    venue_par = float(state.get("venue_par", venue_info["par_score"]))
    pitch_score_delta = float(pitch_info["score_delta"])
    pitch_wicket_mult = float(pitch_info["wicket_mult"])
    batting_strength = float(team_bat["batting"])
    bowling_strength = float(team_bowl["bowling"])
    matchup_edge = batting_strength - bowling_strength

    # Expected remaining runs weighted by DLS resources and par/pitch/matchup
    effective_par = venue_par + pitch_score_delta + matchup_edge * 28.0 + (8.0 if (dew and is_chasing) else 0.0)
    weighted_remaining_capacity = effective_par * (resource / 100.0)

    phase_pp = 1.0 if balls_bowled <= config.POWERPLAY_END_BALL else 0.0
    phase_mid = 1.0 if (config.POWERPLAY_END_BALL < balls_bowled <= config.MIDDLE_END_BALL) else 0.0
    phase_death = 1.0 if balls_bowled > config.MIDDLE_END_BALL else 0.0

    if is_chasing and target > 0 and balls_remaining > 0:
        rrr = max(0.0, (target - current_score) * 6.0 / balls_remaining)
        rrr_gap = max(-10.0, min(12.0, rrr - crr))
    else:
        rrr_gap = 0.0

    # Baseline remaining runs implied by current run rate, clipped safely.
    baseline_rpb = (crr / 6.0) if balls_bowled >= 12 else (effective_par / 120.0)
    crr_proj_remaining = max(0.0, min(190.0, baseline_rpb * balls_remaining))

    return [
        float(balls_bowled),
        float(balls_remaining),
        float(wickets_lost),
        float(wickets_in_hand),
        current_score,
        crr,
        runs_last_30_norm,
        recent_rr,
        wickets_last_30,
        momentum_delta,
        resource,
        weighted_remaining_capacity,
        phase_pp,
        phase_mid,
        phase_death,
        batting_strength,
        bowling_strength,
        matchup_edge,
        venue_par,
        pitch_score_delta,
        pitch_wicket_mult,
        dew * is_chasing,
        is_chasing,
        rrr_gap,
        crr_proj_remaining,
    ]


def crr_baseline_remaining(state: dict[str, Any]) -> float:
    """Classic Current Run Rate projection for remaining runs (naive baseline)."""
    balls_bowled = max(0, min(config.TOTAL_BALLS, int(state["balls_bowled"])))
    balls_remaining = config.TOTAL_BALLS - balls_bowled
    wickets_lost = max(0, min(10, int(state["wickets_lost"])))
    if balls_remaining == 0 or wickets_lost >= 10:
        return 0.0
    if balls_bowled == 0:
        venue_par = float(config.VENUES.get(state["venue"], {"par_score": 168})["par_score"])
        return venue_par
    crr = float(state["current_score"]) * 6.0 / balls_bowled
    return max(0.0, (crr / 6.0) * balls_remaining)
