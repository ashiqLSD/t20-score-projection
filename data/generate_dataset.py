"""Reproducible ball-by-ball T20 cricket dataset generator.

Generates realistic T20 matches and over-by-over innings snapshots calibrated
to modern T20I scoring distributions across powerplay, middle, and death overs,
accounting for team strength, venue par score, pitch surface, dew factor,
wicket resource decay, and recent batting momentum.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config


def _phase_name(balls_bowled: int) -> str:
    if balls_bowled <= config.POWERPLAY_END_BALL:
        return "Powerplay"
    if balls_bowled <= config.MIDDLE_END_BALL:
        return "Middle"
    return "Death"


def _sample_ball_outcome(
    rng: random.Random,
    expected_rpb: float,
    wicket_prob: float,
) -> tuple[int, bool]:
    """Sample runs (0,1,2,3,4,6) and wicket flag for a single legal delivery."""
    if rng.random() < wicket_prob:
        # Rare 1 run on run-out/dismissal not modeled separately; 0 on wicket.
        return 0, True

    # Shape discrete probabilities around the target runs-per-ball (rpb).
    rpb = max(0.55, min(2.45, expected_rpb))
    p_six = max(0.015, min(0.22, (rpb - 0.72) * 0.115))
    p_four = max(0.05, min(0.26, 0.065 + (rpb - 0.75) * 0.12))
    p_three = 0.006
    p_two = max(0.04, min(0.12, 0.055 + 0.02 * (rpb - 1.0)))
    p_one = max(0.24, min(0.46, 0.36 + 0.04 * (1.3 - abs(rpb - 1.3))))

    # Solve for p_dot so probabilities stay realistic and hit expected_rpb closely.
    mean_non_dot = p_one * 1 + p_two * 2 + p_three * 3 + p_four * 4 + p_six * 6
    if mean_non_dot > rpb and mean_non_dot > 0:
        scale = rpb / mean_non_dot
        p_one *= scale
        p_two *= scale
        p_three *= scale
        p_four *= scale
        p_six *= scale

    total_non_dot = p_one + p_two + p_three + p_four + p_six
    if total_non_dot > 0.90:
        scale = 0.90 / total_non_dot
        p_one *= scale
        p_two *= scale
        p_three *= scale
        p_four *= scale
        p_six *= scale
        total_non_dot = 0.90

    u = rng.random()
    acc = p_six
    if u < acc:
        return 6, False
    acc += p_four
    if u < acc:
        return 4, False
    acc += p_three
    if u < acc:
        return 3, False
    acc += p_two
    if u < acc:
        return 2, False
    acc += p_one
    if u < acc:
        return 1, False
    return 0, False


def _simulate_innings(
    rng: random.Random,
    batting_team: str,
    bowling_team: str,
    venue: str,
    pitch_type: str,
    dew: int,
    innings: int,
    target: int,
) -> tuple[list[dict], int, int, int, int | None]:
    """Simulate one T20 innings ball-by-ball and return snapshots + summary.

    To avoid target-censoring bias in the score-projection target variable,
    2nd-innings simulations record the true match finish (balls/score when
    target is passed) separately while letting the full 20-over capacity
    define ``projected_final_score`` for ML training.
    """
    bat_rating = config.TEAMS[batting_team]["batting"]
    bowl_rating = config.TEAMS[bowling_team]["bowling"]
    venue_info = config.VENUES[venue]
    pitch_info = config.PITCH_TYPES[pitch_type]

    # Match-day team form noise makes the dataset realistic and non-deterministic.
    bat_form = rng.gauss(0.0, 0.14)
    bowl_form = rng.gauss(0.0, 0.11)

    # Base venue+pitch+matchup expected 20-over score (first-innings equivalent).
    par_score = venue_info["par_score"]
    strength_delta = (bat_rating - 0.70) * 44.0 - (bowl_rating - 0.68) * 34.0
    dew_boost = 9.0 if (dew == 1 and innings == 2) else (3.0 if dew == 1 else 0.0)
    form_delta = (bat_form - bowl_form) * 36.0
    expected_total = par_score + pitch_info["score_delta"] + strength_delta + dew_boost + form_delta
    expected_total = max(118.0, min(232.0, expected_total))
    # Calibrate slightly upward so average wicket loss and phase curves yield ~168 1st-innings avg.
    base_rpb = (expected_total / 120.0) * 1.15

    balls: list[tuple[int, int]] = []  # (runs, wicket)
    score = 0
    wickets = 0
    actual_balls = 0
    actual_score = 0
    actual_wickets = 0
    chase_won_ball: int | None = None

    # Snapshots are captured at each over end (and occasional mid-over balls).
    raw_states: list[dict] = []

    for ball_num in range(1, config.TOTAL_BALLS + 1):
        if wickets >= 10:
            break

        # Phase multiplier (Powerplay ~1.00, Middle ~0.91, Death ~1.28)
        if ball_num <= config.POWERPLAY_END_BALL:
            phase_mult = 0.99 + 0.02 * (ball_num / 36.0)
            phase_wicket_mult = 0.98
        elif ball_num <= config.MIDDLE_END_BALL:
            progress = (ball_num - 36) / 54.0
            phase_mult = 0.87 + 0.11 * progress
            phase_wicket_mult = 0.86
        else:
            progress = (ball_num - 90) / 30.0
            phase_mult = 1.18 + 0.28 * progress
            phase_wicket_mult = 1.48

        # Wicket resource factor: losing wickets reduces safe scoring rate.
        wickets_in_hand = 10 - wickets
        if wickets <= 2:
            wicket_run_mult = 1.04 - 0.02 * wickets
        elif wickets <= 5:
            wicket_run_mult = 0.98 - 0.065 * (wickets - 2)
        else:
            wicket_run_mult = max(0.46, 0.785 - 0.09 * (wickets - 5))

        # Slight acceleration when chasing a high required rate with wickets in hand.
        chase_mult = 1.0
        chase_wicket_mult = 1.0
        if innings == 2 and target > 0 and chase_won_ball is None:
            balls_left = max(1, config.TOTAL_BALLS - (ball_num - 1))
            rrr = (target - score) * 6.0 / balls_left
            if rrr > 10.5:
                pressure = min(1.0, (rrr - 10.5) / 6.0)
                chase_mult = 1.0 + 0.14 * pressure * (wickets_in_hand / 10.0)
                chase_wicket_mult = 1.0 + 0.30 * pressure

        expected_rpb = base_rpb * phase_mult * wicket_run_mult * chase_mult
        # Small extra run variability per over via gentle drift
        expected_rpb *= max(0.75, min(1.28, 1.0 + rng.gauss(0.0, 0.08)))

        base_wicket_prob = 0.040 + (bowl_rating - 0.68) * 0.022 - (bat_rating - 0.70) * 0.014
        base_wicket_prob *= pitch_info["wicket_mult"] * phase_wicket_mult * chase_wicket_mult
        if dew == 1 and innings == 2:
            base_wicket_prob *= 0.90
        # Slight penalty for tail-enders facing the ball.
        if wickets >= 7:
            base_wicket_prob *= 1.18
        wicket_prob = max(0.015, min(0.14, base_wicket_prob))

        runs_ball, is_wicket = _sample_ball_outcome(rng, expected_rpb, wicket_prob)
        score += runs_ball
        if is_wicket:
            wickets += 1
        balls.append((runs_ball, 1 if is_wicket else 0))

        # Track actual match result when 2nd innings reaches target.
        if innings == 1 or chase_won_ball is None:
            actual_balls = ball_num
            actual_score = score
            actual_wickets = wickets
            if innings == 2 and target > 0 and score >= target:
                chase_won_ball = ball_num

        # Record state at every completed over (balls 6,12,...,114).
        capture = (ball_num % 6 == 0 and ball_num < 120)
        if capture and wickets < 10 and (innings == 1 or chase_won_ball is None):
            recent = balls[-30:]
            raw_states.append(
                {
                    "balls_bowled": ball_num,
                    "current_score": score,
                    "wickets_lost": wickets,
                    "runs_last_30": sum(x[0] for x in recent),
                    "wickets_last_30": sum(x[1] for x in recent),
                    "phase": _phase_name(ball_num),
                }
            )

    # Final uncapped 20-over score (equals actual_score for 1st innings or defended chases).
    final_20ov_score = score
    for st in raw_states:
        st.update(
            {
                "innings": innings,
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "venue": venue,
                "pitch_type": pitch_type,
                "dew": dew,
                "target": target,
                "venue_par": par_score,
                "final_score": final_20ov_score,
            }
        )

    return raw_states, actual_score, actual_wickets, actual_balls, chase_won_ball


def generate_dataset(
    num_matches: int = config.NUM_MATCHES,
    seed: int = config.RANDOM_SEED,
) -> tuple[list[dict], list[dict]]:
    """Generate T20 matches and over-by-over snapshots and write them to CSV."""
    rng = random.Random(seed)
    teams = list(config.TEAMS.keys())
    venues = list(config.VENUES.keys())
    pitches = list(config.PITCH_TYPES.keys())
    pitch_weights = [0.24, 0.34, 0.16, 0.15, 0.11]

    matches: list[dict] = []
    snapshots: list[dict] = []

    for match_id in range(1, num_matches + 1):
        team_a, team_b = rng.sample(teams, 2)
        venue = rng.choice(venues)
        venue_info = config.VENUES[venue]

        # Weight pitch slightly toward venue character.
        weights = list(pitch_weights)
        if venue_info["pace_bias"] > 0.2:
            weights[2] += 0.12
        elif venue_info["pace_bias"] < -0.15:
            weights[3] += 0.14
            weights[4] += 0.08
        if venue_info["par_score"] >= 180:
            weights[0] += 0.16
        pitch_type = rng.choices(pitches, weights=weights, k=1)[0]
        dew = 1 if rng.random() < venue_info["dew_prob"] else 0

        # Innings 1
        inn1_snaps, inn1_score, inn1_wkts, inn1_balls, _ = _simulate_innings(
            rng=rng,
            batting_team=team_a,
            bowling_team=team_b,
            venue=venue,
            pitch_type=pitch_type,
            dew=dew,
            innings=1,
            target=0,
        )
        for s in inn1_snaps:
            s["match_id"] = match_id
            snapshots.append(s)

        # Innings 2 (chasing inn1_score + 1)
        target = inn1_score + 1
        inn2_snaps, inn2_score, inn2_wkts, inn2_balls, chase_won_ball = _simulate_innings(
            rng=rng,
            batting_team=team_b,
            bowling_team=team_a,
            venue=venue,
            pitch_type=pitch_type,
            dew=dew,
            innings=2,
            target=target,
        )
        for s in inn2_snaps:
            s["match_id"] = match_id
            snapshots.append(s)

        if inn2_score >= target:
            winner = team_b
        elif inn2_score == inn1_score:
            winner = "Tie"
        else:
            winner = team_a

        matches.append(
            {
                "match_id": match_id,
                "team_bat_first": team_a,
                "team_bat_second": team_b,
                "venue": venue,
                "pitch_type": pitch_type,
                "dew": dew,
                "venue_par": venue_info["par_score"],
                "innings_1_score": inn1_score,
                "innings_1_wickets": inn1_wkts,
                "innings_1_balls": inn1_balls,
                "innings_2_score": inn2_score,
                "innings_2_wickets": inn2_wkts,
                "innings_2_balls": inn2_balls,
                "winner": winner,
            }
        )

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    match_fields = [
        "match_id",
        "team_bat_first",
        "team_bat_second",
        "venue",
        "pitch_type",
        "dew",
        "venue_par",
        "innings_1_score",
        "innings_1_wickets",
        "innings_1_balls",
        "innings_2_score",
        "innings_2_wickets",
        "innings_2_balls",
        "winner",
    ]
    with config.MATCHES_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=match_fields)
        writer.writeheader()
        writer.writerows(matches)

    snap_fields = [
        "match_id",
        "innings",
        "batting_team",
        "bowling_team",
        "venue",
        "pitch_type",
        "dew",
        "target",
        "balls_bowled",
        "current_score",
        "wickets_lost",
        "runs_last_30",
        "wickets_last_30",
        "phase",
        "venue_par",
        "final_score",
    ]
    with config.SNAPSHOTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=snap_fields)
        writer.writeheader()
        writer.writerows(snapshots)

    return matches, snapshots


if __name__ == "__main__":
    matches, snapshots = generate_dataset()
    avg_inn1 = sum(m["innings_1_score"] for m in matches) / len(matches)
    print(f"Generated {len(matches)} matches -> {config.MATCHES_CSV}")
    print(f"Generated {len(snapshots)} snapshots -> {config.SNAPSHOTS_CSV}")
    print(f"Average 1st innings score: {avg_inn1:.1f}")
