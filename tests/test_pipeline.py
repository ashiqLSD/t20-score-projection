"""Automated unit and integration tests for the T20 Score Projection project."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import Request, urlopen

import config
from backend.app import create_server
from ml.features import (
    FEATURE_NAMES,
    dls_resource_remaining,
    extract_features,
    overs_to_balls,
)
from ml.predict import T20ScorePredictor


class TestFeatureEngineering(unittest.TestCase):
    def test_overs_to_balls_conversion(self):
        self.assertEqual(overs_to_balls(0.0), 0)
        self.assertEqual(overs_to_balls(6.0), 36)
        self.assertEqual(overs_to_balls(12.4), 76)
        self.assertEqual(overs_to_balls(19.5), 119)
        self.assertEqual(overs_to_balls(20.0), 120)

    def test_dls_resources_monotonic(self):
        self.assertAlmostEqual(dls_resource_remaining(120, 0), 100.0, places=2)
        self.assertEqual(dls_resource_remaining(0, 3), 0.0)
        self.assertEqual(dls_resource_remaining(60, 10), 0.0)
        self.assertGreater(dls_resource_remaining(60, 2), dls_resource_remaining(60, 6))
        self.assertGreater(dls_resource_remaining(90, 2), dls_resource_remaining(30, 2))

    def test_feature_vector_length(self):
        sample = {
            "innings": 1,
            "batting_team": "India",
            "bowling_team": "Australia",
            "venue": "Wankhede Stadium, Mumbai",
            "pitch_type": "Balanced",
            "dew": 0,
            "target": 0,
            "balls_bowled": 60,
            "current_score": 88,
            "wickets_lost": 2,
            "runs_last_30": 46,
            "wickets_last_30": 1,
            "venue_par": 182,
        }
        vec = extract_features(sample)
        self.assertEqual(len(vec), len(FEATURE_NAMES))


class TestPredictorAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = T20ScorePredictor()
        cls.server = create_server(host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_prediction_monotonic_in_wickets(self):
        base = {
            "innings": 1,
            "batting_team": "India",
            "bowling_team": "England",
            "venue": "Wankhede Stadium, Mumbai",
            "pitch_type": "Balanced",
            "current_score": 90,
            "balls_bowled": 60,
            "runs_last_30": 45,
            "wickets_last_30": 1,
        }
        p_low_w = self.predictor.predict({**base, "wickets_lost": 1})
        p_high_w = self.predictor.predict({**base, "wickets_lost": 7})
        self.assertGreater(p_low_w["projected_score"], p_high_w["projected_score"])
        self.assertGreaterEqual(p_low_w["projected_score"], 90)
        self.assertGreaterEqual(p_high_w["projected_score"], 90)

    def test_chase_win_probability_bounds(self):
        res = self.predictor.predict(
            {
                "innings": 2,
                "target": 175,
                "batting_team": "Australia",
                "bowling_team": "India",
                "venue": "MCG, Melbourne",
                "pitch_type": "Balanced",
                "dew": True,
                "current_score": 145,
                "wickets_lost": 2,
                "balls_bowled": 96,
                "runs_last_30": 52,
                "wickets_last_30": 0,
            }
        )
        wp = res["match_context"]["win_probability_batting"]
        self.assertIsNotNone(wp)
        self.assertTrue(0.0 <= wp <= 100.0)
        self.assertGreater(wp, 70.0)

    def test_api_endpoints(self):
        base_url = f"http://127.0.0.1:{self.port}"
        with urlopen(f"{base_url}/api/health") as resp:
            self.assertEqual(resp.status, 200)
            health = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")

        with urlopen(f"{base_url}/api/metrics") as resp:
            self.assertEqual(resp.status, 200)
            metrics = json.loads(resp.read().decode("utf-8"))
            self.assertIn("ensemble", metrics["models"])
            # Ensemble should outperform naive CRR baseline
            self.assertLess(metrics["models"]["ensemble"]["rmse"], metrics["models"]["crr_baseline"]["rmse"])

        req = Request(
            f"{base_url}/api/predict",
            data=json.dumps({"current_score": 102, "wickets_lost": 3, "balls_bowled": 72}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            out = json.loads(resp.read().decode("utf-8"))
            self.assertIn("projected_score", out)
            self.assertIn("trajectory", out)
            self.assertGreaterEqual(out["projected_score"], 102)

        with urlopen(f"{base_url}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("T20 Score Projection Studio", html)


if __name__ == "__main__":
    unittest.main()
