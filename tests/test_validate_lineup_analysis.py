from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
import unittest

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELING_DIR = PROJECT_ROOT / "src" / "modeling"
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

# Unit tests for split/metric helpers do not need to fit Ridge. A lightweight
# module stub keeps these tests independent of the Phase 3 script location.
if "build_ridge_adjusted_plus_minus" not in sys.modules:
    ridge_stub = types.ModuleType("build_ridge_adjusted_plus_minus")
    ridge_stub.MINIMUM_POSSESSIONS = 200
    ridge_stub.build_design_matrix = None
    ridge_stub.cross_validate_alpha = None
    ridge_stub.fit_final_model = None
    sys.modules["build_ridge_adjusted_plus_minus"] = ridge_stub

SCRIPT_PATH = MODELING_DIR / "validate_lineup_analysis.py"
SPEC = importlib.util.spec_from_file_location(
    "validate_lineup_analysis",
    SCRIPT_PATH,
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class LineupValidationTests(unittest.TestCase):
    def test_chronological_split_keeps_dates_in_one_block(self):
        games = pd.DataFrame(
            {
                "game_id": [f"{index:010d}" for index in range(10)],
                "game_date": pd.to_datetime(
                    [
                        "2025-01-01",
                        "2025-01-01",
                        "2025-01-02",
                        "2025-01-03",
                        "2025-01-04",
                        "2025-01-05",
                        "2025-01-06",
                        "2025-01-07",
                        "2025-01-08",
                        "2025-01-09",
                    ]
                ),
            }
        )

        training, testing = MODULE.split_games_chronologically(
            games,
            train_fraction=0.60,
        )

        self.assertLess(
            training["game_date"].max(),
            testing["game_date"].min(),
        )
        self.assertTrue(
            set(training["game_id"]).isdisjoint(set(testing["game_id"]))
        )

    def test_validation_metrics_report_error_coverage_and_ranking(self):
        predictions = pd.DataFrame(
            {
                "future_net_rating": [0.0, 10.0, 20.0],
                "future_possessions": [10.0, 30.0, 60.0],
                "prediction_raw_net_rating": [1.0, 9.0, 19.0],
                "prediction_raw_100_plus": [pd.NA, 9.0, 19.0],
                "prediction_team_shrunk": [2.0, 8.0, 18.0],
                "prediction_player_impact": [3.0, 7.0, 17.0],
                "prediction_blended": [1.0, 9.0, 19.0],
            }
        )

        metrics = MODULE.calculate_validation_metrics(predictions)
        available = metrics[
            metrics["evaluation_scope"] == "available_all"
        ].set_index("method")

        self.assertEqual(available.loc["raw_lineup_net_rating", "lineups"], 3)
        self.assertEqual(available.loc["raw_lineup_net_rating", "mae"], 1.0)
        self.assertEqual(
            available.loc["raw_lineup_net_rating", "ranking_stability"],
            1.0,
        )
        self.assertEqual(available.loc["raw_100_plus_only", "lineups"], 2)
        self.assertAlmostEqual(
            available.loc["raw_100_plus_only", "coverage"],
            2 / 3,
            places=4,
        )

    def test_invalid_train_fraction_is_rejected(self):
        games = pd.DataFrame(
            {
                "game_id": [f"{index:010d}" for index in range(10)],
                "game_date": pd.date_range("2025-01-01", periods=10),
            }
        )

        with self.assertRaisesRegex(ValueError, "train_fraction"):
            MODULE.split_games_chronologically(games, train_fraction=1.0)


if __name__ == "__main__":
    unittest.main()
