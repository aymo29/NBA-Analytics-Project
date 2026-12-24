import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.modeling import benchmark_lineup_optimization as benchmark


def observations(count=6):
    rows = []
    for number in range(count):
        row = {
            "team_id": 1, "team_abbreviation": "HOU", "scenario": "balanced",
            "lineup_key": f"{number:02d}-20-30-40-50",
            "player_names": f"Lineup {number}", "historical_possessions": 150.0,
            "future_possessions": 50.0 + number, "future_net_rating": 2.0 * number + 6,
            benchmark.TARGET_COLUMN: 2.0 * number + 1,
        }
        row.update({method: float(number) for method in benchmark.METHODS})
        rows.append(row)
    return pd.DataFrame(rows)


class BenchmarkTests(unittest.TestCase):
    def test_training_shot_model_never_receives_future_shots(self):
        shots = pd.DataFrame([
            {**{feature: 1 for feature in benchmark.ALL_FEATURES},
             "game_id": game, "event_number": event, "points_value": 2,
             benchmark.TARGET: made}
            for game, event, made in [("1", 1, 0), ("1", 2, 1), ("2", 3, 1)]
        ])
        class FakeModel:
            def fit(self, x, y):
                self.x, self.y = x.copy(), y.copy()
            def predict_proba(self, x):
                return np.tile([0.5, 0.5], (len(x), 1))
        first, second = FakeModel(), FakeModel()
        with patch.object(benchmark, "build_model", return_value=first):
            values = benchmark.training_shot_values(shots, {"1"})
        shots.loc[shots["game_id"].eq("2"), benchmark.TARGET] = 0
        with patch.object(benchmark, "build_model", return_value=second):
            changed = benchmark.training_shot_values(shots, {"1"})
        self.assertEqual(len(first.x), 2)
        self.assertEqual(first.y.tolist(), [0, 1])
        self.assertEqual(set(values["game_id"]), {"0000000001"})
        pd.testing.assert_frame_equal(values, changed)
        pd.testing.assert_series_equal(first.y, second.y)

    def test_overlapping_blocks_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            benchmark.build_block({"1"}, {"1"}, None, None, None, None, None)

    def test_middle_only_calibration_recovers_known_units(self):
        fitted = benchmark.fit_calibrations(observations())
        np.testing.assert_allclose(fitted["slope"], 2.0)
        np.testing.assert_allclose(fitted["intercept"], 1.0)

    def test_final_outcomes_cannot_change_calibration(self):
        fitted = benchmark.fit_calibrations(observations())
        before = fitted.copy(deep=True)
        final = observations()
        final[benchmark.TARGET_COLUMN] += 1000
        metrics = benchmark.evaluate_metrics(final, fitted)
        pd.testing.assert_frame_equal(fitted, before)
        self.assertTrue((metrics["mae"] > 999).all())

    def test_error_metrics_match_exact_predictions(self):
        frame = observations()
        metrics = benchmark.evaluate_metrics(frame, benchmark.fit_calibrations(frame))
        for column in ["mae", "rmse", "weighted_mae", "weighted_rmse"]:
            np.testing.assert_allclose(metrics[column], 0.0, atol=1e-10)
        np.testing.assert_allclose(metrics["weighted_score_correlation"], 1.0)

    def test_common_sample_uses_identical_rows(self):
        learning = observations()
        final = observations()
        final.loc[0, "raw_history"] = np.nan
        metrics = benchmark.evaluate_metrics(final, benchmark.fit_calibrations(learning))
        pooled = metrics[metrics["team_abbreviation"].eq("ALL") & metrics["scenario"].eq("ALL")]
        common = pooled[pooled["evaluation_scope"].eq("common_sample")]
        self.assertEqual(set(common["lineup_scenario_rows"]), {5})
        available = pooled[pooled["evaluation_scope"].eq("method_available")].set_index("method")
        self.assertEqual(available.loc["learned_blend", "lineup_scenario_rows"], 6)
        self.assertEqual(available.loc["raw_history", "lineup_scenario_rows"], 5)

    def test_repeat_scenarios_do_not_double_possession_weight(self):
        frame = observations(2)
        repeated = pd.concat([frame, frame.assign(scenario="closing")], ignore_index=True)
        weights = benchmark.balanced_weights(repeated)
        self.assertAlmostEqual(weights.sum(), frame["future_possessions"].sum())

    def test_negative_learning_relationship_has_explicit_constant_fallback(self):
        frame = observations()
        frame[benchmark.TARGET_COLUMN] *= -1
        fitted = benchmark.fit_calibrations(frame)
        self.assertTrue(fitted["slope"].eq(0).all())
        self.assertTrue(fitted["status"].eq("constant_fallback").all())

    def test_invalid_lineups_and_production_threshold_are_respected(self):
        frame = observations(3)
        frame["historical_net_rating"] = [8, 9, 10]
        frame["team_net_rating"] = 3.0
        frame["historical_production_rating_vs_team"] = [1, 2, 3]
        frame["historical_possessions"] = [99, 100, 200]
        frame["lineup_ridge_apm"] = [1, 2, 3]
        frame["weighted_z_score"] = [1, 2, 99]
        frame["historical_evidence_z"] = 1.0
        frame["pair_chemistry_z"] = 1.0
        frame["meets_core_constraints"] = True
        frame["meets_scenario_constraints"] = [True, True, False]
        scored = benchmark.add_methods(frame, [0.2, 0.5, 0.3])
        self.assertEqual(scored.loc[0, "raw_history"], 5)
        self.assertTrue(pd.isna(scored.loc[0, "phase4_production"]))
        self.assertEqual(scored.loc[1, "phase4_production"], 2)
        self.assertTrue(scored.loc[2, list(benchmark.METHODS)].isna().all())
        selected = benchmark.select_top_five(scored)
        self.assertNotIn(frame.loc[2, "lineup_key"], selected["lineup_key"].tolist())

    def test_top_five_is_deterministic_and_ignores_outcomes(self):
        frame = observations(8)
        selected = benchmark.select_top_five(frame)
        frame[benchmark.TARGET_COLUMN] *= -100
        frame = frame.sample(frac=1, random_state=42)
        changed = benchmark.select_top_five(frame)
        pd.testing.assert_frame_equal(selected.reset_index(drop=True), changed.reset_index(drop=True))
        self.assertEqual(set(selected.groupby("method").size()), {5})

    def test_unplayed_recommendations_are_not_zero_performance(self):
        frame = observations()
        selected = benchmark.select_top_five(frame)
        empty = frame.iloc[:0]
        summary, joined = benchmark.evaluate_top_five(selected, empty)
        self.assertTrue(summary["future_coverage"].eq(0).all())
        self.assertTrue(summary["weighted_future_net_rating"].isna().all())
        self.assertTrue(joined["future_possessions"].isna().all())

    def test_stability_handles_lists_shorter_than_five(self):
        early = benchmark.select_top_five(observations(3))
        late_frame = observations(3)
        late_frame["lineup_key"] = ["02-20-30-40-50", "07-20-30-40-50", "08-20-30-40-50"]
        late = benchmark.select_top_five(late_frame)
        result = benchmark.snapshot_stability(early, late)
        np.testing.assert_allclose(result["retained_fraction"], 1 / 3)
        np.testing.assert_allclose(result["jaccard_overlap"], 1 / 5)


if __name__ == "__main__":
    unittest.main()
