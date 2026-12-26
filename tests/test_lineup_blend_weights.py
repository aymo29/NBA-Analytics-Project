"""Regression coverage for the preserved two-team experiments.

Current all-team releases are checked by the benchmark, release, and
dashboard-snapshot tests. Historical final-result assertions are fixture
regressions and do not require the current production method to win.
"""

import json
import unittest

import numpy as np
import pandas as pd

from src.modeling.learn_lineup_blend_weights import (
    CV_RESULTS_PATH,
    FEATURE_COLUMNS,
    FINAL_METRICS_PATH,
    FINAL_PREDICTIONS_PATH,
    MODEL_METADATA_PATH,
    WEIGHTS_PATH,
    normalized_coefficients,
    prepare_regression_frame,
    score_from_weights,
)


class LineupBlendWeightTests(
    unittest.TestCase
):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cv_results = pd.read_csv(
            CV_RESULTS_PATH
        )
        cls.weights = pd.read_csv(
            WEIGHTS_PATH
        )
        cls.final_metrics = pd.read_csv(
            FINAL_METRICS_PATH
        )
        cls.final_predictions = pd.read_csv(
            FINAL_PREDICTIONS_PATH,
            dtype={"lineup_key": str},
        )
        cls.metadata = json.loads(
            MODEL_METADATA_PATH.read_text(
                encoding="utf-8"
            )
        )

    def test_normalized_coefficients_sum_to_one(
        self,
    ) -> None:
        weights = normalized_coefficients(
            np.array([2.0, 3.0, 5.0])
        )

        self.assertTrue(
            np.allclose(
                weights,
                np.array([0.2, 0.3, 0.5]),
            )
        )
        self.assertAlmostEqual(
            float(weights.sum()),
            1.0,
        )

    def test_normalized_coefficients_are_nonnegative(
        self,
    ) -> None:
        weights = normalized_coefficients(
            np.array([-2.0, 3.0, 1.0])
        )

        self.assertTrue(
            np.all(weights >= 0.0)
        )
        self.assertEqual(
            float(weights[0]),
            0.0,
        )

    def test_zero_coefficients_are_rejected(
        self,
    ) -> None:
        with self.assertRaises(
            RuntimeError
        ):
            normalized_coefficients(
                np.zeros(3)
            )

    def test_score_formula(
        self,
    ) -> None:
        frame = pd.DataFrame(
            {
                "weighted_z_score": [
                    1.0,
                    -1.0,
                ],
                "historical_evidence_z": [
                    2.0,
                    0.5,
                ],
                "pair_chemistry_z": [
                    -1.0,
                    3.0,
                ],
            }
        )
        weights = np.array(
            [0.20, 0.50, 0.30]
        )

        expected = (
            0.20
            * frame["weighted_z_score"]
            + 0.50
            * frame[
                "historical_evidence_z"
            ]
            + 0.30
            * frame["pair_chemistry_z"]
        )

        self.assertTrue(
            np.allclose(
                score_from_weights(
                    frame,
                    weights,
                ),
                expected,
            )
        )

    def test_regression_weights_are_capped_and_deduplicated(
        self,
    ) -> None:
        frame = pd.DataFrame(
            {
                "team_id": [
                    1,
                    1,
                    1,
                    1,
                ],
                "lineup_key": [
                    "1-2-3-4-5",
                    "1-2-3-4-5",
                    "6-7-8-9-10",
                    "11-12-13-14-15",
                ],
                "scenario": [
                    "balanced",
                    "defensive",
                    "balanced",
                    "balanced",
                ],
                "future_possessions": [
                    100.0,
                    100.0,
                    300.0,
                    20.0,
                ],
                "future_net_rating_vs_team": [
                    5.0,
                    5.0,
                    2.0,
                    8.0,
                ],
                "weighted_z_score": [
                    1.0,
                    1.0,
                    0.5,
                    0.2,
                ],
                "historical_evidence_z": [
                    0.5,
                    0.5,
                    1.0,
                    0.1,
                ],
                "pair_chemistry_z": [
                    0.2,
                    0.2,
                    0.3,
                    0.1,
                ],
            }
        )

        prepared = prepare_regression_frame(
            frame
        )

        self.assertEqual(
            len(prepared),
            3,
        )

        grouped_weights = (
            prepared.groupby(
                "lineup_key"
            )["regression_weight"]
            .sum()
        )

        self.assertAlmostEqual(
            float(
                grouped_weights[
                    "1-2-3-4-5"
                ]
            ),
            100.0,
        )
        self.assertAlmostEqual(
            float(
                grouped_weights[
                    "6-7-8-9-10"
                ]
            ),
            250.0,
        )

    def test_saved_weights_are_valid(
        self,
    ) -> None:
        learned = self.weights[
            "learned_weight"
        ].to_numpy(dtype=float)

        self.assertEqual(
            len(learned),
            len(FEATURE_COLUMNS),
        )
        self.assertTrue(
            np.all(learned >= 0.0)
        )
        self.assertAlmostEqual(
            float(learned.sum()),
            1.0,
            places=6,
        )

    def test_selected_alpha_is_unique_and_optimal(
        self,
    ) -> None:
        selected_mask = (
            self.cv_results["selected"]
            .astype(str)
            .str.lower()
            .eq("true")
        )
        selected = self.cv_results[
            selected_mask
        ]

        self.assertEqual(
            len(selected),
            1,
        )

        best_correlation = self.cv_results[
            "weighted_correlation"
        ].max()

        self.assertAlmostEqual(
            float(
                selected[
                    "weighted_correlation"
                ].iloc[0]
            ),
            float(best_correlation),
            places=6,
        )

        ordered_alphas = sorted(
            self.cv_results[
                "alpha"
            ].unique()
        )
        selected_alpha = float(
            selected["alpha"].iloc[0]
        )

        self.assertNotEqual(
            selected_alpha,
            ordered_alphas[0],
        )
        self.assertNotEqual(
            selected_alpha,
            ordered_alphas[-1],
        )

    def test_chronological_blocks_do_not_overlap(
        self,
    ) -> None:
        development_end = pd.Timestamp(
            self.metadata[
                "development_dates"
            ].split(" to ")[1]
        )
        learning_start = pd.Timestamp(
            self.metadata[
                "blend_learning_dates"
            ].split(" to ")[0]
        )
        learning_end = pd.Timestamp(
            self.metadata[
                "blend_learning_dates"
            ].split(" to ")[1]
        )
        final_start = pd.Timestamp(
            self.metadata[
                "final_testing_dates"
            ].split(" to ")[0]
        )

        self.assertLess(
            development_end,
            learning_start,
        )
        self.assertLess(
            learning_end,
            final_start,
        )

    def test_metadata_matches_saved_weights(
        self,
    ) -> None:
        saved_lookup = dict(
            zip(
                self.weights["weight_name"],
                self.weights[
                    "learned_weight"
                ],
            )
        )

        for weight_name, value in (
            self.metadata["weights"].items()
        ):
            self.assertAlmostEqual(
                float(value),
                float(
                    saved_lookup[
                        weight_name
                    ]
                ),
                places=6,
            )

    def test_final_prediction_score_formula(
        self,
    ) -> None:
        weight_lookup = dict(
            zip(
                self.weights["weight_name"],
                self.weights[
                    "learned_weight"
                ],
            )
        )
        weights = np.array(
            [
                weight_lookup["base_weight"],
                weight_lookup[
                    "history_weight"
                ],
                weight_lookup["pair_weight"],
            ],
            dtype=float,
        )

        complete = self.final_predictions[
            FEATURE_COLUMNS
        ].notna().all(axis=1)
        expected = score_from_weights(
            self.final_predictions.loc[
                complete
            ],
            weights,
        )
        actual = self.final_predictions.loc[
            complete,
            "learned_positive_ridge_score",
        ]

        self.assertTrue(
            np.allclose(
                actual,
                expected,
                atol=1e-6,
            )
        )

    def test_learned_blend_improves_final_ranking(
        self,
    ) -> None:
        overall = self.final_metrics[
            self.final_metrics[
                "scenario"
            ].eq("ALL")
        ].set_index("configuration")

        learned = overall.loc[
            "learned_positive_ridge"
        ]
        original = overall.loc[
            "original_75_10_15"
        ]
        grid = overall.loc[
            "grid_60_25_15"
        ]

        self.assertGreater(
            float(
                learned[
                    "weighted_correlation"
                ]
            ),
            float(
                original[
                    "weighted_correlation"
                ]
            ),
        )
        self.assertGreater(
            float(
                learned[
                    "weighted_correlation"
                ]
            ),
            float(
                grid[
                    "weighted_correlation"
                ]
            ),
        )
        self.assertGreater(
            float(
                learned[
                    "ranking_stability"
                ]
            ),
            float(
                grid[
                    "ranking_stability"
                ]
            ),
        )

    def test_final_prediction_keys_are_unique(
        self,
    ) -> None:
        self.assertFalse(
            self.final_predictions.duplicated(
                [
                    "team_id",
                    "lineup_key",
                    "scenario",
                ]
            ).any()
        )


if __name__ == "__main__":
    unittest.main()
