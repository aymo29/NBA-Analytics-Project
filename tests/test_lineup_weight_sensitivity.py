"""Regression coverage for the preserved two-team experiments.

Current all-team releases are checked by the benchmark, release, and
dashboard-snapshot tests. Historical final-result assertions are fixture
regressions and do not require the current production method to win.
"""

import unittest

import numpy as np
import pandas as pd

from src.modeling.optimize_lineups import (
    BASE_SCENARIO_WEIGHT,
    HISTORICAL_EVIDENCE_WEIGHT,
    PAIR_CHEMISTRY_WEIGHT,
)
from src.modeling.tune_lineup_optimization import (
    SCENARIO_METRICS_OUTPUT_PATH,
    SENSITIVITY_OUTPUT_PATH,
    WEIGHT_SEARCH_OUTPUT_PATH,
    calculate_score,
    generate_weight_grid,
    load_inputs,
    ranking_sensitivity,
)


PRODUCTION_ID = "production_ridge"
ORIGINAL_ID = "original_75_10_15"
GRID_ID = "grid_60_25_15"


class LineupWeightSensitivityTests(
    unittest.TestCase
):
    @classmethod
    def setUpClass(cls) -> None:
        (
            cls.training_scores,
            cls.predictions,
        ) = load_inputs()

        cls.grid = generate_weight_grid()
        cls.search = pd.read_csv(
            WEIGHT_SEARCH_OUTPUT_PATH
        )
        cls.scenario_metrics = pd.read_csv(
            SCENARIO_METRICS_OUTPUT_PATH
        )
        cls.sensitivity = pd.read_csv(
            SENSITIVITY_OUTPUT_PATH
        )

    def test_grid_contains_expected_configurations(
        self,
    ) -> None:
        self.assertEqual(
            len(self.grid),
            37,
        )

        configuration_ids = set(
            self.grid["configuration_id"]
        )

        self.assertTrue(
            {
                PRODUCTION_ID,
                ORIGINAL_ID,
                GRID_ID,
            }.issubset(configuration_ids)
        )

    def test_configuration_ids_are_unique(
        self,
    ) -> None:
        self.assertFalse(
            self.grid[
                "configuration_id"
            ].duplicated().any()
        )

    def test_all_weights_are_valid(
        self,
    ) -> None:
        weight_columns = [
            "base_weight",
            "history_weight",
            "pair_weight",
        ]

        weights = self.grid[
            weight_columns
        ]

        self.assertTrue(
            weights.ge(0.0).all().all()
        )
        self.assertTrue(
            weights.le(1.0).all().all()
        )
        self.assertTrue(
            np.allclose(
                weights.sum(axis=1),
                1.0,
            )
        )

    def test_production_weights_match_optimizer(
        self,
    ) -> None:
        production = self.grid[
            self.grid[
                "is_production_configuration"
            ]
        ]

        self.assertEqual(
            len(production),
            1,
        )

        row = production.iloc[0]

        self.assertAlmostEqual(
            float(row["base_weight"]),
            BASE_SCENARIO_WEIGHT,
            places=9,
        )
        self.assertAlmostEqual(
            float(row["history_weight"]),
            HISTORICAL_EVIDENCE_WEIGHT,
            places=9,
        )
        self.assertAlmostEqual(
            float(row["pair_weight"]),
            PAIR_CHEMISTRY_WEIGHT,
            places=9,
        )
        self.assertEqual(
            row["configuration_role"],
            "production_learned",
        )

    def test_reference_roles_are_correct(
        self,
    ) -> None:
        roles = self.grid.set_index(
            "configuration_id"
        )["configuration_role"]

        self.assertEqual(
            roles[ORIGINAL_ID],
            "reference_original",
        )
        self.assertEqual(
            roles[GRID_ID],
            "reference_grid",
        )

    def test_production_score_matches_optimizer_output(
        self,
    ) -> None:
        expected = calculate_score(
            self.training_scores,
            BASE_SCENARIO_WEIGHT,
            HISTORICAL_EVIDENCE_WEIGHT,
            PAIR_CHEMISTRY_WEIGHT,
        )

        actual = self.training_scores[
            "evidence_adjusted_score"
        ]

        self.assertTrue(
            np.allclose(
                actual,
                expected,
                atol=1e-4,
            )
        )

    def test_production_ranking_sensitivity_is_identity(
        self,
    ) -> None:
        (
            details,
            summary,
        ) = ranking_sensitivity(
            self.training_scores,
            BASE_SCENARIO_WEIGHT,
            HISTORICAL_EVIDENCE_WEIGHT,
            PAIR_CHEMISTRY_WEIGHT,
        )

        self.assertTrue(
            np.allclose(
                details[
                    "rank_correlation_vs_production"
                ],
                1.0,
            )
        )
        self.assertTrue(
            details[
                "top_10_overlap"
            ].eq(1.0).all()
        )
        self.assertTrue(
            details[
                "top_5_overlap"
            ].eq(1.0).all()
        )
        self.assertTrue(
            details[
                "top_1_matches"
            ].eq(1).all()
        )

        for value in summary.values():
            self.assertAlmostEqual(
                float(value),
                1.0,
            )

    def test_search_output_has_unique_diagnostic_ranks(
        self,
    ) -> None:
        expected_ranks = set(
            range(
                1,
                len(self.search) + 1,
            )
        )
        actual_ranks = set(
            self.search[
                "diagnostic_rank"
            ].astype(int)
        )

        self.assertEqual(
            actual_ranks,
            expected_ranks,
        )

    def test_production_is_top_diagnostic_result(
        self,
    ) -> None:
        production = (
            self.search.set_index(
                "configuration_id"
            ).loc[PRODUCTION_ID]
        )
        original = (
            self.search.set_index(
                "configuration_id"
            ).loc[ORIGINAL_ID]
        )
        prior_grid = (
            self.search.set_index(
                "configuration_id"
            ).loc[GRID_ID]
        )

        self.assertEqual(
            int(
                production[
                    "diagnostic_rank"
                ]
            ),
            1,
        )
        self.assertGreater(
            float(
                production[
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
                production[
                    "weighted_correlation"
                ]
            ),
            float(
                prior_grid[
                    "weighted_correlation"
                ]
            ),
        )

    def test_scenario_metric_keys_are_unique(
        self,
    ) -> None:
        self.assertEqual(
            len(self.scenario_metrics),
            len(self.grid) * 5,
        )
        self.assertFalse(
            self.scenario_metrics.duplicated(
                [
                    "configuration_id",
                    "scenario",
                ]
            ).any()
        )

    def test_sensitivity_keys_are_unique(
        self,
    ) -> None:
        self.assertFalse(
            self.sensitivity.duplicated(
                [
                    "configuration_id",
                    "team_abbreviation",
                    "scenario",
                ]
            ).any()
        )


if __name__ == "__main__":
    unittest.main()
