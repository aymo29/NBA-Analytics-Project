import unittest

import numpy as np
import pandas as pd

from src.modeling.optimize_lineups import (
    DEFAULT_TOP_N,
    SCENARIOS,
    build_recommendations,
    filtered_recommendations,
    load_candidates,
    score_scenarios,
)


class LineupOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.candidates = load_candidates()
        cls.scored = score_scenarios(
            cls.candidates
        )
        cls.recommendations = (
            build_recommendations(
                cls.scored,
                top_n=DEFAULT_TOP_N,
            )
        )

    def test_scenario_weights_sum_to_one(
        self,
    ) -> None:
        for scenario, configuration in (
            SCENARIOS.items()
        ):
            weight_sum = (
                configuration["offense_weight"]
                + configuration["defense_weight"]
                + configuration["spacing_weight"]
                + configuration["turnover_weight"]
            )

            self.assertAlmostEqual(
                weight_sum,
                1.0,
                msg=f"{scenario} weights are invalid.",
            )

    def test_expected_scored_row_count(self) -> None:
        expected = (
            len(self.candidates)
            * len(SCENARIOS)
        )

        self.assertEqual(
            len(self.scored),
            expected,
        )
        self.assertEqual(
            len(self.scored),
            26410,
        )

    def test_expected_scenario_counts(self) -> None:
        actual = (
            self.scored[
                self.scored[
                    "meets_scenario_constraints"
                ]
            ]
            .groupby(
                [
                    "team_abbreviation",
                    "scenario",
                ]
            )
            .size()
            .to_dict()
        )

        expected = {
            ("HOU", "balanced"): 1309,
            ("HOU", "closing"): 462,
            ("HOU", "defensive"): 1309,
            ("HOU", "offensive"): 1236,
            ("HOU", "small_ball"): 597,
            ("OKC", "balanced"): 2578,
            ("OKC", "closing"): 1194,
            ("OKC", "defensive"): 2578,
            ("OKC", "offensive"): 3264,
            ("OKC", "small_ball"): 1833,
        }

        self.assertEqual(actual, expected)

    def test_valid_lineups_satisfy_scenario_rules(
        self,
    ) -> None:
        for scenario, configuration in (
            SCENARIOS.items()
        ):
            valid = self.scored[
                self.scored["scenario"].eq(scenario)
                & self.scored[
                    "meets_scenario_constraints"
                ]
            ]

            self.assertTrue(
                valid[
                    "primary_ball_handler_count"
                ]
                .ge(
                    configuration[
                        "min_ball_handlers"
                    ]
                )
                .all()
            )

            self.assertTrue(
                valid["capable_shooter_count"]
                .ge(
                    configuration["min_shooters"]
                )
                .all()
            )

            self.assertTrue(
                valid["guard_count"]
                .ge(
                    configuration["min_guards"]
                )
                .all()
            )

            self.assertTrue(
                valid["wing_count"]
                .ge(
                    configuration["min_wings"]
                )
                .all()
            )

            self.assertTrue(
                valid["big_count"]
                .between(
                    configuration["min_bigs"],
                    configuration["max_bigs"],
                )
                .all()
            )

    def test_weighted_score_formula(self) -> None:
        for scenario, configuration in (
            SCENARIOS.items()
        ):
            scenario_rows = self.scored[
                self.scored["scenario"].eq(scenario)
            ]

            expected = (
                configuration["offense_weight"]
                * scenario_rows[
                    "projected_offense_score_z"
                ]
                + configuration["defense_weight"]
                * scenario_rows[
                    "projected_defense_score_z"
                ]
                + configuration["spacing_weight"]
                * scenario_rows[
                    "spacing_score_z"
                ]
                - configuration["turnover_weight"]
                * scenario_rows[
                    "turnover_risk_score_z"
                ]
            )

            self.assertTrue(
                np.allclose(
                    scenario_rows[
                        "weighted_z_score"
                    ],
                    expected,
                    atol=0.0001,
                )
            )
    def test_scenario_ranks_are_unique(self) -> None:
        valid = self.scored[
            self.scored[
                "meets_scenario_constraints"
            ]
        ]

        duplicates = valid.duplicated(
            [
                "team_abbreviation",
                "scenario",
                "scenario_rank",
            ]
        )

        self.assertFalse(duplicates.any())

        minimum_ranks = (
            valid.groupby(
                [
                    "team_abbreviation",
                    "scenario",
                ]
            )["scenario_rank"]
            .min()
        )

        self.assertTrue(
            minimum_ranks.eq(1).all()
        )

    def test_top_rank_has_highest_score(self) -> None:
        valid = self.scored[
            self.scored[
                "meets_scenario_constraints"
            ]
        ]

        for _, group in valid.groupby(
            ["team_abbreviation", "scenario"]
        ):
            top = group[
                group["scenario_rank"].eq(1)
            ]

            self.assertEqual(len(top), 1)

            self.assertAlmostEqual(
                float(
                    top[
                       "evidence_adjusted_score"
                    ].iloc[0]
                ),
                float(
                    group[
                        "evidence_adjusted_score"
                    ].max()
                ),
                places=4,
            )

            self.assertAlmostEqual(
                float(
                    top["lineup_score"].iloc[0]
                ),
                100.0,
                places=4,
            )

    def test_recommendation_counts(self) -> None:
        counts = (
            self.recommendations.groupby(
                [
                    "team_abbreviation",
                    "scenario",
                ]
            )
            .size()
        )

        self.assertTrue(
            counts.eq(DEFAULT_TOP_N).all()
        )

        self.assertEqual(
            len(self.recommendations),
            100,
        )

    def test_lineup_scores_are_valid(self) -> None:
        valid = self.scored[
            self.scored[
                "meets_scenario_constraints"
            ]
        ]

        self.assertFalse(
            valid["lineup_score"].isna().any()
        )

        self.assertTrue(
            valid["lineup_score"]
            .between(0.0, 100.0)
            .all()
        )

    def test_excluded_player_is_removed(
        self,
    ) -> None:
        selected = filtered_recommendations(
            scored=self.scored,
            team="HOU",
            scenario="balanced",
            excluded_players=[
                "Alperen Sengun"
            ],
            required_players=[],
            top_n=5,
        )

        self.assertEqual(len(selected), 5)

        self.assertFalse(
            selected["player_names"]
            .str.contains(
                "Alperen Sengun",
                regex=False,
            )
            .any()
        )

        self.assertEqual(
            selected["selection_rank"].tolist(),
            [1, 2, 3, 4, 5],
        )

    def test_required_player_is_present(
        self,
    ) -> None:
        selected = filtered_recommendations(
            scored=self.scored,
            team="OKC",
            scenario="offensive",
            excluded_players=[],
            required_players=[
                "Shai Gilgeous-Alexander"
            ],
            top_n=5,
        )

        self.assertEqual(len(selected), 5)

        self.assertTrue(
            selected["player_names"]
            .str.contains(
                "Shai Gilgeous-Alexander",
                regex=False,
            )
            .all()
        )

    def test_build_is_reproducible(self) -> None:
        second_build = score_scenarios(
            self.candidates
        )

        pd.testing.assert_frame_equal(
            self.scored,
            second_build,
            check_exact=True,
        )


if __name__ == "__main__":
    unittest.main()