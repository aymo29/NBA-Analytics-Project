import unittest
from math import comb
from itertools import combinations

import pandas as pd

from src.modeling.build_lineup_candidates import (
    LINEUP_SIZE,
    MIN_CAPABLE_SHOOTERS,
    MIN_PRIMARY_BALL_HANDLERS,
    build_lineup_candidates,
    build_candidate_row,
    generate_candidates,
    load_player_features,
)


class LineupCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.players = load_player_features()
        cls.candidates = build_lineup_candidates()

    @staticmethod
    def parse_lineup_key(
        lineup_key: str,
    ) -> list[int]:
        return [
            int(player_id)
            for player_id in str(lineup_key).split("-")
        ]

    def test_vectorized_aggregation_preserves_original_calculation(self):
        sample = self.players.groupby("team_id").head(6)
        expected = []
        for _, team in sample.groupby("team_id"):
            team = team.sort_values("player_id").reset_index(drop=True)
            for indices in combinations(range(len(team)), LINEUP_SIZE):
                expected.append(build_candidate_row(team.iloc[list(indices)]))
        pd.testing.assert_frame_equal(pd.DataFrame(expected), generate_candidates(sample),
                                      check_exact=False, rtol=1e-12, atol=1e-12)

    def test_expected_candidate_counts(self) -> None:
        expected_counts = {}

        for team, team_frame in self.players.groupby(
            "team_abbreviation"
        ):
            expected_counts[team] = comb(
                len(team_frame),
                LINEUP_SIZE,
            )

        actual_counts = (
            self.candidates.groupby(
                "team_abbreviation"
            )
            .size()
            .to_dict()
        )

        self.assertEqual(
            actual_counts,
            expected_counts,
        )

        self.assertEqual(len(actual_counts), 30)
        self.assertEqual(len(self.candidates), sum(expected_counts.values()))

    def test_candidate_keys_are_unique(self) -> None:
        duplicates = self.candidates.duplicated(
            ["team_id", "lineup_key"]
        )

        self.assertFalse(duplicates.any())

    def test_every_candidate_has_five_unique_players(
        self,
    ) -> None:
        for lineup_key in self.candidates[
            "lineup_key"
        ]:
            player_ids = self.parse_lineup_key(
                lineup_key
            )

            self.assertEqual(
                len(player_ids),
                LINEUP_SIZE,
            )
            self.assertEqual(
                len(set(player_ids)),
                LINEUP_SIZE,
            )
            self.assertEqual(
                player_ids,
                sorted(player_ids),
            )

    def test_candidates_use_available_team_players(
        self,
    ) -> None:
        available_ids = {
            team: set(
                team_frame["player_id"].astype(int)
            )
            for team, team_frame
            in self.players.groupby(
                "team_abbreviation"
            )
        }

        for row in self.candidates.itertuples(
            index=False
        ):
            player_ids = self.parse_lineup_key(
                row.lineup_key
            )

            self.assertTrue(
                set(player_ids).issubset(
                    available_ids[
                        row.team_abbreviation
                    ]
                )
            )

            self.assertEqual(
                row.available_player_count,
                LINEUP_SIZE,
            )

    def test_core_constraint_flag_is_correct(
        self,
    ) -> None:
        expected = (
            self.candidates[
                "primary_ball_handler_count"
            ].ge(MIN_PRIMARY_BALL_HANDLERS)
            & self.candidates[
                "capable_shooter_count"
            ].ge(MIN_CAPABLE_SHOOTERS)
        )

        pd.testing.assert_series_equal(
            self.candidates[
                "meets_core_constraints"
            ],
            expected,
            check_names=False,
        )

    def test_expected_qualifying_counts(self) -> None:
        qualifying_counts = (
            self.candidates[
                self.candidates[
                    "meets_core_constraints"
                ]
            ]
            .groupby("team_abbreviation")
            .size()
            .to_dict()
        )

        self.assertEqual(len(qualifying_counts), 30)
        self.assertTrue(all(value > 0 for value in qualifying_counts.values()))
        self.assertLessEqual(sum(qualifying_counts.values()), len(self.candidates))

    def test_candidate_component_averages(
        self,
    ) -> None:
        indexed_players = self.players.set_index(
            ["team_id", "player_id"]
        )

        sample = (
            self.candidates.groupby(
                "team_abbreviation",
                group_keys=False,
            )
            .head(10)
        )

        for row in sample.itertuples(index=False):
            player_ids = self.parse_lineup_key(
                row.lineup_key
            )

            lineup_players = indexed_players.loc[
                [
                    (row.team_id, player_id)
                    for player_id in player_ids
                ]
            ]

            self.assertAlmostEqual(
                row.projected_offense_score,
                lineup_players[
                    "projected_offense_score"
                ].mean(),
                places=3,
            )

            self.assertAlmostEqual(
                row.projected_defense_score,
                lineup_players[
                    "projected_defense_score"
                ].mean(),
                places=3,
            )

            self.assertAlmostEqual(
                row.spacing_score,
                lineup_players[
                    "spacing_score"
                ].mean(),
                places=3,
            )

            self.assertAlmostEqual(
                row.turnover_risk_score,
                lineup_players[
                    "turnover_risk_score"
                ].mean(),
                places=3,
            )

            self.assertAlmostEqual(
                row.lineup_ridge_apm,
                lineup_players[
                    "ridge_apm"
                ].sum(),
                places=3,
            )

    def test_historical_coverage_is_preserved(
        self,
    ) -> None:
        observed_counts = (
            self.candidates[
                self.candidates[
                    "historically_observed"
                ]
            ]
            .groupby("team_abbreviation")
            .size()
            .to_dict()
        )

        from src.config import PROCESSED_DATA_DIR
        history = pd.read_csv(PROCESSED_DATA_DIR / "lineup_analysis.csv")
        historical_keys = set(zip(history["team_id"], history["lineup_key"]))
        candidate_keys = set(zip(self.candidates["team_id"], self.candidates["lineup_key"]))
        flagged = self.candidates[self.candidates["historically_observed"]]
        actual_keys = set(zip(flagged["team_id"], flagged["lineup_key"]))
        self.assertEqual(actual_keys, historical_keys & candidate_keys)

        observed = self.candidates[
            self.candidates[
                "historically_observed"
            ]
        ]

        self.assertTrue(
            observed["historical_games_played"]
            .gt(0)
            .all()
        )

    def test_unobserved_lineups_are_labeled(
        self,
    ) -> None:
        unobserved = self.candidates[
            ~self.candidates[
                "historically_observed"
            ]
        ]

        self.assertTrue(
            unobserved[
                "historical_possessions"
            ].eq(0)
            .all()
        )

        self.assertTrue(
            unobserved[
                "historical_sample_size_category"
            ].eq("Unobserved")
            .all()
        )

        self.assertTrue(
            unobserved[
                "historical_confidence"
            ].eq("Unobserved")
            .all()
        )

    def test_player_impact_projection_formula(
        self,
    ) -> None:
        expected = (
            self.candidates["team_net_rating"]
            + self.candidates["lineup_ridge_apm"]
        )

        pd.testing.assert_series_equal(
            self.candidates[
                "player_impact_projected_net_rating"
            ],
            expected.round(4),
            check_names=False,
        )

    def test_build_is_reproducible(self) -> None:
        second_build = build_lineup_candidates()

        pd.testing.assert_frame_equal(
            self.candidates,
            second_build,
            check_exact=True,
        )


if __name__ == "__main__":
    unittest.main()