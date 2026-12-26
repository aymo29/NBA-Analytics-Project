import unittest

import pandas as pd

from src.modeling.build_optimization_features import (
    MIN_RAW_THREE_POINT_PERCENTAGE,
    MIN_SHRUNK_THREE_POINT_PERCENTAGE,
    MIN_THREE_POINT_ATTEMPTS,
    MIN_THREE_POINT_ATTEMPTS_PER_36,
    PRIMARY_BALL_HANDLER_IDS,
    TARGET_TEAMS,
    build_features,
)


class OptimizationFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.features = build_features()
        cls.eligible = cls.features[
            cls.features["is_eligible_for_optimization"]
        ].copy()

    def test_expected_teams_are_present(self) -> None:
        teams = set(
            self.features["team_abbreviation"].dropna()
        )
        self.assertEqual(teams, set(TARGET_TEAMS))

    def test_team_player_rows_are_unique(self) -> None:
        duplicates = self.features.duplicated(
            ["team_id", "player_id"]
        )
        self.assertFalse(duplicates.any())

    def test_each_team_has_enough_available_players(self) -> None:
        available_counts = (
            self.features[
                self.features["is_available"]
            ]
            .groupby("team_abbreviation")
            .size()
        )

        for team in TARGET_TEAMS:
            self.assertGreaterEqual(
                int(available_counts.get(team, 0)),
                5,
            )

    def test_available_players_are_eligible(self) -> None:
        available = self.features[
            self.features["is_available"]
        ]

        self.assertTrue(
            available[
                "is_eligible_for_optimization"
            ].all()
        )

    def test_eligible_players_have_known_positions(
        self,
    ) -> None:
        self.assertFalse(
            self.eligible["position_group"]
            .eq("UNKNOWN")
            .any()
        )

    def test_each_team_has_required_roles(self) -> None:
        for team, team_frame in self.eligible.groupby(
            "team_abbreviation"
        ):
            handler_count = int(
                team_frame[
                    "is_primary_ball_handler"
                ].sum()
            )

            shooter_count = int(
                team_frame[
                    "is_capable_shooter"
                ].sum()
            )

            self.assertGreaterEqual(
                handler_count,
                1,
                msg=f"{team} has no primary ball handler.",
            )

            self.assertGreaterEqual(
                shooter_count,
                2,
                msg=f"{team} has fewer than two shooters.",
            )

    def test_reviewed_ball_handler_ids_are_used(
        self,
    ) -> None:
        actual_ids = set(
            self.features.loc[
                self.features[
                    "is_primary_ball_handler"
                ],
                "player_id",
            ].astype(int)
        )

        eligible_ids = set(
            self.eligible["player_id"].astype(int)
        )

        expected_ids = (
            PRIMARY_BALL_HANDLER_IDS
            & eligible_ids
        )

        self.assertTrue(expected_ids.issubset(actual_ids))
        data_driven_ids = set(self.features.loc[self.features["data_driven_ball_handler_candidate"], "player_id"].astype(int))
        self.assertEqual(actual_ids, expected_ids | data_driven_ids)

    def test_capable_shooters_meet_thresholds(
        self,
    ) -> None:
        shooters = self.features[
            self.features["is_capable_shooter"]
        ]

        self.assertTrue(
            shooters["three_pointers_attempted"]
            .ge(MIN_THREE_POINT_ATTEMPTS)
            .all()
        )

        self.assertTrue(
            shooters["three_point_attempts_per_36"]
            .ge(MIN_THREE_POINT_ATTEMPTS_PER_36)
            .all()
        )

        self.assertTrue(
            shooters["three_point_percentage"]
            .ge(MIN_RAW_THREE_POINT_PERCENTAGE)
            .all()
        )

        self.assertTrue(
            shooters["shrunk_three_point_percentage"]
            .ge(MIN_SHRUNK_THREE_POINT_PERCENTAGE)
            .all()
        )

    def test_score_ranges_are_valid(self) -> None:
        score_columns = [
            "ball_handler_score",
            "spacing_score",
            "turnover_risk_score",
            "projected_offense_score",
            "projected_defense_score",
        ]

        for column in score_columns:
            values = self.eligible[column]

            self.assertFalse(
                values.isna().any(),
                msg=f"{column} contains missing values.",
            )

            self.assertTrue(
                values.between(0.0, 100.0).all(),
                msg=f"{column} is outside 0–100.",
            )

    def test_important_position_overrides(self) -> None:
        expected_positions = {
            1641708: "G-F",  # Amen Thompson
            1630256: "F",    # Jae'Sean Tate
            1631114: "G-F",  # Jalen Williams
            1631096: "F-C",  # Chet Holmgren
            1642382: "C",    # Branden Carlson
        }

        actual_positions = (
            self.features.set_index("player_id")[
                "position_group"
            ].to_dict()
        )

        for player_id, expected in (
            expected_positions.items()
        ):
            self.assertEqual(
                actual_positions.get(player_id),
                expected,
            )

    def test_build_is_reproducible(self) -> None:
        second_build = build_features()

        pd.testing.assert_frame_equal(
            self.features,
            second_build,
            check_exact=True,
        )


if __name__ == "__main__":
    unittest.main()