from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import pandas as pd


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "modeling"
    / "build_lineup_analysis.py"
)
SPEC = importlib.util.spec_from_file_location(
    "build_lineup_analysis",
    SCRIPT_PATH,
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def sample_inputs():
    stints = pd.DataFrame(
        {
            "stint_id": [1, 2, 3],
            "game_id": ["0022400001", "0022400002", "0022400002"],
            "team_id": [10, 10, 10],
            "seconds_played": [300.0, 180.0, 120.0],
            "points_for": [12.0, 8.0, 4.0],
            "points_against": [10.0, 9.0, 6.0],
            "estimated_possessions": [10.0, 8.0, 5.0],
            "expected_points_for": [11.0, 8.5, 5.0],
            "start_action_id": [1, 1, 21],
            "end_action_id": [20, 20, 40],
        }
    )

    lineup_players = pd.DataFrame(
        [
            {"stint_id": stint_id, "team_id": 10, "player_id": player_id}
            for stint_id, player_ids in [
                (1, [5, 1, 3, 2, 4]),
                (2, [4, 3, 2, 1, 5]),
                (3, [1, 2, 3, 4, 6]),
            ]
            for player_id in player_ids
        ]
    )

    players = pd.DataFrame(
        {
            "player_id": [1, 2, 3, 4, 5, 6],
            "full_name": [
                "Player One",
                "Player Two",
                "Player Three",
                "Player Four",
                "Player Five",
                "Player Six",
            ],
        }
    )
    teams = pd.DataFrame(
        {
            "team_id": [10],
            "team_name": ["Test Team"],
            "abbreviation": ["TST"],
        }
    )

    return stints, lineup_players, players, teams


class LineupAnalysisTests(unittest.TestCase):
    def test_aggregate_lineups_uses_stable_identity_and_sums_stints(self):
        stints, lineup_players, players, teams = sample_inputs()

        result = MODULE.aggregate_lineups(
            stints,
            lineup_players,
            players,
            teams,
        )

        self.assertEqual(len(result), 2)

        repeated = result.loc[
            result["lineup_key"] == "1-2-3-4-5"
        ].iloc[0]
        self.assertEqual(repeated["games_played"], 2)
        self.assertEqual(repeated["stints_played"], 2)
        self.assertEqual(repeated["minutes"], 8.0)
        self.assertEqual(repeated["possessions"], 18.0)
        self.assertEqual(repeated["points_for"], 20.0)
        self.assertEqual(repeated["points_against"], 19.0)
        self.assertEqual(repeated["raw_plus_minus"], 1.0)
        self.assertEqual(repeated["offensive_rating"], 111.111)
        self.assertEqual(repeated["defensive_rating"], 105.556)
        self.assertEqual(repeated["net_rating"], 5.556)
        self.assertEqual(
            repeated["expected_offensive_rating"],
            108.333,
        )
        self.assertEqual(repeated["team"], "TST")

    def test_invalid_stint_with_fewer_than_five_players_fails(self):
        stints, lineup_players, players, _ = sample_inputs()
        lineup_players = lineup_players[
            ~(
                (lineup_players["stint_id"] == 1)
                & (lineup_players["player_id"] == 5)
            )
        ]

        with self.assertRaisesRegex(ValueError, "non-five-player stints"):
            MODULE.build_stint_lineup_identities(
                stints,
                lineup_players,
                players,
            )

    def test_zero_possessions_produces_missing_ratings(self):
        stints, lineup_players, players, teams = sample_inputs()
        stints.loc[
            stints["stint_id"] == 3,
            "estimated_possessions",
        ] = 0.0

        result = MODULE.aggregate_lineups(
            stints,
            lineup_players,
            players,
            teams,
        )

        zero_possession = result.loc[
            result["lineup_key"] == "1-2-3-4-6"
        ].iloc[0]
        self.assertTrue(pd.isna(zero_possession["offensive_rating"]))
        self.assertTrue(pd.isna(zero_possession["defensive_rating"]))
        self.assertTrue(pd.isna(zero_possession["net_rating"]))
        self.assertTrue(
            pd.isna(zero_possession["expected_offensive_rating"])
        )

    def test_team_baselines_and_comparisons_use_the_same_team(self):
        stints, lineup_players, players, teams = sample_inputs()
        lineups = MODULE.aggregate_lineups(
            stints,
            lineup_players,
            players,
            teams,
        )
        baselines = MODULE.calculate_team_baselines(stints, teams)
        result = MODULE.add_team_comparisons(lineups, baselines)

        baseline = baselines.iloc[0]
        self.assertEqual(baseline["team_total_possessions"], 23.0)
        self.assertEqual(baseline["team_points_per_possession"], 1.043)
        self.assertEqual(baseline["team_offensive_rating"], 104.348)
        self.assertEqual(baseline["team_defensive_rating"], 108.696)
        self.assertEqual(baseline["team_net_rating"], -4.348)

        repeated = result.loc[
            result["lineup_key"] == "1-2-3-4-5"
        ].iloc[0]
        self.assertEqual(repeated["net_rating_vs_team"], 9.904)

    def test_sample_size_category_boundaries(self):
        lineups = pd.DataFrame(
            {
                "possessions": [
                    0.0,
                    24.999,
                    25.0,
                    99.999,
                    100.0,
                    249.999,
                    250.0,
                ]
            }
        )

        result = MODULE.add_sample_size_categories(lineups)

        self.assertEqual(
            result["sample_size_category"].tolist(),
            [
                "Insufficient",
                "Insufficient",
                "Small sample",
                "Small sample",
                "Moderate sample",
                "Moderate sample",
                "Established",
            ],
        )
        self.assertEqual(
            result["qualifies_for_default_ranking"].tolist(),
            [False, False, False, False, True, True, True],
        )

    def test_empirical_bayes_shrinkage_uses_possession_weight(self):
        lineups = pd.DataFrame(
            {
                "possessions": [0.0, 100.0, 300.0],
                "offensive_rating": [float("nan"), 130.0, 130.0],
                "defensive_rating": [float("nan"), 90.0, 90.0],
                "net_rating": [float("nan"), 40.0, 40.0],
                "team_offensive_rating": [110.0, 110.0, 110.0],
                "team_defensive_rating": [100.0, 100.0, 100.0],
                "team_net_rating": [10.0, 10.0, 10.0],
            }
        )

        result = MODULE.apply_empirical_bayes_shrinkage(
            lineups,
            shrinkage_k=100.0,
        )

        self.assertEqual(result["shrinkage_weight"].tolist(), [0.0, 0.5, 0.75])
        self.assertEqual(
            result["shrunk_net_rating"].tolist(),
            [10.0, 25.0, 32.5],
        )
        self.assertEqual(
            result["shrunk_offensive_rating"].tolist(),
            [110.0, 120.0, 125.0],
        )
        self.assertEqual(
            result["shrunk_defensive_rating"].tolist(),
            [100.0, 95.0, 92.5],
        )

    def test_empirical_bayes_shrinkage_rejects_invalid_k(self):
        lineups = pd.DataFrame()

        with self.assertRaisesRegex(
            ValueError,
            "shrinkage_k must be greater than zero",
        ):
            MODULE.apply_empirical_bayes_shrinkage(
                lineups,
                shrinkage_k=0,
            )

    def test_game_bootstrap_is_reproducible_and_marks_single_game_lineups(self):
        stints, lineup_players, players, teams = sample_inputs()
        lineups = MODULE.aggregate_lineups(
            stints,
            lineup_players,
            players,
            teams,
        )
        baselines = MODULE.calculate_team_baselines(stints, teams)
        lineups = MODULE.add_team_comparisons(lineups, baselines)
        lineups = MODULE.apply_empirical_bayes_shrinkage(lineups)

        first = MODULE.add_bootstrap_confidence_intervals(
            lineups,
            stints,
            lineup_players,
            players,
            n_bootstrap=200,
            random_seed=123,
        )
        second = MODULE.add_bootstrap_confidence_intervals(
            lineups,
            stints,
            lineup_players,
            players,
            n_bootstrap=200,
            random_seed=123,
        )

        interval_columns = [
            "raw_net_rating_ci_lower",
            "raw_net_rating_ci_upper",
            "shrunk_net_rating_ci_lower",
            "shrunk_net_rating_ci_upper",
        ]
        pd.testing.assert_frame_equal(
            first[interval_columns],
            second[interval_columns],
        )

        repeated = first.loc[
            first["lineup_key"] == "1-2-3-4-5"
        ].iloc[0]
        single_game = first.loc[
            first["lineup_key"] == "1-2-3-4-6"
        ].iloc[0]

        self.assertTrue(repeated["bootstrap_ci_eligible"])
        self.assertFalse(single_game["bootstrap_ci_eligible"])
        self.assertFalse(pd.isna(repeated["shrunk_net_rating_ci_lower"]))
        self.assertTrue(pd.isna(single_game["shrunk_net_rating_ci_lower"]))
        self.assertGreater(repeated["bootstrap_valid_samples"], 0)

    def test_game_bootstrap_requires_at_least_100_samples(self):
        with self.assertRaisesRegex(
            ValueError,
            "n_bootstrap must be at least 100",
        ):
            MODULE.add_bootstrap_confidence_intervals(
                pd.DataFrame(),
                pd.DataFrame(),
                pd.DataFrame(),
                pd.DataFrame(),
                n_bootstrap=99,
            )

    def test_expected_shots_are_assigned_by_action_boundaries(self):
        stints, _, _, _ = sample_inputs()
        shots = pd.DataFrame(
            {
                "game_id": ["0022400001", "0022400002", "0022400002"],
                "event_number": [10, 11, 30],
                "team_id": [10, 10, 10],
            }
        )
        expected_shots = pd.DataFrame(
            {
                "game_id": ["0022400001", "0022400002", "0022400002"],
                "event_number": [10, 11, 30],
                "expected_points": [1.0, 1.2, 0.8],
            }
        )
        play_by_play = pd.DataFrame(
            {
                "game_id": ["0022400001", "0022400002", "0022400002"],
                "event_number": [10, 11, 30],
                "action_id": [10, 10, 30],
                "event_type": [1, 2, 1],
            }
        )

        result, diagnostics = MODULE.populate_stint_expected_points(
            stints,
            shots,
            expected_shots,
            play_by_play,
        )
        indexed = result.set_index("stint_id")

        self.assertEqual(indexed.loc[1, "expected_points_for"], 1.0)
        self.assertEqual(indexed.loc[2, "expected_points_for"], 1.2)
        self.assertEqual(indexed.loc[3, "expected_points_for"], 0.8)
        self.assertEqual(indexed.loc[2, "shot_quality_per_attempt"], 1.2)
        self.assertEqual(diagnostics["matched_shots"], 3)
        self.assertEqual(diagnostics["unmatched_shots"], 0)

        no_third_shot, _ = MODULE.populate_stint_expected_points(
            stints,
            shots.iloc[:2].copy(),
            expected_shots.iloc[:2].copy(),
            play_by_play.iloc[:2].copy(),
        )
        no_third_shot = no_third_shot.set_index("stint_id")
        self.assertEqual(no_third_shot.loc[3, "expected_points_for"], 0.0)
        self.assertTrue(
            pd.isna(no_third_shot.loc[3, "shot_quality_per_attempt"])
        )

    def test_player_impacts_are_summed_and_blended_with_history(self):
        stints, lineup_players, players, teams = sample_inputs()
        lineups = MODULE.aggregate_lineups(
            stints,
            lineup_players,
            players,
            teams,
        )
        baselines = MODULE.calculate_team_baselines(stints, teams)
        lineups = MODULE.add_team_comparisons(lineups, baselines)
        lineups = MODULE.apply_empirical_bayes_shrinkage(lineups)
        player_impacts = pd.DataFrame(
            {
                "team_id": [10, 10, 10, 10, 10, 10],
                "player_id": [1, 2, 3, 4, 5, 6],
                "ridge_apm": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "meets_threshold": [True, True, True, True, True, False],
                "ridge_alpha": [1000.0] * 6,
            }
        )

        result = MODULE.add_player_impact_projection(
            lineups,
            stints,
            lineup_players,
            players,
            player_impacts,
        )

        repeated = result.loc[
            result["lineup_key"] == "1-2-3-4-5"
        ].iloc[0]
        player_six_lineup = result.loc[
            result["lineup_key"] == "1-2-3-4-6"
        ].iloc[0]

        self.assertEqual(repeated["lineup_player_impact"], 15.0)
        self.assertEqual(
            repeated["player_impact_projected_net_rating"],
            round(repeated["team_net_rating"] + 15.0, 3),
        )
        expected_weight = repeated["possessions"] / (
            repeated["possessions"] + 100.0
        )
        expected_projection = (
            expected_weight * repeated["shrunk_net_rating"]
            + (1.0 - expected_weight)
            * repeated["player_impact_projected_net_rating"]
        )
        self.assertAlmostEqual(
            repeated["projected_lineup_rating"],
            expected_projection,
            places=3,
        )
        self.assertTrue(repeated["all_player_impacts_qualified"])
        self.assertFalse(
            player_six_lineup["all_player_impacts_qualified"]
        )

    def test_player_impact_projection_rejects_missing_player(self):
        stints, lineup_players, players, teams = sample_inputs()
        lineups = MODULE.aggregate_lineups(
            stints,
            lineup_players,
            players,
            teams,
        )
        baselines = MODULE.calculate_team_baselines(stints, teams)
        lineups = MODULE.add_team_comparisons(lineups, baselines)
        lineups = MODULE.apply_empirical_bayes_shrinkage(lineups)
        incomplete_impacts = pd.DataFrame(
            {
                "team_id": [10, 10, 10, 10, 10],
                "player_id": [1, 2, 3, 4, 5],
                "ridge_apm": [1.0, 2.0, 3.0, 4.0, 5.0],
                "meets_threshold": [True] * 5,
                "ridge_alpha": [1000.0] * 5,
            }
        )

        with self.assertRaisesRegex(ValueError, "Ridge APM is missing"):
            MODULE.add_player_impact_projection(
                lineups,
                stints,
                lineup_players,
                players,
                incomplete_impacts,
            )

    def test_production_rating_uses_shrunk_method_and_team_ranks(self):
        lineups = pd.DataFrame(
            {
                "team_id": [10, 10, 10, 20, 20],
                "qualifies_for_default_ranking": [
                    True,
                    True,
                    False,
                    True,
                    True,
                ],
                "shrunk_net_rating": [5.0, 10.0, 50.0, 2.0, -1.0],
                "shrunk_net_rating_vs_team": [1.0, 6.0, 46.0, 3.0, 0.0],
            }
        )

        result = MODULE.add_production_rating(lineups)

        self.assertTrue(
            (result["production_rating_method"]
             == "team_shrunk_net_rating").all()
        )
        self.assertEqual(result["production_rating"].tolist(), [5, 10, 50, 2, -1])
        self.assertEqual(
            result["production_rank_team"].tolist(),
            [2, 1, pd.NA, 1, 2],
        )
        self.assertFalse(result.loc[2, "production_ranking_eligible"])


if __name__ == "__main__":
    unittest.main()
