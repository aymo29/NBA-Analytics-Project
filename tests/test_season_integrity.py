"""Domain checks against the committed all-team season, not synthetic counts."""
import json
from pathlib import Path
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class SeasonIntegrityTests(unittest.TestCase):
    def test_every_game_has_opposite_perspectives_and_82_per_team(self):
        games = pd.read_csv(ROOT / "data/raw/games.csv", dtype={"game_id": str})
        perspectives = pd.read_csv(ROOT / "data/raw/game_teams.csv", dtype={"game_id": str})
        counts = perspectives.groupby("team_id").size()
        self.assertEqual(len(games), 1230)
        self.assertEqual(len(counts), 30)
        self.assertTrue(counts.eq(82).all())
        reverse = perspectives.merge(perspectives, left_on=["game_id", "team_id"],
                                     right_on=["game_id", "opponent_team_id"], validate="one_to_one")
        self.assertTrue(reverse.team_points_x.eq(reverse.opponent_points_y).all())
        self.assertTrue(reverse.opponent_points_x.eq(reverse.team_points_y).all())
        self.assertTrue(reverse.home_away_x.ne(reverse.home_away_y).all())
        self.assertTrue(perspectives.groupby("game_id").size().eq(2).all())

    def test_player_minutes_and_five_player_membership(self):
        box = pd.read_csv(ROOT / "data/raw/player_game_boxscores.csv", dtype={"game_id": str})
        stints = pd.read_csv(ROOT / "data/raw/lineup_stints.csv", dtype={"game_id": str})
        members = pd.read_csv(ROOT / "data/raw/lineup_stint_players.csv")
        self.assertTrue(members.groupby("stint_id").player_id.nunique().eq(5).all())
        appearances = members.merge(stints[["stint_id", "team_id", "game_id", "seconds_played"]],
                                    on=["stint_id", "team_id"], validate="many_to_one")
        reconstructed = appearances.groupby(["game_id", "team_id", "player_id"]).seconds_played.sum()
        official = box.set_index(["game_id", "team_id", "player_id"]).minutes.mul(60)
        reconstructed, official = reconstructed.align(official, fill_value=0)
        error = (reconstructed - official).abs()
        self.assertLessEqual(error.max(), 6.0, error.nlargest(10).to_string())

    def test_release_quality_has_no_unresolved_score_or_minute_errors(self):
        quality = json.loads((ROOT / "data/processed/season_quality_report.json").read_text())
        self.assertEqual(quality["status"], "passed")
        self.assertEqual(quality["score_mismatches"], 0)
        self.assertEqual(quality["player_games_outside_minute_tolerance"], 0)
        actual_shots = pd.read_csv(ROOT / "data/raw/shots.csv", usecols=["event_number"])
        self.assertEqual(quality["shots"], len(actual_shots))


if __name__ == "__main__":
    unittest.main()
