from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import pandas as pd
from unittest.mock import patch

from src.ingestion.refresh_season import NBAFeed, MinuteCorrectionRequired, complete_missing_positions, corrected_box_minutes, iso_minutes, normalize_boxscore, normalize_playbyplay, normalize_stats_playbyplay
from src.refresh_project import input_fingerprint, publish_prepared


def game(home_points=2):
    return SimpleNamespace(game_id="0022400001", home_team_id=10, away_team_id=20,
                           home_points=home_points, away_points=0)


def action(number, kind, subtype="", team=0, player=0, clock="PT06M00.00S", home=2, period=1):
    return {"actionNumber": number, "orderNumber": number * 10000, "actionType": kind,
            "subType": subtype, "teamId": team, "personId": player, "period": period,
            "clock": clock, "scoreHome": str(home), "scoreAway": "0", "description": "Test action",
            "shotResult": "Made" if kind == "2pt" else "", "isFieldGoal": int(kind == "2pt")}


def live_game():
    return {"game": {"gameId": "0022400001", "actions": [
        action(1, "period", "start", clock="PT12M00.00S", home=0),
        action(2, "2pt", team=10, player=101),
        action(3, "substitution", "out", team=10, player=101),
        action(4, "substitution", "in", team=10, player=106),
        action(5, "period", "end", clock="PT00M00.00S"),
    ]}}


def boxscore():
    data = {"gameId": "0022400001", "gameStatus": 3}
    for side, team, points in [("homeTeam", 10, 2), ("awayTeam", 20, 0)]:
        data[side] = {"teamId": team, "score": points, "players": [
            {"personId": team * 10 + index, "starter": "1", "position": "G",
             "name": f"Test Player {team * 10 + index}",
             "statistics": {"points": points if index == 1 else 0, "minutes": "PT12M00.00S"}}
            for index in range(1, 6)]}
    return {"game": data}


class NBARefreshTests(unittest.TestCase):
    def test_substitution_uses_explicit_player_ids(self):
        rows, _ = normalize_playbyplay(live_game(), game())
        substitutions = [row for row in rows if row["event_type"] == 8]
        self.assertEqual(len(substitutions), 1)
        self.assertEqual((substitutions[0]["player1_id"], substitutions[0]["player2_id"]), (101, 106))
        self.assertEqual(len({row["action_id"] for row in rows}), len(rows))

    def test_missing_incoming_player_is_rejected(self):
        payload = live_game()
        payload["game"]["actions"].pop(3)
        with self.assertRaisesRegex(ValueError, "Unpaired substitutions"):
            normalize_playbyplay(payload, game())

    def test_wrong_final_score_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "final score disagrees"):
            normalize_playbyplay(live_game(), game(3))

    def test_retroactive_clock_regression_requires_corrected_source(self):
        payload = live_game()
        payload["game"]["actions"][2]["clock"] = "PT07M00.00S"
        payload["game"]["actions"][3]["clock"] = "PT07M00.00S"
        with self.assertRaisesRegex(ValueError, "clock/order correction"):
            normalize_playbyplay(payload, game())

    def test_iso_clock_preserves_fractional_seconds(self):
        self.assertAlmostEqual(iso_minutes("PT00M59.50S"), 59.5 / 60)
        with self.assertRaises(ValueError):
            iso_minutes("unknown")

    def test_corrected_precise_minutes_replace_a_stale_cameo(self):
        payload = boxscore()
        official = {(team, team * 10 + index): {"points": 2 if team == 10 and index == 1 else 0,
                                               "minutes_rounded": 12.0}
                    for team in [10, 20] for index in range(1, 6)}
        official[(10, 101)]["minutes_rounded"] = 8
        with self.assertRaises(MinuteCorrectionRequired):
            normalize_boxscore(payload, game(), official)
        corrected = {"boxScoreTraditional": {side: {"teamId": payload["game"][side]["teamId"],
                    "players": [{"personId": player["personId"], "statistics": {"minutes":
                                  "8:20" if player["personId"] == 101 else "12:00"}}
                                for player in payload["game"][side]["players"]]}
                    for side in ["homeTeam", "awayTeam"]}}
        rows, _ = normalize_boxscore(corrected_box_minutes(payload, corrected), game(), official)
        self.assertAlmostEqual(rows[0]["minutes"], 8 + 20 / 60)
        self.assertEqual(payload["game"]["homeTeam"]["players"][0]["statistics"]["minutes"], "PT12M00.00S")

    def test_overtime_elapsed_time(self):
        payload = {"game": {"gameId": "0022400001", "actions": [
            action(1, "period", "end", clock="PT00M00.00S", period=6)]}}
        rows, _ = normalize_playbyplay(payload, game())
        self.assertEqual(rows[0]["seconds_elapsed_game"], 58 * 60)

    def test_boxscore_requires_five_official_starters(self):
        payload = boxscore()
        payload["game"]["homeTeam"]["players"][0]["starter"] = "0"
        with self.assertRaisesRegex(ValueError, "4 starters"):
            normalize_boxscore(payload, game())

    def test_canonical_stat_correction_preserves_playing_time(self):
        payload = boxscore()
        official = {(team, team * 10 + index): {"points": 3 if team == 10 and index == 1 else 0}
                    for team in [10, 20] for index in range(1, 6)}
        rows, _ = normalize_boxscore(payload, game(3), official)
        self.assertEqual(sum(row["points"] for row in rows), 3)
        self.assertTrue(all(row["minutes"] == 12 for row in rows))

    def test_missing_canonical_participant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing from the official player game log"):
            normalize_boxscore(boxscore(), game(), {})

    def test_corrected_stats_feed_supplies_the_real_score(self):
        source = live_game()
        actions = [
            {**action(1, "period", "start", clock="PT12M00.00S", home=0), "actionId": 1},
            {**action(2, "Made Shot", team=10, player=101, home=3), "actionId": 2, "shotValue": 3},
            {**action(3, "period", "end", clock="PT00M00.00S", home=3), "actionId": 3},
        ]
        corrected = {"game": {"gameId": "0022400001", "actions": actions}}
        rows = normalize_stats_playbyplay(corrected, game(3), source, {})
        self.assertEqual(rows[-1]["score"], "0 - 3")
        self.assertEqual(rows[1]["shot_value"], 3)

    def test_corrected_substitution_overrides_stale_live_pair(self):
        source = live_game()
        corrected_action = {**action(3, "Substitution", team=10, player=101),
                            "actionId": 3, "description": "SUB: Newcomer FOR Outgoing"}
        corrected = {"game": {"gameId": "0022400001", "actions": [corrected_action]}}
        roster = {10: [{"personId": 106, "name": "Stale Player"},
                       {"personId": 107, "name": "Actual Newcomer III"}]}
        rows = normalize_stats_playbyplay(corrected, game(), source, roster)
        self.assertEqual(rows[0]["player2_id"], 107)

    def test_departed_player_position_comes_from_the_official_record(self):
        box = pd.DataFrame([{"team_id": 1, "player_id": 101, "position": None, "minutes": 10},
                            {"team_id": 1, "player_id": 102, "position": "F", "minutes": 20},
                            {"team_id": 1, "player_id": 103, "position": None, "minutes": 0}])
        positions = pd.DataFrame([{"team_id": 1, "player_id": 102, "position": "F"}])
        payload = {"resultSets": [{"headers": ["POSITION"], "rowSet": [["Guard"]]}]}
        with tempfile.TemporaryDirectory() as directory:
            feed = NBAFeed(directory, minimum_gap=0)
            with patch.object(feed, "get", return_value=payload) as request:
                result, roster = complete_missing_positions(feed, box, positions)
                self.assertEqual(request.call_count, 1)
        self.assertEqual(result.loc[0, "position"], "Guard")
        self.assertEqual(result.loc[1, "position"], "F")
        self.assertTrue(pd.isna(result.loc[2, "position"]))
        self.assertEqual(roster.player_id.nunique(), 2)

    def test_cache_resumes_without_redownloading(self):
        with tempfile.TemporaryDirectory() as directory:
            feed = NBAFeed(directory, minimum_gap=0)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"game":1}')) as request:
                self.assertEqual(feed.get("sample", "https://cdn.nba.com/sample"), {"game": 1})
                self.assertEqual(feed.get("sample", "https://cdn.nba.com/sample"), {"game": 1})
                self.assertEqual(request.call_count, 1)

    def test_fingerprint_detects_data_and_recipe_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            (root / "src").mkdir()
            (root / "src/model.py").write_text("recipe = 1\n")
            (raw / "games.csv").write_text("game_id\n1\n")
            first = input_fingerprint(raw, root)
            (raw / "ingestion_manifest.json").write_text('{"refreshed_at": "later"}')
            self.assertEqual(first, input_fingerprint(raw, root))
            (raw / "games.csv").write_text("game_id\n2\n")
            self.assertNotEqual(first, input_fingerprint(raw, root))
            changed_data = input_fingerprint(raw, root)
            (root / "src/model.py").write_text("recipe = 2\n")
            self.assertNotEqual(changed_data, input_fingerprint(raw, root))

    def test_incomplete_build_does_not_replace_published_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staging, target = root / "staging", root / "target"
            staging.mkdir()
            (target / "data/dashboard").mkdir(parents=True)
            published = target / "data/dashboard/nba_analytics.sqlite.gz"
            published.write_bytes(b"Existing verified release")
            with self.assertRaises(FileNotFoundError):
                publish_prepared(staging, target)
            self.assertEqual(published.read_bytes(), b"Existing verified release")


if __name__ == "__main__":
    unittest.main()
