"""Validate full-season coverage and reconstructed player minutes."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def validate_season(root=ROOT, minute_tolerance_seconds=6.0):
    raw = Path(root) / "data/raw"
    games = pd.read_csv(raw / "games.csv", dtype={"game_id": str})
    teams = pd.read_csv(raw / "game_teams.csv", dtype={"game_id": str})
    box = pd.read_csv(raw / "player_game_boxscores.csv", dtype={"game_id": str})
    shots = pd.read_csv(raw / "shots.csv", dtype={"game_id": str})
    stints = pd.read_csv(raw / "lineup_stints.csv", dtype={"game_id": str})
    members = pd.read_csv(raw / "lineup_stint_players.csv")
    counts = teams.groupby("team_id").size()
    if len(games) != 1230 or games["game_id"].nunique() != 1230 or len(counts) != 30 or not counts.eq(82).all():
        raise ValueError("Season coverage must contain 1,230 unique games and 82 games for each of 30 teams")
    keys = ["game_id", "team_id"]
    official = teams.set_index(keys)[["team_points", "opponent_points"]]
    reconstructed = stints.groupby(keys)[["points_for", "points_against"]].sum()
    check = official.join(reconstructed, how="outer")
    if check.isna().any().any() or not (check.team_points.eq(check.points_for) & check.opponent_points.eq(check.points_against)).all():
        raise ValueError("Reconstructed lineup scores disagree with the official season game log")
    appearances = members.merge(stints[["stint_id", "game_id", "team_id", "seconds_played"]],
                                on=["stint_id", "team_id"], validate="many_to_one")
    actual = appearances.groupby(["game_id", "team_id", "player_id"])["seconds_played"].sum().rename("reconstructed_seconds")
    expected = box.set_index(["game_id", "team_id", "player_id"])["minutes"].fillna(0).mul(60).rename("official_seconds")
    minutes = expected.to_frame().join(actual, how="outer").fillna(0)
    minutes["absolute_error_seconds"] = (minutes.official_seconds - minutes.reconstructed_seconds).abs()
    bad = minutes[minutes.absolute_error_seconds.gt(minute_tolerance_seconds)]
    report = {
        "status": "passed" if bad.empty else "failed", "season": "2024-25", "teams": 30,
        "games": len(games), "team_games": len(teams), "shots": len(shots),
        "lineup_stints": len(stints), "stint_player_records": len(members),
        "positive_minute_player_games": int(expected.gt(0).sum()),
        "minute_tolerance_seconds": minute_tolerance_seconds,
        "maximum_player_minute_error_seconds": float(minutes.absolute_error_seconds.max()),
        "mean_player_minute_error_seconds": float(minutes.loc[minutes.official_seconds.gt(0), "absolute_error_seconds"].mean()),
        "player_games_outside_minute_tolerance": len(bad),
        "score_mismatches": 0,
    }
    output = Path(root) / "data/processed/season_quality_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    if not bad.empty:
        failures = bad.reset_index().sort_values("absolute_error_seconds", ascending=False)
        failures.to_csv(output.with_name("season_minute_mismatches.csv"), index=False)
        raise ValueError("Player-minute reconstruction needs review:\n" + failures.head(20).to_string(index=False))
    output.with_name("season_minute_mismatches.csv").unlink(missing_ok=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    validate_season()
