"""Build the Phase 4 raw five-player lineup analysis dataset.

This first Phase 4 production step aggregates matching five-player units across
games and prints possession-distribution diagnostics. Shrinkage, confidence
intervals, player-impact projections, and chronological validation are added in
later Phase 4 steps.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

DEFAULT_LINEUP_STINTS_PATH = RAW_DATA_DIR / "lineup_stints.csv"
DEFAULT_LINEUP_PLAYERS_PATH = RAW_DATA_DIR / "lineup_stint_players.csv"
DEFAULT_PLAYERS_PATH = RAW_DATA_DIR / "players.csv"
DEFAULT_TEAMS_PATH = RAW_DATA_DIR / "teams.csv"
DEFAULT_SHOTS_PATH = RAW_DATA_DIR / "shots.csv"
DEFAULT_EXPECTED_SHOTS_PATH = RAW_DATA_DIR / "shot_expected_values.csv"
DEFAULT_PLAY_BY_PLAY_PATH = RAW_DATA_DIR / "play_by_play.csv"
DEFAULT_PLAYER_IMPACT_PATH = (
    PROCESSED_DATA_DIR / "ridge_adjusted_plus_minus.csv"
)
DEFAULT_OUTPUT_PATH = PROCESSED_DATA_DIR / "lineup_analysis.csv"

STINT_REQUIRED_COLUMNS = {
    "stint_id",
    "game_id",
    "team_id",
    "seconds_played",
    "points_for",
    "points_against",
    "estimated_possessions",
}
LINEUP_PLAYER_REQUIRED_COLUMNS = {
    "stint_id",
    "team_id",
    "player_id",
}
PLAYER_REQUIRED_COLUMNS = {"player_id", "full_name"}

INSUFFICIENT_POSSESSIONS = 25
MODERATE_POSSESSIONS = 100
ESTABLISHED_POSSESSIONS = 250
DEFAULT_RANKING_MIN_POSSESSIONS = MODERATE_POSSESSIONS
DEFAULT_SHRINKAGE_K = 100.0
DEFAULT_BOOTSTRAP_SAMPLES = 1_000
DEFAULT_BOOTSTRAP_SEED = 42
MIN_BOOTSTRAP_GAMES = 2
PRODUCTION_RATING_METHOD = "team_shrunk_net_rating"


def require_columns(
    frame: pd.DataFrame,
    required: Iterable[str],
    source_name: str,
) -> None:
    """Raise a readable error when an input does not match the expected schema."""
    missing = sorted(set(required) - set(frame.columns))

    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: "
            f"{', '.join(missing)}"
        )


def load_inputs(
    lineup_stints_path: Path = DEFAULT_LINEUP_STINTS_PATH,
    lineup_players_path: Path = DEFAULT_LINEUP_PLAYERS_PATH,
    players_path: Path = DEFAULT_PLAYERS_PATH,
    teams_path: Path | None = DEFAULT_TEAMS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Load and validate the Phase 4 raw inputs."""
    lineup_stints = pd.read_csv(
        lineup_stints_path,
        dtype={"game_id": str},
    )
    lineup_players = pd.read_csv(lineup_players_path)
    players = pd.read_csv(players_path)

    teams = None
    if teams_path is not None and teams_path.exists():
        teams = pd.read_csv(teams_path)

    if lineup_stints.empty:
        raise ValueError(f"{lineup_stints_path.name} is empty.")
    if lineup_players.empty:
        raise ValueError(f"{lineup_players_path.name} is empty.")
    if players.empty:
        raise ValueError(f"{players_path.name} is empty.")

    require_columns(
        lineup_stints,
        STINT_REQUIRED_COLUMNS,
        lineup_stints_path.name,
    )
    require_columns(
        lineup_players,
        LINEUP_PLAYER_REQUIRED_COLUMNS,
        lineup_players_path.name,
    )
    require_columns(players, PLAYER_REQUIRED_COLUMNS, players_path.name)

    if teams is not None:
        require_columns(
            teams,
            {"team_id", "team_name", "abbreviation"},
            teams_path.name,
        )

    lineup_stints = lineup_stints.copy()
    lineup_players = lineup_players.copy()
    players = players.copy()

    lineup_stints["game_id"] = (
        lineup_stints["game_id"].astype(str).str.zfill(10)
    )

    integer_columns = ["stint_id", "team_id"]
    for column in integer_columns:
        lineup_stints[column] = pd.to_numeric(
            lineup_stints[column], errors="raise"
        ).astype("int64")
        lineup_players[column] = pd.to_numeric(
            lineup_players[column], errors="raise"
        ).astype("int64")

    lineup_players["player_id"] = pd.to_numeric(
        lineup_players["player_id"], errors="raise"
    ).astype("int64")
    players["player_id"] = pd.to_numeric(
        players["player_id"], errors="raise"
    ).astype("int64")

    metric_columns = [
        "seconds_played",
        "points_for",
        "points_against",
        "estimated_possessions",
    ]
    if "expected_points_for" in lineup_stints.columns:
        metric_columns.append("expected_points_for")

    for column in metric_columns:
        lineup_stints[column] = pd.to_numeric(
            lineup_stints[column], errors="coerce"
        )

    if lineup_stints[
        [
            "seconds_played",
            "points_for",
            "points_against",
            "estimated_possessions",
        ]
    ].isna().any().any():
        raise ValueError(
            "lineup_stints.csv contains missing or nonnumeric values in "
            "the required performance columns."
        )

    if teams is not None:
        teams = teams.copy()
        teams["team_id"] = pd.to_numeric(
            teams["team_id"], errors="raise"
        ).astype("int64")

    return lineup_stints, lineup_players, players, teams


def load_expected_shot_inputs(
    shots_path: Path = DEFAULT_SHOTS_PATH,
    expected_shots_path: Path = DEFAULT_EXPECTED_SHOTS_PATH,
    play_by_play_path: Path = DEFAULT_PLAY_BY_PLAY_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the shot data needed to calculate stint expected points."""
    shots = pd.read_csv(shots_path, dtype={"game_id": str})
    expected_shots = pd.read_csv(
        expected_shots_path,
        dtype={"game_id": str},
    )
    play_by_play = pd.read_csv(
        play_by_play_path,
        dtype={"game_id": str},
        low_memory=False,
    )

    require_columns(
        shots,
        {"game_id", "event_number", "team_id"},
        shots_path.name,
    )
    require_columns(
        expected_shots,
        {"game_id", "event_number", "expected_points"},
        expected_shots_path.name,
    )
    require_columns(
        play_by_play,
        {"game_id", "event_number", "action_id", "event_type"},
        play_by_play_path.name,
    )

    for frame in (shots, expected_shots, play_by_play):
        frame["game_id"] = frame["game_id"].astype(str).str.zfill(10)
        frame["event_number"] = pd.to_numeric(
            frame["event_number"], errors="raise"
        ).astype("int64")

    shots["team_id"] = pd.to_numeric(
        shots["team_id"], errors="raise"
    ).astype("int64")
    expected_shots["expected_points"] = pd.to_numeric(
        expected_shots["expected_points"], errors="coerce"
    )
    play_by_play["action_id"] = pd.to_numeric(
        play_by_play["action_id"], errors="coerce"
    )
    play_by_play["event_type"] = pd.to_numeric(
        play_by_play["event_type"], errors="coerce"
    )

    return shots, expected_shots, play_by_play


def load_player_impacts(
    player_impact_path: Path = DEFAULT_PLAYER_IMPACT_PATH,
) -> pd.DataFrame:
    """Load and validate the Phase 3 Ridge APM coefficient table."""
    player_impacts = pd.read_csv(player_impact_path)
    required_columns = {
        "team_id",
        "player_id",
        "full_name",
        "ridge_apm",
        "meets_threshold",
        "ridge_alpha",
    }
    require_columns(
        player_impacts,
        required_columns,
        player_impact_path.name,
    )

    player_impacts = player_impacts.copy()
    for column in ["team_id", "player_id"]:
        player_impacts[column] = pd.to_numeric(
            player_impacts[column], errors="raise"
        ).astype("int64")

    for column in ["ridge_apm", "ridge_alpha"]:
        player_impacts[column] = pd.to_numeric(
            player_impacts[column], errors="coerce"
        )

    if player_impacts[["ridge_apm", "ridge_alpha"]].isna().any().any():
        raise ValueError(
            "ridge_adjusted_plus_minus.csv contains missing or nonnumeric "
            "Ridge values."
        )

    if player_impacts["meets_threshold"].dtype != bool:
        normalized_threshold = (
            player_impacts["meets_threshold"]
            .astype(str)
            .str.strip()
            .str.lower()
        )
        invalid_threshold = ~normalized_threshold.isin(["true", "false"])
        if invalid_threshold.any():
            raise ValueError(
                "meets_threshold must contain only True or False values."
            )
        player_impacts["meets_threshold"] = normalized_threshold.eq("true")

    duplicate_players = player_impacts.duplicated(
        subset=["team_id", "player_id"],
        keep=False,
    )
    if duplicate_players.any():
        raise ValueError(
            "ridge_adjusted_plus_minus.csv contains duplicate team/player "
            "rows."
        )

    return player_impacts


def populate_stint_expected_points(
    lineup_stints: pd.DataFrame,
    shots: pd.DataFrame,
    expected_shots: pd.DataFrame,
    play_by_play: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Assign expected shot values to stints using action-ID boundaries."""
    require_columns(
        lineup_stints,
        {
            "stint_id",
            "game_id",
            "team_id",
            "start_action_id",
            "end_action_id",
        },
        "lineup_stints.csv",
    )

    stints = lineup_stints.copy()
    stints["start_action_id"] = pd.to_numeric(
        stints["start_action_id"], errors="raise"
    ).astype("int64")
    stints["end_action_id"] = pd.to_numeric(
        stints["end_action_id"], errors="raise"
    ).astype("int64")

    duplicate_shots = shots.duplicated(
        subset=["game_id", "event_number"],
        keep=False,
    )
    if duplicate_shots.any():
        raise ValueError(
            "shots.csv contains duplicate game/event shot identities."
        )

    duplicate_expected = expected_shots.duplicated(
        subset=["game_id", "event_number"],
        keep=False,
    )
    if duplicate_expected.any():
        raise ValueError(
            "shot_expected_values.csv contains duplicate game/event rows."
        )

    shot_values = shots[["game_id", "event_number", "team_id"]].merge(
        expected_shots[
            ["game_id", "event_number", "expected_points"]
        ],
        on=["game_id", "event_number"],
        how="left",
        validate="one_to_one",
    )
    missing_expected_points = shot_values["expected_points"].isna()
    if missing_expected_points.any():
        missing_count = int(missing_expected_points.sum())
        raise ValueError(
            f"Expected points are missing for {missing_count:,} shot(s)."
        )

    shot_actions = (
        play_by_play[
            play_by_play["event_type"].isin([1, 2])
            & play_by_play["action_id"].notna()
        ]
        .groupby(["game_id", "event_number"], as_index=False)[
            "action_id"
        ]
        .min()
    )
    shot_values = shot_values.merge(
        shot_actions,
        on=["game_id", "event_number"],
        how="left",
        validate="one_to_one",
    )
    missing_action_ids = shot_values["action_id"].isna()
    if missing_action_ids.any():
        missing_count = int(missing_action_ids.sum())
        raise ValueError(
            f"Action IDs are missing for {missing_count:,} shot(s)."
        )
    shot_values["action_id"] = shot_values["action_id"].astype("int64")

    assigned_stint_ids = pd.Series(
        pd.NA,
        index=shot_values.index,
        dtype="Int64",
    )

    for (game_id, team_id), team_shots in shot_values.groupby(
        ["game_id", "team_id"],
        sort=False,
    ):
        team_stints = stints[
            (stints["game_id"] == game_id)
            & (stints["team_id"] == team_id)
        ].sort_values(["start_action_id", "end_action_id"])

        if team_stints.empty:
            continue

        start_actions = team_stints["start_action_id"].to_numpy(dtype=int)
        end_actions = team_stints["end_action_id"].to_numpy(dtype=int)
        stint_ids = team_stints["stint_id"].to_numpy(dtype=int)
        shot_action_ids = team_shots["action_id"].to_numpy(dtype=int)

        candidate_positions = (
            np.searchsorted(start_actions, shot_action_ids, side="right") - 1
        )
        valid_candidates = candidate_positions >= 0
        valid_candidates &= np.where(
            candidate_positions >= 0,
            shot_action_ids
            <= end_actions[np.maximum(candidate_positions, 0)],
            False,
        )

        valid_indices = team_shots.index.to_numpy()[valid_candidates]
        assigned_stint_ids.loc[valid_indices] = stint_ids[
            candidate_positions[valid_candidates]
        ]

    shot_values["stint_id"] = assigned_stint_ids
    matched_shots = shot_values[shot_values["stint_id"].notna()].copy()
    matched_shots["stint_id"] = matched_shots["stint_id"].astype("int64")

    stint_expected = (
        matched_shots.groupby("stint_id", as_index=False)
        .agg(
            expected_points_for=("expected_points", "sum"),
            shot_quality_per_attempt=("expected_points", "mean"),
            expected_shot_attempts=("event_number", "count"),
        )
    )

    stints = stints.drop(
        columns=["expected_points_for", "shot_quality_per_attempt"],
        errors="ignore",
    ).merge(
        stint_expected[
            [
                "stint_id",
                "expected_points_for",
                "shot_quality_per_attempt",
            ]
        ],
        on="stint_id",
        how="left",
        validate="one_to_one",
    )
    # Because every shot is matched and scored, a stint absent from
    # stint_expected had zero field-goal attempts. Expected shot points are
    # therefore zero, while quality per attempt remains undefined.
    stints["expected_points_for"] = stints[
        "expected_points_for"
    ].fillna(0.0)

    diagnostics = {
        "input_shots": int(len(shot_values)),
        "matched_shots": int(len(matched_shots)),
        "unmatched_shots": int(len(shot_values) - len(matched_shots)),
        "stints_with_expected_shots": int(len(stint_expected)),
    }
    return stints, diagnostics


def build_stint_lineup_identities(
    lineup_stints: pd.DataFrame,
    lineup_players: pd.DataFrame,
    players: pd.DataFrame,
) -> pd.DataFrame:
    """Return one stable five-player identity for every lineup stint."""
    duplicate_members = lineup_players.duplicated(
        subset=["stint_id", "player_id"],
        keep=False,
    )
    if duplicate_members.any():
        duplicate_stints = sorted(
            lineup_players.loc[duplicate_members, "stint_id"]
            .astype(int)
            .unique()
            .tolist()
        )
        raise ValueError(
            "Duplicate player membership found within stint(s): "
            f"{duplicate_stints[:10]}"
        )

    member_counts = lineup_players.groupby("stint_id")[
        "player_id"
    ].nunique()
    invalid_counts = member_counts[member_counts != 5]

    missing_stints = sorted(
        set(lineup_stints["stint_id"])
        - set(member_counts.index)
    )

    if not invalid_counts.empty or missing_stints:
        details = []
        if not invalid_counts.empty:
            details.append(
                "non-five-player stints="
                f"{invalid_counts.head(10).to_dict()}"
            )
        if missing_stints:
            details.append(
                f"stints without players={missing_stints[:10]}"
            )
        raise ValueError("Invalid lineup membership: " + "; ".join(details))

    unmatched_members = sorted(
        set(lineup_players["stint_id"])
        - set(lineup_stints["stint_id"])
    )
    if unmatched_members:
        raise ValueError(
            "lineup_stint_players.csv contains stint IDs that are absent "
            f"from lineup_stints.csv: {unmatched_members[:10]}"
        )

    team_check = lineup_players.merge(
        lineup_stints[["stint_id", "team_id"]],
        on="stint_id",
        how="left",
        suffixes=("_member", "_stint"),
        validate="many_to_one",
    )
    team_mismatch = (
        team_check["team_id_member"] != team_check["team_id_stint"]
    )
    if team_mismatch.any():
        bad_stints = sorted(
            team_check.loc[team_mismatch, "stint_id"]
            .astype(int)
            .unique()
            .tolist()
        )
        raise ValueError(
            "Team IDs disagree between lineup_stints.csv and "
            f"lineup_stint_players.csv for stint(s): {bad_stints[:10]}"
        )

    named_members = lineup_players.merge(
        players[["player_id", "full_name"]],
        on="player_id",
        how="left",
        validate="many_to_one",
    )
    missing_names = named_members["full_name"].isna()
    if missing_names.any():
        missing_ids = sorted(
            named_members.loc[missing_names, "player_id"]
            .astype(int)
            .unique()
            .tolist()
        )
        raise ValueError(
            "Player names are missing for player ID(s): "
            f"{missing_ids[:10]}"
        )

    # Sorting by player_id makes the identity independent of lineup slot or
    # the row order in lineup_stint_players.csv.
    named_members = named_members.sort_values(
        ["stint_id", "player_id"]
    )

    identities = (
        named_members.groupby("stint_id", as_index=False)
        .agg(
            lineup_key=(
                "player_id",
                lambda values: "-".join(
                    str(int(value)) for value in values
                ),
            ),
            player_names=("full_name", lambda values: ", ".join(values)),
        )
    )

    return identities


def safe_rating(
    numerator: pd.Series,
    possessions: pd.Series,
) -> pd.Series:
    """Calculate a per-100-possession rate without dividing by zero."""
    rating = numerator.div(possessions).mul(100.0)
    return rating.where(possessions > 0)


def calculate_team_baselines(
    lineup_stints: pd.DataFrame,
    teams: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Calculate each team's own Phase 4 performance baseline."""
    team_counts = (
        lineup_stints.groupby("team_id", as_index=False)
        .agg(team_games=("game_id", "nunique"))
    )
    team_totals = (
        lineup_stints.groupby("team_id", as_index=False)[
            [
                "estimated_possessions",
                "points_for",
                "points_against",
            ]
        ]
        .sum(min_count=1)
        .rename(
            columns={
                "estimated_possessions": "team_total_possessions",
                "points_for": "team_points_for",
                "points_against": "team_points_against",
            }
        )
    )

    baselines = team_counts.merge(
        team_totals,
        on="team_id",
        how="inner",
        validate="one_to_one",
    )
    baselines["team_points_per_possession"] = (
        baselines["team_points_for"]
        .div(baselines["team_total_possessions"])
        .where(baselines["team_total_possessions"] > 0)
    )
    baselines["team_offensive_rating"] = safe_rating(
        baselines["team_points_for"],
        baselines["team_total_possessions"],
    )
    baselines["team_defensive_rating"] = safe_rating(
        baselines["team_points_against"],
        baselines["team_total_possessions"],
    )
    baselines["team_net_rating"] = (
        baselines["team_offensive_rating"]
        - baselines["team_defensive_rating"]
    )

    if teams is not None:
        team_lookup = teams[
            ["team_id", "team_name", "abbreviation"]
        ].drop_duplicates("team_id")
        baselines = baselines.merge(
            team_lookup,
            on="team_id",
            how="left",
            validate="one_to_one",
        ).rename(columns={"abbreviation": "team"})
    else:
        baselines["team"] = baselines["team_id"].astype(str)
        baselines["team_name"] = pd.NA

    numeric_columns = [
        "team_total_possessions",
        "team_points_for",
        "team_points_against",
        "team_points_per_possession",
        "team_offensive_rating",
        "team_defensive_rating",
        "team_net_rating",
    ]
    baselines[numeric_columns] = baselines[numeric_columns].round(3)

    output_columns = [
        "team_id",
        "team",
        "team_name",
        "team_games",
        "team_total_possessions",
        "team_points_for",
        "team_points_against",
        "team_points_per_possession",
        "team_offensive_rating",
        "team_defensive_rating",
        "team_net_rating",
    ]
    return baselines[output_columns].sort_values("team").reset_index(
        drop=True
    )


def add_team_comparisons(
    lineups: pd.DataFrame,
    team_baselines: pd.DataFrame,
) -> pd.DataFrame:
    """Attach the correct team baseline and lineup-versus-team differences."""
    baseline_columns = [
        "team_id",
        "team_total_possessions",
        "team_points_per_possession",
        "team_offensive_rating",
        "team_defensive_rating",
        "team_net_rating",
    ]
    result = lineups.merge(
        team_baselines[baseline_columns],
        on="team_id",
        how="left",
        validate="many_to_one",
    )

    if result["team_net_rating"].isna().any():
        missing_team_ids = sorted(
            result.loc[result["team_net_rating"].isna(), "team_id"]
            .astype(int)
            .unique()
            .tolist()
        )
        raise ValueError(
            "Team baselines are missing for team ID(s): "
            f"{missing_team_ids}"
        )

    # Positive offense and net differences are better. A negative defensive
    # difference is better because the lineup allowed fewer points per 100.
    result["offensive_rating_vs_team"] = (
        result["offensive_rating"] - result["team_offensive_rating"]
    )
    result["defensive_rating_vs_team"] = (
        result["defensive_rating"] - result["team_defensive_rating"]
    )
    result["net_rating_vs_team"] = (
        result["net_rating"] - result["team_net_rating"]
    )

    comparison_columns = [
        "offensive_rating_vs_team",
        "defensive_rating_vs_team",
        "net_rating_vs_team",
    ]
    result[comparison_columns] = result[comparison_columns].round(3)
    return result


def add_sample_size_categories(lineups: pd.DataFrame) -> pd.DataFrame:
    """Add Phase 4 possession categories and default ranking eligibility."""
    result = lineups.copy()
    result["sample_size_category"] = pd.cut(
        result["possessions"],
        bins=[
            float("-inf"),
            INSUFFICIENT_POSSESSIONS,
            MODERATE_POSSESSIONS,
            ESTABLISHED_POSSESSIONS,
            float("inf"),
        ],
        labels=[
            "Insufficient",
            "Small sample",
            "Moderate sample",
            "Established",
        ],
        right=False,
    ).astype("string")

    usage_by_category = {
        "Insufficient": "Display only; do not rank",
        "Small sample": "Rank cautiously with strong shrinkage",
        "Moderate sample": "More reliable",
        "Established": "Most reliable historical results",
    }
    result["sample_size_usage"] = result[
        "sample_size_category"
    ].map(usage_by_category)
    result["qualifies_for_default_ranking"] = (
        result["possessions"] >= DEFAULT_RANKING_MIN_POSSESSIONS
    )
    return result


def apply_empirical_bayes_shrinkage(
    lineups: pd.DataFrame,
    shrinkage_k: float = DEFAULT_SHRINKAGE_K,
) -> pd.DataFrame:
    """Shrink lineup ratings toward the appropriate team baseline.

    The historical weight is possessions / (possessions + k). With k=100,
    a lineup with 100 possessions receives equal historical and team-baseline
    weight.
    """
    if shrinkage_k <= 0:
        raise ValueError("shrinkage_k must be greater than zero.")

    required_columns = {
        "possessions",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
        "team_offensive_rating",
        "team_defensive_rating",
        "team_net_rating",
    }
    require_columns(lineups, required_columns, "lineup analysis")

    result = lineups.copy()
    result["shrinkage_k"] = float(shrinkage_k)
    result["shrinkage_weight"] = result["possessions"].div(
        result["possessions"] + shrinkage_k
    )

    rating_pairs = [
        (
            "offensive_rating",
            "team_offensive_rating",
            "shrunk_offensive_rating",
        ),
        (
            "defensive_rating",
            "team_defensive_rating",
            "shrunk_defensive_rating",
        ),
        (
            "net_rating",
            "team_net_rating",
            "shrunk_net_rating",
        ),
    ]

    for raw_column, baseline_column, output_column in rating_pairs:
        # Zero-possession raw ratings are undefined. Filling them with the team
        # baseline gives the correct no-evidence result when weight equals zero.
        historical_rating = result[raw_column].fillna(
            result[baseline_column]
        )
        result[output_column] = (
            result["shrinkage_weight"] * historical_rating
            + (1.0 - result["shrinkage_weight"])
            * result[baseline_column]
        )

    result["shrunk_net_rating_vs_team"] = (
        result["shrunk_net_rating"] - result["team_net_rating"]
    )

    result["shrinkage_weight"] = result["shrinkage_weight"].round(4)
    shrinkage_output_columns = [
        "shrinkage_k",
        "shrunk_offensive_rating",
        "shrunk_defensive_rating",
        "shrunk_net_rating",
        "shrunk_net_rating_vs_team",
    ]
    result[shrinkage_output_columns] = result[
        shrinkage_output_columns
    ].round(3)
    return result


def add_player_impact_projection(
    lineups: pd.DataFrame,
    lineup_stints: pd.DataFrame,
    lineup_players: pd.DataFrame,
    players: pd.DataFrame,
    player_impacts: pd.DataFrame,
    projection_k: float = DEFAULT_SHRINKAGE_K,
) -> pd.DataFrame:
    """Add five-player Ridge impact and a blended lineup projection.

    Ridge APM coefficients are relative effects from a model that also contains
    an intercept and contextual controls. Their five-player sum is therefore
    anchored to the team's full-sample net rating to create a context-neutral
    absolute projection.
    """
    if projection_k <= 0:
        raise ValueError("projection_k must be greater than zero.")

    require_columns(
        lineups,
        {
            "team_id",
            "lineup_key",
            "possessions",
            "shrunk_net_rating",
            "team_net_rating",
        },
        "lineup analysis",
    )

    identities = build_stint_lineup_identities(
        lineup_stints,
        lineup_players,
        players,
    )
    membership = (
        lineup_players[["stint_id", "team_id", "player_id"]]
        .merge(
            identities[["stint_id", "lineup_key"]],
            on="stint_id",
            how="left",
            validate="many_to_one",
        )
        .drop_duplicates(["team_id", "lineup_key", "player_id"])
    )

    lineup_member_counts = membership.groupby(
        ["team_id", "lineup_key"]
    )["player_id"].nunique()
    invalid_lineups = lineup_member_counts[lineup_member_counts != 5]
    if not invalid_lineups.empty:
        raise ValueError(
            "Player-impact projection found a lineup without five unique "
            "players."
        )

    impact_columns = [
        "team_id",
        "player_id",
        "ridge_apm",
        "meets_threshold",
        "ridge_alpha",
    ]
    membership = membership.merge(
        player_impacts[impact_columns],
        on=["team_id", "player_id"],
        how="left",
        validate="many_to_one",
    )

    missing_impacts = membership["ridge_apm"].isna()
    if missing_impacts.any():
        missing_pairs = (
            membership.loc[missing_impacts, ["team_id", "player_id"]]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            "Ridge APM is missing for lineup player(s): "
            f"{missing_pairs}"
        )

    lineup_impacts = (
        membership.groupby(
            ["team_id", "lineup_key"],
            as_index=False,
            sort=True,
        )
        .agg(
            lineup_player_impact=("ridge_apm", "sum"),
            player_impact_players=("player_id", "nunique"),
            qualified_player_impacts=("meets_threshold", "sum"),
            player_impact_ridge_alpha=("ridge_alpha", "first"),
            player_impact_alpha_count=("ridge_alpha", "nunique"),
        )
    )
    if (lineup_impacts["player_impact_alpha_count"] != 1).any():
        raise ValueError(
            "A lineup contains player impacts produced with different Ridge "
            "alpha values."
        )
    lineup_impacts = lineup_impacts.drop(
        columns="player_impact_alpha_count"
    )

    result = lineups.merge(
        lineup_impacts,
        on=["team_id", "lineup_key"],
        how="left",
        validate="one_to_one",
    )
    if result["lineup_player_impact"].isna().any():
        raise ValueError(
            "Player-impact projection is missing for one or more lineups."
        )

    result["all_player_impacts_qualified"] = (
        result["qualified_player_impacts"] == 5
    )
    result["player_impact_projected_net_rating"] = (
        result["team_net_rating"] + result["lineup_player_impact"]
    )
    result["projection_history_weight"] = result["possessions"].div(
        result["possessions"] + projection_k
    )
    result["projected_lineup_rating"] = (
        result["projection_history_weight"]
        * result["shrunk_net_rating"]
        + (1.0 - result["projection_history_weight"])
        * result["player_impact_projected_net_rating"]
    )
    result["projected_lineup_rating_vs_team"] = (
        result["projected_lineup_rating"] - result["team_net_rating"]
    )
    result["history_player_projection_gap"] = (
        result["shrunk_net_rating"]
        - result["player_impact_projected_net_rating"]
    )

    result["projection_history_weight"] = result[
        "projection_history_weight"
    ].round(4)
    projection_columns = [
        "lineup_player_impact",
        "player_impact_ridge_alpha",
        "player_impact_projected_net_rating",
        "projected_lineup_rating",
        "projected_lineup_rating_vs_team",
        "history_player_projection_gap",
    ]
    result[projection_columns] = result[projection_columns].round(3)
    return result


def add_production_rating(lineups: pd.DataFrame) -> pd.DataFrame:
    """Select and rank the method that won chronological validation."""
    require_columns(
        lineups,
        {
            "team_id",
            "qualifies_for_default_ranking",
            "shrunk_net_rating",
            "shrunk_net_rating_vs_team",
        },
        "lineup analysis",
    )

    result = lineups.copy()
    result["production_rating_method"] = PRODUCTION_RATING_METHOD
    result["production_rating"] = result["shrunk_net_rating"]
    result["production_rating_vs_team"] = result[
        "shrunk_net_rating_vs_team"
    ]
    result["production_ranking_eligible"] = (
        result["qualifies_for_default_ranking"]
        & result["production_rating"].notna()
    )

    result["production_rank_team"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="Int64",
    )
    eligible = result["production_ranking_eligible"]
    eligible_ranks = (
        result.loc[eligible]
        .groupby("team_id")["production_rating"]
        .rank(method="min", ascending=False)
        .astype("int64")
    )
    result.loc[eligible, "production_rank_team"] = eligible_ranks

    result["production_rating"] = result["production_rating"].round(3)
    result["production_rating_vs_team"] = result[
        "production_rating_vs_team"
    ].round(3)
    return result


def add_bootstrap_confidence_intervals(
    lineups: pd.DataFrame,
    lineup_stints: pd.DataFrame,
    lineup_players: pd.DataFrame,
    players: pd.DataFrame,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    random_seed: int = DEFAULT_BOOTSTRAP_SEED,
    shrinkage_k: float = DEFAULT_SHRINKAGE_K,
) -> pd.DataFrame:
    """Add game-level bootstrap intervals for raw and shrunk net rating.

    Each team schedule is sampled with replacement. All stint results from a
    selected game receive the same bootstrap weight, preserving within-game
    dependence. The team baseline is recalculated inside every resample before
    shrinkage is applied.
    """
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100.")
    if shrinkage_k <= 0:
        raise ValueError("shrinkage_k must be greater than zero.")

    require_columns(
        lineups,
        {"team_id", "lineup_key", "games_played"},
        "lineup analysis",
    )

    identities = build_stint_lineup_identities(
        lineup_stints,
        lineup_players,
        players,
    )
    stints = lineup_stints.merge(
        identities[["stint_id", "lineup_key"]],
        on="stint_id",
        how="left",
        validate="one_to_one",
    )

    game_lineups = (
        stints.groupby(
            ["team_id", "game_id", "lineup_key"],
            as_index=False,
            sort=True,
        )[
            [
                "estimated_possessions",
                "points_for",
                "points_against",
            ]
        ]
        .sum(min_count=1)
    )

    rng = np.random.default_rng(random_seed)
    bootstrap_rows = []

    for team_id, team_lineups in lineups.groupby("team_id", sort=True):
        team_game_lineups = game_lineups[
            game_lineups["team_id"] == team_id
        ].copy()
        game_ids = sorted(team_game_lineups["game_id"].unique().tolist())
        lineup_keys = sorted(team_lineups["lineup_key"].unique().tolist())

        if not game_ids or not lineup_keys:
            raise ValueError(
                f"Cannot bootstrap team {team_id}: no games or lineups."
            )

        game_index = {game_id: index for index, game_id in enumerate(game_ids)}
        lineup_index = {
            lineup_key: index for index, lineup_key in enumerate(lineup_keys)
        }

        shape = (len(game_ids), len(lineup_keys))
        possessions_matrix = np.zeros(shape, dtype=float)
        points_for_matrix = np.zeros(shape, dtype=float)
        points_against_matrix = np.zeros(shape, dtype=float)

        row_indices = team_game_lineups["game_id"].map(game_index).to_numpy()
        column_indices = (
            team_game_lineups["lineup_key"].map(lineup_index).to_numpy()
        )
        possessions_matrix[row_indices, column_indices] = team_game_lineups[
            "estimated_possessions"
        ].to_numpy(dtype=float)
        points_for_matrix[row_indices, column_indices] = team_game_lineups[
            "points_for"
        ].to_numpy(dtype=float)
        points_against_matrix[row_indices, column_indices] = team_game_lineups[
            "points_against"
        ].to_numpy(dtype=float)

        game_probabilities = np.full(
            len(game_ids),
            1.0 / len(game_ids),
            dtype=float,
        )
        game_weights = rng.multinomial(
            len(game_ids),
            game_probabilities,
            size=n_bootstrap,
        ).astype(float)

        bootstrap_possessions = game_weights @ possessions_matrix
        bootstrap_points_for = game_weights @ points_for_matrix
        bootstrap_points_against = game_weights @ points_against_matrix

        with np.errstate(divide="ignore", invalid="ignore"):
            raw_net_rating = np.where(
                bootstrap_possessions > 0,
                100.0
                * (bootstrap_points_for - bootstrap_points_against)
                / bootstrap_possessions,
                np.nan,
            )

        team_possessions = bootstrap_possessions.sum(axis=1)
        team_points_for = bootstrap_points_for.sum(axis=1)
        team_points_against = bootstrap_points_against.sum(axis=1)
        team_net_rating = np.where(
            team_possessions > 0,
            100.0
            * (team_points_for - team_points_against)
            / team_possessions,
            np.nan,
        )

        bootstrap_shrinkage_weight = bootstrap_possessions / (
            bootstrap_possessions + shrinkage_k
        )
        shrunk_net_rating = (
            bootstrap_shrinkage_weight * raw_net_rating
            + (1.0 - bootstrap_shrinkage_weight)
            * team_net_rating[:, np.newaxis]
        )

        # A lineup absent from a resampled schedule has no bootstrap estimate.
        shrunk_net_rating[bootstrap_possessions <= 0] = np.nan

        valid_samples = np.isfinite(raw_net_rating).sum(axis=0)

        raw_lower = np.full(len(lineup_keys), np.nan, dtype=float)
        raw_upper = np.full(len(lineup_keys), np.nan, dtype=float)
        shrunk_lower = np.full(len(lineup_keys), np.nan, dtype=float)
        shrunk_upper = np.full(len(lineup_keys), np.nan, dtype=float)
        has_valid_samples = valid_samples > 0

        if has_valid_samples.any():
            raw_percentiles = np.nanpercentile(
                raw_net_rating[:, has_valid_samples],
                [2.5, 97.5],
                axis=0,
            )
            shrunk_percentiles = np.nanpercentile(
                shrunk_net_rating[:, has_valid_samples],
                [2.5, 97.5],
                axis=0,
            )
            raw_lower[has_valid_samples] = raw_percentiles[0]
            raw_upper[has_valid_samples] = raw_percentiles[1]
            shrunk_lower[has_valid_samples] = shrunk_percentiles[0]
            shrunk_upper[has_valid_samples] = shrunk_percentiles[1]

        indexed_team_lineups = team_lineups.set_index("lineup_key")
        team_games_played = (
            indexed_team_lineups["games_played"]
            .reindex(lineup_keys)
            .to_numpy(dtype=int)
        )
        original_possessions = (
            indexed_team_lineups["possessions"]
            .reindex(lineup_keys)
            .to_numpy(dtype=float)
        )
        interval_eligible = (
            (team_games_played >= MIN_BOOTSTRAP_GAMES)
            & (original_possessions > 0)
            & has_valid_samples
        )

        raw_lower = np.where(interval_eligible, raw_lower, np.nan)
        raw_upper = np.where(interval_eligible, raw_upper, np.nan)
        shrunk_lower = np.where(interval_eligible, shrunk_lower, np.nan)
        shrunk_upper = np.where(interval_eligible, shrunk_upper, np.nan)

        for index, lineup_key in enumerate(lineup_keys):
            bootstrap_rows.append(
                {
                    "team_id": int(team_id),
                    "lineup_key": lineup_key,
                    "bootstrap_samples": int(n_bootstrap),
                    "bootstrap_seed": int(random_seed),
                    "bootstrap_valid_samples": int(valid_samples[index]),
                    "bootstrap_ci_eligible": bool(interval_eligible[index]),
                    "raw_net_rating_ci_lower": raw_lower[index],
                    "raw_net_rating_ci_upper": raw_upper[index],
                    "shrunk_net_rating_ci_lower": shrunk_lower[index],
                    "shrunk_net_rating_ci_upper": shrunk_upper[index],
                }
            )

    bootstrap_results = pd.DataFrame(bootstrap_rows)
    bootstrap_results["shrunk_net_rating_ci_width"] = (
        bootstrap_results["shrunk_net_rating_ci_upper"]
        - bootstrap_results["shrunk_net_rating_ci_lower"]
    )

    interval_columns = [
        "raw_net_rating_ci_lower",
        "raw_net_rating_ci_upper",
        "shrunk_net_rating_ci_lower",
        "shrunk_net_rating_ci_upper",
        "shrunk_net_rating_ci_width",
    ]
    bootstrap_results[interval_columns] = bootstrap_results[
        interval_columns
    ].round(3)

    result = lineups.merge(
        bootstrap_results,
        on=["team_id", "lineup_key"],
        how="left",
        validate="one_to_one",
    )
    if result["bootstrap_samples"].isna().any():
        raise ValueError("Bootstrap results are missing for one or more lineups.")

    return result


def aggregate_lineups(
    lineup_stints: pd.DataFrame,
    lineup_players: pd.DataFrame,
    players: pd.DataFrame,
    teams: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate all matching five-player units across games."""
    identities = build_stint_lineup_identities(
        lineup_stints,
        lineup_players,
        players,
    )

    stints = lineup_stints.merge(
        identities,
        on="stint_id",
        how="left",
        validate="one_to_one",
    )

    group_columns = [
        "team_id",
        "lineup_key",
        "player_names",
    ]
    grouped = stints.groupby(group_columns, as_index=False, sort=True)

    counts = grouped.agg(
        games_played=("game_id", "nunique"),
        stints_played=("stint_id", "nunique"),
    )

    total_columns = [
        "seconds_played",
        "estimated_possessions",
        "points_for",
        "points_against",
    ]
    has_expected_points = "expected_points_for" in stints.columns
    if has_expected_points:
        total_columns.append("expected_points_for")

    totals = (
        stints.groupby(group_columns, as_index=False, sort=True)[
            total_columns
        ]
        .sum(min_count=1)
    )

    lineups = counts.merge(
        totals,
        on=group_columns,
        how="inner",
        validate="one_to_one",
    )

    lineups = lineups.rename(
        columns={
            "estimated_possessions": "possessions",
        }
    )
    lineups["minutes"] = lineups["seconds_played"] / 60.0
    lineups["raw_plus_minus"] = (
        lineups["points_for"] - lineups["points_against"]
    )
    lineups["offensive_rating"] = safe_rating(
        lineups["points_for"], lineups["possessions"]
    )
    lineups["defensive_rating"] = safe_rating(
        lineups["points_against"], lineups["possessions"]
    )
    lineups["net_rating"] = (
        lineups["offensive_rating"] - lineups["defensive_rating"]
    )

    if has_expected_points:
        lineups["expected_offensive_rating"] = safe_rating(
            lineups["expected_points_for"],
            lineups["possessions"],
        )
    else:
        lineups["expected_points_for"] = pd.NA
        lineups["expected_offensive_rating"] = pd.NA

    if teams is not None:
        team_lookup = teams[
            ["team_id", "team_name", "abbreviation"]
        ].drop_duplicates("team_id")
        lineups = lineups.merge(
            team_lookup,
            on="team_id",
            how="left",
            validate="many_to_one",
        ).rename(columns={"abbreviation": "team"})
    else:
        lineups["team"] = lineups["team_id"].astype(str)
        lineups["team_name"] = pd.NA

    output_columns = [
        "team_id",
        "team",
        "team_name",
        "lineup_key",
        "player_names",
        "games_played",
        "stints_played",
        "minutes",
        "possessions",
        "points_for",
        "points_against",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
        "expected_points_for",
        "expected_offensive_rating",
        "raw_plus_minus",
    ]

    lineups = lineups[output_columns].sort_values(
        ["team", "possessions", "lineup_key"],
        ascending=[True, False, True],
    )

    numeric_output_columns = [
        "minutes",
        "possessions",
        "points_for",
        "points_against",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
        "expected_points_for",
        "expected_offensive_rating",
        "raw_plus_minus",
    ]
    lineups[numeric_output_columns] = lineups[
        numeric_output_columns
    ].round(3)

    return lineups.reset_index(drop=True)


def possession_distribution(lineups: pd.DataFrame) -> pd.Series:
    """Return the diagnostics used to choose Phase 4 sample thresholds."""
    if lineups.empty:
        raise ValueError("No lineups were produced.")

    return lineups["possessions"].describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )


def print_diagnostics(lineups: pd.DataFrame) -> None:
    """Print concise lineup and possession-distribution checks."""
    print("\nPhase 4 raw lineup aggregation")
    print(f"Lineups: {len(lineups):,}")
    print(f"Teams: {lineups['team_id'].nunique():,}")
    print(
        "Input stints represented: "
        f"{int(lineups['stints_played'].sum()):,}"
    )
    print(
        "Lineups with zero possessions: "
        f"{int((lineups['possessions'] <= 0).sum()):,}"
    )
    print(
        "Lineups missing expected offensive rating: "
        f"{int(lineups['expected_offensive_rating'].isna().sum()):,}"
    )

    print("\nPossession distribution")
    diagnostics = possession_distribution(lineups)
    for label, value in diagnostics.items():
        if label == "count":
            print(f"{label:>6}: {int(value):,}")
        else:
            print(f"{label:>6}: {value:,.3f}")

    print("\nCurrent threshold counts (diagnostic only)")
    threshold_counts = {
        "Below 25": int((lineups["possessions"] < 25).sum()),
        "25-99": int(
            lineups["possessions"].between(25, 100, inclusive="left").sum()
        ),
        "100-249": int(
            lineups["possessions"].between(100, 250, inclusive="left").sum()
        ),
        "250+": int((lineups["possessions"] >= 250).sum()),
    }
    for label, count in threshold_counts.items():
        percentage = 100.0 * count / len(lineups)
        print(f"{label:>7}: {count:>4,} ({percentage:5.1f}%)")

    print("\nThreshold counts by team")
    for team, team_lineups in lineups.groupby("team", sort=True):
        counts = {
            "<25": int((team_lineups["possessions"] < 25).sum()),
            "25-99": int(
                team_lineups["possessions"]
                .between(25, 100, inclusive="left")
                .sum()
            ),
            "100-249": int(
                team_lineups["possessions"]
                .between(100, 250, inclusive="left")
                .sum()
            ),
            "250+": int((team_lineups["possessions"] >= 250).sum()),
        }
        counts_text = ", ".join(
            f"{label}={count}" for label, count in counts.items()
        )
        print(f"{team}: lineups={len(team_lineups)}, {counts_text}")

    if "qualifies_for_default_ranking" in lineups.columns:
        qualifying = lineups[lineups["qualifies_for_default_ranking"]]
        print(
            "\nDefault ranking threshold: "
            f"{DEFAULT_RANKING_MIN_POSSESSIONS}+ possessions"
        )
        print(f"Qualifying lineups: {len(qualifying):,}")
        for team, team_lineups in qualifying.groupby("team", sort=True):
            print(f"{team}: {len(team_lineups):,}")

    if "shrunk_net_rating" in lineups.columns:
        valid_raw_ratings = lineups["net_rating"].notna()
        mean_adjustment = (
            lineups.loc[valid_raw_ratings, "shrunk_net_rating"]
            - lineups.loc[valid_raw_ratings, "net_rating"]
        ).abs().mean()
        print("\nEmpirical-Bayes shrinkage")
        print(f"k: {DEFAULT_SHRINKAGE_K:.0f}")
        print(
            "Mean absolute net-rating adjustment: "
            f"{mean_adjustment:.3f}"
        )
        print(
            "Shrinkage-weight range: "
            f"{lineups['shrinkage_weight'].min():.4f} to "
            f"{lineups['shrinkage_weight'].max():.4f}"
        )

    if "bootstrap_ci_eligible" in lineups.columns:
        eligible_intervals = lineups[lineups["bootstrap_ci_eligible"]]
        missing_intervals = eligible_intervals[
            "shrunk_net_rating_ci_lower"
        ].isna().sum()
        bootstrap_samples = int(lineups["bootstrap_samples"].iloc[0])
        bootstrap_seed = int(lineups["bootstrap_seed"].iloc[0])
        print("\nGame-level bootstrap confidence intervals")
        print(f"Samples: {bootstrap_samples:,}")
        print(f"Random seed: {bootstrap_seed}")
        print(
            f"Eligible lineups ({MIN_BOOTSTRAP_GAMES}+ games): "
            f"{len(eligible_intervals):,}"
        )
        print(f"Eligible lineups missing intervals: {missing_intervals:,}")
        if not eligible_intervals.empty:
            print(
                "Median shrunk interval width: "
                f"{eligible_intervals['shrunk_net_rating_ci_width'].median():.3f}"
            )

    if "projected_lineup_rating" in lineups.columns:
        print("\nPhase 3 player-impact projection")
        print(
            "Lineups with five player impacts: "
            f"{int((lineups['player_impact_players'] == 5).sum()):,}"
        )
        print(
            "Lineups with all five impacts qualified: "
            f"{int(lineups['all_player_impacts_qualified'].sum()):,}"
        )
        print(
            "Lineup player-impact range: "
            f"{lineups['lineup_player_impact'].min():.3f} to "
            f"{lineups['lineup_player_impact'].max():.3f}"
        )
        print(
            "Blended projected-rating range: "
            f"{lineups['projected_lineup_rating'].min():.3f} to "
            f"{lineups['projected_lineup_rating'].max():.3f}"
        )

    if "production_rating" in lineups.columns:
        eligible = lineups[lineups["production_ranking_eligible"]]
        print("\nValidated production rating")
        print(f"Method: {PRODUCTION_RATING_METHOD}")
        print(f"Ranking minimum: {DEFAULT_RANKING_MIN_POSSESSIONS}+ possessions")
        print(f"Ranked lineups: {len(eligible):,}")

        display_columns = [
            "production_rank_team",
            "player_names",
            "possessions",
            "net_rating",
            "production_rating",
        ]
        for team, team_lineups in eligible.groupby("team", sort=True):
            leaders = team_lineups.sort_values(
                ["production_rank_team", "possessions"],
                ascending=[True, False],
            ).head(5)
            print(f"\n{team} production leaders")
            print(leaders[display_columns].to_string(index=False))


def print_team_baselines(team_baselines: pd.DataFrame) -> None:
    """Print the team-level reference ratings used for comparisons."""
    print("\nTeam baselines")
    display_columns = [
        "team",
        "team_games",
        "team_total_possessions",
        "team_offensive_rating",
        "team_defensive_rating",
        "team_net_rating",
    ]
    print(team_baselines[display_columns].to_string(index=False))


def print_expected_shot_diagnostics(diagnostics: dict[str, int]) -> None:
    """Print validation counts for the CSV shot-to-stint enrichment."""
    print("\nExpected-shot assignment")
    print(f"Input shots: {diagnostics['input_shots']:,}")
    print(f"Matched shots: {diagnostics['matched_shots']:,}")
    print(f"Unmatched shots: {diagnostics['unmatched_shots']:,}")
    print(
        "Stints with expected shots: "
        f"{diagnostics['stints_with_expected_shots']:,}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate raw five-player lineup results and print "
            "possession-distribution diagnostics."
        )
    )
    parser.add_argument(
        "--lineup-stints",
        type=Path,
        default=DEFAULT_LINEUP_STINTS_PATH,
    )
    parser.add_argument(
        "--lineup-players",
        type=Path,
        default=DEFAULT_LINEUP_PLAYERS_PATH,
    )
    parser.add_argument(
        "--players",
        type=Path,
        default=DEFAULT_PLAYERS_PATH,
    )
    parser.add_argument(
        "--teams",
        type=Path,
        default=DEFAULT_TEAMS_PATH,
    )
    parser.add_argument(
        "--shots",
        type=Path,
        default=DEFAULT_SHOTS_PATH,
    )
    parser.add_argument(
        "--expected-shots",
        type=Path,
        default=DEFAULT_EXPECTED_SHOTS_PATH,
    )
    parser.add_argument(
        "--play-by-play",
        type=Path,
        default=DEFAULT_PLAY_BY_PLAY_PATH,
    )
    parser.add_argument(
        "--player-impact",
        type=Path,
        default=DEFAULT_PLAYER_IMPACT_PATH,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lineup_stints, lineup_players, players, teams = load_inputs(
        lineup_stints_path=args.lineup_stints,
        lineup_players_path=args.lineup_players,
        players_path=args.players,
        teams_path=args.teams,
    )
    shots, expected_shots, play_by_play = load_expected_shot_inputs(
        shots_path=args.shots,
        expected_shots_path=args.expected_shots,
        play_by_play_path=args.play_by_play,
    )
    player_impacts = load_player_impacts(args.player_impact)
    lineup_stints, expected_shot_diagnostics = (
        populate_stint_expected_points(
            lineup_stints,
            shots,
            expected_shots,
            play_by_play,
        )
    )

    lineups = aggregate_lineups(
        lineup_stints,
        lineup_players,
        players,
        teams,
    )
    team_baselines = calculate_team_baselines(lineup_stints, teams)
    lineups = add_team_comparisons(lineups, team_baselines)
    lineups = add_sample_size_categories(lineups)
    lineups = apply_empirical_bayes_shrinkage(lineups)
    lineups = add_bootstrap_confidence_intervals(
        lineups,
        lineup_stints,
        lineup_players,
        players,
        n_bootstrap=args.bootstrap_samples,
        random_seed=args.bootstrap_seed,
    )
    lineups = add_player_impact_projection(
        lineups,
        lineup_stints,
        lineup_players,
        players,
        player_impacts,
    )
    lineups = add_production_rating(lineups)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    lineups.to_csv(args.output, index=False)

    print_diagnostics(lineups)
    print_expected_shot_diagnostics(expected_shot_diagnostics)
    print_team_baselines(team_baselines)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
