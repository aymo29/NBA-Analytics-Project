from __future__ import annotations

from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PLAYER_FEATURES_PATH = (
    PROCESSED_DIR / "player_optimization_features.csv"
)
LINEUP_HISTORY_PATH = (
    PROCESSED_DIR / "lineup_analysis.csv"
)
OUTPUT_PATH = (
    PROCESSED_DIR / "lineup_candidates.csv"
)

LINEUP_SIZE = 5
MIN_PRIMARY_BALL_HANDLERS = 1
MIN_CAPABLE_SHOOTERS = 2


def validate_columns(
    frame: pd.DataFrame,
    required_columns: set[str],
    frame_name: str,
) -> None:
    missing = required_columns.difference(frame.columns)

    if missing:
        raise ValueError(
            f"{frame_name} is missing required columns: "
            f"{sorted(missing)}"
        )


def normalize_boolean(
    values: pd.Series,
) -> pd.Series:
    return (
        values.fillna(False)
        .astype(str)
        .str.lower()
        .isin({"true", "1", "yes"})
    )


def create_lineup_key(
    player_ids: list[int],
) -> str:
    return "-".join(
        str(player_id)
        for player_id in sorted(player_ids)
    )


def constraint_failure_reason(
    primary_ball_handlers: int,
    capable_shooters: int,
) -> str:
    failures = []

    if (
        primary_ball_handlers
        < MIN_PRIMARY_BALL_HANDLERS
    ):
        failures.append(
            "missing_primary_ball_handler"
        )

    if capable_shooters < MIN_CAPABLE_SHOOTERS:
        failures.append(
            "fewer_than_two_capable_shooters"
        )

    if not failures:
        return "passes_core_constraints"

    return "|".join(failures)


def load_player_features() -> pd.DataFrame:
    features = pd.read_csv(PLAYER_FEATURES_PATH)

    validate_columns(
        features,
        {
            "team_id",
            "team_name",
            "team_abbreviation",
            "player_id",
            "full_name",
            "position_group",
            "minutes",
            "is_guard",
            "is_wing",
            "is_big",
            "is_eligible_for_optimization",
            "is_available",
            "is_primary_ball_handler",
            "is_capable_shooter",
            "ball_handler_score",
            "spacing_score",
            "turnover_risk_score",
            "projected_offense_score",
            "projected_defense_score",
            "ridge_apm",
            "impact_reliability",
            "shrunk_three_point_percentage",
            "shooting_over_expected_per_100_attempts",
        },
        "player_optimization_features",
    )

    boolean_columns = [
        "is_guard",
        "is_wing",
        "is_big",
        "is_eligible_for_optimization",
        "is_available",
        "is_primary_ball_handler",
        "is_capable_shooter",
    ]

    for column in boolean_columns:
        features[column] = normalize_boolean(
            features[column]
        )

    available = features[
        features["is_eligible_for_optimization"]
        & features["is_available"]
    ].copy()

    if available.empty:
        raise ValueError(
            "No available optimization players were found."
        )

    return available


def load_lineup_history() -> pd.DataFrame:
    history = pd.read_csv(LINEUP_HISTORY_PATH)

    validate_columns(
        history,
        {
            "team_id",
            "lineup_key",
            "games_played",
            "stints_played",
            "minutes",
            "possessions",
            "offensive_rating",
            "defensive_rating",
            "net_rating",
            "sample_size_category",
            "shrinkage_weight",
            "shrunk_offensive_rating",
            "shrunk_defensive_rating",
            "shrunk_net_rating",
            "raw_net_rating_ci_lower",
            "raw_net_rating_ci_upper",
            "lineup_player_impact",
            "player_impact_projected_net_rating",
            "projected_lineup_rating",
            "production_rating",
            "production_rating_vs_team",
            "production_ranking_eligible",
            "production_rank_team",
            "team_offensive_rating",
            "team_defensive_rating",
            "team_net_rating",
        },
        "lineup_analysis",
    )

    if history.duplicated(
        ["team_id", "lineup_key"]
    ).any():
        raise ValueError(
            "Historical lineup data contains duplicate "
            "team-lineup keys."
        )

    return history


def build_candidate_row(
    team_frame: pd.DataFrame,
) -> dict:
    team_frame = team_frame.sort_values(
        "player_id"
    ).reset_index(drop=True)

    player_ids = (
        team_frame["player_id"]
        .astype(int)
        .tolist()
    )

    player_names = (
        team_frame["full_name"]
        .astype(str)
        .tolist()
    )

    position_groups = (
        team_frame["position_group"]
        .astype(str)
        .tolist()
    )

    primary_ball_handler_count = int(
        team_frame[
            "is_primary_ball_handler"
        ].sum()
    )

    capable_shooter_count = int(
        team_frame[
            "is_capable_shooter"
        ].sum()
    )

    meets_core_constraints = (
        primary_ball_handler_count
        >= MIN_PRIMARY_BALL_HANDLERS
        and capable_shooter_count
        >= MIN_CAPABLE_SHOOTERS
    )

    row = {
        "team_id": int(
            team_frame["team_id"].iloc[0]
        ),
        "team_name": str(
            team_frame["team_name"].iloc[0]
        ),
        "team_abbreviation": str(
            team_frame[
                "team_abbreviation"
            ].iloc[0]
        ),
        "lineup_key": create_lineup_key(
            player_ids
        ),
        "player_ids": "-".join(
            str(player_id)
            for player_id in player_ids
        ),
        "player_names": ", ".join(
            player_names
        ),
        "position_groups": ", ".join(
            position_groups
        ),
        "lineup_size": len(player_ids),
        "available_player_count": int(
            team_frame["is_available"].sum()
        ),
        "primary_ball_handler_count": (
            primary_ball_handler_count
        ),
        "capable_shooter_count": (
            capable_shooter_count
        ),
        "guard_count": int(
            team_frame["is_guard"].sum()
        ),
        "wing_count": int(
            team_frame["is_wing"].sum()
        ),
        "big_count": int(
            team_frame["is_big"].sum()
        ),
        "has_primary_ball_handler": (
            primary_ball_handler_count
            >= MIN_PRIMARY_BALL_HANDLERS
        ),
        "has_two_capable_shooters": (
            capable_shooter_count
            >= MIN_CAPABLE_SHOOTERS
        ),
        "has_guard": bool(
            team_frame["is_guard"].any()
        ),
        "has_wing": bool(
            team_frame["is_wing"].any()
        ),
        "has_big": bool(
            team_frame["is_big"].any()
        ),
        "meets_core_constraints": (
            meets_core_constraints
        ),
        "core_constraint_status": (
            constraint_failure_reason(
                primary_ball_handler_count,
                capable_shooter_count,
            )
        ),
        "projected_offense_score": float(
            team_frame[
                "projected_offense_score"
            ].mean()
        ),
        "projected_defense_score": float(
            team_frame[
                "projected_defense_score"
            ].mean()
        ),
        "spacing_score": float(
            team_frame["spacing_score"].mean()
        ),
        "turnover_risk_score": float(
            team_frame[
                "turnover_risk_score"
            ].mean()
        ),
        "lineup_ridge_apm": float(
            team_frame["ridge_apm"].sum()
        ),
        "mean_ridge_apm": float(
            team_frame["ridge_apm"].mean()
        ),
        "mean_impact_reliability": float(
            team_frame[
                "impact_reliability"
            ].mean()
        ),
        "minimum_impact_reliability": float(
            team_frame[
                "impact_reliability"
            ].min()
        ),
        "mean_ball_handler_score": float(
            team_frame[
                "ball_handler_score"
            ].mean()
        ),
        "maximum_ball_handler_score": float(
            team_frame[
                "ball_handler_score"
            ].max()
        ),
        "mean_shrunk_three_point_percentage": (
            float(
                team_frame[
                    "shrunk_three_point_percentage"
                ].mean()
            )
        ),
        "mean_shooting_over_expected_per_100": (
            float(
                team_frame[
                    "shooting_over_expected_per_100_attempts"
                ].mean()
            )
        ),
        "minimum_player_minutes": float(
            team_frame["minutes"].min()
        ),
        "total_player_minutes": float(
            team_frame["minutes"].sum()
        ),
    }

    for slot, player in enumerate(
        team_frame.itertuples(index=False),
        start=1,
    ):
        row[f"player_{slot}_id"] = int(
            player.player_id
        )
        row[f"player_{slot}_name"] = str(
            player.full_name
        )
        row[f"player_{slot}_position"] = str(
            player.position_group
        )

    return row


def generate_candidates(player_features: pd.DataFrame) -> pd.DataFrame:
    """Enumerate five-player combinations with vectorized numeric aggregation."""
    frames = []
    for _, team in player_features.groupby("team_id"):
        team = team.sort_values("player_id").reset_index(drop=True)
        if len(team) < LINEUP_SIZE:
            raise ValueError(f"{team['team_abbreviation'].iloc[0]} has fewer than five available players.")
        indices = np.array(list(combinations(range(len(team)), LINEUP_SIZE)), dtype=int)
        ids = team["player_id"].to_numpy(dtype=int)[indices]
        names = team["full_name"].astype(str).to_numpy()[indices]
        positions = team["position_group"].astype(str).to_numpy()[indices]
        def count(column):
            return team[column].to_numpy(dtype=int)[indices].sum(axis=1)
        handlers, shooters = count("is_primary_ball_handler"), count("is_capable_shooter")
        guards, wings, bigs = count("is_guard"), count("is_wing"), count("is_big")
        keys = ["-".join(map(str, row)) for row in ids]
        data = {
            "team_id": int(team.team_id.iloc[0]), "team_name": str(team.team_name.iloc[0]),
            "team_abbreviation": str(team.team_abbreviation.iloc[0]),
            "lineup_key": keys, "player_ids": keys,
            "player_names": [", ".join(row) for row in names],
            "position_groups": [", ".join(row) for row in positions],
            "lineup_size": LINEUP_SIZE, "available_player_count": count("is_available"),
            "primary_ball_handler_count": handlers, "capable_shooter_count": shooters,
            "guard_count": guards, "wing_count": wings, "big_count": bigs,
            "has_primary_ball_handler": handlers >= MIN_PRIMARY_BALL_HANDLERS,
            "has_two_capable_shooters": shooters >= MIN_CAPABLE_SHOOTERS,
            "has_guard": guards > 0, "has_wing": wings > 0, "has_big": bigs > 0,
            "meets_core_constraints": (handlers >= MIN_PRIMARY_BALL_HANDLERS) & (shooters >= MIN_CAPABLE_SHOOTERS),
            "core_constraint_status": [constraint_failure_reason(int(a), int(b)) for a, b in zip(handlers, shooters)],
        }
        metrics = {
            "projected_offense_score": ("projected_offense_score", np.nanmean),
            "projected_defense_score": ("projected_defense_score", np.nanmean),
            "spacing_score": ("spacing_score", np.nanmean),
            "turnover_risk_score": ("turnover_risk_score", np.nanmean),
            "lineup_ridge_apm": ("ridge_apm", np.nansum),
            "mean_ridge_apm": ("ridge_apm", np.nanmean),
            "mean_impact_reliability": ("impact_reliability", np.nanmean),
            "minimum_impact_reliability": ("impact_reliability", np.nanmin),
            "mean_ball_handler_score": ("ball_handler_score", np.nanmean),
            "maximum_ball_handler_score": ("ball_handler_score", np.nanmax),
            "mean_shrunk_three_point_percentage": ("shrunk_three_point_percentage", np.nanmean),
            "mean_shooting_over_expected_per_100": ("shooting_over_expected_per_100_attempts", np.nanmean),
            "minimum_player_minutes": ("minutes", np.nanmin),
            "total_player_minutes": ("minutes", np.nansum),
        }
        for output, (column, operation) in metrics.items():
            data[output] = operation(team[column].to_numpy(dtype=float)[indices], axis=1)
        for slot in range(LINEUP_SIZE):
            data[f"player_{slot+1}_id"] = ids[:, slot]
            data[f"player_{slot+1}_name"] = names[:, slot]
            data[f"player_{slot+1}_position"] = positions[:, slot]
        frames.append(pd.DataFrame(data))
    if not frames:
        raise ValueError("No five-player candidates were generated.")
    return pd.concat(frames, ignore_index=True)


def add_team_baselines(
    candidates: pd.DataFrame,
    history: pd.DataFrame,
) -> pd.DataFrame:
    team_baselines = (
        history.groupby("team_id", as_index=False)
        .agg(
            team_offensive_rating=(
                "team_offensive_rating",
                "first",
            ),
            team_defensive_rating=(
                "team_defensive_rating",
                "first",
            ),
            team_net_rating=(
                "team_net_rating",
                "first",
            ),
        )
    )

    candidates = candidates.merge(
        team_baselines,
        on="team_id",
        how="left",
        validate="many_to_one",
    )

    candidates[
        "player_impact_projected_net_rating"
    ] = (
        candidates["team_net_rating"]
        + candidates["lineup_ridge_apm"]
    )

    candidates[
        "player_impact_projection_vs_team"
    ] = candidates["lineup_ridge_apm"]

    return candidates


def add_historical_lineup_data(
    candidates: pd.DataFrame,
    history: pd.DataFrame,
) -> pd.DataFrame:
    history_columns = [
        "team_id",
        "lineup_key",
        "games_played",
        "stints_played",
        "minutes",
        "possessions",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
        "sample_size_category",
        "shrinkage_weight",
        "shrunk_offensive_rating",
        "shrunk_defensive_rating",
        "shrunk_net_rating",
        "raw_net_rating_ci_lower",
        "raw_net_rating_ci_upper",
        "lineup_player_impact",
        "player_impact_projected_net_rating",
        "projected_lineup_rating",
        "production_rating",
        "production_rating_vs_team",
        "production_ranking_eligible",
        "production_rank_team",
    ]

    historical = history[
        history_columns
    ].copy()

    historical = historical.rename(
        columns={
            column: f"historical_{column}"
            for column in history_columns
            if column
            not in {"team_id", "lineup_key"}
        }
    )

    candidates = candidates.merge(
        historical,
        on=["team_id", "lineup_key"],
        how="left",
        validate="one_to_one",
        indicator="_historical_merge",
    )

    candidates["historically_observed"] = (
        candidates["_historical_merge"].eq("both")
    )

    candidates = candidates.drop(
        columns="_historical_merge"
    )

    zero_fill_columns = [
        "historical_games_played",
        "historical_stints_played",
        "historical_minutes",
        "historical_possessions",
    ]

    candidates[zero_fill_columns] = (
        candidates[zero_fill_columns]
        .fillna(0.0)
    )

    candidates[
        "historical_sample_size_category"
    ] = (
        candidates[
            "historical_sample_size_category"
        ]
        .fillna("Unobserved")
    )

    candidates["historical_confidence"] = (
        "Unobserved"
    )

    candidates.loc[
        candidates["historical_possessions"] > 0,
        "historical_confidence",
    ] = "Insufficient"

    candidates.loc[
        candidates["historical_possessions"] >= 25,
        "historical_confidence",
    ] = "Small sample"

    candidates.loc[
        candidates["historical_possessions"] >= 100,
        "historical_confidence",
    ] = "Moderate"

    candidates.loc[
        candidates["historical_possessions"] >= 250,
        "historical_confidence",
    ] = "Established"

    return candidates


def validate_candidates(
    candidates: pd.DataFrame,
    player_features: pd.DataFrame,
) -> None:
    expected_total = 0

    for _, team_frame in player_features.groupby(
        "team_id"
    ):
        expected_total += comb(
            len(team_frame),
            LINEUP_SIZE,
        )

    if len(candidates) != expected_total:
        raise ValueError(
            "Candidate count mismatch: "
            f"expected {expected_total}, "
            f"generated {len(candidates)}."
        )

    if not candidates["lineup_size"].eq(
        LINEUP_SIZE
    ).all():
        raise ValueError(
            "A candidate does not contain five players."
        )

    if not candidates[
        "available_player_count"
    ].eq(LINEUP_SIZE).all():
        raise ValueError(
            "A candidate contains an unavailable player."
        )

    if candidates.duplicated(
        ["team_id", "lineup_key"]
    ).any():
        raise ValueError(
            "Duplicate lineup candidates were generated."
        )

    component_columns = [
        "projected_offense_score",
        "projected_defense_score",
        "spacing_score",
        "turnover_risk_score",
        "lineup_ridge_apm",
        "mean_impact_reliability",
        "player_impact_projected_net_rating",
    ]

    if candidates[component_columns].isna().any().any():
        raise ValueError(
            "A candidate is missing optimization features."
        )

    qualifying_counts = (
        candidates[
            candidates["meets_core_constraints"]
        ]
        .groupby("team_abbreviation")
        .size()
    )

    for team in player_features[
        "team_abbreviation"
    ].unique():
        if int(qualifying_counts.get(team, 0)) == 0:
            raise ValueError(
                f"{team} has no lineups that satisfy "
                "the core constraints."
            )


def print_diagnostics(
    candidates: pd.DataFrame,
    player_features: pd.DataFrame,
) -> None:
    print("\nLineup candidate diagnostics")
    print("=" * 60)

    for team, team_players in (
        player_features.groupby(
            "team_abbreviation"
        )
    ):
        team_candidates = candidates[
            candidates["team_abbreviation"].eq(team)
        ]

        qualifying = team_candidates[
            team_candidates["meets_core_constraints"]
        ]

        observed = team_candidates[
            team_candidates["historically_observed"]
        ]

        observed_qualifying = qualifying[
            qualifying["historically_observed"]
        ]

        print(f"\n{team}")
        print(
            f"Available roster: {len(team_players)}"
        )
        print(
            f"All five-player combinations: "
            f"{len(team_candidates)}"
        )
        print(
            f"Core-constraint qualifiers: "
            f"{len(qualifying)}"
        )
        print(
            f"Historically observed candidates: "
            f"{len(observed)}"
        )
        print(
            f"Observed and core-qualified: "
            f"{len(observed_qualifying)}"
        )

        failure_counts = (
            team_candidates.loc[
                ~team_candidates[
                    "meets_core_constraints"
                ],
                "core_constraint_status",
            ]
            .value_counts()
        )

        print("\nConstraint failures:")
        if failure_counts.empty:
            print("NONE")
        else:
            print(failure_counts.to_string())

        top_impact = (
            qualifying.sort_values(
                [
                    "player_impact_projected_net_rating",
                    "mean_impact_reliability",
                ],
                ascending=[False, False],
            )
            .head(5)
        )

        print("\nTop five by player-impact projection:")
        print(
            top_impact[
                [
                    "player_names",
                    "primary_ball_handler_count",
                    "capable_shooter_count",
                    "player_impact_projected_net_rating",
                    "historically_observed",
                    "historical_possessions",
                ]
            ].to_string(index=False)
        )


def build_lineup_candidates() -> pd.DataFrame:
    player_features = load_player_features()
    history = load_lineup_history()

    candidates = generate_candidates(
        player_features
    )

    candidates = add_team_baselines(
        candidates,
        history,
    )

    candidates = add_historical_lineup_data(
        candidates,
        history,
    )

    validate_candidates(
        candidates,
        player_features,
    )

    candidates = candidates.sort_values(
        [
            "team_abbreviation",
            "meets_core_constraints",
            "player_impact_projected_net_rating",
            "lineup_key",
        ],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)

    float_columns = candidates.select_dtypes(
        include=["float64", "float32"]
    ).columns

    candidates[float_columns] = candidates[
        float_columns
    ].round(4)

    return candidates


def main() -> None:
    candidates = build_lineup_candidates()

    player_features = load_player_features()

    candidates.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print_diagnostics(
        candidates,
        player_features,
    )

    print(f"\nRows written: {len(candidates)}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()