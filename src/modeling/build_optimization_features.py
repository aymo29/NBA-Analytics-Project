from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH = PROCESSED_DIR / "player_optimization_features.csv"

from src.config import TEAM_ABBREVIATIONS

TARGET_TEAMS = tuple(TEAM_ABBREVIATIONS)

MIN_MINUTES = 200.0
MIN_THREE_POINT_ATTEMPTS = 50
MIN_THREE_POINT_ATTEMPTS_PER_36 = 3.5
MIN_SHRUNK_THREE_POINT_PERCENTAGE = 0.34
MIN_ASSISTS_PER_36 = 3.5
MIN_BALL_HANDLER_SCORE = 65.0

THREE_POINT_PRIOR_ATTEMPTS = 100.0
IMPACT_PRIOR_POSSESSIONS = 500.0
DEFAULT_AVAILABILITY_DAYS = 45
MIN_RAW_THREE_POINT_PERCENTAGE = 0.33

POSITION_GROUP_OVERRIDES = {
    # Houston Rockets
    1630224: "G",       # Jalen Green
    1630578: "C",       # Alperen Sengun
    1628415: "F",       # Dillon Brooks
    1641708: "G-F",     # Amen Thompson
    1627832: "G",       # Fred VanVleet
    1631095: "F-C",     # Jabari Smith Jr.
    1631106: "F",       # Tari Eason
    1641715: "F",       # Cam Whitmore
    203500: "C",        # Steven Adams
    1628988: "G",       # Aaron Holiday
    1642263: "G",       # Reed Sheppard
    1630256: "F",       # Jae'Sean Tate
    1629111: "C",       # Jock Landale
    201145: "F-C",      # Jeff Green
    1631466: "F",       # Nate Williams
    1642368: "C",       # N'Faly Dante
    1629098: "F",       # Jack McVeigh
    1631223: "F",       # David Roddy

    # Oklahoma City Thunder
    1628983: "G",       # Shai Gilgeous-Alexander
    1631114: "G-F",     # Jalen Williams
    1629652: "G-F",     # Luguentz Dort
    1641717: "G",       # Cason Wallace
    1630598: "G-F",     # Aaron Wiggins
    1630198: "G",       # Isaiah Joe
    1628392: "C",       # Isaiah Hartenstein
    1629026: "F",       # Kenrich Williams
    1627936: "G",       # Alex Caruso
    1631096: "F-C",     # Chet Holmgren
    1631119: "C",       # Jaylin Williams
    1642349: "G",       # Ajay Mitchell
    1641794: "F",       # Dillon Jones
    1631172: "F",       # Ousmane Dieng
    1642382: "C",       # Branden Carlson
    1641745: "G",       # Adam Flagler
    1642505: "F",       # Alex Ducas
    1642502: "F",       # Malevy Leons
    1642024: "F-C",     # Alex Reese
}

PRIMARY_BALL_HANDLER_IDS = {
    # Houston
    1627832,  # Fred VanVleet
    1641708,  # Amen Thompson
    1628988,  # Aaron Holiday
    1642263,  # Reed Sheppard

    # Oklahoma City
    1628983,  # Shai Gilgeous-Alexander
    1631114,  # Jalen Williams
    1641717,  # Cason Wallace
    1642349,  # Ajay Mitchell
}

def validate_columns(
    frame: pd.DataFrame,
    required_columns: set[str],
    frame_name: str,
) -> None:
    missing = required_columns.difference(frame.columns)

    if missing:
        raise ValueError(
            f"{frame_name} is missing required columns: {sorted(missing)}"
        )


def safe_divide(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator.div(denominator)


def modal_position(values: pd.Series) -> str:
    cleaned = values.fillna("").astype(str).str.strip()
    cleaned = cleaned[cleaned.ne("")]

    if cleaned.empty:
        return "UNKNOWN"

    modes = cleaned.mode()
    return str(modes.iloc[0])


def position_group(position: str) -> str:
    position = str(position).upper()

    groups = [
        label
        for label in ("G", "F", "C")
        if label in position
    ]

    if not groups:
        return "UNKNOWN"

    return "-".join(groups)


def eligible_team_percentile(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    result = pd.Series(np.nan, index=frame.index, dtype=float)

    for _, team_frame in frame.groupby("team_id"):
        eligible = team_frame[
            team_frame["is_eligible_for_optimization"]
        ]

        if eligible.empty:
            continue

        values = eligible[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )

        median = values.median()

        if pd.isna(median):
            median = 0.0

        values = values.fillna(median)

        result.loc[eligible.index] = values.rank(
            method="average",
            pct=True,
        )

    return result


def load_inputs() -> dict[str, pd.DataFrame]:
    inputs = {
        "boxscores": pd.read_csv(
            RAW_DIR / "player_game_boxscores.csv"
        ),
        "game_teams": pd.read_csv(
            RAW_DIR / "game_teams.csv"
        ),
        "players": pd.read_csv(
            RAW_DIR / "players.csv"
        ),
        "teams": pd.read_csv(
            RAW_DIR / "teams.csv"
        ),
        "shots": pd.read_csv(
            RAW_DIR / "shots.csv"
        ),
        "shot_expected_values": pd.read_csv(
            RAW_DIR / "shot_expected_values.csv"
        ),
        "player_impact": pd.read_csv(
            PROCESSED_DIR / "player_impact_metrics.csv"
        ),
    }

    validate_columns(
        inputs["boxscores"],
        {
            "game_id",
            "team_id",
            "player_id",
            "starter",
            "position",
            "minutes",
            "points",
            "field_goals_attempted",
            "three_pointers_made",
            "three_pointers_attempted",
            "free_throws_attempted",
            "assists",
            "steals",
            "blocks",
            "turnovers",
        },
        "player_game_boxscores",
    )

    validate_columns(
        inputs["player_impact"],
        {
            "team_id",
            "player_id",
            "possessions",
            "on_offensive_rating_swing",
            "on_defensive_rating_swing",
            "on_off_net_rating_swing",
            "ridge_apm",
            "sign_consistency",
            "meets_threshold",
        },
        "player_impact_metrics",
    )

    return inputs


def aggregate_boxscores(
    boxscores: pd.DataFrame,
    game_teams: pd.DataFrame,
    target_team_ids: set[int],
) -> pd.DataFrame:
    boxscores = boxscores[
        boxscores["team_id"].isin(target_team_ids)
    ].copy()

    numeric_columns = [
        "minutes",
        "points",
        "field_goals_attempted",
        "three_pointers_made",
        "three_pointers_attempted",
        "free_throws_attempted",
        "assists",
        "steals",
        "blocks",
        "turnovers",
    ]

    for column in numeric_columns:
        boxscores[column] = pd.to_numeric(
            boxscores[column],
            errors="coerce",
        ).fillna(0.0)

    boxscores = boxscores[boxscores["minutes"] > 0].copy()

    boxscores["starter"] = (
        boxscores["starter"]
        .astype(str)
        .str.lower()
        .isin({"true", "1", "yes"})
    )

    summary = (
        boxscores.groupby(
            ["team_id", "player_id"],
            as_index=False,
        )
        .agg(
            games=("game_id", "nunique"),
            starts=("starter", "sum"),
            minutes=("minutes", "sum"),
            points=("points", "sum"),
            field_goals_attempted=(
                "field_goals_attempted",
                "sum",
            ),
            three_pointers_made=(
                "three_pointers_made",
                "sum",
            ),
            three_pointers_attempted=(
                "three_pointers_attempted",
                "sum",
            ),
            free_throws_attempted=(
                "free_throws_attempted",
                "sum",
            ),
            assists=("assists", "sum"),
            steals=("steals", "sum"),
            blocks=("blocks", "sum"),
            turnovers=("turnovers", "sum"),
        )
    )

    positions = (
        boxscores.groupby(["team_id", "player_id"])["position"]
        .apply(modal_position)
        .rename("position")
        .reset_index()
    )

    game_dates = game_teams[
        game_teams["team_id"].isin(target_team_ids)
    ][["game_id", "team_id", "game_date"]].copy()

    game_dates["game_date"] = pd.to_datetime(
        game_dates["game_date"]
    )

    game_dates = game_dates.drop_duplicates(
        ["game_id", "team_id"]
    )

    appearances = (
        boxscores[
            ["game_id", "team_id", "player_id"]
        ]
        .drop_duplicates()
        .merge(
            game_dates,
            on=["game_id", "team_id"],
            how="left",
            validate="many_to_one",
        )
    )

    last_appearance = (
        appearances.groupby(
            ["team_id", "player_id"],
            as_index=False,
        )
        .agg(last_game_date=("game_date", "max"))
    )

    team_last_game = (
        game_dates.groupby("team_id", as_index=False)
        .agg(team_last_game_date=("game_date", "max"))
    )

    summary = (
        summary.merge(
            positions,
            on=["team_id", "player_id"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            last_appearance,
            on=["team_id", "player_id"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            team_last_game,
            on="team_id",
            how="left",
            validate="many_to_one",
        )
    )

    summary["days_since_last_appearance"] = (
        summary["team_last_game_date"]
        - summary["last_game_date"]
    ).dt.days

    return summary


def aggregate_shooting_value(
    shots: pd.DataFrame,
    expected_values: pd.DataFrame,
    target_team_ids: set[int],
) -> pd.DataFrame:
    shots = shots[
        shots["team_id"].isin(target_team_ids)
    ].copy()

    modeled = shots.merge(
        expected_values[
            ["game_id", "event_number", "expected_points"]
        ].drop_duplicates(["game_id", "event_number"]),
        on=["game_id", "event_number"],
        how="left",
        validate="many_to_one",
    )

    modeled = modeled[
        modeled["expected_points"].notna()
    ].copy()

    modeled["actual_points"] = (
        modeled["shot_made"] * modeled["points_value"]
    )

    summary = (
        modeled.groupby(
            ["team_id", "player_id"],
            as_index=False,
        )
        .agg(
            modeled_shot_attempts=(
                "event_number",
                "count",
            ),
            actual_shot_points=(
                "actual_points",
                "sum",
            ),
            expected_shot_points=(
                "expected_points",
                "sum",
            ),
        )
    )

    summary["shooting_points_over_expected"] = (
        summary["actual_shot_points"]
        - summary["expected_shot_points"]
    )

    summary["shooting_over_expected_per_100_attempts"] = (
        100.0
        * safe_divide(
            summary["shooting_points_over_expected"],
            summary["modeled_shot_attempts"],
        )
    )

    return summary


def build_features(
    inputs: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    if inputs is None:
        inputs = load_inputs()

    teams = inputs["teams"].copy()
    target_teams = teams[
        teams["abbreviation"].isin(TARGET_TEAMS)
    ].copy()

    if set(target_teams["abbreviation"]) != set(TARGET_TEAMS):
        raise ValueError(
            f"Could not find all configured target teams: {TARGET_TEAMS}"
        )

    target_team_ids = set(
        target_teams["team_id"].astype(int)
    )

    features = aggregate_boxscores(
        inputs["boxscores"],
        inputs["game_teams"],
        target_team_ids,
    )

    features = features.merge(
        inputs["players"][["player_id", "full_name"]],
        on="player_id",
        how="left",
        validate="many_to_one",
    )

    features = features.merge(
        target_teams[
            ["team_id", "team_name", "abbreviation"]
        ].rename(
            columns={
                "abbreviation": "team_abbreviation",
            }
        ),
        on="team_id",
        how="left",
        validate="many_to_one",
    )

    shooting_value = aggregate_shooting_value(
        inputs["shots"],
        inputs["shot_expected_values"],
        target_team_ids,
    )

    features = features.merge(
        shooting_value,
        on=["team_id", "player_id"],
        how="left",
        validate="one_to_one",
    )

    impact_columns = [
        "team_id",
        "player_id",
        "possessions",
        "on_offensive_rating_swing",
        "on_defensive_rating_swing",
        "on_off_net_rating_swing",
        "ridge_apm",
        "sign_consistency",
        "meets_threshold",
    ]

    impact = inputs["player_impact"][impact_columns].copy()

    impact = impact.rename(
        columns={
            "possessions": "impact_possessions",
            "meets_threshold": "impact_meets_threshold",
        }
    )

    impact["impact_meets_threshold"] = (
        impact["impact_meets_threshold"]
        .astype(str)
        .str.lower()
        .isin({"true", "1", "yes"})
    )

    features = features.merge(
        impact,
        on=["team_id", "player_id"],
        how="left",
        validate="one_to_one",
    )

    features["impact_data_available"] = (
        features["ridge_apm"].notna()
    )

    fill_zero_columns = [
        "modeled_shot_attempts",
        "actual_shot_points",
        "expected_shot_points",
        "shooting_points_over_expected",
        "shooting_over_expected_per_100_attempts",
        "impact_possessions",
        "on_offensive_rating_swing",
        "on_defensive_rating_swing",
        "on_off_net_rating_swing",
        "ridge_apm",
        "sign_consistency",
    ]

    features[fill_zero_columns] = features[
        fill_zero_columns
    ].fillna(0.0)

    features["impact_meets_threshold"] = (
        features["impact_meets_threshold"]
        .fillna(False)
        .astype(bool)
    )

    features["starter_rate"] = safe_divide(
        features["starts"],
        features["games"],
    )

    features["points_per_36"] = (
        36.0
        * safe_divide(
            features["points"],
            features["minutes"],
        )
    )

    features["assists_per_36"] = (
        36.0
        * safe_divide(
            features["assists"],
            features["minutes"],
        )
    )

    features["steals_per_36"] = (
        36.0
        * safe_divide(
            features["steals"],
            features["minutes"],
        )
    )

    features["blocks_per_36"] = (
        36.0
        * safe_divide(
            features["blocks"],
            features["minutes"],
        )
    )

    features["turnovers_per_36"] = (
        36.0
        * safe_divide(
            features["turnovers"],
            features["minutes"],
        )
    )

    features["assist_to_turnover_ratio"] = safe_divide(
        features["assists"],
        features["turnovers"].clip(lower=1.0),
    )

    features["three_point_percentage"] = safe_divide(
        features["three_pointers_made"],
        features["three_pointers_attempted"],
    ).fillna(0.0)

    features["three_point_attempts_per_36"] = (
        36.0
        * safe_divide(
            features["three_pointers_attempted"],
            features["minutes"],
        )
    )

    three_point_prior = safe_divide(
        pd.Series(
            [features["three_pointers_made"].sum()]
        ),
        pd.Series(
            [features["three_pointers_attempted"].sum()]
        ),
    ).iloc[0]

    features["shrunk_three_point_percentage"] = (
        features["three_pointers_made"]
        + THREE_POINT_PRIOR_ATTEMPTS * three_point_prior
    ) / (
        features["three_pointers_attempted"]
        + THREE_POINT_PRIOR_ATTEMPTS
    )

    turnover_opportunities = (
        features["field_goals_attempted"]
        + 0.44 * features["free_throws_attempted"]
        + features["turnovers"]
    )

    features["turnover_rate_proxy"] = safe_divide(
        features["turnovers"],
        turnover_opportunities,
    ).fillna(0.0)

    features["impact_reliability"] = safe_divide(
        features["impact_possessions"],
        features["impact_possessions"]
        + IMPACT_PRIOR_POSSESSIONS,
    ).fillna(0.0)

    features["offensive_impact_projection"] = (
        features["on_offensive_rating_swing"]
        .clip(lower=-20.0, upper=20.0)
        * features["impact_reliability"]
    )

    features["defensive_impact_projection"] = (
        features["on_defensive_rating_swing"]
        .clip(lower=-20.0, upper=20.0)
        * features["impact_reliability"]
    )

    features["position_group"] = features.apply(
    lambda row: POSITION_GROUP_OVERRIDES.get(
        int(row["player_id"]),
        position_group(row["position"]),
    ),
    axis=1,
)

    features["is_guard"] = features[
        "position_group"
    ].str.contains("G", na=False)

    features["is_wing"] = features[
        "position_group"
    ].str.contains("F", na=False)

    features["is_big"] = features[
        "position_group"
    ].str.contains("C", na=False)

    features["is_eligible_for_optimization"] = (
        features["minutes"].ge(MIN_MINUTES)
        & features["impact_data_available"]
        & features["impact_meets_threshold"]
    )

    features["is_available"] = (
        features["is_eligible_for_optimization"]
        & features["days_since_last_appearance"]
        .fillna(9999)
        .le(DEFAULT_AVAILABILITY_DAYS)
    )
    # Restrict traded players to their most recently observed team in this
    # input period. Training builds use only the training-period appearances.
    latest_appearance = features.groupby("player_id")["last_game_date"].transform("max")
    features["is_available"] &= features["last_game_date"].eq(latest_appearance)

    percentile_columns = {
        "assist_rate_percentile": "assists_per_36",
        "assist_turnover_percentile": (
            "assist_to_turnover_ratio"
        ),
        "three_point_efficiency_percentile": (
            "shrunk_three_point_percentage"
        ),
        "three_point_volume_percentile": (
            "three_point_attempts_per_36"
        ),
        "turnover_frequency_percentile": (
            "turnovers_per_36"
        ),
        "turnover_rate_percentile": (
            "turnover_rate_proxy"
        ),
        "offensive_impact_percentile": (
            "offensive_impact_projection"
        ),
        "defensive_impact_percentile": (
            "defensive_impact_projection"
        ),
        "shooting_value_percentile": (
            "shooting_over_expected_per_100_attempts"
        ),
        "scoring_volume_percentile": "points_per_36",
        "steal_percentile": "steals_per_36",
        "block_percentile": "blocks_per_36",
    }

    for output_column, source_column in (
        percentile_columns.items()
    ):
        features[output_column] = eligible_team_percentile(
            features,
            source_column,
        )

    features["ball_handler_score"] = 100.0 * (
        0.70 * features["assist_rate_percentile"]
        + 0.30
        * features["assist_turnover_percentile"]
    )

    features["spacing_score"] = 100.0 * (
        0.60
        * features["three_point_efficiency_percentile"]
        + 0.40
        * features["three_point_volume_percentile"]
    )

    features["turnover_risk_score"] = 100.0 * (
        0.50
        * features["turnover_frequency_percentile"]
        + 0.50
        * features["turnover_rate_percentile"]
    )

    features["projected_offense_score"] = 100.0 * (
        0.45
        * features["offensive_impact_percentile"]
        + 0.20
        * features["shooting_value_percentile"]
        + 0.20
        * features["scoring_volume_percentile"]
        + 0.15
        * features["assist_rate_percentile"]
    )

    features["projected_defense_score"] = 100.0 * (
        0.70
        * features["defensive_impact_percentile"]
        + 0.15
        * features["steal_percentile"]
        + 0.15
        * features["block_percentile"]
    )

    features["data_driven_ball_handler_candidate"] = (
        features["is_eligible_for_optimization"]
        & features["assists_per_36"].ge(
            MIN_ASSISTS_PER_36
        )
        & features["ball_handler_score"].ge(
            MIN_BALL_HANDLER_SCORE
        )
    )

    features["is_primary_ball_handler"] = (
        features["is_eligible_for_optimization"]
        & (features["player_id"].isin(PRIMARY_BALL_HANDLER_IDS)
           | features["data_driven_ball_handler_candidate"])
    )

    features["is_capable_shooter"] = (
    features["is_eligible_for_optimization"]
    & features["three_pointers_attempted"].ge(
        MIN_THREE_POINT_ATTEMPTS
    )
    & features["three_point_attempts_per_36"].ge(
        MIN_THREE_POINT_ATTEMPTS_PER_36
    )
    & features["three_point_percentage"].ge(
        MIN_RAW_THREE_POINT_PERCENTAGE
    )
    & features[
        "shrunk_three_point_percentage"
    ].ge(
        MIN_SHRUNK_THREE_POINT_PERCENTAGE
    )
)

    score_columns = [
        "ball_handler_score",
        "spacing_score",
        "turnover_risk_score",
        "projected_offense_score",
        "projected_defense_score",
    ]

    for column in score_columns:
        valid = features[column].dropna()

        if not valid.between(0.0, 100.0).all():
            raise ValueError(
                f"{column} contains values outside 0–100."
            )

    if features.duplicated(
        ["team_id", "player_id"]
    ).any():
        raise ValueError(
            "Duplicate team-player rows were generated."
        )

    features = features.sort_values(
        [
            "team_abbreviation",
            "is_eligible_for_optimization",
            "minutes",
        ],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    float_columns = features.select_dtypes(
        include=["float64", "float32"]
    ).columns

    features[float_columns] = features[
        float_columns
    ].round(4)

    return features


def print_diagnostics(features: pd.DataFrame) -> None:
    print("\nPlayer optimization feature diagnostics")
    print("=" * 50)

    for team, team_frame in features.groupby(
        "team_abbreviation"
    ):
        eligible = team_frame[
            team_frame["is_eligible_for_optimization"]
        ]

        available = eligible[eligible["is_available"]]

        handlers = eligible[
            eligible["is_primary_ball_handler"]
        ]["full_name"].tolist()

        shooters = eligible[
            eligible["is_capable_shooter"]
        ]["full_name"].tolist()

        unknown_positions = eligible[
            eligible["position_group"].eq("UNKNOWN")
        ]["full_name"].tolist()

        print(f"\n{team}")
        print(f"Eligible players: {len(eligible)}")
        print(f"Default available players: {len(available)}")
        print(
            "Primary ball handlers: "
            + (", ".join(handlers) if handlers else "NONE")
        )
        print(
            "Capable shooters: "
            + (", ".join(shooters) if shooters else "NONE")
        )
        print(
            "Unknown positions: "
            + (
                ", ".join(unknown_positions)
                if unknown_positions
                else "NONE"
            )
        )

        print("\nTop projected offense:")
        print(
            eligible.nlargest(
                5,
                "projected_offense_score",
            )[
                [
                    "full_name",
                    "projected_offense_score",
                ]
            ].to_string(index=False)
        )

        print("\nTop projected defense:")
        print(
            eligible.nlargest(
                5,
                "projected_defense_score",
            )[
                [
                    "full_name",
                    "projected_defense_score",
                ]
            ].to_string(index=False)
        )


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    features = build_features()
    features.to_csv(OUTPUT_PATH, index=False)

    print_diagnostics(features)

    print(f"\nRows written: {len(features)}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
