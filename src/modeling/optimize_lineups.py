from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TEAM_ABBREVIATIONS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CANDIDATES_PATH = (
    PROCESSED_DIR / "lineup_candidates.csv"
)
LINEUP_EVIDENCE_PATH = (
    PROCESSED_DIR
    / "lineup_candidate_evidence.csv"
)

SCORED_OUTPUT_PATH = (
    PROCESSED_DIR / "lineup_scenario_scores.csv"
)
RECOMMENDATIONS_OUTPUT_PATH = (
    PROCESSED_DIR / "lineup_recommendations.csv"
)

DEFAULT_TOP_N = 10
BASE_SCENARIO_WEIGHT = 0.152318
HISTORICAL_EVIDENCE_WEIGHT = 0.597500
PAIR_CHEMISTRY_WEIGHT = 0.250182

COMPONENT_COLUMNS = [
    "projected_offense_score",
    "projected_defense_score",
    "spacing_score",
    "turnover_risk_score",
]

SCENARIOS = {
    "balanced": {
        "offense_weight": 0.35,
        "defense_weight": 0.35,
        "spacing_weight": 0.20,
        "turnover_weight": 0.10,
        "min_ball_handlers": 1,
        "min_shooters": 2,
        "min_guards": 1,
        "min_wings": 1,
        "min_bigs": 1,
        "max_bigs": 2,
    },
    "offensive": {
        "offense_weight": 0.55,
        "defense_weight": 0.20,
        "spacing_weight": 0.20,
        "turnover_weight": 0.05,
        "min_ball_handlers": 1,
        "min_shooters": 3,
        "min_guards": 1,
        "min_wings": 0,
        "min_bigs": 0,
        "max_bigs": 2,
    },
    "defensive": {
        "offense_weight": 0.20,
        "defense_weight": 0.60,
        "spacing_weight": 0.10,
        "turnover_weight": 0.10,
        "min_ball_handlers": 1,
        "min_shooters": 2,
        "min_guards": 1,
        "min_wings": 1,
        "min_bigs": 1,
        "max_bigs": 2,
    },
    "closing": {
        "offense_weight": 0.40,
        "defense_weight": 0.40,
        "spacing_weight": 0.15,
        "turnover_weight": 0.05,
        "min_ball_handlers": 2,
        "min_shooters": 3,
        "min_guards": 1,
        "min_wings": 1,
        "min_bigs": 0,
        "max_bigs": 1,
    },
    "small_ball": {
        "offense_weight": 0.40,
        "defense_weight": 0.30,
        "spacing_weight": 0.25,
        "turnover_weight": 0.05,
        "min_ball_handlers": 1,
        "min_shooters": 3,
        "min_guards": 1,
        "min_wings": 2,
        "min_bigs": 0,
        "max_bigs": 1,
    },
}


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


def load_candidates() -> pd.DataFrame:
    candidates = pd.read_csv(CANDIDATES_PATH)

    evidence = pd.read_csv(
        LINEUP_EVIDENCE_PATH,
        dtype={"lineup_key": str},
    )

    validate_columns(
        candidates,
        {
            "team_id",
            "team_abbreviation",
            "lineup_key",
            "player_names",
            "primary_ball_handler_count",
            "capable_shooter_count",
            "guard_count",
            "wing_count",
            "big_count",
            "meets_core_constraints",
            "projected_offense_score",
            "projected_defense_score",
            "spacing_score",
            "turnover_risk_score",
            "lineup_ridge_apm",
            "mean_impact_reliability",
            "player_impact_projected_net_rating",
            "historically_observed",
            "historical_possessions",
            "historical_production_rating",
        },
        "lineup_candidates",
    )

    validate_columns(
        evidence,
        {
            "team_id",
            "lineup_key",
            "historical_lineup_evidence",
            "historical_evidence_reliability",
            "pair_chemistry_score",
            "pair_evidence_reliability",
            "pair_coverage",
            "reliable_pair_count",
            "established_pair_count",
        },
        "lineup_candidate_evidence",
    )

    if evidence.duplicated(
        ["team_id", "lineup_key"]
    ).any():
        raise ValueError(
            "Duplicate lineup-evidence rows found."
        )

    candidates["meets_core_constraints"] = (
        normalize_boolean(
            candidates["meets_core_constraints"]
        )
    )

    candidates["historically_observed"] = (
        normalize_boolean(
            candidates["historically_observed"]
        )
    )

    evidence_columns = [
        "team_id",
        "lineup_key",
        "historical_lineup_evidence",
        "historical_evidence_reliability",
        "pair_chemistry_score",
        "pair_evidence_reliability",
        "pair_coverage",
        "reliable_pair_count",
        "established_pair_count",
    ]

    candidates = candidates.merge(
        evidence[evidence_columns],
        on=["team_id", "lineup_key"],
        how="left",
        validate="one_to_one",
    )

    required_evidence = [
        "historical_lineup_evidence",
        "historical_evidence_reliability",
        "pair_chemistry_score",
        "pair_evidence_reliability",
    ]

    if candidates[
        required_evidence
    ].isna().any().any():
        raise ValueError(
            "A lineup candidate is missing evidence."
        )

    candidates[
        "historical_reliability_adjusted_evidence"
    ] = (
        candidates[
            "historical_lineup_evidence"
        ]
        * candidates[
            "historical_evidence_reliability"
        ]
    )

    candidates = candidates[
        candidates["meets_core_constraints"]
    ].copy()

    if candidates.empty:
        raise ValueError(
            "No core-qualified candidates were found."
        )

    return candidates


def validate_scenario_configuration() -> None:
    for scenario, configuration in (
        SCENARIOS.items()
    ):
        weight_sum = (
            configuration["offense_weight"]
            + configuration["defense_weight"]
            + configuration["spacing_weight"]
            + configuration["turnover_weight"]
        )

        if not np.isclose(weight_sum, 1.0):
            raise ValueError(
                f"{scenario} weights sum to "
                f"{weight_sum}, not 1.0."
            )

        if (
            configuration["min_bigs"]
            > configuration["max_bigs"]
        ):
            raise ValueError(
                f"{scenario} has invalid big constraints."
            )


def z_score(
    values: pd.Series,
    winsorize: bool = False,
) -> pd.Series:
    values = values.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    median = values.median()

    if pd.isna(median):
        median = 0.0

    values = values.fillna(median)

    if winsorize:
        lower = values.quantile(0.025)
        upper = values.quantile(0.975)

        values = values.clip(
            lower=lower,
            upper=upper,
        )

    standard_deviation = values.std(ddof=0)

    if standard_deviation <= 0:
        return pd.Series(
            0.0,
            index=values.index,
        )

    return (
        values - values.mean()
    ) / standard_deviation


def standardize_components(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    candidates = candidates.copy()

    for component in COMPONENT_COLUMNS:
        output_column = f"{component}_z"

        candidates[output_column] = (
            candidates.groupby(
                "team_abbreviation"
            )[component]
            .transform(z_score)
        )

    candidates["historical_evidence_z"] = (
        candidates.groupby(
            "team_abbreviation"
        )[
            "historical_reliability_adjusted_evidence"
        ]
        .transform(
            lambda values: z_score(
                values,
                winsorize=True,
            )
        )
    )

    candidates["pair_chemistry_z"] = (
        candidates.groupby(
            "team_abbreviation"
        )["pair_chemistry_score"]
        .transform(z_score)
    )

    return candidates

def scenario_constraint_failures(
    row: pd.Series,
    configuration: dict,
) -> str:
    failures = []

    if (
        row["primary_ball_handler_count"]
        < configuration["min_ball_handlers"]
    ):
        failures.append(
            "insufficient_ball_handlers"
        )

    if (
        row["capable_shooter_count"]
        < configuration["min_shooters"]
    ):
        failures.append(
            "insufficient_shooters"
        )

    if (
        row["guard_count"]
        < configuration["min_guards"]
    ):
        failures.append("insufficient_guards")

    if (
        row["wing_count"]
        < configuration["min_wings"]
    ):
        failures.append("insufficient_wings")

    if (
        row["big_count"]
        < configuration["min_bigs"]
    ):
        failures.append("insufficient_bigs")

    if (
        row["big_count"]
        > configuration["max_bigs"]
    ):
        failures.append("too_many_bigs")

    if not failures:
        return "passes_scenario_constraints"

    return "|".join(failures)


def scenario_constraint_description(
    configuration: dict,
) -> str:
    return (
        f"handlers>={configuration['min_ball_handlers']};"
        f"shooters>={configuration['min_shooters']};"
        f"guards>={configuration['min_guards']};"
        f"wings>={configuration['min_wings']};"
        f"bigs={configuration['min_bigs']}-"
        f"{configuration['max_bigs']}"
    )


def score_scenarios(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    validate_scenario_configuration()

    standardized = standardize_components(
        candidates
    )

    scenario_frames = []

    for scenario, configuration in (
        SCENARIOS.items()
    ):
        scenario_frame = standardized.copy()

        scenario_frame["scenario"] = scenario

        scenario_frame[
            "scenario_constraint_status"
        ] = scenario_frame.apply(
            scenario_constraint_failures,
            axis=1,
            configuration=configuration,
        )

        scenario_frame[
            "meets_scenario_constraints"
        ] = scenario_frame[
            "scenario_constraint_status"
        ].eq("passes_scenario_constraints")

        scenario_frame["weighted_z_score"] = (
            configuration["offense_weight"]
            * scenario_frame[
                "projected_offense_score_z"
            ]
            + configuration["defense_weight"]
            * scenario_frame[
                "projected_defense_score_z"
            ]
            + configuration["spacing_weight"]
            * scenario_frame[
                "spacing_score_z"
            ]
            - configuration["turnover_weight"]
            * scenario_frame[
                "turnover_risk_score_z"
            ]
        )
        scenario_frame[
            "base_score_contribution"
        ] = (
            BASE_SCENARIO_WEIGHT
            * scenario_frame["weighted_z_score"]
        )

        scenario_frame[
            "historical_evidence_contribution"
        ] = (
            HISTORICAL_EVIDENCE_WEIGHT
            * scenario_frame["historical_evidence_z"]
        )

        scenario_frame[
            "pair_chemistry_contribution"
        ] = (
            PAIR_CHEMISTRY_WEIGHT
            * scenario_frame["pair_chemistry_z"]
        )

        scenario_frame[
            "evidence_adjusted_score"
        ] = (
            scenario_frame[
                "base_score_contribution"
            ]
            + scenario_frame[
                "historical_evidence_contribution"
            ]
            + scenario_frame[
                "pair_chemistry_contribution"
            ]
        )

        scenario_frame[
            "offense_weight"
        ] = configuration["offense_weight"]

        scenario_frame[
            "defense_weight"
        ] = configuration["defense_weight"]

        scenario_frame[
            "spacing_weight"
        ] = configuration["spacing_weight"]

        scenario_frame[
            "turnover_weight"
        ] = configuration["turnover_weight"]

        scenario_frame[
            "constraints_applied"
        ] = scenario_constraint_description(
            configuration
        )

        scenario_frame["lineup_score"] = np.nan
        scenario_frame["scenario_rank"] = np.nan

        valid_mask = scenario_frame[
            "meets_scenario_constraints"
        ]

        valid = scenario_frame[
            valid_mask
        ].copy()

        if valid.empty:
            raise ValueError(
                f"No candidates qualify for {scenario}."
            )

        valid["lineup_score"] = (
            valid.groupby(
            "team_abbreviation"
        )["evidence_adjusted_score"]
            .rank(
                method="average",
                pct=True,
            )
            * 100.0
        )

        valid = valid.sort_values(
            [
                "team_abbreviation",
                "evidence_adjusted_score",
                "player_impact_projected_net_rating",
                "mean_impact_reliability",
                "lineup_key",
            ],
            ascending=[
                True,
                False,
                False,
                False,
                True,
            ],
        )

        valid["scenario_rank"] = (
            valid.groupby(
                "team_abbreviation"
            )
            .cumcount()
            + 1
        )

        scenario_frame.loc[
            valid.index,
            "lineup_score",
        ] = valid["lineup_score"]

        scenario_frame.loc[
            valid.index,
            "scenario_rank",
        ] = valid["scenario_rank"]

        scenario_frames.append(scenario_frame)

    scored = pd.concat(
        scenario_frames,
        ignore_index=True,
    )

    scored["scenario_rank"] = (
        scored["scenario_rank"].astype("Int64")
    )

    float_columns = scored.select_dtypes(
        include=["float64", "float32"]
    ).columns

    scored[float_columns] = scored[
        float_columns
    ].round(4)

    return scored


def build_recommendations(
    scored: pd.DataFrame,
    top_n: int = DEFAULT_TOP_N,
) -> pd.DataFrame:
    recommendations = scored[
        scored["meets_scenario_constraints"]
        & scored["scenario_rank"].le(top_n)
    ].copy()

    recommendations = recommendations.sort_values(
        [
            "team_abbreviation",
            "scenario",
            "scenario_rank",
        ]
    ).reset_index(drop=True)

    if recommendations.empty:
        raise ValueError(
            "No lineup recommendations were generated."
        )

    return recommendations


def build_player_lookup(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    player_rows = []

    for slot in range(1, 6):
        id_column = f"player_{slot}_id"
        name_column = f"player_{slot}_name"

        if (
            id_column not in candidates.columns
            or name_column not in candidates.columns
        ):
            continue

        slot_players = candidates[
            [id_column, name_column]
        ].rename(
            columns={
                id_column: "player_id",
                name_column: "full_name",
            }
        )

        player_rows.append(slot_players)

    if not player_rows:
        raise ValueError(
            "Candidate data has no player slot columns."
        )

    lookup = (
        pd.concat(player_rows, ignore_index=True)
        .drop_duplicates("player_id")
        .sort_values("full_name")
        .reset_index(drop=True)
    )

    lookup["normalized_name"] = (
        lookup["full_name"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return lookup


def resolve_player(
    query: str,
    player_lookup: pd.DataFrame,
) -> int:
    query = str(query).strip()

    if query.isdigit():
        player_id = int(query)

        if player_id not in set(
            player_lookup["player_id"].astype(int)
        ):
            raise ValueError(
                f"Unknown player ID: {player_id}"
            )

        return player_id

    normalized = query.lower()

    exact = player_lookup[
        player_lookup["normalized_name"].eq(
            normalized
        )
    ]

    if len(exact) == 1:
        return int(exact["player_id"].iloc[0])

    partial = player_lookup[
        player_lookup["normalized_name"].str.contains(
            normalized,
            regex=False,
        )
    ]

    if len(partial) == 1:
        return int(partial["player_id"].iloc[0])

    if partial.empty:
        raise ValueError(
            f"No player matched: {query}"
        )

    names = ", ".join(
        partial["full_name"].astype(str)
    )

    raise ValueError(
        f"Ambiguous player query '{query}': {names}"
    )


def lineup_contains_player(
    lineup_keys: pd.Series,
    player_id: int,
) -> pd.Series:
    player_id = str(player_id)

    return lineup_keys.astype(str).apply(
        lambda lineup_key: player_id
        in lineup_key.split("-")
    )


def filtered_recommendations(
    scored: pd.DataFrame,
    team: str | None,
    scenario: str | None,
    excluded_players: list[str],
    required_players: list[str],
    top_n: int,
) -> pd.DataFrame:
    filtered = scored[
        scored["meets_scenario_constraints"]
    ].copy()

    if team:
        filtered = filtered[
            filtered["team_abbreviation"].eq(team)
        ]

    if scenario:
        filtered = filtered[
            filtered["scenario"].eq(scenario)
        ]

    player_lookup = build_player_lookup(
        scored
    )

    for query in excluded_players:
        player_id = resolve_player(
            query,
            player_lookup,
        )

        filtered = filtered[
            ~lineup_contains_player(
                filtered["lineup_key"],
                player_id,
            )
        ]

    for query in required_players:
        player_id = resolve_player(
            query,
            player_lookup,
        )

        filtered = filtered[
            lineup_contains_player(
                filtered["lineup_key"],
                player_id,
            )
        ]

    filtered = filtered.sort_values(
        [
    "team_abbreviation",
    "scenario",
    "evidence_adjusted_score",
    "player_impact_projected_net_rating",
    "mean_impact_reliability",
    "lineup_key",
        ],
        ascending=[
            True,
            True,
            False,
            False,
            False,
            True,
        ],
    )

    filtered["selection_rank"] = (
        filtered.groupby(
            ["team_abbreviation", "scenario"]
        )
        .cumcount()
        + 1
    )

    return filtered[
        filtered["selection_rank"].le(top_n)
    ].copy()


def print_diagnostics(
    scored: pd.DataFrame,
) -> None:
    print("\nScenario optimization diagnostics")
    print("=" * 70)

    qualifying_counts = (
        scored[
            scored["meets_scenario_constraints"]
        ]
        .groupby(
            ["team_abbreviation", "scenario"]
        )
        .size()
        .unstack(fill_value=0)
    )

    print("\nScenario-eligible candidate counts:")
    print(qualifying_counts.to_string())

    top = scored[
        scored["scenario_rank"].eq(1)
    ].copy()

    top = top.sort_values(
        ["team_abbreviation", "scenario"]
    )

    print("\nTop lineup for each scenario:")
    print(
        top[
            [
                "team_abbreviation",
                "scenario",
                "player_names",
                "lineup_score",
                "evidence_adjusted_score",
                "weighted_z_score",
                "historical_reliability_adjusted_evidence",
                "pair_chemistry_score",
                "pair_evidence_reliability",
                "projected_offense_score",
                "projected_defense_score",
                "spacing_score",
                "turnover_risk_score",
                "historically_observed",
                "historical_possessions",
            ]
        ].to_string(index=False)
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score and recommend five-player lineups."
        )
    )

    parser.add_argument(
        "--team",
        choices=TEAM_ABBREVIATIONS,
    )

    parser.add_argument(
        "--scenario",
        choices=sorted(SCENARIOS),
    )

    parser.add_argument(
        "--exclude-player",
        action="append",
        default=[],
        help=(
            "Player name or ID to exclude. "
            "May be supplied more than once."
        ),
    )

    parser.add_argument(
        "--require-player",
        action="append",
        default=[],
        help=(
            "Player name or ID to require. "
            "May be supplied more than once."
        ),
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()

    if arguments.top_n < 1:
        raise ValueError("--top-n must be positive.")

    candidates = load_candidates()
    scored = score_scenarios(candidates)
    # The public release freezes a separately versioned training-only blend.
    from src.modeling.build_lineup_release import read_benchmark, reweight_scores
    _, production_weights, _ = read_benchmark()
    scored = reweight_scores(scored, production_weights)

    recommendations = build_recommendations(
        scored,
        top_n=DEFAULT_TOP_N,
    )

    recommendations.to_csv(
        RECOMMENDATIONS_OUTPUT_PATH,
        index=False,
    )

    print_diagnostics(scored)

    if (
        arguments.team
        or arguments.scenario
        or arguments.exclude_player
        or arguments.require_player
    ):
        selected = filtered_recommendations(
            scored=scored,
            team=arguments.team,
            scenario=arguments.scenario,
            excluded_players=(
                arguments.exclude_player
            ),
            required_players=(
                arguments.require_player
            ),
            top_n=arguments.top_n,
        )

        print("\nFiltered recommendations:")
        print(
            selected[
                [
                    "team_abbreviation",
                    "scenario",
                    "selection_rank",
                    "player_names",
                    "lineup_score",
                    "evidence_adjusted_score",
                    "weighted_z_score",
                    "historically_observed",
                    "historical_possessions",
                ]
            ].to_string(index=False)
        )

    print(f"\nScored rows evaluated: {len(scored)}")
    print("Full current scores are stored in the prepared versioned model release.")
    print(
        f"Recommendation rows written: "
        f"{len(recommendations)}"
    )
    print(
        f"Saved: {RECOMMENDATIONS_OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
