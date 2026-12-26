from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PAIR_METRICS_PATH = (
    PROCESSED_DIR / "teammate_pair_metrics.csv"
)
LINEUP_CANDIDATES_PATH = (
    PROCESSED_DIR / "lineup_candidates.csv"
)

PAIR_EVIDENCE_OUTPUT_PATH = (
    PROCESSED_DIR / "teammate_pair_evidence.csv"
)
LINEUP_EVIDENCE_OUTPUT_PATH = (
    PROCESSED_DIR / "lineup_candidate_evidence.csv"
)

PAIR_SHRINKAGE_K = 250.0
PAIR_COUNT_PER_LINEUP = 10
QUALIFYING_PAIR_POSSESSIONS = 100.0
ESTABLISHED_PAIR_POSSESSIONS = 250.0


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


def parse_lineup_key(
    lineup_key: str,
) -> list[int]:
    player_ids = [
        int(player_id)
        for player_id
        in str(lineup_key).split("-")
    ]

    if len(player_ids) != 5:
        raise ValueError(
            f"Invalid lineup key: {lineup_key}"
        )

    if len(set(player_ids)) != 5:
        raise ValueError(
            f"Duplicate player in lineup: {lineup_key}"
        )

    return sorted(player_ids)


def load_inputs() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    pairs = pd.read_csv(PAIR_METRICS_PATH)

    candidates = pd.read_csv(
        LINEUP_CANDIDATES_PATH,
        dtype={"lineup_key": str},
    )

    validate_columns(
        pairs,
        {
            "team_id",
            "team_abbreviation",
            "player_id_a",
            "player_id_b",
            "player_a",
            "player_b",
            "games",
            "stints",
            "possessions",
            "offensive_rating",
            "defensive_rating",
            "net_rating",
        },
        "teammate_pair_metrics",
    )

    validate_columns(
        candidates,
        {
            "team_id",
            "team_abbreviation",
            "lineup_key",
            "player_names",
            "meets_core_constraints",
            "team_net_rating",
            "historically_observed",
            "historical_possessions",
            "historical_shrinkage_weight",
            "historical_production_rating_vs_team",
        },
        "lineup_candidates",
    )

    candidates["historically_observed"] = (
        normalize_boolean(
            candidates["historically_observed"]
        )
    )

    candidates["meets_core_constraints"] = (
        normalize_boolean(
            candidates["meets_core_constraints"]
        )
    )

    return pairs, candidates


def add_pair_sample_category(
    possessions: pd.Series,
) -> pd.Series:
    return pd.cut(
        possessions,
        bins=[
            -np.inf,
            25.0,
            100.0,
            250.0,
            np.inf,
        ],
        labels=[
            "Insufficient",
            "Small sample",
            "Moderate",
            "Established",
        ],
        right=False,
    ).astype(str)


def build_pair_evidence(
    pairs: pd.DataFrame,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    team_baselines = (
        candidates.groupby(
            ["team_id", "team_abbreviation"],
            as_index=False,
        )
        .agg(
            team_net_rating=(
                "team_net_rating",
                "first",
            )
        )
    )

    pair_evidence = pairs.merge(
        team_baselines,
        on=["team_id", "team_abbreviation"],
        how="left",
        validate="many_to_one",
    )

    if pair_evidence[
        "team_net_rating"
    ].isna().any():
        raise ValueError(
            "A teammate pair is missing its team baseline."
        )

    pair_evidence[
        "pair_net_rating_vs_team"
    ] = (
        pair_evidence["net_rating"]
        - pair_evidence["team_net_rating"]
    )

    pair_evidence[
        "pair_shrinkage_weight"
    ] = (
        pair_evidence["possessions"]
        / (
            pair_evidence["possessions"]
            + PAIR_SHRINKAGE_K
        )
    )

    pair_evidence[
        "pair_shrunk_net_rating_vs_team"
    ] = (
        pair_evidence[
            "pair_shrinkage_weight"
        ]
        * pair_evidence[
            "pair_net_rating_vs_team"
        ]
    )

    # A pair can share a zero-possession stint in a training block. It has
    # no observed rating and contributes the team prior with zero reliability.
    zero_exposure = pair_evidence["possessions"].eq(0)
    if pair_evidence["possessions"].lt(0).any() or not np.isfinite(pair_evidence["possessions"]).all():
        raise ValueError("Pair possessions must be finite and nonnegative.")
    if not np.isfinite(pair_evidence.loc[~zero_exposure, "net_rating"]).all():
        raise ValueError("A positive-possession pair is missing its observed rating.")
    pair_evidence.loc[zero_exposure, "pair_shrunk_net_rating_vs_team"] = 0.0

    pair_evidence[
        "pair_shrunk_net_rating"
    ] = (
        pair_evidence["team_net_rating"]
        + pair_evidence[
            "pair_shrunk_net_rating_vs_team"
        ]
    )

    pair_evidence["pair_sample_category"] = (
        add_pair_sample_category(
            pair_evidence["possessions"]
        )
    )

    pair_evidence[
        "qualifies_as_reliable_pair"
    ] = pair_evidence["possessions"].ge(
        QUALIFYING_PAIR_POSSESSIONS
    )

    pair_evidence[
        "is_established_pair"
    ] = pair_evidence["possessions"].ge(
        ESTABLISHED_PAIR_POSSESSIONS
    )

    float_columns = pair_evidence.select_dtypes(
        include=["float64", "float32"]
    ).columns

    pair_evidence[float_columns] = (
        pair_evidence[float_columns].round(4)
    )

    return pair_evidence.sort_values(
        [
            "team_abbreviation",
            "pair_shrunk_net_rating_vs_team",
        ],
        ascending=[True, False],
    ).reset_index(drop=True)


def build_pair_lookup(
    pair_evidence: pd.DataFrame,
) -> dict:
    lookup = {}

    for row in pair_evidence.itertuples(
        index=False
    ):
        key = (
            int(row.team_id),
            int(row.player_id_a),
            int(row.player_id_b),
        )

        if key in lookup:
            raise ValueError(
                f"Duplicate pair key: {key}"
            )

        lookup[key] = {
            "possessions": float(
                row.possessions
            ),
            "shrinkage_weight": float(
                row.pair_shrinkage_weight
            ),
            "shrunk_net_rating_vs_team": float(
                row.pair_shrunk_net_rating_vs_team
            ),
            "qualifies": bool(
                row.qualifies_as_reliable_pair
            ),
            "established": bool(
                row.is_established_pair
            ),
        }

    return lookup


def build_candidate_evidence(
    candidates: pd.DataFrame,
    pair_evidence: pd.DataFrame,
) -> pd.DataFrame:
    pair_lookup = build_pair_lookup(
        pair_evidence
    )

    evidence_rows = []

    for candidate in candidates.itertuples(
        index=False
    ):
        team_id = int(candidate.team_id)

        player_ids = parse_lineup_key(
            candidate.lineup_key
        )

        lineup_pairs = list(
            combinations(player_ids, 2)
        )

        if len(lineup_pairs) != (
            PAIR_COUNT_PER_LINEUP
        ):
            raise ValueError(
                "A five-player lineup did not produce "
                "exactly ten teammate pairs."
            )

        pair_possessions = []
        pair_weights = []
        pair_values = []
        observed_values = []

        reliable_pair_count = 0
        established_pair_count = 0
        observed_pair_count = 0

        for player_a, player_b in lineup_pairs:
            key = (
                team_id,
                int(player_a),
                int(player_b),
            )

            pair = pair_lookup.get(key)

            if pair is None:
                pair_possessions.append(0.0)
                pair_weights.append(0.0)
                pair_values.append(0.0)
                continue

            observed_pair_count += 1

            possessions = pair["possessions"]
            weight = pair["shrinkage_weight"]
            value = (
                pair[
                    "shrunk_net_rating_vs_team"
                ]
            )

            pair_possessions.append(possessions)
            pair_weights.append(weight)
            pair_values.append(value)
            observed_values.append(value)

            reliable_pair_count += int(
                pair["qualifies"]
            )

            established_pair_count += int(
                pair["established"]
            )

        historical_evidence = (
            candidate
            .historical_production_rating_vs_team
        )

        if pd.isna(historical_evidence):
            historical_evidence = 0.0

        historical_reliability = (
            candidate.historical_shrinkage_weight
        )

        if pd.isna(historical_reliability):
            historical_reliability = 0.0

        evidence_rows.append(
            {
                "team_id": team_id,
                "team_abbreviation": (
                    candidate.team_abbreviation
                ),
                "lineup_key": (
                    candidate.lineup_key
                ),
                "player_names": (
                    candidate.player_names
                ),
                "meets_core_constraints": bool(
                    candidate
                    .meets_core_constraints
                ),
                "historically_observed": bool(
                    candidate
                    .historically_observed
                ),
                "historical_possessions": float(
                    candidate
                    .historical_possessions
                ),
                "historical_lineup_evidence": (
                    float(historical_evidence)
                ),
                "historical_evidence_reliability": (
                    float(historical_reliability)
                ),
                "total_possible_pairs": (
                    PAIR_COUNT_PER_LINEUP
                ),
                "observed_pair_count": (
                    observed_pair_count
                ),
                "reliable_pair_count": (
                    reliable_pair_count
                ),
                "established_pair_count": (
                    established_pair_count
                ),
                "pair_coverage": (
                    observed_pair_count
                    / PAIR_COUNT_PER_LINEUP
                ),
                "reliable_pair_coverage": (
                    reliable_pair_count
                    / PAIR_COUNT_PER_LINEUP
                ),
                "established_pair_coverage": (
                    established_pair_count
                    / PAIR_COUNT_PER_LINEUP
                ),
                "total_pair_possessions": float(
                    sum(pair_possessions)
                ),
                "mean_pair_possessions": float(
                    np.mean(pair_possessions)
                ),
                "minimum_pair_possessions": float(
                    min(pair_possessions)
                ),
                "maximum_pair_possessions": float(
                    max(pair_possessions)
                ),
                "pair_evidence_reliability": float(
                    np.mean(pair_weights)
                ),
                "pair_chemistry_score": float(
                    np.mean(pair_values)
                ),
                "observed_pair_chemistry_score": (
                    float(
                        np.mean(observed_values)
                    )
                    if observed_values
                    else 0.0
                ),
                "minimum_pair_chemistry": float(
                    min(pair_values)
                ),
                "maximum_pair_chemistry": float(
                    max(pair_values)
                ),
            }
        )

    evidence = pd.DataFrame(evidence_rows)

    float_columns = evidence.select_dtypes(
        include=["float64", "float32"]
    ).columns

    evidence[float_columns] = evidence[
        float_columns
    ].round(4)

    return evidence.sort_values(
        [
            "team_abbreviation",
            "pair_chemistry_score",
            "lineup_key",
        ],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def validate_outputs(
    pairs: pd.DataFrame,
    pair_evidence: pd.DataFrame,
    candidates: pd.DataFrame,
    lineup_evidence: pd.DataFrame,
) -> None:
    if len(pair_evidence) != len(pairs):
        raise ValueError(
            "Pair evidence row count changed."
        )

    if pair_evidence.duplicated(
        [
            "team_id",
            "player_id_a",
            "player_id_b",
        ]
    ).any():
        raise ValueError(
            "Duplicate teammate-pair evidence rows."
        )

    if len(lineup_evidence) != len(candidates):
        raise ValueError(
            "Candidate evidence row count changed."
        )

    if lineup_evidence.duplicated(
        ["team_id", "lineup_key"]
    ).any():
        raise ValueError(
            "Duplicate candidate-evidence rows."
        )

    if not lineup_evidence[
        "total_possible_pairs"
    ].eq(PAIR_COUNT_PER_LINEUP).all():
        raise ValueError(
            "A candidate does not have ten pairs."
        )

    coverage_columns = [
        "pair_coverage",
        "reliable_pair_coverage",
        "established_pair_coverage",
        "pair_evidence_reliability",
        "historical_evidence_reliability",
    ]

    for column in coverage_columns:
        if not lineup_evidence[
            column
        ].between(0.0, 1.0).all():
            raise ValueError(
                f"{column} is outside 0–1."
            )

    unobserved = lineup_evidence[
        ~lineup_evidence[
            "historically_observed"
        ]
    ]

    if not unobserved[
        "historical_lineup_evidence"
    ].eq(0.0).all():
        raise ValueError(
            "Unobserved lineups received historical "
            "lineup evidence."
        )

    required_numeric = [
        "historical_lineup_evidence",
        "pair_chemistry_score",
        "pair_evidence_reliability",
    ]

    if lineup_evidence[
        required_numeric
    ].isna().any().any():
        raise ValueError(
            "Candidate evidence contains missing values."
        )


def print_diagnostics(
    pair_evidence: pd.DataFrame,
    lineup_evidence: pd.DataFrame,
) -> None:
    print("\nLineup evidence diagnostics")
    print("=" * 70)

    print(f"Pair shrinkage k: {PAIR_SHRINKAGE_K:.0f}")
    print(
        "Mean absolute raw pair adjustment: "
        f"{pair_evidence['pair_net_rating_vs_team'].abs().mean():.4f}"
    )
    print(
        "Mean absolute shrunk pair adjustment: "
        f"{pair_evidence['pair_shrunk_net_rating_vs_team'].abs().mean():.4f}"
    )

    for team, team_frame in (
        lineup_evidence.groupby(
            "team_abbreviation"
        )
    ):
        print(f"\n{team}")
        print(f"Candidates: {len(team_frame)}")

        print("\nPair coverage quantiles:")
        print(
            team_frame[
                [
                    "pair_coverage",
                    "reliable_pair_coverage",
                    "pair_evidence_reliability",
                ]
            ]
            .quantile(
                [0.00, 0.25, 0.50, 0.75, 1.00]
            )
            .round(4)
            .to_string()
        )

        qualifying = team_frame[
            team_frame["meets_core_constraints"]
        ]

        print("\nTop core-qualified pair chemistry:")
        print(
            qualifying.nlargest(
                5,
                "pair_chemistry_score",
            )[
                [
                    "player_names",
                    "pair_chemistry_score",
                    "observed_pair_count",
                    "reliable_pair_count",
                    "pair_evidence_reliability",
                    "historically_observed",
                    "historical_possessions",
                    "historical_lineup_evidence",
                ]
            ].to_string(index=False)
        )


def main() -> None:
    pairs, candidates = load_inputs()

    pair_evidence = build_pair_evidence(
        pairs,
        candidates,
    )

    lineup_evidence = build_candidate_evidence(
        candidates,
        pair_evidence,
    )

    validate_outputs(
        pairs,
        pair_evidence,
        candidates,
        lineup_evidence,
    )

    pair_evidence.to_csv(
        PAIR_EVIDENCE_OUTPUT_PATH,
        index=False,
    )

    lineup_evidence.to_csv(
        LINEUP_EVIDENCE_OUTPUT_PATH,
        index=False,
    )

    print_diagnostics(
        pair_evidence,
        lineup_evidence,
    )

    print(
        f"\nPair-evidence rows written: "
        f"{len(pair_evidence)}"
    )
    print(
        f"Saved: {PAIR_EVIDENCE_OUTPUT_PATH}"
    )
    print(
        f"Candidate-evidence rows written: "
        f"{len(lineup_evidence)}"
    )
    print(
        f"Saved: {LINEUP_EVIDENCE_OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()