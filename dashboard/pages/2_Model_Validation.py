from pathlib import Path
import json
import sys

import altair as alt
import mysql.connector
import pandas as pd
import streamlit as st
from mysql.connector import Error


# This file belongs at dashboard/pages/2_Model_Validation.py.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (
    MYSQL_DATABASE,
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_USER,
)


METHOD_LABELS = {
    "base_scenario_score": "Base scenario score",
    "evidence_adjusted_score": "Learned evidence blend",
}

SCENARIO_LABELS = {
    "balanced": "Balanced",
    "offensive": "Offensive",
    "defensive": "Defensive",
    "closing": "Closing",
    "small_ball": "Small ball",
}

WEIGHT_LABELS = {
    "base_weight": "Base scenario score",
    "history_weight": "Historical lineup evidence",
    "pair_weight": "Teammate-pair chemistry",
}

METRIC_LABELS = {
    "weighted_correlation": "Possession-weighted correlation",
    "ranking_stability": "Rank correlation",
    "correlation": "Unweighted correlation",
}


def run_query(connection, query):
    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute(query)
        columns = [column[0] for column in cursor.description]

        return pd.DataFrame.from_records(
            cursor.fetchall(),
            columns=columns,
            coerce_float=True,
        )

    finally:
        cursor.close()


def load_results(password):
    connection = mysql.connector.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=password,
        database=MYSQL_DATABASE,
    )

    try:
        weights = run_query(
            connection,
            """
            SELECT
                feature,
                weight_name,
                learned_weight,
                bootstrap_mean,
                bootstrap_std,
                bootstrap_ci_lower,
                bootstrap_ci_upper,
                bootstrap_samples
            FROM lineup_blend_learned_weights
            ORDER BY CASE weight_name
                WHEN 'base_weight' THEN 1
                WHEN 'history_weight' THEN 2
                WHEN 'pair_weight' THEN 3
                ELSE 4
            END;
            """,
        )

        metrics = run_query(
            connection,
            """
            SELECT
                team_abbreviation,
                scenario,
                method,
                lineups,
                coverage,
                future_possessions,
                correlation,
                weighted_correlation,
                ranking_stability
            FROM vw_lineup_validation_summary
            ORDER BY team_abbreviation, scenario, method;
            """,
        )

        return weights, metrics

    finally:
        connection.close()


def load_metadata():
    path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "lineup_blend_model.json"
    )

    try:
        metadata = json.loads(path.read_text())
        return metadata if isinstance(metadata, dict) else {}

    except (OSError, ValueError):
        return {}


def format_correlation(value):
    return "Unavailable" if pd.isna(value) else f"{value:.4f}"


def metric_table(frame):
    display = frame.copy()

    display["method"] = display["method"].replace(METHOD_LABELS)
    display["scenario"] = display["scenario"].replace(SCENARIO_LABELS)
    display["coverage"] = display["coverage"] * 100

    return display.rename(
        columns={
            "team_abbreviation": "Team",
            "scenario": "Scenario",
            "method": "Method",
            "lineups": "Evaluated rows",
            "coverage": "Coverage (%)",
            "future_possessions": "Future possessions",
            "correlation": "Unweighted correlation",
            "weighted_correlation": "Weighted correlation",
            "ranking_stability": "Rank correlation",
        }
    ).round(
        {
            "Coverage (%)": 1,
            "Future possessions": 2,
            "Unweighted correlation": 4,
            "Weighted correlation": 4,
            "Rank correlation": 4,
        }
    )


def show_weights(weights, metadata):
    st.subheader("Learned Evidence Blend")

    if weights.empty:
        st.info("No learned blend weights are loaded in the database.")
        return

    display = pd.DataFrame(
        {
            "Component": weights["weight_name"].replace(WEIGHT_LABELS),
            "Weight (%)": weights["learned_weight"] * 100,
            "95% CI lower (%)": weights["bootstrap_ci_lower"] * 100,
            "95% CI upper (%)": weights["bootstrap_ci_upper"] * 100,
            "Bootstrap samples": weights["bootstrap_samples"],
        }
    )

    st.dataframe(
        display.round(2),
        hide_index=True,
        use_container_width=True,
    )

    bars = (
        alt.Chart(display)
        .mark_bar(color="#2563eb")
        .encode(
            y=alt.Y(
                "Component:N",
                title=None,
                sort=list(WEIGHT_LABELS.values()),
            ),
            x=alt.X(
                "Weight (%):Q",
                scale=alt.Scale(domain=[0, 100]),
            ),
            tooltip=[
                alt.Tooltip("Component:N"),
                alt.Tooltip("Weight (%):Q", format=".2f"),
                alt.Tooltip("95% CI lower (%):Q", format=".2f"),
                alt.Tooltip("95% CI upper (%):Q", format=".2f"),
            ],
        )
    )

    intervals = (
        alt.Chart(display)
        .mark_rule(
            color="#111827",
            strokeWidth=3,
        )
        .encode(
            y=alt.Y(
                "Component:N",
                title=None,
                sort=list(WEIGHT_LABELS.values()),
            ),
            x=alt.X(
                "95% CI lower (%):Q",
                title="Blend weight (%)",
            ),
            x2="95% CI upper (%):Q",
        )
    )

    st.altair_chart(
        (bars + intervals).properties(height=230),
        use_container_width=True,
    )

    st.caption(
        "The same three blend weights are shared across teams and scenarios. "
        "Black lines show 95% bootstrap intervals from resampling whole "
        "lineups. These are blend coefficients, not win probabilities."
    )

    rows = metadata.get("learning_reliable_rows")
    lineups = metadata.get("learning_distinct_lineups")

    if rows is not None and lineups is not None:
        st.write(
            f"The blend-learning sample contains {rows} reliable "
            f"lineup–scenario rows from {lineups} distinct lineups. "
            "Wide intervals indicate uncertainty in the exact weights."
        )


def show_overall_results(metrics):
    st.subheader("Overall Holdout Results Across Both Teams")

    overall = metrics[
        metrics["team_abbreviation"].eq("ALL")
        & metrics["scenario"].eq("ALL")
    ].copy()

    if overall.empty:
        st.info("No overall holdout results are loaded in the database.")
        return

    base = overall[
        overall["method"].eq("base_scenario_score")
    ]

    learned = overall[
        overall["method"].eq("evidence_adjusted_score")
    ]

    column1, column2, column3, column4 = st.columns(4)

    if not base.empty:
        column1.metric(
            "Base weighted correlation",
            format_correlation(
                base.iloc[0]["weighted_correlation"]
            ),
        )

    if not learned.empty:
        row = learned.iloc[0]

        column2.metric(
            "Learned weighted correlation",
            format_correlation(row["weighted_correlation"]),
        )

        column3.metric(
            "Evaluated lineup–scenario rows",
            int(row["lineups"]),
        )

        column4.metric(
            "Future-score coverage",
            f"{row['coverage']:.1%}",
        )

    st.dataframe(
        metric_table(overall),
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "These saved results use future lineups with at least 25 estimated "
        "possessions. Coverage is the fraction with an eligible training "
        "score and a usable outcome. The overall row count can include "
        "the same five-player lineup in several scenarios. Correlations "
        "range from −1 to +1 and are not accuracy percentages."
    )


def show_scenario_results(metrics):
    st.subheader("Holdout Results by Team and Scenario")

    scope_labels = {
        "ALL": "Both teams combined",
        "HOU": "Houston Rockets",
        "OKC": "Oklahoma City Thunder",
    }

    selected_scope = st.selectbox(
        "Validation team",
        options=list(scope_labels),
        format_func=scope_labels.get,
        key="validation_team",
    )

    selected_metric = st.selectbox(
        "Metric to compare",
        options=list(METRIC_LABELS),
        format_func=METRIC_LABELS.get,
        key="validation_comparison_metric",
    )

    selected = metrics[
        metrics["team_abbreviation"].eq(selected_scope)
        & metrics["scenario"].ne("ALL")
    ].copy()

    if selected.empty:
        st.info("No saved scenario results are available for this team.")
        return

    st.dataframe(
        metric_table(selected),
        hide_index=True,
        use_container_width=True,
    )

    plot = selected.dropna(
        subset=[selected_metric]
    ).copy()

    if not plot.empty:
        plot["Scenario"] = plot["scenario"].replace(
            SCENARIO_LABELS
        )

        plot["Method"] = plot["method"].replace(
            METHOD_LABELS
        )

        plot["Value"] = plot[selected_metric]

        chart = (
            alt.Chart(plot)
            .mark_bar()
            .encode(
                x=alt.X(
                    "Scenario:N",
                    sort=list(SCENARIO_LABELS.values()),
                ),
                xOffset="Method:N",
                y=alt.Y(
                    "Value:Q",
                    title=METRIC_LABELS[selected_metric],
                    scale=alt.Scale(domain=[-1, 1]),
                ),
                color=alt.Color(
                    "Method:N",
                    scale=alt.Scale(
                        domain=list(METHOD_LABELS.values()),
                        range=["#f97316", "#2563eb"],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("Scenario:N"),
                    alt.Tooltip("Method:N"),
                    alt.Tooltip("Value:Q", format=".4f"),
                    alt.Tooltip(
                        "lineups:Q",
                        title="Evaluated rows",
                        format=".0f",
                    ),
                ],
            )
            .properties(height=360)
        )

        st.altair_chart(
            chart,
            use_container_width=True,
        )

    st.caption(
        "Rank correlation compares predicted and observed ordering. Blank "
        "correlations can occur with too few observations or constant "
        "scores or outcomes. These saved evaluation results are independent "
        "of the player filters on the main dashboard."
    )


def main():
    st.set_page_config(
        page_title="NBA Model Validation",
        page_icon="🏀",
        layout="wide",
    )

    st.title("Lineup Model Validation")

    st.write(
        "Review the learned evidence blend and how the model's scores "
        "related to lineup performance in held-out games."
    )

    with st.sidebar:
        st.header("Database Connection")

        password = st.text_input(
            "MySQL password",
            type="password",
            key="validation_database_password",
        )

        st.caption("Season: 2024–25 | Teams: HOU and OKC")

    if not password:
        st.info(
            "Enter your MySQL password in the sidebar to load results."
        )
        st.stop()

    try:
        weights, metrics = load_results(password)

    except Error as error:
        st.error(
            f"Unable to load the saved model results: {error}"
        )
        st.stop()

    metadata = load_metadata()

    if metadata:
        st.subheader("Chronological Data Split")

        split_rows = []

        for label, prefix in [
            ("Development", "development"),
            ("Blend learning", "blend_learning"),
            ("Final test", "final_testing"),
        ]:
            split_rows.append(
                {
                    "Block": label,
                    "Games": metadata.get(f"{prefix}_games"),
                    "Dates": metadata.get(
                        f"{prefix}_dates",
                        "Unavailable",
                    ),
                }
            )

        st.dataframe(
            pd.DataFrame(split_rows),
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "Weights were learned before the final test block. This page "
            "reads saved results and does not retrain or tune the model."
        )

    st.divider()

    show_weights(weights, metadata)

    st.divider()

    if metrics.empty:
        st.info(
            "No reliable-future validation metrics are loaded."
        )

    else:
        show_overall_results(metrics)

        st.divider()

        show_scenario_results(metrics)

    st.divider()

    column1, column2 = st.columns(2)

    with column1:
        st.download_button(
            "Download learned blend weights",
            data=weights.to_csv(index=False),
            file_name="lineup_blend_learned_weights.csv",
            mime="text/csv",
            disabled=weights.empty,
        )

    with column2:
        st.download_button(
            "Download all reliable holdout metrics",
            data=metrics.to_csv(index=False),
            file_name="lineup_reliable_holdout_metrics.csv",
            mime="text/csv",
            disabled=metrics.empty,
        )


if __name__ == "__main__":
    main()