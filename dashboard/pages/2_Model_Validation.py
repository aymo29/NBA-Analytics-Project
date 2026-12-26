"""Display the corrected, training-only Phase 5 benchmark reports."""

from pathlib import Path
import json
import hashlib
import sys

import altair as alt
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from dashboard.data_access import snapshot_info, run_query
RESULTS_DIR = PROJECT_ROOT / "data/processed/lineup_optimizer_benchmark"

METHODS = {
    "raw_history": "Raw historical net rating",
    "shrunk_history": "Team-shrunk historical net rating",
    "phase4_production": "Phase 4 production (100+ possessions)",
    "sum_ridge_apm": "Sum of team-specific ridge APM",
    "base_scenario": "Base scenario score",
    "learned_blend": "Training-only learned evidence blend",
}
TEAMS = {"ALL": "All 30 teams"}
try:
    for row in run_query("SELECT abbreviation, team_name FROM teams ORDER BY team_name").itertuples(index=False):
        TEAMS[row.abbreviation] = row.team_name
except (OSError, ValueError):
    pass
SCENARIOS = {"ALL": "All scenarios", "balanced": "Balanced", "offensive": "Offensive",
             "defensive": "Defensive", "closing": "Closing", "small_ball": "Small ball"}
SCOPES = {"common_sample": "Common sample: identical observations",
          "method_available": "Method-specific available observations"}
METRICS = {"weighted_rmse": "Weighted RMSE", "weighted_mae": "Weighted MAE",
           "weighted_score_correlation": "Weighted score correlation",
           "rank_correlation": "Rank correlation"}
WEIGHTS = {"base_weight": "Base scenario score", "history_weight": "Historical lineup evidence",
           "pair_weight": "Teammate-pair chemistry"}
FILES = {
    "metrics": "metrics.csv", "weights": "blend_weights.csv",
    "calibrations": "calibrations.csv", "top5": "top5_metrics.csv",
    "stability": "top5_stability.csv", "selections": "top5_selections.csv",
}
REQUIRED = {
    "metrics": {"team_abbreviation", "scenario", "evaluation_scope", "method",
                "lineup_scenario_rows", "distinct_lineups", "coverage", "mae", "rmse",
                "weighted_mae", "weighted_rmse", "score_correlation",
                "weighted_score_correlation", "rank_correlation"},
    "weights": {"weight_name", "learned_weight", "bootstrap_ci_lower", "bootstrap_ci_upper"},
    "calibrations": {"method", "rows", "distinct_lineups", "slope", "intercept", "status"},
    "top5": {"team_abbreviation", "scenario", "method", "recommendations",
             "future_appearances", "future_coverage", "reliable_future_appearances",
             "future_possessions", "weighted_future_net_rating", "weighted_future_net_vs_team"},
    "stability": {"team_abbreviation", "scenario", "method", "earlier_top_count",
                  "later_top_count", "shared_lineups", "retained_fraction", "jaccard_overlap",
                  "top_one_matches"},
    "selections": {"team_abbreviation", "scenario", "method", "recommendation_rank",
                   "lineup_key", "player_names", "ranking_score", "historical_possessions",
                   "future_possessions", "future_net_rating", "future_net_rating_vs_team"},
}
DISPLAY_NAMES = {
    "team_abbreviation": "Team", "scenario": "Scenario", "method": "Method",
    "lineup_scenario_rows": "Lineup–scenario rows", "distinct_lineups": "Distinct lineups",
    "coverage": "Coverage (%)", "mae": "MAE", "rmse": "RMSE",
    "weighted_mae": "Weighted MAE", "weighted_rmse": "Weighted RMSE",
    "score_correlation": "Score correlation", "weighted_score_correlation": "Weighted score correlation",
    "rank_correlation": "Rank correlation", "recommendations": "Recommended lineups",
    "future_appearances": "Played in final block", "future_coverage": "Played (%)",
    "reliable_future_appearances": "Played 25+ possessions", "future_possessions": "Future possessions",
    "weighted_future_net_rating": "Weighted future net rating",
    "weighted_future_net_vs_team": "Weighted future net vs. team",
    "earlier_top_count": "Earlier list size", "later_top_count": "Later list size",
    "shared_lineups": "Shared lineups", "retained_fraction": "Retained (%)",
    "jaccard_overlap": "Jaccard overlap (%)", "top_one_matches": "Same top lineup",
    "recommendation_rank": "Rank", "player_names": "Lineup", "ranking_score": "Ranking score",
    "historical_possessions": "Historical possessions", "future_net_rating": "Future net rating",
    "future_net_rating_vs_team": "Future net vs. team", "rows": "Calibration rows",
    "slope": "Calibration slope", "intercept": "Calibration intercept", "status": "Calibration status",
}


def load_results(directory=RESULTS_DIR):
    missing = [name for name in [*FILES.values(), "metadata.json"]
               if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing benchmark files: " + ", ".join(missing))
    tables = {key: pd.read_csv(directory / name) for key, name in FILES.items()}
    for key, required in REQUIRED.items():
        absent = required.difference(tables[key].columns)
        if absent:
            raise ValueError(f"{FILES[key]} is missing columns: {sorted(absent)}")
    metadata = json.loads((directory / "metadata.json").read_text())
    if not isinstance(metadata, dict) or metadata.get("benchmark_version") != "3.0-all-teams-training-only-shots":
        raise ValueError("Expected the version 3 all-team training-only benchmark. Re-run the benchmark script.")
    if tables["metrics"].duplicated(["team_abbreviation", "scenario", "evaluation_scope", "method"]).any():
        raise ValueError("Benchmark metric identities are duplicated.")
    return tables, metadata


def format_number(value, digits=4):
    return "Unavailable" if pd.isna(value) else f"{value:.{digits}f}"


def presentation(frame):
    result = frame.copy()
    for column, labels in [("method", METHODS), ("scenario", SCENARIOS)]:
        if column in result:
            result[column] = result[column].replace(labels)
    for column in ["coverage", "future_coverage", "retained_fraction", "jaccard_overlap"]:
        if column in result:
            result[column] = result[column] * 100
    return result.rename(columns=DISPLAY_NAMES).round(4)


def filter_group(frame, team, scenario, method=None):
    result = frame.copy()
    if team != "ALL":
        result = result[result["team_abbreviation"].eq(team)]
    if scenario != "ALL":
        result = result[result["scenario"].eq(scenario)]
    if method is not None:
        result = result[result["method"].eq(method)]
    return result


def show_weights(weights):
    st.subheader("Corrected Benchmark Blend Weights")
    display = pd.DataFrame({
        "Component": weights["weight_name"].replace(WEIGHTS),
        "Weight (%)": weights["learned_weight"] * 100,
        "Lower": weights["bootstrap_ci_lower"] * 100,
        "Upper": weights["bootstrap_ci_upper"] * 100,
    })
    st.dataframe(display.round(2), hide_index=True, width="stretch")
    active = weights[weights["learned_weight"].gt(1e-8)]
    if len(active) == 1:
        component = WEIGHTS.get(active.iloc[0]["weight_name"], active.iloc[0]["weight_name"])
        st.info(f"The constrained training fit selected only {component.lower()} for this release. "
                "The other coefficients are zero; this does not establish better future performance.")
    if not display.empty:
        base = alt.Chart(display).encode(
            y=alt.Y("Component:N", title=None, sort=list(WEIGHTS.values()))
        )
        bars = base.mark_bar(color="#2563eb").encode(
            x=alt.X("Weight (%):Q", scale=alt.Scale(domain=[0, 100])),
            tooltip=[alt.Tooltip("Component:N"), alt.Tooltip("Weight (%):Q", format=".2f"),
                     alt.Tooltip("Lower:Q", title="95% CI lower", format=".2f"),
                     alt.Tooltip("Upper:Q", title="95% CI upper", format=".2f")],
        )
        intervals = base.mark_rule(color="#111827", strokeWidth=3).encode(
            x=alt.X("Lower:Q", title="Blend weight (%)"), x2="Upper:Q"
        )
        st.altair_chart((bars + intervals).properties(height=230), width="stretch")
    st.caption(
        "The bars are blend coefficients shared across teams and scenarios. Black lines are "
        "95% bootstrap intervals. Neither the coefficients nor correlations are win probabilities."
    )


def show_metrics(metrics, team, scenario, scope):
    st.subheader("Final-Block Method Comparison")
    selected = metrics[
        metrics["team_abbreviation"].eq(team) & metrics["scenario"].eq(scenario)
        & metrics["evaluation_scope"].eq(scope)
    ].copy()
    if selected.empty:
        st.info("No metric rows match these filters.")
        return selected
    learned = selected[selected["method"].eq("learned_blend")]
    shrunk = selected[selected["method"].eq("shrunk_history")]
    column1, column2 = st.columns(2)
    column3, column4 = st.columns(2)
    columns = [column1, column2, column3, column4]
    if not learned.empty:
        row = learned.iloc[0]
        columns[0].metric("Learned-model distinct lineups", int(row["distinct_lineups"]))
        columns[1].metric("Learned-model lineup–scenario rows", int(row["lineup_scenario_rows"]))
        columns[2].metric("Learned weighted RMSE", format_number(row["weighted_rmse"]))
        if int(row["lineup_scenario_rows"]) == 0:
            st.info("No reliable observations remain for the learned model under these filters.")
    if not shrunk.empty:
        columns[3].metric("Shrinkage weighted RMSE", format_number(shrunk.iloc[0]["weighted_rmse"]))
    st.dataframe(
        presentation(selected.drop(columns="evaluation_scope")),
        hide_index=True, width="stretch",
    )
    metric = st.selectbox("Chart metric", list(METRICS), format_func=METRICS.get,
                          key="benchmark_chart_metric")
    plot = selected.dropna(subset=[metric]).copy()
    if not plot.empty:
        plot["Method"] = plot["method"].replace(METHODS)
        plot["Value"] = plot[metric]
        scale = alt.Scale(domain=[-1, 1]) if "correlation" in metric else alt.Scale(zero=True)
        chart = alt.Chart(plot).mark_bar(color="#2563eb").encode(
            y=alt.Y("Method:N", title=None, sort=list(METHODS.values())),
            x=alt.X("Value:Q", title=METRICS[metric], scale=scale),
            tooltip=[alt.Tooltip("Method:N"), alt.Tooltip("Value:Q", format=".4f"),
                     alt.Tooltip("lineup_scenario_rows:Q", title="Rows", format=".0f"),
                     alt.Tooltip("distinct_lineups:Q", title="Distinct lineups", format=".0f")],
        ).properties(height=300)
        st.altair_chart(chart, width="stretch")
    st.caption(
        "Lower MAE/RMSE means lower prediction error. Correlations range from −1 to +1. "
        "Error metrics use middle-block calibration in net-rating units relative to the team. "
        "Common-sample results compare identical observations; method-specific results have "
        "different coverage. A lineup can appear in several scenario rows."
    )
    return selected


def show_recommendations(tables, team, scenario):
    st.subheader("Top-Five Recommendation Checks")
    method = st.selectbox("Recommendation method", list(METHODS), index=5,
                          format_func=METHODS.get, key="benchmark_recommendation_method")
    top = filter_group(tables["top5"], team, scenario, method)
    st.dataframe(presentation(top), hide_index=True, width="stretch")
    st.caption(
        "Played (%) is the fraction of recommended lineups that appeared in the final block. "
        "Unplayed lineups have unknown performance. These are benchmark recommendations; "
        "their observed outcomes do not establish a causal benefit."
    )
    st.subheader("Top-Five Snapshot Stability")
    stable = filter_group(tables["stability"], team, scenario, method)
    st.dataframe(presentation(stable), hide_index=True, width="stretch")
    st.caption(
        "This compares the 60% and 80% training snapshots using the same frozen blend. "
        "It is a retrospective sensitivity check. Retention uses the earlier list size, "
        "including cases where fewer than five candidates qualified."
    )
    with st.expander("Inspect benchmark lineups and their later outcomes"):
        selections = filter_group(tables["selections"], team, scenario, method)
        selections = selections.sort_values(["team_abbreviation", "scenario", "recommendation_rank"])
        st.dataframe(presentation(selections), hide_index=True, width="stretch")
    return top


def show_snapshot_status(metadata):
    try:
        active = snapshot_info()
        expected_metadata = hashlib.sha256((RESULTS_DIR / "metadata.json").read_bytes()).hexdigest()
        expected_weights = hashlib.sha256((RESULTS_DIR / "blend_weights.csv").read_bytes()).hexdigest()
        matches = (
            active.get("model_version") == metadata["benchmark_version"]
            and active.get("benchmark_metadata_sha256") == expected_metadata
            and active.get("benchmark_weights_sha256") == expected_weights
        )
        if matches:
            st.success(
                f"The main dashboard uses this corrected model version. "
                f"Active release: {active['release_id']}"
            )
        else:
            st.warning("The dashboard snapshot and benchmark versions differ. Rebuild the snapshot before publishing.")
    except Exception as error:
        st.warning(f"The dashboard snapshot version could not be verified: {error}")


def main():
    st.set_page_config(page_title="NBA Model Validation", page_icon="🏀", layout="wide")
    st.title("Lineup Model Validation")
    st.write("Compare the corrected training-only benchmark across six methods and five game scenarios.")
    try:
        tables, metadata = load_results()
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"The benchmark reports could not be loaded: {error}")
        st.write("Run this command from the project's main folder, then refresh this page:")
        st.code("python -m src.modeling.benchmark_lineup_optimization", language="bash")
        st.stop()
    show_snapshot_status(metadata)
    with st.sidebar:
        st.header("Benchmark Filters")
        team = st.selectbox("Team", list(TEAMS), format_func=TEAMS.get, key="benchmark_team")
        scenario = st.selectbox("Scenario", list(SCENARIOS), format_func=SCENARIOS.get,
                               key="benchmark_scenario")
        scope = st.selectbox("Evaluation sample", list(SCOPES), format_func=SCOPES.get,
                            key="benchmark_scope")
        st.caption(f"Version: {metadata['benchmark_version']}")
    st.subheader("Chronological Data Split")
    blocks = metadata.get("blocks", {})
    split = [{"Block": label, "Games": blocks[key].get("games"),
              "Start": blocks[key].get("start"), "End": blocks[key].get("end")}
             for key, label in [("development", "Development"), ("middle", "Blend learning and calibration"),
                                ("final", "Final evaluation")]
             if key in blocks]
    st.dataframe(pd.DataFrame(split), hide_index=True, width="stretch")
    st.caption(
        "Shot models use only their training games. Blend weights and calibration are fitted "
        "before final evaluation. This final period was examined previously, so these results "
        "are a corrected chronological re-evaluation rather than a newly unseen test."
    )
    st.divider()
    selected = show_metrics(tables["metrics"], team, scenario, scope)
    st.divider()
    show_weights(tables["weights"])
    st.divider()
    top = show_recommendations(tables, team, scenario)
    with st.expander("Calibration and metric interpretation"):
        st.dataframe(presentation(tables["calibrations"]), hide_index=True, width="stretch")
        st.write(
            "Every method receives a nonnegative affine calibration fitted in the middle block. "
            "This converts scores to rating units for MAE/RMSE. Correlations and rankings use "
            "the original score. A constant_fallback status means a fitted slope of zero."
        )
        st.write(
            "Possession weights are shared among repeated scenario rows for the same lineup. "
            "This weighting differs from the legacy metric. Use the distinct-lineup counts "
            "when judging the evidence; the shared comparison sample is small."
        )
    st.divider()
    columns = st.columns(3)
    for column, label, frame, filename in [
        (columns[0], "Download selected metrics", selected, "lineup_benchmark_metrics.csv"),
        (columns[1], "Download selected top-five outcomes", top, "lineup_benchmark_top5.csv"),
        (columns[2], "Download corrected blend weights", tables["weights"], "lineup_benchmark_weights.csv"),
    ]:
        with column:
            st.download_button(label, data=frame.to_csv(index=False), file_name=filename,
                               mime="text/csv", disabled=frame.empty)


if __name__ == "__main__":
    main()
