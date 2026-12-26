from pathlib import Path
import json
import sys
import sqlite3

import altair as alt
import pandas as pd
import streamlit as st


# Locate the src folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_access import run_query, snapshot_info


st.set_page_config(
    page_title="NBA Analytics Dashboard",
    page_icon="🏀",
    layout="wide",
)

st.title("NBA Analytics Dashboard")
st.caption(
    "All 30 NBA teams — 2024–25 Regular Season"
)


# The public demo reads a prepared snapshot and requires no database login.
try:
    model_info = snapshot_info()
except (OSError, ValueError, sqlite3.Error, pd.errors.DatabaseError) as error:
    st.error(f"The public dashboard snapshot could not be loaded: {error}")
    st.code("python -m src.export_dashboard_snapshot", language="bash")
    st.stop()

st.sidebar.success("Read-only public demo")
st.sidebar.caption(f"Model: {model_info['model_version']}")
st.caption(
    f"Snapshot as of {model_info['snapshot_as_of']} | "
    f"Release {model_info['release_id']}"
)
if model_info.get("data_refreshed_at_utc"):
    st.sidebar.caption(f"Source refreshed: {model_info['data_refreshed_at_utc'][:10]} UTC")
refresh_status_path = PROJECT_ROOT / "data/dashboard/refresh_status.json"
if refresh_status_path.is_file():
    refresh_status = json.loads(refresh_status_path.read_text())
    if refresh_status.get("status") == "success":
        st.sidebar.caption(f"Last successful source check: {refresh_status['checked_at_utc'][:10]} UTC")


# Team selection.
teams_query = """
SELECT
    team_id,
    team_name,
    abbreviation
FROM teams
WHERE EXISTS (SELECT 1 FROM game_teams g WHERE g.team_id = teams.team_id)
ORDER BY team_name;
"""

teams_df = run_query(teams_query)

team_names = teams_df["team_name"].tolist()

selected_team_name = st.sidebar.selectbox(
    "Select a team",
    options=team_names,
)

selected_team = teams_df[
    teams_df["team_name"] == selected_team_name
].iloc[0]

selected_team_id = int(selected_team["team_id"])
selected_abbreviation = selected_team["abbreviation"]


# Season overview.
summary_query = """
SELECT
    COUNT(*) AS games,
    SUM(CASE WHEN win_loss = 'W' THEN 1 ELSE 0 END) AS wins,
    SUM(CASE WHEN win_loss = 'L' THEN 1 ELSE 0 END) AS losses,
    AVG(team_points) AS points_per_game,
    AVG(opponent_points) AS opponent_points_per_game,
    AVG(team_points - opponent_points) AS average_point_differential
FROM game_teams
WHERE team_id = %s;
"""

summary_df = run_query(
    summary_query,
    (selected_team_id,),
)

summary = summary_df.iloc[0]

st.header(f"{selected_team_name} Season Overview")

column1, column2, column3 = st.columns(3)
column4, column5, column6 = st.columns(3)

column1.metric(
    "Games",
    int(summary["games"]),
)

column2.metric(
    "Record",
    f"{int(summary['wins'])}-{int(summary['losses'])}",
)

column3.metric(
    "Points per game",
    f"{float(summary['points_per_game']):.1f}",
)

column4.metric(
    "Opponent PPG",
    f"{float(summary['opponent_points_per_game']):.1f}",
)

column5.metric(
    "Point differential",
    f"{float(summary['average_point_differential']):+.1f}",
)

column6.metric(
    "Season",
    "2024–25",
)

st.divider()


# Player shooting.
st.header("Player Shooting")

st.write(
    "Compare each player's actual shooting percentage with the "
    "percentage expected from the types and locations of their shots."
)

minimum_attempts = st.sidebar.slider(
    "Minimum shot attempts",
    min_value=0,
    max_value=500,
    value=100,
    step=25,
)

shooting_query = """
SELECT
    player_id,
    full_name,
    shot_attempts,
    shots_made,
    field_goal_percentage,
    expected_field_goal_percentage,
    actual_points_per_shot,
    expected_points_per_shot,
    shooting_over_expected
FROM vw_player_shooting
WHERE team_id = %s
  AND shot_attempts >= %s
ORDER BY shooting_over_expected DESC;
"""

shooting_df = run_query(
    shooting_query,
    (selected_team_id, minimum_attempts),
)

if shooting_df.empty:
    st.warning(
        "No players meet the selected minimum-attempt requirement."
    )

else:
    shooting_display = shooting_df.copy()

    shooting_display["FG%"] = (
        shooting_display["field_goal_percentage"] * 100
    ).round(1)

    shooting_display["Expected FG%"] = (
        shooting_display["expected_field_goal_percentage"] * 100
    ).round(1)

    shooting_display["Shooting +/-"] = (
        shooting_display["shooting_over_expected"] * 100
    ).round(1)

    shooting_display["Points per shot"] = (
        shooting_display["actual_points_per_shot"]
    ).round(3)

    shooting_display["Expected points per shot"] = (
        shooting_display["expected_points_per_shot"]
    ).round(3)

    st.dataframe(
        shooting_display[
            [
                "full_name",
                "shot_attempts",
                "shots_made",
                "FG%",
                "Expected FG%",
                "Shooting +/-",
                "Points per shot",
                "Expected points per shot",
            ]
        ].rename(
            columns={
                "full_name": "Player",
                "shot_attempts": "Attempts",
                "shots_made": "Makes",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Actual vs. Expected Field-Goal Percentage")

    shooting_chart = pd.DataFrame(
        {
            "Player": shooting_df["full_name"],
            "Actual FG%": pd.to_numeric(
                shooting_df["field_goal_percentage"]
            ).astype(float),
            "Expected FG%": pd.to_numeric(
                shooting_df["expected_field_goal_percentage"]
            ).astype(float),
        }
    ).melt(
        id_vars="Player",
        var_name="Metric",
        value_name="Percentage",
    )

    chart = (
        alt.Chart(shooting_chart)
        .mark_bar()
        .encode(
            x=alt.X("Player:N", title="Player", sort=None),
            xOffset="Metric:N",
            y=alt.Y(
                "Percentage:Q",
                title="Field-goal percentage",
                axis=alt.Axis(format=".1%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=alt.Color(
                "Metric:N",
                title=None,
                scale=alt.Scale(
                    range=["#1f77b4", "#ff7f0e"]
                ),
            ),
            tooltip=[
                alt.Tooltip("Player:N"),
                alt.Tooltip("Metric:N"),
                alt.Tooltip(
                    "Percentage:Q",
                    title="Percentage",
                    format=".1%",
                ),
            ],
        )
    )

    st.altair_chart(chart, width="stretch")

st.divider()


# Shot-zone analysis.
st.header("Shot-Zone Value")

st.write(
    "Compare the efficiency and expected value of shots from "
    "different areas of the court."
)

minimum_zone_attempts = st.sidebar.slider(
    "Minimum zone attempts",
    min_value=10,
    max_value=200,
    value=50,
    step=10,
)

zone_query = """
SELECT
    s.shot_zone_basic,
    s.shot_zone_area,
    s.shot_zone_range,
    COUNT(*) AS attempts,
    AVG(s.shot_made) AS field_goal_percentage,
    AVG(s.points_value * s.shot_made) AS actual_points_per_shot,
    AVG(x.expected_points) AS expected_points_per_shot
FROM shots s
LEFT JOIN shot_expected_values x
    ON x.game_id = s.game_id
    AND x.event_number = s.event_number
WHERE s.team_id = %s
GROUP BY
    s.shot_zone_basic,
    s.shot_zone_area,
    s.shot_zone_range
HAVING COUNT(*) >= %s
ORDER BY actual_points_per_shot DESC;
"""

zone_df = run_query(
    zone_query,
    (selected_team_id, minimum_zone_attempts),
)

if zone_df.empty:
    st.warning(
        "No shot zones meet the selected minimum-attempt requirement."
    )

else:
    zone_display = zone_df.copy()

    zone_display["Zone"] = (
        zone_display["shot_zone_basic"]
        + " — "
        + zone_display["shot_zone_area"]
    )

    zone_display["FG%"] = (
        pd.to_numeric(
            zone_display["field_goal_percentage"]
        ).astype(float) * 100
    ).round(1)

    zone_display["Actual points per shot"] = pd.to_numeric(
        zone_display["actual_points_per_shot"]
    ).astype(float).round(3)

    zone_display["Expected points per shot"] = pd.to_numeric(
        zone_display["expected_points_per_shot"]
    ).astype(float).round(3)

    st.dataframe(
        zone_display[
            [
                "Zone",
                "shot_zone_range",
                "attempts",
                "FG%",
                "Actual points per shot",
                "Expected points per shot",
            ]
        ].rename(
            columns={
                "shot_zone_range": "Range",
                "attempts": "Attempts",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Actual vs. Expected Points per Shot")

    zone_chart = zone_display[
        [
            "Zone",
            "Actual points per shot",
            "Expected points per shot",
        ]
    ].melt(
        id_vars="Zone",
        var_name="Metric",
        value_name="Points per shot",
    )

    chart = (
        alt.Chart(zone_chart)
        .mark_bar()
        .encode(
            y=alt.Y("Zone:N", title=None, sort="-x"),
            yOffset="Metric:N",
            x=alt.X(
                "Points per shot:Q",
                title="Points per attempt",
            ),
            color=alt.Color(
                "Metric:N",
                title=None,
                scale=alt.Scale(
                    range=["#2ca02c", "#9467bd"]
                ),
            ),
            tooltip=[
                alt.Tooltip("Zone:N"),
                alt.Tooltip("Metric:N"),
                alt.Tooltip(
                    "Points per shot:Q",
                    format=".3f",
                ),
            ],
        )
    )

    st.altair_chart(chart, width="stretch")

st.divider()


# Player impact.
st.header("Player Impact")

st.write(
    "Compare raw net rating, on/off net-rating swing, and "
    "team-specific ridge adjusted plus-minus."
)

minimum_impact_possessions = st.sidebar.slider(
    "Minimum player-impact possessions",
    min_value=0,
    max_value=1000,
    value=200,
    step=50,
)

stable_impact_only = st.sidebar.checkbox(
    "Show only stable impact estimates",
    value=False,
)

player_impact_query = """
SELECT
    player_id,
    full_name,
    minutes,
    possessions,
    raw_plus_minus,
    raw_net_rating,
    on_off_net_rating_swing,
    ridge_apm,
    coefficient_stability_std,
    sign_consistency,
    consensus_rank,
    lineup_context_flag,
    stability_flag
FROM vw_player_impact
WHERE team_id = %s
  AND possessions >= %s
ORDER BY
    consensus_rank,
    ridge_apm DESC;
"""

player_impact_df = run_query(
    player_impact_query,
    (selected_team_id, minimum_impact_possessions),
)

impact_numeric_columns = [
    "minutes",
    "possessions",
    "raw_plus_minus",
    "raw_net_rating",
    "on_off_net_rating_swing",
    "ridge_apm",
    "coefficient_stability_std",
    "sign_consistency",
    "consensus_rank",
]

if not player_impact_df.empty:
    for column in impact_numeric_columns:
        player_impact_df[column] = pd.to_numeric(
            player_impact_df[column],
            errors="coerce",
        )

if stable_impact_only and not player_impact_df.empty:
    player_impact_df = player_impact_df[
        player_impact_df["stability_flag"] == "stable"
    ].copy()

if player_impact_df.empty:
    st.warning(
        "No players meet the selected possession and stability requirements."
    )

else:
    consensus_leader = (
        player_impact_df.sort_values(
            ["consensus_rank", "ridge_apm"],
            ascending=[True, False],
        ).iloc[0]
    )

    ridge_leader = player_impact_df.loc[
        player_impact_df["ridge_apm"].idxmax()
    ]

    on_off_leader = player_impact_df.loc[
        player_impact_df["on_off_net_rating_swing"].idxmax()
    ]

    metric_column1, metric_column2 = st.columns(2)
    metric_column3, metric_column4 = st.columns(2)

    metric_column1.metric(
        "Players shown",
        len(player_impact_df),
    )

    metric_column2.metric(
        "Consensus leader",
        consensus_leader["full_name"],
    )

    metric_column3.metric(
        "Ridge APM leader",
        ridge_leader["full_name"],
        f"{ridge_leader['ridge_apm']:+.2f}",
    )

    metric_column4.metric(
        "On/off leader",
        on_off_leader["full_name"],
        f"{on_off_leader['on_off_net_rating_swing']:+.2f}",
    )

    impact_display = player_impact_df.copy()

    impact_display[impact_numeric_columns] = (
        impact_display[impact_numeric_columns].round(2)
    )

    st.dataframe(
        impact_display[
            [
                "full_name",
                "minutes",
                "possessions",
                "raw_plus_minus",
                "raw_net_rating",
                "on_off_net_rating_swing",
                "ridge_apm",
                "coefficient_stability_std",
                "sign_consistency",
                "consensus_rank",
                "lineup_context_flag",
                "stability_flag",
            ]
        ].rename(
            columns={
                "full_name": "Player",
                "minutes": "Minutes",
                "possessions": "Possessions",
                "raw_plus_minus": "Raw +/-",
                "raw_net_rating": "Raw net rating",
                "on_off_net_rating_swing": "On/off swing",
                "ridge_apm": "Ridge APM",
                "coefficient_stability_std": "Coefficient variation",
                "sign_consistency": "Sign consistency",
                "consensus_rank": "Consensus rank",
                "lineup_context_flag": "Lineup context",
                "stability_flag": "Stability",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Impact Metric Comparison")

    impact_chart_source = (
        player_impact_df.sort_values(
            ["consensus_rank", "ridge_apm"],
            ascending=[True, False],
        ).head(15).copy()
    )

    player_order = impact_chart_source["full_name"].tolist()

    impact_chart_source = impact_chart_source[
        [
            "full_name",
            "raw_net_rating",
            "on_off_net_rating_swing",
            "ridge_apm",
        ]
    ].melt(
        id_vars="full_name",
        var_name="metric",
        value_name="rating",
    )

    impact_chart_source["metric"] = (
        impact_chart_source["metric"].replace(
            {
                "raw_net_rating": "Raw net rating",
                "on_off_net_rating_swing": "On/off swing",
                "ridge_apm": "Ridge APM",
            }
        )
    )

    zero_line = (
        alt.Chart(pd.DataFrame({"rating": [0]}))
        .mark_rule(color="#555555", strokeWidth=1)
        .encode(x="rating:Q")
    )

    impact_points = (
        alt.Chart(impact_chart_source)
        .mark_point(filled=True, size=100)
        .encode(
            y=alt.Y(
                "full_name:N",
                title=None,
                sort=player_order,
            ),
            x=alt.X(
                "rating:Q",
                title="Estimated points per 100 possessions",
            ),
            color=alt.Color(
                "metric:N",
                title="Impact metric",
                scale=alt.Scale(
                    domain=[
                        "Raw net rating",
                        "On/off swing",
                        "Ridge APM",
                    ],
                    range=[
                        "#9467bd",
                        "#ff7f0e",
                        "#2ca02c",
                    ],
                ),
            ),
            tooltip=[
                alt.Tooltip("full_name:N", title="Player"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip(
                    "rating:Q",
                    title="Rating",
                    format="+.2f",
                ),
            ],
        )
    )

    impact_chart = (
        zero_line + impact_points
    ).properties(
        height=max(350, 30 * len(player_order))
    )

    st.altair_chart(
        impact_chart,
        width="stretch",
    )

    st.caption(
        "Ridge APM is team-specific and controls for teammates, "
        "opponent team, period, and home-court context. Because opponent "
        "player lineups are not stored, it is not full NBA RAPM."
    )

st.divider()


# Historical lineup rankings.
st.header("Five-Player Lineup Performance")

st.write(
    "Compare historical five-player lineups using sample-adjusted rankings "
    "or explore their raw net ratings."
)

lineup_ranking_mode = st.radio(
    "Historical lineup ranking",
    options=[
        "Sample-adjusted rankings",
        "Raw net rating",
    ],
    horizontal=True,
    key="historical_lineup_ranking_mode",
)

minimum_lineup_possessions = st.sidebar.slider(
    "Minimum lineup possessions",
    min_value=10,
    max_value=1000,
    value=100,
    step=10,
)

maximum_lineups = st.sidebar.slider(
    "Number of lineups to display",
    min_value=5,
    max_value=25,
    value=10,
    step=5,
)

use_adjusted_rankings = (
    lineup_ranking_mode == "Sample-adjusted rankings"
)

if use_adjusted_rankings:
    effective_lineup_minimum = max(
        100,
        minimum_lineup_possessions,
    )

    st.caption(
        "Sample-adjusted rankings require at least 100 estimated possessions "
        "and shrink each lineup's rating toward its team's baseline. "
        f"Current minimum: {effective_lineup_minimum:,} possessions."
    )

    lineup_query = """
    SELECT
        production_rank_team AS production_rank,
        lineup_key,
        player_names AS lineup_players,
        games_played,
        stints_played AS stints,
        minutes,
        possessions,
        points_for,
        points_against,
        offensive_rating,
        defensive_rating,
        raw_net_rating AS net_rating,
        expected_offensive_rating,
        production_rating,
        production_ci_lower,
        production_ci_upper
    FROM vw_lineup_rankings
    WHERE team_id = %s
      AND possessions >= %s
    ORDER BY production_rank_team ASC, lineup_key ASC;
    """

else:
    effective_lineup_minimum = minimum_lineup_possessions

    st.caption(
        "Raw net ratings describe observed scoring margins per 100 "
        "estimated possessions. Small samples can produce extreme values."
    )

    lineup_query = """
    SELECT
        lineup_key,
        lineup_players,
        stints,
        minutes,
        possessions,
        points_for,
        points_against,
        offensive_rating,
        defensive_rating,
        net_rating,
        expected_offensive_rating
    FROM vw_lineup_performance
    WHERE team_id = %s
      AND possessions >= %s
    ORDER BY net_rating DESC, lineup_key ASC;
    """

lineup_df = run_query(
    lineup_query,
    (
        selected_team_id,
        effective_lineup_minimum,
    ),
)

if lineup_df.empty:
    st.info(
        "No historical lineups meet the selected possession requirement."
    )

else:
    lineup_df = lineup_df.head(maximum_lineups).copy()

    lineup_numeric_columns = [
        "minutes",
        "possessions",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
        "expected_offensive_rating",
    ]

    if use_adjusted_rankings:
        lineup_numeric_columns += [
            "production_rating",
            "production_ci_lower",
            "production_ci_upper",
        ]

        lineup_df["production_rank"] = pd.to_numeric(
            lineup_df["production_rank"],
            errors="coerce",
        ).astype("Int64")

    for column in lineup_numeric_columns:
        lineup_df[column] = pd.to_numeric(
            lineup_df[column],
            errors="coerce",
        ).astype(float)

    lineup_display_columns = [
        "lineup_players",
        "minutes",
        "possessions",
        "points_for",
        "points_against",
        "offensive_rating",
        "defensive_rating",
        "net_rating",
        "expected_offensive_rating",
    ]

    if use_adjusted_rankings:
        lineup_display_columns = [
            "production_rank",
            "lineup_players",
            "games_played",
            "minutes",
            "possessions",
            "net_rating",
            "production_rating",
            "production_ci_lower",
            "production_ci_upper",
            "offensive_rating",
            "defensive_rating",
            "expected_offensive_rating",
        ]

    st.dataframe(
        lineup_df[lineup_display_columns].rename(
            columns={
                "production_rank": "Team rank",
                "lineup_players": "Lineup",
                "games_played": "Games",
                "minutes": "Minutes",
                "possessions": "Possessions",
                "points_for": "Points for",
                "points_against": "Points against",
                "offensive_rating": "Offensive rating",
                "defensive_rating": "Defensive rating",
                "net_rating": "Raw net rating",
                "expected_offensive_rating": "Expected offensive rating",
                "production_rating": "Sample-adjusted net rating",
                "production_ci_lower": "95% CI lower",
                "production_ci_upper": "95% CI upper",
            }
        ).round(2),
        hide_index=True,
        width="stretch",
    )

    def shorten_lineup(lineup):
        separator = " | " if " | " in lineup else ", "
        names = []

        for player_name in lineup.split(separator):
            parts = player_name.strip().split()

            if len(parts) > 1:
                names.append(
                    f"{parts[0][0]}. {' '.join(parts[1:])}"
                )
            elif parts:
                names.append(parts[0])

        return " | ".join(names)

    lineup_chart = lineup_df.copy()

    lineup_chart["Lineup"] = [
        f"{index}. {shorten_lineup(names)}"
        for index, names in enumerate(
            lineup_chart["lineup_players"],
            start=1,
        )
    ]

    lineup_order = lineup_chart["Lineup"].tolist()

    rating_columns = ["net_rating"]

    if use_adjusted_rankings:
        rating_columns.append("production_rating")

    lineup_comparison = lineup_chart.melt(
        id_vars=[
            "Lineup",
            "lineup_players",
            "possessions",
        ],
        value_vars=rating_columns,
        var_name="Metric",
        value_name="Rating",
    )

    lineup_comparison["Metric"] = (
        lineup_comparison["Metric"].replace(
            {
                "net_rating": "Raw net rating",
                "production_rating": "Sample-adjusted net rating",
            }
        )
    )

    st.subheader("Historical Lineup Ratings")

    chart = (
        alt.Chart(lineup_comparison)
        .mark_bar()
        .encode(
            y=alt.Y(
                "Lineup:N",
                title=None,
                sort=lineup_order,
            ),
            yOffset="Metric:N",
            x=alt.X(
                "Rating:Q",
                title="Net points per 100 estimated possessions",
            ),
            color=alt.Color(
                "Metric:N",
                title=None,
            ),
            tooltip=[
                alt.Tooltip(
                    "lineup_players:N",
                    title="Lineup",
                ),
                alt.Tooltip(
                    "possessions:Q",
                    title="Possessions",
                    format=".2f",
                ),
                alt.Tooltip("Metric:N"),
                alt.Tooltip(
                    "Rating:Q",
                    format="+.2f",
                ),
            ],
        )
        .properties(
            height=max(300, 55 * len(lineup_chart))
        )
    )

    st.altair_chart(
        chart,
        width="stretch",
    )

    if use_adjusted_rankings:
        st.subheader("Uncertainty in Sample-Adjusted Ratings")

        interval_rows = lineup_chart.dropna(
            subset=[
                "production_ci_lower",
                "production_ci_upper",
            ]
        )

        intervals = (
            alt.Chart(interval_rows)
            .mark_rule(
                color="#2563eb",
                strokeWidth=3,
            )
            .encode(
                y=alt.Y(
                    "Lineup:N",
                    title=None,
                    sort=lineup_order,
                ),
                x=alt.X(
                    "production_ci_lower:Q",
                    title=(
                        "Sample-adjusted net points "
                        "per 100 possessions"
                    ),
                ),
                x2="production_ci_upper:Q",
            )
        )

        estimates = (
            alt.Chart(lineup_chart)
            .mark_point(
                color="#2563eb",
                filled=True,
                size=90,
            )
            .encode(
                y=alt.Y(
                    "Lineup:N",
                    title=None,
                    sort=lineup_order,
                ),
                x="production_rating:Q",
                tooltip=[
                    alt.Tooltip(
                        "lineup_players:N",
                        title="Lineup",
                    ),
                    alt.Tooltip(
                        "possessions:Q",
                        title="Possessions",
                        format=".2f",
                    ),
                    alt.Tooltip(
                        "production_rating:Q",
                        title="Adjusted rating",
                        format="+.2f",
                    ),
                    alt.Tooltip(
                        "production_ci_lower:Q",
                        title="95% CI lower",
                        format="+.2f",
                    ),
                    alt.Tooltip(
                        "production_ci_upper:Q",
                        title="95% CI upper",
                        format="+.2f",
                    ),
                ],
            )
        )

        zero_line = (
            alt.Chart(pd.DataFrame({"zero": [0]}))
            .mark_rule(
                color="#777777",
                strokeDash=[4, 4],
            )
            .encode(x="zero:Q")
        )

        interval_chart = (
            zero_line + intervals + estimates
        ).properties(
            height=max(300, 35 * len(lineup_chart))
        )

        st.altair_chart(
            interval_chart,
            width="stretch",
        )

        st.caption(
            "Dots show sample-adjusted net ratings. Horizontal lines show "
            "saved 95% game-level bootstrap confidence intervals. Wider "
            "intervals indicate greater uncertainty. Missing intervals "
            "mean there was insufficient bootstrap support. These intervals "
            "describe estimation uncertainty, not future-game prediction ranges."
        )

st.divider()


# Scenario recommendations and player filters.
st.header("Recommended Five-Player Lineups")

st.write(
    "Explore the top lineup recommendations for the selected team "
    "across five game situations."
)

active_weights = model_info.get("blend_weights", {})
if active_weights:
    st.caption(
        "Active scoring weights: "
        f"scenario features {active_weights.get('base', 0):.0%}, "
        f"lineup history {active_weights.get('history', 0):.0%}, "
        f"teammate pairs {active_weights.get('pair', 0):.0%}. "
        "The selected situation also determines which lineup constraints apply."
    )

scenario_labels = {
    "balanced": "Balanced",
    "offensive": "Offensive",
    "defensive": "Defensive",
    "closing": "Closing",
    "small_ball": "Small ball",
}

selected_scenario = st.selectbox(
    "Choose a game situation",
    options=list(scenario_labels),
    format_func=lambda scenario: scenario_labels[scenario],
    key="recommendation_scenario",
)

optimization_players_df = run_query(
    """
    SELECT
        player_id,
        full_name
    FROM vw_available_optimization_players
    WHERE team_id = %s
    ORDER BY full_name, player_id;
    """,
    (selected_team_id,),
)

player_labels = {
    int(row["player_id"]): row["full_name"]
    for row in optimization_players_df.to_dict("records")
}

required_player_ids = st.multiselect(
    "Players every recommended lineup must include",
    options=list(player_labels),
    format_func=player_labels.get,
    key=f"required_lineup_players_{selected_team_id}",
)

excluded_player_ids = st.multiselect(
    "Players to exclude from recommendations",
    options=list(player_labels),
    format_func=player_labels.get,
    key=f"excluded_lineup_players_{selected_team_id}",
)

conflicting_player_ids = (
    set(required_player_ids) & set(excluded_player_ids)
)

recommendations_df = pd.DataFrame()

if conflicting_player_ids:
    st.warning(
        "A player cannot be both required and excluded. "
        "Remove the player from one of the selections."
    )

elif len(required_player_ids) > 5:
    st.warning(
        "A lineup contains five players. "
        "Select no more than five required players."
    )

else:
    conditions = [
        "team_id = %s",
        "scenario = %s",
        "meets_core_constraints = TRUE",
        "meets_scenario_constraints = TRUE",
    ]

    query_parameters = [
        int(selected_team_id),
        selected_scenario,
    ]

    player_columns = ", ".join(
        f"player_{number}_id"
        for number in range(1, 6)
    )

    for player_id in required_player_ids:
        conditions.append(
            f"%s IN ({player_columns})"
        )
        query_parameters.append(int(player_id))

    for player_id in excluded_player_ids:
        conditions.append(
            f"%s NOT IN ({player_columns})"
        )
        query_parameters.append(int(player_id))

    recommendations_query = f"""
    SELECT
        scenario_rank,
        player_names,
        lineup_score,
        historical_possessions,
        historical_confidence,
        pair_chemistry_score
    FROM lineup_scenario_scores
    WHERE {" AND ".join(conditions)}
    ORDER BY scenario_rank ASC, lineup_key ASC
    LIMIT 10;
    """

    recommendations_df = run_query(
        recommendations_query,
        tuple(query_parameters),
    )

    if not recommendations_df.empty:
        recommendations_df["scenario_rank"] = range(
            1,
            len(recommendations_df) + 1,
        )

if recommendations_df.empty:
    st.info(
        "No eligible lineups match your team, scenario, "
        "and player filters."
    )

else:
    numeric_columns = [
        "lineup_score",
        "historical_possessions",
        "pair_chemistry_score",
    ]

    for column in numeric_columns:
        recommendations_df[column] = pd.to_numeric(
            recommendations_df[column],
            errors="coerce",
        )

    recommendations_display = recommendations_df.rename(
        columns={
            "scenario_rank": "Rank",
            "player_names": "Lineup",
            "lineup_score": "Lineup score",
            "historical_possessions": "Historical possessions",
            "historical_confidence": "Historical confidence",
            "pair_chemistry_score": "Pair chemistry",
        }
    ).round(2)

    st.dataframe(
        recommendations_display,
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Lineup scores range from 0 to 100 within each team and "
        "game situation. They are relative rankings, not win probabilities. "
        "Historical possessions describe the exact five-player lineup."
    )

    st.download_button(
        label="Download lineup recommendations",
        data=recommendations_display.to_csv(index=False),
        file_name=(
            f"{selected_abbreviation.lower()}_"
            f"{selected_scenario}_recommendations.csv"
        ),
        mime="text/csv",
        key="download_lineup_recommendations",
    )

st.divider()


# Teammate combinations.
st.header("Teammate Combinations")

st.write(
    "Identify which two-player combinations produced the strongest "
    "net ratings while sharing the court."
)

minimum_pair_minutes = st.sidebar.slider(
    "Minimum teammate minutes",
    min_value=25,
    max_value=500,
    value=100,
    step=25,
)

maximum_pairs = st.sidebar.slider(
    "Number of teammate pairs",
    min_value=5,
    max_value=25,
    value=10,
    step=5,
)

pair_query = """
SELECT
    pa.full_name AS player_a,
    pb.full_name AS player_b,
    SUM(ls.seconds_played) / 60.0 AS minutes_together,
    100 * SUM(ls.points_for - ls.points_against)
        / NULLIF(SUM(ls.estimated_possessions), 0) AS net_rating
FROM lineup_stint_players a
JOIN lineup_stint_players b
    ON a.stint_id = b.stint_id
    AND a.team_id = b.team_id
    AND a.player_id < b.player_id
JOIN lineup_stints ls
    ON ls.stint_id = a.stint_id
JOIN players pa
    ON pa.player_id = a.player_id
JOIN players pb
    ON pb.player_id = b.player_id
WHERE a.team_id = %s
GROUP BY
    a.player_id,
    b.player_id,
    pa.full_name,
    pb.full_name
HAVING SUM(ls.seconds_played) / 60.0 >= %s
ORDER BY net_rating DESC;
"""

pair_df = run_query(
    pair_query,
    (
        selected_team_id,
        minimum_pair_minutes,
    ),
)

if pair_df.empty:
    st.warning(
        "No teammate pairs meet the selected minimum-minute requirement."
    )

else:
    pair_df = pair_df.head(maximum_pairs).copy()

    pair_df["minutes_together"] = pd.to_numeric(
        pair_df["minutes_together"]
    ).astype(float).round(2)

    pair_df["net_rating"] = pd.to_numeric(
        pair_df["net_rating"]
    ).astype(float).round(2)

    pair_df["Pair"] = (
        pair_df["player_a"] + " + " + pair_df["player_b"]
    )

    st.dataframe(
        pair_df[
            [
                "Pair",
                "minutes_together",
                "net_rating",
            ]
        ].rename(
            columns={
                "minutes_together": "Minutes together",
                "net_rating": "Net rating",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Teammate Net Rating")

    chart = (
        alt.Chart(pair_df)
        .mark_bar()
        .encode(
            y=alt.Y(
                "Pair:N",
                title=None,
                sort="-x",
            ),
            x=alt.X(
                "net_rating:Q",
                title="Net rating per 100 estimated possessions",
            ),
            color=alt.condition(
                alt.datum.net_rating >= 0,
                alt.value("#2ca02c"),
                alt.value("#d62728"),
            ),
            tooltip=[
                alt.Tooltip("Pair:N"),
                alt.Tooltip(
                    "minutes_together:Q",
                    title="Minutes together",
                    format=".2f",
                ),
                alt.Tooltip(
                    "net_rating:Q",
                    title="Net rating",
                    format="+.2f",
                ),
            ],
        )
    )

    st.altair_chart(chart, width="stretch")

st.divider()


# Player shot map.
st.header("Player Shot Map")

st.write(
    "Select a player to view where their shots were attempted "
    "and whether each shot was made or missed."
)

shot_players_query = """
SELECT DISTINCT
    p.player_id,
    p.full_name
FROM shots s
JOIN players p
    ON p.player_id = s.player_id
WHERE s.team_id = %s
ORDER BY p.full_name;
"""

shot_players_df = run_query(
    shot_players_query,
    (selected_team_id,),
)

shot_player_names = shot_players_df["full_name"].tolist()

selected_shot_player = st.selectbox(
    "Select a player for the shot map",
    options=shot_player_names,
)

selected_shot_player_row = shot_players_df[
    shot_players_df["full_name"] == selected_shot_player
].iloc[0]

selected_shot_player_id = int(
    selected_shot_player_row["player_id"]
)

player_shots_query = """
SELECT
    loc_x,
    loc_y,
    shot_made,
    shot_type,
    action_type,
    shot_distance,
    shot_zone_basic,
    shot_zone_area
FROM shots
WHERE team_id = %s
  AND player_id = %s
  AND loc_x IS NOT NULL
  AND loc_y IS NOT NULL
  AND loc_y BETWEEN -50 AND 500;
"""

player_shots_df = run_query(
    player_shots_query,
    (
        selected_team_id,
        selected_shot_player_id,
    ),
)

if player_shots_df.empty:
    st.warning(
        "No shot-location data are available for this player."
    )

else:
    player_shots_df["loc_x"] = pd.to_numeric(
        player_shots_df["loc_x"]
    ).astype(float)

    player_shots_df["loc_y"] = pd.to_numeric(
        player_shots_df["loc_y"]
    ).astype(float)

    player_shots_df["shot_distance"] = pd.to_numeric(
        player_shots_df["shot_distance"]
    ).astype(float)

    player_shots_df["Result"] = player_shots_df["shot_made"].map(
        {
            1: "Made",
            0: "Missed",
            True: "Made",
            False: "Missed",
        }
    )

    total_attempts = len(player_shots_df)

    total_makes = (
        player_shots_df["Result"] == "Made"
    ).sum()

    field_goal_percentage = (
        total_makes / total_attempts
        if total_attempts > 0
        else 0
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Shot attempts",
        total_attempts,
    )

    metric2.metric(
        "Shots made",
        total_makes,
    )

    metric3.metric(
        "Field-goal percentage",
        f"{field_goal_percentage:.1%}",
    )

    shot_map = (
        alt.Chart(player_shots_df)
        .mark_circle(
            size=55,
            opacity=0.65,
        )
        .encode(
            x=alt.X(
                "loc_x:Q",
                title="Horizontal court location",
                scale=alt.Scale(
                    domain=[-250, 250]
                ),
            ),
            y=alt.Y(
                "loc_y:Q",
                title="Distance from baseline",
                scale=alt.Scale(
                    domain=[-50, 500]
                ),
            ),
            color=alt.Color(
                "Result:N",
                scale=alt.Scale(
                    domain=["Made", "Missed"],
                    range=["#2ca02c", "#d62728"],
                ),
            ),
            tooltip=[
                alt.Tooltip("Result:N"),
                alt.Tooltip(
                    "shot_type:N",
                    title="Shot type",
                ),
                alt.Tooltip(
                    "action_type:N",
                    title="Action",
                ),
                alt.Tooltip(
                    "shot_distance:Q",
                    title="Distance",
                    format=".0f",
                ),
                alt.Tooltip(
                    "shot_zone_basic:N",
                    title="Zone",
                ),
                alt.Tooltip(
                    "shot_zone_area:N",
                    title="Area",
                ),
            ],
        )
        .properties(
            height=600,
            title=f"{selected_shot_player} Shot Locations",
        )
        .interactive()
    )

    st.altair_chart(
        shot_map,
        width="stretch",
    )

st.divider()


# Downloads.
st.header("Download Dashboard Results")

st.write(
    "Download the filtered results for additional analysis "
    "or portfolio documentation."
)

download_column1, download_column2, download_column3 = st.columns(3)

with download_column1:
    st.download_button(
        label="Download player shooting",
        data=shooting_df.to_csv(index=False),
        file_name=(
            f"{selected_abbreviation.lower()}_player_shooting.csv"
        ),
        mime="text/csv",
        disabled=shooting_df.empty,
    )

    st.download_button(
        label="Download shot-zone value",
        data=zone_df.to_csv(index=False),
        file_name=(
            f"{selected_abbreviation.lower()}_shot_zones.csv"
        ),
        mime="text/csv",
        disabled=zone_df.empty,
    )

    st.download_button(
        label="Download player impact",
        data=player_impact_df.to_csv(index=False),
        file_name=(
            f"{selected_abbreviation.lower()}_player_impact.csv"
        ),
        mime="text/csv",
        disabled=player_impact_df.empty,
    )

    st.download_button(
        label="Download lineup performance",
        data=lineup_df.to_csv(index=False),
        file_name=(
            f"{selected_abbreviation.lower()}_lineups.csv"
        ),
        mime="text/csv",
        disabled=lineup_df.empty,
    )

with download_column3:
    st.download_button(
        label="Download teammate pairs",
        data=pair_df.to_csv(index=False),
        file_name=(
            f"{selected_abbreviation.lower()}_teammate_pairs.csv"
        ),
        mime="text/csv",
        disabled=pair_df.empty,
    )

    st.download_button(
        label="Download player shot map",
        data=player_shots_df.to_csv(index=False),
        file_name=(
            f"{selected_abbreviation.lower()}_"
            f"{selected_shot_player.lower().replace(' ', '_')}_shots.csv"
        ),
        mime="text/csv",
        disabled=player_shots_df.empty,
    )

st.divider()


# Methodology.
with st.expander("Methodology and limitations"):
    st.markdown(
        """
        ### Data source

        Game, box-score, play-by-play, and shot-chart records originate
        from official NBA Stats and NBA live-data feeds. Historical game logs,
        box scores, play-by-play, and shot charts are validated before publication.

        ### Expected-shot model

        Expected shooting results come from the production location-based
        Random Forest model using:

        - Shot distance
        - Horizontal and vertical court coordinates
        - Two-point or three-point shot type
        - NBA shot-zone classifications
        - Shot action type

        Historical shooting comparisons use the full-season production fit.
        Chronological benchmark evaluation refits the shot model using each
        training period only.

        Player identity is excluded from the model. This allows actual
        shooting results to be compared with the difficulty and location
        of each player's attempts.

        ### Possessions

        Possessions are estimated from play-by-play field-goal attempts,
        free throws, turnovers, and offensive rebounds. Therefore,
        lineup ratings should be treated as exploratory estimates.

        ### On/off statistics

        On/off ratings describe how the team performed during a player's
        on-court and off-court minutes. They do not prove that the player
        caused the difference because teammate quality, opponent quality,
        injuries, and game situations are not yet controlled.

        ### Sample sizes

        Lineup and teammate results can be unstable when based on limited
        minutes or possessions. Use the sidebar filters to increase the
        minimum sample requirements.

        ### Historical lineup rankings

        Sample-adjusted rankings use the saved team-shrunk net rating and
        require at least 100 estimated possessions. Raw ratings remain
        available in the ranking selector. The saved 95% confidence intervals
        come from game-level bootstrap samples and describe estimation
        uncertainty rather than future-game prediction ranges.

        ### Lineup recommendations

        The optimizer combines player-based scenario scores, historical
        lineup evidence, and teammate-pair evidence. Required-player and
        excluded-player filters search all eligible scored candidates.
        Scores are relative to the selected team and scenario and are not
        win probabilities. Availability reflects the saved dataset.

        ### Project scope

        This version covers all 30 NBA teams
        during the 2024–25 regular season.
        """
    )

st.divider()

st.caption(
    "NBA Analytics Portfolio Project | "
    "All 30 NBA teams | "
    "2024–25 Regular Season"
)

with st.sidebar:
    st.divider()
    st.caption("Data: Official NBA Stats and live-data feeds")
    st.caption("Season: 2024–25 Regular Season")
    st.caption(f"Teams: {len(teams_df)} NBA teams")
