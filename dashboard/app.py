from pathlib import Path
import sys
import altair as alt
import mysql.connector
import streamlit as st
from mysql.connector import Error
import pandas as pd

# Locate the src folder so app.py can import config.py.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# Import the MySQL settings from src/config.py.
from config import (
    MYSQL_DATABASE,
    MYSQL_HOST,
    MYSQL_PORT,
    MYSQL_USER,
)


# Configure the browser tab and dashboard layout.
st.set_page_config(
    page_title="NBA Analytics Dashboard",
    page_icon="🏀",
    layout="wide",
)


# Dashboard heading.
st.title("NBA Analytics Dashboard")
st.caption("Houston Rockets and Oklahoma City Thunder — 2024–25 Regular Season")


# Ask for the password without storing it in the code.
with st.sidebar:
    st.header("Database Connection")

    mysql_password = st.text_input(
        "MySQL password",
        type="password",
    )


# Stop until the user enters a password.
if not mysql_password:
    st.info("Enter your MySQL root password in the sidebar to connect.")
    st.stop()


# Cache the connection so Streamlit does not reconnect after every interaction.
@st.cache_resource
def get_database_connection(password):
    return mysql.connector.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=password,
        database=MYSQL_DATABASE,
    )


# Attempt to connect to MySQL.
try:
    connection = get_database_connection(mysql_password)

    if connection.is_connected():
        st.sidebar.success("Database connected")

except Error as error:
    st.error(f"Database connection failed: {error}")
    st.stop()


# Run a SQL query and return the results as a pandas DataFrame.
def run_query(query, parameters=None):
    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute(query, parameters or ())
        rows = cursor.fetchall()
        return pd.DataFrame(rows)

    finally:
        cursor.close()


# Retrieve the two project teams.
teams_query = """
SELECT
    team_id,
    team_name,
    abbreviation
FROM teams
WHERE abbreviation IN ('HOU', 'OKC')
ORDER BY team_name;
"""

teams_df = run_query(teams_query)


# Create a dropdown displaying team names.
team_names = teams_df["team_name"].tolist()

selected_team_name = st.sidebar.selectbox(
    "Select a team",
    options=team_names,
)


# Retrieve the selected team's ID and abbreviation.
selected_team = teams_df[
    teams_df["team_name"] == selected_team_name
].iloc[0]

selected_team_id = int(selected_team["team_id"])
selected_abbreviation = selected_team["abbreviation"]


# Query the selected team's season summary.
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


# Add a section heading for the selected team.
st.header(f"{selected_team_name} Season Overview")


# Display six summary cards across the page.
column1, column2, column3, column4, column5, column6 = st.columns(6)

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

# Separate the overview from the shooting section.
st.divider()

st.header("Player Shooting")
st.write(
    "Compare each player's actual shooting percentage with the "
    "percentage expected from the types and locations of their shots."
)


# Allow the user to control the minimum sample size.
minimum_attempts = st.sidebar.slider(
    "Minimum shot attempts",
    min_value=0,
    max_value=500,
    value=100,
    step=25,
)


# Retrieve shooting results for the selected team.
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
    (
        selected_team_id,
        minimum_attempts,
    ),
)

# Handle the possibility that no player meets the selected minimum.
if shooting_df.empty:
    st.warning(
        "No players meet the selected minimum-attempt requirement."
    )

else:
    # Create a copy for presentation formatting.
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

        # Display the most useful columns in a readable table.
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
        use_container_width=True,
    )

    st.subheader("Actual vs. Expected Field-Goal Percentage")

    # Use the original database decimals, not shooting_display.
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
    )

    shooting_chart = shooting_chart.melt(
        id_vars="Player",
        var_name="Metric",
        value_name="Percentage",
    )

    chart = (
        alt.Chart(shooting_chart)
        .mark_bar()
        .encode(
            x=alt.X(
                "Player:N",
                title="Player",
                sort=None,
            ),
            xOffset="Metric:N",
            y=alt.Y(
                "Percentage:Q",
                title="Field-goal percentage",
                axis=alt.Axis(format=".1%"),
                scale=alt.Scale(domain=[0, 0.7]),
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

    st.altair_chart(
        chart,
        use_container_width=True,
    )

    st.divider()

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
    (
        selected_team_id,
        minimum_zone_attempts,
    ),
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

    zone_display["Actual points per shot"] = (
        pd.to_numeric(
            zone_display["actual_points_per_shot"]
        ).astype(float)
    ).round(3)

    zone_display["Expected points per shot"] = (
        pd.to_numeric(
            zone_display["expected_points_per_shot"]
        ).astype(float)
    ).round(3)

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
        use_container_width=True,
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
            y=alt.Y(
                "Zone:N",
                title=None,
                sort="-x",
            ),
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

    st.altair_chart(
        chart,
        use_container_width=True,
    )
st.divider()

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
    (
        selected_team_id,
        minimum_impact_possessions,
    ),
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
        player_impact_df
        .sort_values(
            ["consensus_rank", "ridge_apm"],
            ascending=[True, False],
        )
        .iloc[0]
    )

    ridge_leader = player_impact_df.loc[
        player_impact_df["ridge_apm"].idxmax()
    ]

    on_off_leader = player_impact_df.loc[
        player_impact_df["on_off_net_rating_swing"].idxmax()
    ]

    metric_column1, metric_column2, metric_column3, metric_column4 = (
        st.columns(4)
    )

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

    display_numeric_columns = [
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

    impact_display[display_numeric_columns] = (
        impact_display[display_numeric_columns].round(2)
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
        use_container_width=True,
    )


    st.subheader("Impact Metric Comparison")

    impact_chart_source = (
        player_impact_df
        .sort_values(
            ["consensus_rank", "ridge_apm"],
            ascending=[True, False],
        )
        .head(15)
        .copy()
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
        .mark_rule(
            color="#555555",
            strokeWidth=1,
        )
        .encode(
            x="rating:Q",
        )
    )

    impact_points = (
        alt.Chart(impact_chart_source)
        .mark_point(
            filled=True,
            size=100,
        )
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
                alt.Tooltip(
                    "full_name:N",
                    title="Player",
                ),
                alt.Tooltip(
                    "metric:N",
                    title="Metric",
                ),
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
        height=max(
            350,
            30 * len(player_order),
        )
    )

    st.altair_chart(
        impact_chart,
        use_container_width=True,
    )

    st.caption(
        "Ridge APM is team-specific and controls for teammates, "
        "opponent team, period, and home-court context. Because opponent "
        "player lineups are not stored, it is not full NBA RAPM."
    )


st.divider()

st.header("Five-Player Lineup Performance")
st.write(
    "Compare the offensive, defensive, and net ratings of the "
    "five-player combinations used by the selected team."
)


minimum_lineup_possessions = st.sidebar.slider(
    "Minimum lineup possessions",
    min_value=10,
    max_value=200,
    value=50,
    step=10,
)


maximum_lineups = st.sidebar.slider(
    "Number of lineups to display",
    min_value=5,
    max_value=25,
    value=10,
    step=5,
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
ORDER BY net_rating DESC;
"""

lineup_df = run_query(
    lineup_query,
    (
        selected_team_id,
        minimum_lineup_possessions,
    ),
)

if lineup_df.empty:
    st.warning(
        "No lineups meet the selected minimum-possession requirement."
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

    for column in lineup_numeric_columns:
        lineup_df[column] = pd.to_numeric(
            lineup_df[column]
        ).astype(float)

    lineup_df[lineup_numeric_columns] = (
        lineup_df[lineup_numeric_columns].round(2)
    )

    st.dataframe(
        lineup_df[
            [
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
        ].rename(
            columns={
                "lineup_players": "Lineup",
                "minutes": "Minutes",
                "possessions": "Possessions",
                "points_for": "Points for",
                "points_against": "Points against",
                "offensive_rating": "Offensive rating",
                "defensive_rating": "Defensive rating",
                "net_rating": "Net rating",
                "expected_offensive_rating": "Expected offensive rating",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    lineup_chart = lineup_df[
        [
            "lineup_players",
            "net_rating",
            "possessions",
        ]
    ].copy()


    def shorten_lineup(lineup):
        player_names = lineup.split(" | ")

        shortened_names = []

        for player_name in player_names:
            name_parts = player_name.split()

            if len(name_parts) > 1:
                shortened_names.append(
                    f"{name_parts[0][0]}. {' '.join(name_parts[1:])}"
                )
            else:
                shortened_names.append(player_name)

        return " | ".join(shortened_names)


    lineup_chart["Lineup"] = (
        lineup_chart["lineup_players"].apply(shorten_lineup)
    )  
    st.subheader("Lineup Net Rating")

    chart = (
        alt.Chart(lineup_chart)
        .mark_bar()
        .encode(
            y=alt.Y(
                "Lineup:N",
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
                    "net_rating:Q",
                    title="Net rating",
                    format="+.2f",
                ),
            ],
        )
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )

st.divider()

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
        pair_df["player_a"]
        + " + "
        + pair_df["player_b"]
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
        use_container_width=True,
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

    st.altair_chart(
        chart,
        use_container_width=True,
    )

st.divider()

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
    st.warning("No shot-location data are available for this player.")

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

    player_shots_df["Result"] = player_shots_df[
        "shot_made"
    ].map(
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
        use_container_width=True,
    )
st.divider()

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

with st.expander("Methodology and limitations"):
    st.markdown(
        """
        ### Data source

        Game, box-score, play-by-play, and shot-chart records originate
        from NBA.com Stats and were collected through the `nba_api`
        Python package.

        ### Expected-shot model

        Expected shooting results come from a baseline logistic-regression
        model using:

        - Shot distance
        - Horizontal and vertical court coordinates
        - Two-point or three-point shot type
        - NBA shot-zone classifications
        - Shot action type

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

        ### Project scope

        This version covers the Houston Rockets and Oklahoma City Thunder
        during the 2024–25 regular season.
        """
    )

st.divider()

st.caption(
    "NBA Analytics Portfolio Project | "
    "Houston Rockets and Oklahoma City Thunder | "
    "2024–25 Regular Season"
)

with st.sidebar:
    st.divider()

    st.caption(
        "Data: NBA.com Stats via nba_api"
    )

    st.caption(
        "Season: 2024–25 Regular Season"
    )

    st.caption(
        "Teams: HOU and OKC"
    )