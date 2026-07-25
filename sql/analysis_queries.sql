USE nba_analytics;

-- -------------------------------------------------------------------------
-- PHASES 1-2: SHOTS AND EXPECTED VALUE
-- -------------------------------------------------------------------------

-- 1. Where does each player shoot from?
SELECT
    p.full_name,
    s.shot_zone_basic,
    s.shot_zone_area,
    COUNT(*) AS attempts,
    ROUND(AVG(s.shot_made), 3) AS field_goal_percentage
FROM shots s
JOIN players p
    ON p.player_id = s.player_id
GROUP BY
    p.full_name,
    s.shot_zone_basic,
    s.shot_zone_area
HAVING COUNT(*) >= 5
ORDER BY attempts DESC;

-- 2. Who shoots above the model's expectation?
SELECT
    player_id,
    full_name,
    team_id,
    shot_attempts,
    field_goal_percentage,
    expected_field_goal_percentage,
    shooting_over_expected,
    actual_points_per_shot,
    expected_points_per_shot
FROM vw_player_shooting
WHERE shot_attempts >= 25
ORDER BY shooting_over_expected DESC;

-- 3. Which locations produce the highest expected value?
SELECT
    shot_zone_basic,
    shot_zone_area,
    shot_zone_range,
    attempts,
    field_goal_percentage,
    actual_points_per_shot,
    expected_points_per_shot
FROM vw_shot_zone_value
WHERE attempts >= 25
ORDER BY expected_points_per_shot DESC;

-- -------------------------------------------------------------------------
-- PHASE 3: PLAYER IMPACT AND LINEUP CONTEXT
-- -------------------------------------------------------------------------

-- 4. Which players have the best official raw plus-minus?
-- The minutes requirement reduces very small samples.
SELECT *
FROM vw_player_raw_plus_minus
WHERE minutes >= 200
ORDER BY raw_plus_minus DESC;

-- 5. Which players have the strongest on/off net-rating swing?
SELECT *
FROM vw_player_on_off
WHERE on_minutes >= 50
ORDER BY on_off_net_rating_swing DESC;

-- 6. Which teammate pairs performed best while sharing the floor?
SELECT
    a.team_id,
    pa.full_name AS player_a,
    pb.full_name AS player_b,
    ROUND(SUM(ls.seconds_played) / 60, 2) AS minutes_together,
    ROUND(SUM(ls.estimated_possessions), 2) AS possessions_together,
    ROUND(
        100 * SUM(ls.points_for - ls.points_against)
        / NULLIF(SUM(ls.estimated_possessions), 0),
        2
    ) AS net_rating
FROM lineup_stint_players a
JOIN lineup_stint_players b
    ON b.stint_id = a.stint_id
    AND b.team_id = a.team_id
    AND b.player_id > a.player_id
JOIN lineup_stints ls
    ON ls.stint_id = a.stint_id
JOIN players pa
    ON pa.player_id = a.player_id
JOIN players pb
    ON pb.player_id = b.player_id
GROUP BY
    a.team_id,
    a.player_id,
    b.player_id,
    pa.full_name,
    pb.full_name
HAVING possessions_together >= 100
ORDER BY net_rating DESC;

-- 7. Final Phase 3 player-impact comparison.
SELECT
    team_abbreviation,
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
WHERE meets_threshold = TRUE
ORDER BY
    team_abbreviation,
    consensus_rank,
    ridge_apm DESC;

-- -------------------------------------------------------------------------
-- PHASE 4: RELIABILITY-AWARE HISTORICAL LINEUP RANKINGS
-- -------------------------------------------------------------------------

-- 8. Production-ranked historical lineups.
-- The view contains only lineups meeting the 100-possession threshold.
SELECT
    team_abbreviation,
    production_rank_team,
    player_names,
    games_played,
    minutes,
    possessions,
    raw_net_rating,
    production_rating,
    production_rating_vs_team,
    production_ci_lower,
    production_ci_upper,
    player_impact_projected_net_rating,
    sample_size_category
FROM vw_lineup_rankings
ORDER BY
    team_abbreviation,
    production_rank_team;

-- 9. Largest disagreements between raw and shrunk lineup performance.
SELECT
    team,
    player_names,
    possessions,
    net_rating AS raw_net_rating,
    production_rating,
    ROUND(net_rating - production_rating, 2) AS shrinkage_adjustment,
    shrunk_net_rating_ci_lower,
    shrunk_net_rating_ci_upper
FROM lineup_analysis
WHERE possessions >= 25
ORDER BY ABS(net_rating - production_rating) DESC;

-- -------------------------------------------------------------------------
-- PHASE 5: LINEUP OPTIMIZATION
-- -------------------------------------------------------------------------

-- 10. Available player pools and required roles.
SELECT
    team_abbreviation,
    COUNT(*) AS available_players,
    SUM(is_primary_ball_handler) AS primary_ball_handlers,
    SUM(is_capable_shooter) AS capable_shooters,
    ROUND(AVG(projected_offense_score), 2) AS average_offense_score,
    ROUND(AVG(projected_defense_score), 2) AS average_defense_score
FROM vw_available_optimization_players
GROUP BY team_abbreviation
ORDER BY team_abbreviation;

-- 11. Inspect every available player's role and component scores.
SELECT
    team_abbreviation,
    full_name,
    position_group,
    is_primary_ball_handler,
    is_capable_shooter,
    ridge_apm,
    impact_reliability,
    ball_handler_score,
    spacing_score,
    turnover_risk_score,
    projected_offense_score,
    projected_defense_score
FROM vw_available_optimization_players
ORDER BY
    team_abbreviation,
    projected_offense_score DESC,
    projected_defense_score DESC;

-- 12. Rank-1 production recommendation for every team and scenario.
SELECT
    team_abbreviation,
    scenario,
    player_names,
    primary_ball_handler_count,
    capable_shooter_count,
    guard_count,
    wing_count,
    big_count,
    projected_offense_score,
    projected_defense_score,
    spacing_score,
    turnover_risk_score,
    historically_observed,
    historical_possessions,
    historical_confidence,
    pair_chemistry_score,
    pair_evidence_reliability,
    evidence_adjusted_score,
    lineup_score
FROM vw_lineup_recommendations
WHERE scenario_rank = 1
ORDER BY
    team_abbreviation,
    FIELD(
        scenario,
        'balanced',
        'offensive',
        'defensive',
        'closing',
        'small_ball'
    );

-- 13. Top five alternatives for a selected team and scenario.
SELECT
    scenario_rank,
    player_names,
    position_groups,
    projected_offense_score,
    projected_defense_score,
    spacing_score,
    turnover_risk_score,
    historically_observed,
    historical_possessions,
    pair_chemistry_score,
    evidence_adjusted_score,
    lineup_score
FROM vw_lineup_recommendations
WHERE
    team_abbreviation = 'HOU'
    AND scenario = 'balanced'
    AND scenario_rank <= 5
ORDER BY scenario_rank;

-- 14. How restrictive is each scenario?
SELECT
    team_abbreviation,
    scenario,
    COUNT(*) AS core_qualified_candidates,
    SUM(meets_scenario_constraints) AS valid_candidates,
    ROUND(
        100 * SUM(meets_scenario_constraints) / COUNT(*),
        2
    ) AS valid_percentage
FROM lineup_scenario_scores
GROUP BY
    team_abbreviation,
    scenario
ORDER BY
    team_abbreviation,
    FIELD(
        scenario,
        'balanced',
        'offensive',
        'defensive',
        'closing',
        'small_ball'
    );

-- 15. Why do lineups fail scenario constraints?
SELECT
    team_abbreviation,
    scenario,
    scenario_constraint_status,
    COUNT(*) AS lineups
FROM lineup_scenario_scores
WHERE meets_scenario_constraints = FALSE
GROUP BY
    team_abbreviation,
    scenario,
    scenario_constraint_status
ORDER BY
    team_abbreviation,
    scenario,
    lineups DESC;

-- 16. Which top lineup is reused across multiple scenarios?
SELECT
    team_abbreviation,
    lineup_key,
    player_names,
    COUNT(*) AS rank_one_scenarios,
    GROUP_CONCAT(
        scenario
        ORDER BY FIELD(
            scenario,
            'balanced',
            'offensive',
            'defensive',
            'closing',
            'small_ball'
        )
        SEPARATOR ', '
    ) AS scenarios
FROM vw_lineup_recommendations
WHERE scenario_rank = 1
GROUP BY
    team_abbreviation,
    lineup_key,
    player_names
ORDER BY
    team_abbreviation,
    rank_one_scenarios DESC,
    player_names;

-- 17. Frozen positive-Ridge blend weights and uncertainty.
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
ORDER BY FIELD(
    weight_name,
    'base_weight',
    'history_weight',
    'pair_weight'
);

-- 18. Final untouched-test comparison by method and scenario.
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
WHERE team_abbreviation = 'ALL'
ORDER BY
    FIELD(
        scenario,
        'ALL',
        'balanced',
        'offensive',
        'defensive',
        'closing',
        'small_ball'
    ),
    FIELD(
        method,
        'base_scenario_score',
        'evidence_adjusted_score'
    );

-- 19. Improvement from the base score to the learned evidence blend.
SELECT
    learned.scenario,
    learned.lineups,
    learned.coverage,
    base.weighted_correlation AS base_weighted_correlation,
    learned.weighted_correlation AS learned_weighted_correlation,
    ROUND(
        learned.weighted_correlation
        - base.weighted_correlation,
        4
    ) AS weighted_correlation_improvement,
    base.ranking_stability AS base_ranking_stability,
    learned.ranking_stability AS learned_ranking_stability,
    ROUND(
        learned.ranking_stability
        - base.ranking_stability,
        4
    ) AS ranking_stability_improvement
FROM vw_lineup_validation_summary learned
JOIN vw_lineup_validation_summary base
    ON base.team_abbreviation = learned.team_abbreviation
    AND base.scenario = learned.scenario
    AND base.method = 'base_scenario_score'
WHERE
    learned.team_abbreviation = 'ALL'
    AND learned.method = 'evidence_adjusted_score'
ORDER BY FIELD(
    learned.scenario,
    'ALL',
    'balanced',
    'offensive',
    'defensive',
    'closing',
    'small_ball'
);

-- 20. Evidence supporting each rank-1 recommendation.
SELECT
    team_abbreviation,
    scenario,
    player_names,
    historically_observed,
    historical_possessions,
    historical_confidence,
    historical_lineup_evidence,
    historical_evidence_reliability,
    pair_chemistry_score,
    pair_evidence_reliability,
    evidence_adjusted_score,
    lineup_score
FROM vw_lineup_recommendations
WHERE scenario_rank = 1
ORDER BY
    team_abbreviation,
    FIELD(
        scenario,
        'balanced',
        'offensive',
        'defensive',
        'closing',
        'small_ball'
    );
