CREATE DATABASE IF NOT EXISTS nba_analytics
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE nba_analytics;

SET FOREIGN_KEY_CHECKS = 0;

DROP VIEW IF EXISTS vw_lineup_performance;
DROP VIEW IF EXISTS vw_player_on_off;
DROP VIEW IF EXISTS vw_player_shooting;
DROP VIEW IF EXISTS vw_shot_zone_value;
DROP VIEW IF EXISTS vw_player_impact;
DROP VIEW IF EXISTS vw_lineup_rankings;
DROP VIEW IF EXISTS vw_lineup_recommendations;
DROP VIEW IF EXISTS vw_available_optimization_players;
DROP VIEW IF EXISTS vw_lineup_validation_summary;


DROP TABLE IF EXISTS lineup_recommendations;
DROP TABLE IF EXISTS lineup_scenario_scores;
DROP TABLE IF EXISTS lineup_optimization_validation_metrics;
DROP TABLE IF EXISTS lineup_blend_learned_weights;
DROP TABLE IF EXISTS player_optimization_features;
DROP TABLE IF EXISTS shot_expected_values;
DROP TABLE IF EXISTS lineup_analysis;
DROP TABLE IF EXISTS lineup_stint_players;
DROP TABLE IF EXISTS lineup_stints;
DROP TABLE IF EXISTS play_by_play;
DROP TABLE IF EXISTS shots;
DROP TABLE IF EXISTS player_game_boxscores;
DROP TABLE IF EXISTS game_teams;
DROP TABLE IF EXISTS games;
DROP TABLE IF EXISTS players;
DROP TABLE IF EXISTS teams;
DROP TABLE IF EXISTS data_sources;
DROP TABLE IF EXISTS player_impact_metrics;

SET FOREIGN_KEY_CHECKS = 1;

CREATE TABLE data_sources (
    source_id INT AUTO_INCREMENT PRIMARY KEY,
    source_name VARCHAR(100) NOT NULL,
    source_url VARCHAR(255) NOT NULL,
    access_method VARCHAR(100) NOT NULL,
    notes TEXT,
    retrieved_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE teams (
    team_id BIGINT PRIMARY KEY,
    team_name VARCHAR(100) NOT NULL,
    abbreviation VARCHAR(5) NOT NULL UNIQUE,
    city VARCHAR(100),
    state VARCHAR(100)
);

CREATE TABLE players (
    player_id BIGINT PRIMARY KEY,
    full_name VARCHAR(150) NOT NULL,
    first_name VARCHAR(100),
    last_name VARCHAR(100),
    is_active BOOLEAN NOT NULL
);

-- One row per NBA game.
CREATE TABLE games (
    game_id VARCHAR(20) PRIMARY KEY,
    game_date DATE NOT NULL,
    season VARCHAR(10) NOT NULL,
    season_type VARCHAR(30) NOT NULL,
    home_team_id BIGINT,
    away_team_id BIGINT,
    home_points INT,
    away_points INT,
    source_id INT,
    CONSTRAINT fk_games_home_team FOREIGN KEY (home_team_id) REFERENCES teams(team_id),
    CONSTRAINT fk_games_away_team FOREIGN KEY (away_team_id) REFERENCES teams(team_id),
    CONSTRAINT fk_games_source FOREIGN KEY (source_id) REFERENCES data_sources(source_id),
    INDEX idx_games_date (game_date),
    INDEX idx_games_season (season, season_type)
);

-- One row per team perspective per game. This preserves the original project table.
CREATE TABLE game_teams (
    game_id VARCHAR(20) NOT NULL,
    team_id BIGINT NOT NULL,
    opponent_team_id BIGINT,
    opponent_abbreviation VARCHAR(5) NOT NULL,
    matchup VARCHAR(50) NOT NULL,
    home_away ENUM('Home', 'Away') NOT NULL,
    team_points INT,
    opponent_points INT,
    win_loss ENUM('W', 'L'),
    PRIMARY KEY (game_id, team_id),
    CONSTRAINT fk_game_teams_game FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE,
    CONSTRAINT fk_game_teams_team FOREIGN KEY (team_id) REFERENCES teams(team_id),
    CONSTRAINT fk_game_teams_opponent FOREIGN KEY (opponent_team_id) REFERENCES teams(team_id),
    INDEX idx_game_teams_team (team_id)
);

CREATE TABLE player_game_boxscores (
    game_id VARCHAR(20) NOT NULL,
    team_id BIGINT NOT NULL,
    player_id BIGINT NOT NULL,
    starter BOOLEAN NOT NULL DEFAULT FALSE,
    position VARCHAR(10),
    minutes DECIMAL(7,2),
    points INT,
    field_goals_made INT,
    field_goals_attempted INT,
    three_pointers_made INT,
    three_pointers_attempted INT,
    free_throws_made INT,
    free_throws_attempted INT,
    offensive_rebounds INT,
    defensive_rebounds INT,
    assists INT,
    steals INT,
    blocks INT,
    turnovers INT,
    personal_fouls INT,
    plus_minus DECIMAL(8,2),
    PRIMARY KEY (game_id, player_id),
    CONSTRAINT fk_box_game FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE,
    CONSTRAINT fk_box_team FOREIGN KEY (team_id) REFERENCES teams(team_id),
    CONSTRAINT fk_box_player FOREIGN KEY (player_id) REFERENCES players(player_id),
    INDEX idx_box_team_player (team_id, player_id)
);

CREATE TABLE shots (
    game_id VARCHAR(20) NOT NULL,
    event_number INT NOT NULL,
    team_id BIGINT NOT NULL,
    player_id BIGINT NOT NULL,
    period INT NOT NULL,
    minutes_remaining INT,
    seconds_remaining INT,
    action_type VARCHAR(100),
    shot_type VARCHAR(20),
    shot_zone_basic VARCHAR(100),
    shot_zone_area VARCHAR(100),
    shot_zone_range VARCHAR(100),
    shot_distance DECIMAL(6,2),
    loc_x DECIMAL(8,2),
    loc_y DECIMAL(8,2),
    shot_made BOOLEAN NOT NULL,
    points_value TINYINT NOT NULL,
    PRIMARY KEY (game_id, event_number),
    CONSTRAINT fk_shots_game FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE,
    CONSTRAINT fk_shots_team FOREIGN KEY (team_id) REFERENCES teams(team_id),
    CONSTRAINT fk_shots_player FOREIGN KEY (player_id) REFERENCES players(player_id),
    INDEX idx_shots_player (player_id),
    INDEX idx_shots_zone (shot_zone_basic, shot_zone_area),
    INDEX idx_shots_location (loc_x, loc_y)
);

CREATE TABLE play_by_play (
    game_id VARCHAR(20) NOT NULL,
    event_number INT NOT NULL,
    action_id INT NOT NULL,
    period INT NOT NULL,
    clock VARCHAR(20),
    seconds_elapsed_game INT,
    event_type INT,
    event_action_type INT,
    team_id BIGINT,
    player1_id BIGINT,
    player2_id BIGINT,
    player3_id BIGINT,
    home_description TEXT,
    neutral_description TEXT,
    visitor_description TEXT,
    score VARCHAR(20),
    score_margin VARCHAR(20),
    PRIMARY KEY (game_id, action_id),
CONSTRAINT fk_pbp_game
    FOREIGN KEY (game_id)
    REFERENCES games(game_id)
    ON DELETE CASCADE,
INDEX idx_pbp_event (game_id, event_number),
INDEX idx_pbp_game_period (game_id, period),
INDEX idx_pbp_players (player1_id, player2_id)
);

-- A stint is a period of game time during which both five-player lineups stay unchanged.
CREATE TABLE lineup_stints (
    stint_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    game_id VARCHAR(20) NOT NULL,
    team_id BIGINT NOT NULL,
    opponent_team_id BIGINT NOT NULL,
    period INT NOT NULL,
    start_event_number INT NOT NULL,
    end_event_number INT NOT NULL,
    start_action_id INT NOT NULL,
    end_action_id INT NOT NULL,
    start_seconds_elapsed INT NOT NULL,
    end_seconds_elapsed INT NOT NULL,
    seconds_played INT NOT NULL,
    points_for INT NOT NULL DEFAULT 0,
    points_against INT NOT NULL DEFAULT 0,
    estimated_possessions DECIMAL(10,3) NOT NULL DEFAULT 0,
    offensive_rating DECIMAL(10,3),
    defensive_rating DECIMAL(10,3),
    net_rating DECIMAL(10,3),
    expected_points_for DECIMAL(10,3),
    shot_quality_per_attempt DECIMAL(10,5),
    CONSTRAINT fk_stint_game FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE,
    CONSTRAINT fk_stint_team FOREIGN KEY (team_id) REFERENCES teams(team_id),
    CONSTRAINT fk_stint_opponent FOREIGN KEY (opponent_team_id) REFERENCES teams(team_id),
    UNIQUE KEY uq_stint (game_id, team_id, start_event_number, end_event_number),
    INDEX idx_stint_team (team_id),
    INDEX idx_stint_game (game_id)
);

CREATE TABLE lineup_stint_players (
    stint_id BIGINT NOT NULL,
    team_id BIGINT NOT NULL,
    player_id BIGINT NOT NULL,
    lineup_slot TINYINT NOT NULL,
    PRIMARY KEY (stint_id, team_id, player_id),
    CONSTRAINT fk_lsp_stint FOREIGN KEY (stint_id) REFERENCES lineup_stints(stint_id) ON DELETE CASCADE,
    CONSTRAINT fk_lsp_team FOREIGN KEY (team_id) REFERENCES teams(team_id),
    CONSTRAINT fk_lsp_player FOREIGN KEY (player_id) REFERENCES players(player_id),
    CHECK (lineup_slot BETWEEN 1 AND 5),
    INDEX idx_lsp_player (player_id),
    INDEX idx_lsp_lineup (stint_id, team_id)
);

-- Model output. One record per shot after expected-value modeling.
CREATE TABLE shot_expected_values (
    game_id VARCHAR(20) NOT NULL,
    event_number INT NOT NULL,
    expected_make_probability DECIMAL(10,7) NOT NULL,
    expected_points DECIMAL(10,7) NOT NULL,
    model_name VARCHAR(100) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    trained_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (game_id, event_number),
    CONSTRAINT fk_xshot_shot FOREIGN KEY (game_id, event_number)
        REFERENCES shots(game_id, event_number) ON DELETE CASCADE
);
CREATE TABLE player_impact_metrics (
    team_id BIGINT NOT NULL,
    player_id BIGINT NOT NULL,

    games INT NOT NULL,
    minutes DECIMAL(12,4) NOT NULL,
    stints INT NOT NULL,
    possessions DECIMAL(12,4) NOT NULL,

    points_for INT NOT NULL,
    points_against INT NOT NULL,

    raw_plus_minus DECIMAL(12,4) NOT NULL,
    stint_plus_minus DECIMAL(12,4) NOT NULL,
    plus_minus_per_game DECIMAL(12,4),
    plus_minus_per_100_possessions DECIMAL(12,4),

    raw_offensive_rating DECIMAL(12,4),
    raw_defensive_rating DECIMAL(12,4),
    raw_net_rating DECIMAL(12,4),

    on_minutes DECIMAL(12,4),
    on_possessions DECIMAL(12,4),
    on_offensive_rating DECIMAL(12,4),
    on_defensive_rating DECIMAL(12,4),
    on_net_rating DECIMAL(12,4),

    off_minutes DECIMAL(12,4),
    off_possessions DECIMAL(12,4),
    off_offensive_rating DECIMAL(12,4),
    off_defensive_rating DECIMAL(12,4),
    off_net_rating DECIMAL(12,4),

    on_offensive_rating_swing DECIMAL(12,4),
    on_defensive_rating_swing DECIMAL(12,4),
    on_off_net_rating_swing DECIMAL(12,4),

    ridge_apm DECIMAL(12,4),
    fold_coefficient_mean DECIMAL(12,4),
    coefficient_stability_std DECIMAL(12,4),
    sign_consistency DECIMAL(8,4),
    ridge_alpha DECIMAL(12,4),

    raw_rank DECIMAL(8,2),
    on_off_rank DECIMAL(8,2),
    ridge_rank DECIMAL(8,2),
    consensus_score DECIMAL(8,4),
    consensus_rank DECIMAL(8,2),

    raw_ridge_gap DECIMAL(12,4),
    on_off_ridge_gap DECIMAL(12,4),

    lineup_context_flag VARCHAR(50) NOT NULL,
    stability_flag VARCHAR(20) NOT NULL,
    high_across_metrics BOOLEAN NOT NULL,
    meets_threshold BOOLEAN NOT NULL,

    created_at TIMESTAMP
        NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (team_id, player_id),

    CONSTRAINT fk_impact_team
        FOREIGN KEY (team_id)
        REFERENCES teams(team_id),

    CONSTRAINT fk_impact_player
        FOREIGN KEY (player_id)
        REFERENCES players(player_id),

    INDEX idx_impact_consensus (
        team_id,
        meets_threshold,
        consensus_rank
    ),

    INDEX idx_impact_ridge (
        team_id,
        ridge_apm
    )
);

-- Phase 4 production output. One row per stable five-player lineup and team.
CREATE TABLE lineup_analysis (
    team_id BIGINT NOT NULL,
    team VARCHAR(5) NOT NULL,
    team_name VARCHAR(100) NOT NULL,
    lineup_key VARCHAR(120) NOT NULL,
    player_names VARCHAR(1000) NOT NULL,

    games_played INT NOT NULL,
    stints_played INT NOT NULL,
    minutes DECIMAL(16,4) NOT NULL,
    possessions DECIMAL(16,4) NOT NULL,
    points_for INT NOT NULL,
    points_against INT NOT NULL,
    offensive_rating DECIMAL(16,4),
    defensive_rating DECIMAL(16,4),
    net_rating DECIMAL(16,4),
    expected_points_for DECIMAL(16,4),
    expected_offensive_rating DECIMAL(16,4),
    raw_plus_minus INT NOT NULL,

    team_total_possessions DECIMAL(16,4) NOT NULL,
    team_points_per_possession DECIMAL(16,6),
    team_offensive_rating DECIMAL(16,4),
    team_defensive_rating DECIMAL(16,4),
    team_net_rating DECIMAL(16,4),
    offensive_rating_vs_team DECIMAL(16,4),
    defensive_rating_vs_team DECIMAL(16,4),
    net_rating_vs_team DECIMAL(16,4),

    sample_size_category VARCHAR(30) NOT NULL,
    sample_size_usage VARCHAR(100) NOT NULL,
    qualifies_for_default_ranking BOOLEAN NOT NULL,

    shrinkage_k DECIMAL(16,4) NOT NULL,
    shrinkage_weight DECIMAL(10,6) NOT NULL,
    shrunk_offensive_rating DECIMAL(16,4),
    shrunk_defensive_rating DECIMAL(16,4),
    shrunk_net_rating DECIMAL(16,4),
    shrunk_net_rating_vs_team DECIMAL(16,4),

    bootstrap_samples INT NOT NULL,
    bootstrap_seed INT NOT NULL,
    bootstrap_valid_samples INT NOT NULL,
    bootstrap_ci_eligible BOOLEAN NOT NULL,
    raw_net_rating_ci_lower DECIMAL(16,4),
    raw_net_rating_ci_upper DECIMAL(16,4),
    shrunk_net_rating_ci_lower DECIMAL(16,4),
    shrunk_net_rating_ci_upper DECIMAL(16,4),
    shrunk_net_rating_ci_width DECIMAL(16,4),

    lineup_player_impact DECIMAL(16,4) NOT NULL,
    player_impact_players TINYINT NOT NULL,
    qualified_player_impacts TINYINT NOT NULL,
    player_impact_ridge_alpha DECIMAL(16,4) NOT NULL,
    all_player_impacts_qualified BOOLEAN NOT NULL,
    player_impact_projected_net_rating DECIMAL(16,4),
    projection_history_weight DECIMAL(10,6) NOT NULL,
    projected_lineup_rating DECIMAL(16,4),
    projected_lineup_rating_vs_team DECIMAL(16,4),
    history_player_projection_gap DECIMAL(16,4),

    production_rating_method VARCHAR(50) NOT NULL,
    production_rating DECIMAL(16,4),
    production_rating_vs_team DECIMAL(16,4),
    production_ranking_eligible BOOLEAN NOT NULL,
    production_rank_team INT,

    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (team_id, lineup_key),

    CONSTRAINT fk_lineup_analysis_team
        FOREIGN KEY (team_id)
        REFERENCES teams(team_id),

    INDEX idx_lineup_production_rank (
        team_id,
        production_ranking_eligible,
        production_rank_team
    ),

    INDEX idx_lineup_production_rating (
        team_id,
        production_rating
    ),

    INDEX idx_lineup_possessions (
        team_id,
        possessions
    ),

    INDEX idx_lineup_sample_size (
        team_id,
        sample_size_category
    )
);

-- Phase 5 player pool. One row per team-player optimization profile.
CREATE TABLE player_optimization_features (
    team_id BIGINT NOT NULL,
    player_id BIGINT NOT NULL,
    team_abbreviation VARCHAR(5) NOT NULL,
    full_name VARCHAR(150) NOT NULL,
    position VARCHAR(20) NOT NULL,
    position_group VARCHAR(20) NOT NULL,

    games INT NOT NULL,
    starts INT NOT NULL,
    minutes DECIMAL(16,4) NOT NULL,
    days_since_last_appearance INT NOT NULL,

    impact_possessions DECIMAL(16,4),
    on_off_net_rating_swing DECIMAL(16,6),
    ridge_apm DECIMAL(16,6),
    sign_consistency DECIMAL(10,6),
    impact_meets_threshold BOOLEAN NOT NULL,
    impact_data_available BOOLEAN NOT NULL,
    impact_reliability DECIMAL(10,6),

    three_point_percentage DECIMAL(10,6),
    three_point_attempts_per_36 DECIMAL(16,6),
    shrunk_three_point_percentage DECIMAL(10,6),
    shooting_over_expected_per_100_attempts DECIMAL(16,6),
    assist_to_turnover_ratio DECIMAL(16,6),
    turnover_rate_proxy DECIMAL(16,6),

    offensive_impact_projection DECIMAL(16,6),
    defensive_impact_projection DECIMAL(16,6),

    is_guard BOOLEAN NOT NULL,
    is_wing BOOLEAN NOT NULL,
    is_big BOOLEAN NOT NULL,
    is_eligible_for_optimization BOOLEAN NOT NULL,
    is_available BOOLEAN NOT NULL,
    data_driven_ball_handler_candidate BOOLEAN NOT NULL,
    is_primary_ball_handler BOOLEAN NOT NULL,
    is_capable_shooter BOOLEAN NOT NULL,

    ball_handler_score DECIMAL(10,4),
    spacing_score DECIMAL(10,4),
    turnover_risk_score DECIMAL(10,4),
    projected_offense_score DECIMAL(10,4),
    projected_defense_score DECIMAL(10,4),

    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (team_id, player_id),

    CONSTRAINT fk_optimization_player_team
        FOREIGN KEY (team_id)
        REFERENCES teams(team_id),

    CONSTRAINT fk_optimization_player
        FOREIGN KEY (player_id)
        REFERENCES players(player_id),

    INDEX idx_optimization_availability (
        team_id,
        is_eligible_for_optimization,
        is_available
    ),

    INDEX idx_optimization_roles (
        team_id,
        is_primary_ball_handler,
        is_capable_shooter
    ),

    INDEX idx_optimization_projection (
        team_id,
        projected_offense_score,
        projected_defense_score
    )
);

-- Phase 5 complete scenario-scoring output.
-- Invalid scenario combinations remain present with a NULL scenario rank.
CREATE TABLE lineup_scenario_scores (
    team_id BIGINT NOT NULL,
    team_abbreviation VARCHAR(5) NOT NULL,
    lineup_key VARCHAR(120) NOT NULL,
    player_ids VARCHAR(120) NOT NULL,
    player_names VARCHAR(1000) NOT NULL,
    position_groups VARCHAR(100) NOT NULL,

    player_1_id BIGINT NOT NULL,
    player_2_id BIGINT NOT NULL,
    player_3_id BIGINT NOT NULL,
    player_4_id BIGINT NOT NULL,
    player_5_id BIGINT NOT NULL,

    primary_ball_handler_count TINYINT NOT NULL,
    capable_shooter_count TINYINT NOT NULL,
    guard_count TINYINT NOT NULL,
    wing_count TINYINT NOT NULL,
    big_count TINYINT NOT NULL,

    meets_core_constraints BOOLEAN NOT NULL,
    core_constraint_status VARCHAR(255) NOT NULL,

    projected_offense_score DECIMAL(16,6),
    projected_defense_score DECIMAL(16,6),
    spacing_score DECIMAL(16,6),
    turnover_risk_score DECIMAL(16,6),
    lineup_ridge_apm DECIMAL(16,6),
    mean_impact_reliability DECIMAL(10,6),
    player_impact_projected_net_rating DECIMAL(16,6),
    player_impact_projection_vs_team DECIMAL(16,6),

    historical_possessions DECIMAL(16,4) NOT NULL DEFAULT 0,
    historical_shrunk_net_rating DECIMAL(16,6),
    historical_production_rating_vs_team DECIMAL(16,6),
    historically_observed BOOLEAN NOT NULL,
    historical_confidence VARCHAR(30) NOT NULL,
    historical_lineup_evidence DECIMAL(16,6),
    historical_evidence_reliability DECIMAL(10,6),
    historical_reliability_adjusted_evidence DECIMAL(16,6),

    pair_chemistry_score DECIMAL(16,6),
    pair_evidence_reliability DECIMAL(10,6),
    pair_coverage DECIMAL(10,6),
    reliable_pair_count TINYINT NOT NULL,
    established_pair_count TINYINT NOT NULL,

    scenario VARCHAR(20) NOT NULL,
    scenario_constraint_status VARCHAR(255) NOT NULL,
    meets_scenario_constraints BOOLEAN NOT NULL,

    weighted_z_score DECIMAL(16,8),
    base_score_contribution DECIMAL(16,8),
    historical_evidence_contribution DECIMAL(16,8),
    pair_chemistry_contribution DECIMAL(16,8),
    evidence_adjusted_score DECIMAL(16,8),

    offense_weight DECIMAL(10,6) NOT NULL,
    defense_weight DECIMAL(10,6) NOT NULL,
    spacing_weight DECIMAL(10,6) NOT NULL,
    turnover_weight DECIMAL(10,6) NOT NULL,
    constraints_applied VARCHAR(500) NOT NULL,

    lineup_score DECIMAL(10,4),
    scenario_rank INT,

    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (
        team_id,
        lineup_key,
        scenario
    ),

    CONSTRAINT fk_scenario_score_team
        FOREIGN KEY (team_id)
        REFERENCES teams(team_id),

    CONSTRAINT fk_scenario_player_1
        FOREIGN KEY (player_1_id)
        REFERENCES players(player_id),

    CONSTRAINT fk_scenario_player_2
        FOREIGN KEY (player_2_id)
        REFERENCES players(player_id),

    CONSTRAINT fk_scenario_player_3
        FOREIGN KEY (player_3_id)
        REFERENCES players(player_id),

    CONSTRAINT fk_scenario_player_4
        FOREIGN KEY (player_4_id)
        REFERENCES players(player_id),

    CONSTRAINT fk_scenario_player_5
        FOREIGN KEY (player_5_id)
        REFERENCES players(player_id),

    CHECK (
        scenario IN (
            'balanced',
            'offensive',
            'defensive',
            'closing',
            'small_ball'
        )
    ),

    CHECK (
        offense_weight
        + defense_weight
        + spacing_weight
        + turnover_weight
        BETWEEN 0.999999 AND 1.000001
    ),

    INDEX idx_scenario_rank (
        team_id,
        scenario,
        meets_scenario_constraints,
        scenario_rank
    ),

    INDEX idx_scenario_final_score (
        team_id,
        scenario,
        evidence_adjusted_score
    ),

    INDEX idx_scenario_player_1 (player_1_id),
    INDEX idx_scenario_player_2 (player_2_id),
    INDEX idx_scenario_player_3 (player_3_id),
    INDEX idx_scenario_player_4 (player_4_id),
    INDEX idx_scenario_player_5 (player_5_id)
);

-- Materialized top-ten recommendations exported by the optimizer.
CREATE TABLE lineup_recommendations (
    team_id BIGINT NOT NULL,
    team_abbreviation VARCHAR(5) NOT NULL,
    lineup_key VARCHAR(120) NOT NULL,
    player_ids VARCHAR(120) NOT NULL,
    player_names VARCHAR(1000) NOT NULL,
    position_groups VARCHAR(100) NOT NULL,

    player_1_id BIGINT NOT NULL,
    player_2_id BIGINT NOT NULL,
    player_3_id BIGINT NOT NULL,
    player_4_id BIGINT NOT NULL,
    player_5_id BIGINT NOT NULL,

    primary_ball_handler_count TINYINT NOT NULL,
    capable_shooter_count TINYINT NOT NULL,
    guard_count TINYINT NOT NULL,
    wing_count TINYINT NOT NULL,
    big_count TINYINT NOT NULL,

    meets_core_constraints BOOLEAN NOT NULL,
    core_constraint_status VARCHAR(255) NOT NULL,

    projected_offense_score DECIMAL(16,6),
    projected_defense_score DECIMAL(16,6),
    spacing_score DECIMAL(16,6),
    turnover_risk_score DECIMAL(16,6),
    lineup_ridge_apm DECIMAL(16,6),
    mean_impact_reliability DECIMAL(10,6),
    player_impact_projected_net_rating DECIMAL(16,6),
    player_impact_projection_vs_team DECIMAL(16,6),

    historical_possessions DECIMAL(16,4) NOT NULL DEFAULT 0,
    historical_shrunk_net_rating DECIMAL(16,6),
    historical_production_rating_vs_team DECIMAL(16,6),
    historically_observed BOOLEAN NOT NULL,
    historical_confidence VARCHAR(30) NOT NULL,
    historical_lineup_evidence DECIMAL(16,6),
    historical_evidence_reliability DECIMAL(10,6),
    historical_reliability_adjusted_evidence DECIMAL(16,6),

    pair_chemistry_score DECIMAL(16,6),
    pair_evidence_reliability DECIMAL(10,6),
    pair_coverage DECIMAL(10,6),
    reliable_pair_count TINYINT NOT NULL,
    established_pair_count TINYINT NOT NULL,

    scenario VARCHAR(20) NOT NULL,
    scenario_constraint_status VARCHAR(255) NOT NULL,
    meets_scenario_constraints BOOLEAN NOT NULL,

    weighted_z_score DECIMAL(16,8),
    base_score_contribution DECIMAL(16,8),
    historical_evidence_contribution DECIMAL(16,8),
    pair_chemistry_contribution DECIMAL(16,8),
    evidence_adjusted_score DECIMAL(16,8),

    offense_weight DECIMAL(10,6) NOT NULL,
    defense_weight DECIMAL(10,6) NOT NULL,
    spacing_weight DECIMAL(10,6) NOT NULL,
    turnover_weight DECIMAL(10,6) NOT NULL,
    constraints_applied VARCHAR(500) NOT NULL,

    lineup_score DECIMAL(10,4) NOT NULL,
    scenario_rank INT NOT NULL,

    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (
        team_id,
        scenario,
        scenario_rank
    ),

    UNIQUE KEY uq_recommendation_lineup (
        team_id,
        lineup_key,
        scenario
    ),

    CONSTRAINT fk_recommendation_score
        FOREIGN KEY (
            team_id,
            lineup_key,
            scenario
        )
        REFERENCES lineup_scenario_scores (
            team_id,
            lineup_key,
            scenario
        )
        ON DELETE CASCADE,

    CHECK (scenario_rank BETWEEN 1 AND 10),

    INDEX idx_recommendation_lineup (
        lineup_key
    )
);

-- Learned global blend weights from the leakage-safe 60/20/20 procedure.
CREATE TABLE lineup_blend_learned_weights (
    feature VARCHAR(100) NOT NULL,
    weight_name VARCHAR(50) NOT NULL,
    learned_weight DECIMAL(12,9) NOT NULL,
    bootstrap_mean DECIMAL(12,9) NOT NULL,
    bootstrap_std DECIMAL(12,9) NOT NULL,
    bootstrap_ci_lower DECIMAL(12,9) NOT NULL,
    bootstrap_ci_upper DECIMAL(12,9) NOT NULL,
    bootstrap_samples INT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (weight_name),
    UNIQUE KEY uq_blend_weight_feature (feature),

    CHECK (learned_weight BETWEEN 0 AND 1),
    CHECK (
        bootstrap_ci_lower
        <= bootstrap_ci_upper
    )
);

-- Chronological final-holdout validation metrics for the optimizer.
CREATE TABLE lineup_optimization_validation_metrics (
    team_abbreviation VARCHAR(5) NOT NULL,
    scenario VARCHAR(20) NOT NULL,
    method VARCHAR(50) NOT NULL,
    evaluation_scope VARCHAR(50) NOT NULL,
    lineups INT NOT NULL,
    coverage DECIMAL(10,6) NOT NULL,
    future_possessions DECIMAL(16,4) NOT NULL,
    correlation DECIMAL(12,8),
    weighted_correlation DECIMAL(12,8),
    ranking_stability DECIMAL(12,8),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (
        team_abbreviation,
        scenario,
        method,
        evaluation_scope
    ),

    CHECK (coverage BETWEEN 0 AND 1),
    CHECK (
        correlation IS NULL
        OR correlation BETWEEN -1 AND 1
    ),
    CHECK (
        weighted_correlation IS NULL
        OR weighted_correlation BETWEEN -1 AND 1
    ),
    CHECK (
        ranking_stability IS NULL
        OR ranking_stability BETWEEN -1 AND 1
    ),

    INDEX idx_optimization_validation (
        method,
        evaluation_scope,
        scenario
    )
);

CREATE OR REPLACE VIEW vw_player_impact AS
SELECT
    impact.team_id,
    teams.abbreviation AS team_abbreviation,
    impact.player_id,
    players.full_name,

    impact.games,
    impact.minutes,
    impact.stints,
    impact.possessions,

    impact.raw_plus_minus,
    impact.raw_net_rating,
    impact.on_off_net_rating_swing,
    impact.ridge_apm,

    impact.coefficient_stability_std,
    impact.sign_consistency,

    impact.raw_rank,
    impact.on_off_rank,
    impact.ridge_rank,
    impact.consensus_score,
    impact.consensus_rank,

    impact.lineup_context_flag,
    impact.stability_flag,
    impact.high_across_metrics,
    impact.meets_threshold

FROM player_impact_metrics impact

JOIN players
    ON players.player_id = impact.player_id

JOIN teams
    ON teams.team_id = impact.team_id;

CREATE OR REPLACE VIEW vw_lineup_rankings AS
SELECT
    analysis.team_id,
    analysis.team AS team_abbreviation,
    analysis.production_rank_team,
    analysis.lineup_key,
    analysis.player_names,
    analysis.games_played,
    analysis.stints_played,
    analysis.minutes,
    analysis.possessions,
    analysis.points_for,
    analysis.points_against,
    analysis.raw_plus_minus,
    analysis.offensive_rating,
    analysis.defensive_rating,
    analysis.net_rating AS raw_net_rating,
    analysis.expected_offensive_rating,
    analysis.production_rating_method,
    analysis.production_rating,
    analysis.production_rating_vs_team,
    analysis.shrunk_net_rating_ci_lower AS production_ci_lower,
    analysis.shrunk_net_rating_ci_upper AS production_ci_upper,
    analysis.lineup_player_impact,
    analysis.player_impact_projected_net_rating,
    analysis.projected_lineup_rating,
    analysis.sample_size_category
FROM lineup_analysis analysis
WHERE analysis.production_ranking_eligible = TRUE;

CREATE OR REPLACE VIEW vw_available_optimization_players AS
SELECT
    features.team_id,
    features.team_abbreviation,
    features.player_id,
    features.full_name,
    features.position,
    features.position_group,
    features.minutes,
    features.ridge_apm,
    features.impact_reliability,
    features.is_primary_ball_handler,
    features.is_capable_shooter,
    features.ball_handler_score,
    features.spacing_score,
    features.turnover_risk_score,
    features.projected_offense_score,
    features.projected_defense_score
FROM player_optimization_features features
WHERE
    features.is_eligible_for_optimization = TRUE
    AND features.is_available = TRUE;

CREATE OR REPLACE VIEW vw_lineup_recommendations AS
SELECT
    recommendations.team_id,
    recommendations.team_abbreviation,
    recommendations.scenario,
    recommendations.scenario_rank,
    recommendations.lineup_key,
    recommendations.player_names,
    recommendations.position_groups,
    recommendations.primary_ball_handler_count,
    recommendations.capable_shooter_count,
    recommendations.guard_count,
    recommendations.wing_count,
    recommendations.big_count,
    recommendations.projected_offense_score,
    recommendations.projected_defense_score,
    recommendations.spacing_score,
    recommendations.turnover_risk_score,
    recommendations.historically_observed,
    recommendations.historical_possessions,
    recommendations.historical_confidence,
    recommendations.historical_lineup_evidence,
    recommendations.historical_evidence_reliability,
    recommendations.pair_chemistry_score,
    recommendations.pair_evidence_reliability,
    recommendations.evidence_adjusted_score,
    recommendations.lineup_score
FROM lineup_recommendations recommendations;

CREATE OR REPLACE VIEW vw_lineup_validation_summary AS
SELECT
    metrics.team_abbreviation,
    metrics.scenario,
    metrics.method,
    metrics.lineups,
    metrics.coverage,
    metrics.future_possessions,
    metrics.correlation,
    metrics.weighted_correlation,
    metrics.ranking_stability
FROM lineup_optimization_validation_metrics metrics
WHERE metrics.evaluation_scope = 'future_25_plus';

CREATE OR REPLACE VIEW vw_player_shooting AS
SELECT
    s.player_id,
    p.full_name,
    s.team_id,
    COUNT(*) AS shot_attempts,
    SUM(s.shot_made) AS shots_made,
    ROUND(AVG(s.shot_made), 4) AS field_goal_percentage,
    ROUND(AVG(s.points_value * s.shot_made), 4) AS actual_points_per_shot,
    ROUND(AVG(x.expected_make_probability), 4) AS expected_field_goal_percentage,
    ROUND(AVG(x.expected_points), 4) AS expected_points_per_shot,
    ROUND(AVG(s.shot_made - x.expected_make_probability), 4) AS shooting_over_expected
FROM shots s
JOIN players p ON p.player_id = s.player_id
LEFT JOIN shot_expected_values x
    ON x.game_id = s.game_id AND x.event_number = s.event_number
GROUP BY s.player_id, p.full_name, s.team_id;

CREATE OR REPLACE VIEW vw_shot_zone_value AS
SELECT
    shot_zone_basic,
    shot_zone_area,
    shot_zone_range,
    COUNT(*) AS attempts,
    ROUND(AVG(shot_made), 4) AS field_goal_percentage,
    ROUND(AVG(points_value * shot_made), 4) AS actual_points_per_shot,
    ROUND(AVG(x.expected_points), 4) AS expected_points_per_shot
FROM shots s
LEFT JOIN shot_expected_values x
    ON x.game_id = s.game_id AND x.event_number = s.event_number
GROUP BY shot_zone_basic, shot_zone_area, shot_zone_range;

CREATE OR REPLACE VIEW vw_lineup_performance AS
SELECT
    ls.team_id,
    identity.lineup_key,
    identity.lineup_players,
    COUNT(*) AS stints,
    ROUND(SUM(ls.seconds_played) / 60.0, 2) AS minutes,
    ROUND(SUM(ls.estimated_possessions), 2) AS possessions,
    SUM(ls.points_for) AS points_for,
    SUM(ls.points_against) AS points_against,
    ROUND(100 * SUM(ls.points_for) / NULLIF(SUM(ls.estimated_possessions), 0), 2) AS offensive_rating,
    ROUND(100 * SUM(ls.points_against) / NULLIF(SUM(ls.estimated_possessions), 0), 2) AS defensive_rating,
    ROUND(100 * (SUM(ls.points_for) - SUM(ls.points_against)) / NULLIF(SUM(ls.estimated_possessions), 0), 2) AS net_rating,
    ROUND(SUM(ls.expected_points_for) / NULLIF(SUM(ls.estimated_possessions), 0) * 100, 2) AS expected_offensive_rating,
    ROUND(SUM(ls.expected_points_for) / NULLIF(SUM(CASE WHEN ls.shot_quality_per_attempt IS NULL THEN 0 ELSE 1 END), 0), 4)
        AS average_stint_expected_points
FROM lineup_stints ls
JOIN (
    SELECT
        lsp.stint_id,
        lsp.team_id,
        GROUP_CONCAT(
            lsp.player_id
            ORDER BY lsp.player_id
            SEPARATOR '-'
        ) AS lineup_key,
        GROUP_CONCAT(
            p.full_name
            ORDER BY lsp.player_id
            SEPARATOR ' | '
        ) AS lineup_players
    FROM lineup_stint_players lsp
    JOIN players p
        ON p.player_id = lsp.player_id
    GROUP BY
        lsp.stint_id,
        lsp.team_id
    HAVING COUNT(*) = 5
) identity
  ON identity.stint_id = ls.stint_id
 AND identity.team_id = ls.team_id
GROUP BY ls.team_id, identity.lineup_key, identity.lineup_players;

-- Raw plus-minus aggregated from official player game box scores.
-- This metric does not adjust for teammates, opponents, or game context.
CREATE OR REPLACE VIEW vw_player_raw_plus_minus AS
SELECT
    b.team_id,
    t.abbreviation AS team_abbreviation,
    b.player_id,
    p.full_name,
    COUNT(*) AS games_played,
    ROUND(SUM(b.minutes), 2) AS minutes,
    ROUND(SUM(b.plus_minus), 2) AS raw_plus_minus,
    ROUND(AVG(b.plus_minus), 2) AS plus_minus_per_game,
    ROUND(
        36 * SUM(b.plus_minus) /
        NULLIF(SUM(b.minutes), 0),
        2
    ) AS plus_minus_per_36_minutes
FROM player_game_boxscores b
JOIN game_teams gt
    ON gt.game_id = b.game_id
    AND gt.team_id = b.team_id
JOIN players p
    ON p.player_id = b.player_id
JOIN teams t
    ON t.team_id = b.team_id
WHERE b.minutes > 0
    AND b.plus_minus IS NOT NULL
GROUP BY
    b.team_id,
    t.abbreviation,
    b.player_id,
    p.full_name;

CREATE OR REPLACE VIEW vw_player_on_off AS
SELECT
    t.team_id,
    t.player_id,
    p.full_name,
    ROUND(SUM(CASE WHEN t.on_court = 1 THEN t.seconds_played ELSE 0 END) / 60.0, 2) AS on_minutes,
    ROUND(100 * SUM(CASE WHEN t.on_court = 1 THEN t.points_for ELSE 0 END)
        / NULLIF(SUM(CASE WHEN t.on_court = 1 THEN t.possessions ELSE 0 END), 0), 2) AS on_offensive_rating,
    ROUND(100 * SUM(CASE WHEN t.on_court = 1 THEN t.points_against ELSE 0 END)
        / NULLIF(SUM(CASE WHEN t.on_court = 1 THEN t.possessions ELSE 0 END), 0), 2) AS on_defensive_rating,
    ROUND(100 * SUM(CASE WHEN t.on_court = 0 THEN t.points_for ELSE 0 END)
        / NULLIF(SUM(CASE WHEN t.on_court = 0 THEN t.possessions ELSE 0 END), 0), 2) AS off_offensive_rating,
    ROUND(100 * SUM(CASE WHEN t.on_court = 0 THEN t.points_against ELSE 0 END)
        / NULLIF(SUM(CASE WHEN t.on_court = 0 THEN t.possessions ELSE 0 END), 0), 2) AS off_defensive_rating,
    ROUND(
        100 * SUM(CASE WHEN t.on_court = 1 THEN t.points_for - t.points_against ELSE 0 END)
            / NULLIF(SUM(CASE WHEN t.on_court = 1 THEN t.possessions ELSE 0 END), 0)
        -
        100 * SUM(CASE WHEN t.on_court = 0 THEN t.points_for - t.points_against ELSE 0 END)
            / NULLIF(SUM(CASE WHEN t.on_court = 0 THEN t.possessions ELSE 0 END), 0),
        2
    ) AS on_off_net_rating_swing
FROM (
    SELECT
        roster.team_id,
        roster.player_id,
        ls.stint_id,
        ls.seconds_played,
        ls.points_for,
        ls.points_against,
        ls.estimated_possessions AS possessions,
        CASE WHEN lsp.player_id IS NULL THEN 0 ELSE 1 END AS on_court
    FROM (
        SELECT DISTINCT game_id, team_id, player_id FROM player_game_boxscores
    ) roster
    JOIN lineup_stints ls
      ON ls.game_id = roster.game_id
     AND ls.team_id = roster.team_id
    LEFT JOIN lineup_stint_players lsp
      ON lsp.stint_id = ls.stint_id
     AND lsp.team_id = roster.team_id
     AND lsp.player_id = roster.player_id
) t
JOIN players p ON p.player_id = t.player_id
GROUP BY t.team_id, t.player_id, p.full_name;

INSERT INTO data_sources (source_name, source_url, access_method, notes)
VALUES
('NBA.com Stats', 'https://www.nba.com/stats', 'NBA Stats endpoints',
 'Official NBA statistics source. Game, box-score, play-by-play, and shot-chart records originate from NBA.com Stats.'),
('nba_api', 'https://github.com/swar/nba_api', 'Python API client',
 'Open-source Python client used to request NBA.com Stats endpoints. nba_api is not the original owner of the statistics.');
