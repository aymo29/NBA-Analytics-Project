CREATE DATABASE IF NOT EXISTS nba_analytics
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE nba_analytics;

DROP TABLE IF EXISTS play_by_play;
DROP TABLE IF EXISTS games;
DROP TABLE IF EXISTS players;
DROP TABLE IF EXISTS teams;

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

CREATE TABLE games (
    game_id VARCHAR(20) NOT NULL,
    game_date DATE NOT NULL,
    season VARCHAR(10) NOT NULL,
    season_type VARCHAR(30) NOT NULL,
    team_id BIGINT NOT NULL,
    opponent_abbreviation VARCHAR(5) NOT NULL,
    matchup VARCHAR(50) NOT NULL,
    home_away ENUM('Home', 'Away') NOT NULL,
    team_points INT,
    opponent_points INT,
    win_loss ENUM('W', 'L'),
    PRIMARY KEY (game_id, team_id),
    CONSTRAINT fk_games_team
        FOREIGN KEY (team_id)
        REFERENCES teams(team_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT
);

CREATE TABLE play_by_play (
    game_id VARCHAR(20) NOT NULL,
    event_number INT NOT NULL,
    period INT NOT NULL,
    clock VARCHAR(20),
    event_type INT,
    event_action_type INT,
    player1_id BIGINT,
    player2_id BIGINT,
    player3_id BIGINT,
    home_description TEXT,
    neutral_description TEXT,
    visitor_description TEXT,
    score VARCHAR(20),
    score_margin VARCHAR(20),
    PRIMARY KEY (game_id, event_number),
    INDEX idx_pbp_game_id (game_id),
    INDEX idx_pbp_period (period)
);

CREATE INDEX idx_games_team_id
    ON games(team_id);

CREATE INDEX idx_games_game_date
    ON games(game_date);

CREATE INDEX idx_games_opponent
    ON games(opponent_abbreviation);
