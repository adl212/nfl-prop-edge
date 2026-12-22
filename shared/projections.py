import json

import pandas as pd

PROJECTION_COLUMNS = ['projection_id', 'player_id', 'allowed_wager_types', 'line_score', 'stat_type', 'odds_type', 'game_id']


def parse_row(row):
    _id = row['id']
    attributes = row['attributes']
    relationships = row['relationships']
    player_id = relationships['new_player']['data']['id']
    allowed_wager_types = attributes.get('allowed_wager_types')
    line = attributes['line_score']
    stat_type = attributes['stat_type']
    odds_type = attributes['odds_type']
    if '(Combo)' in stat_type or odds_type != 'standard':
        return None
    game_id = relationships['game']['data']['id']
    return [_id, player_id, allowed_wager_types, line, stat_type, odds_type, game_id]


def is_over(allowed_wager_types):
    if allowed_wager_types is None:
        return False
    return 'over' in allowed_wager_types


def is_under(allowed_wager_types):
    if allowed_wager_types is None:
        return False
    return 'under' in allowed_wager_types


def get_players(included, positions=["QB", "RB", "WR", "TE", "K"]):
    team_abbreviations = {
        obj['id']: obj.get('attributes', {}).get('abbreviation')
        for obj in included
        if obj['type'] == 'team'
    }
    for obj in included:
        if obj['type'] == 'new_player':
            player_id = obj['id']
            player_name = obj['attributes']['name']
            team_id = obj['relationships']['team_data']['data']['id']
            team_name = obj['attributes']['team_name']
            position = obj['attributes']['position']
            if position in positions and not obj['attributes']['ppid'].startswith('CMB'):
                yield [player_id, player_name, team_id, team_name, position, team_abbreviations.get(team_id)]


def build_projection_tables(json_file):
    """Return (projections, players) DataFrames, indexed by projection_id and player_id, from a PrizePicks board JSON."""
    with open(json_file, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    data, included = payload['data'], payload['included']
    df = pd.DataFrame(data)
    df = df[df.type == 'projection']
    df = pd.DataFrame(df.apply(parse_row, axis=1).dropna().to_list(), columns=PROJECTION_COLUMNS)

    players_df = pd.DataFrame(
        get_players(included),
        columns=['player_id', 'player_name', 'team_id', 'team_name', 'position', 'team_abbreviation'],
    )
    players_df = players_df.set_index('player_id')

    game_context = {}
    team_names_by_abbreviation = {}
    for item in included:
        attributes = item.get('attributes', {})
        if item['type'] == 'team':
            abbreviation = attributes.get('abbreviation')
            if abbreviation:
                team_names_by_abbreviation[abbreviation] = attributes.get('name')
        elif item['type'] == 'game':
            teams = attributes.get('metadata', {}).get('game_info', {}).get('teams', {})
            away = teams.get('away', {}).get('abbreviation')
            home = teams.get('home', {}).get('abbreviation')
            if away and home:
                game_context[item['id']] = {
                    'away_team': away,
                    'home_team': home,
                    'game_start_time': attributes.get('start_time'),
                }

    final_df = df.merge(players_df, left_on='player_id', right_index=True)
    for column in ['away_team', 'home_team', 'game_start_time']:
        final_df[column] = final_df['game_id'].map(
            lambda game_id, column=column: game_context.get(str(game_id), {}).get(column)
        )

    def get_opponent(row):
        if row['team_abbreviation'] == row['away_team']:
            return row['home_team']
        if row['team_abbreviation'] == row['home_team']:
            return row['away_team']
        return pd.NA

    final_df['opponent_team'] = final_df.apply(get_opponent, axis=1)
    if final_df['opponent_team'].isna().any():
        missing_games = sorted(final_df.loc[final_df['opponent_team'].isna(), 'game_id'].astype(str).unique())
        raise ValueError(f'Could not resolve opponents for game IDs: {missing_games}')
    final_df['opponent_team_name'] = final_df['opponent_team'].map(team_names_by_abbreviation)
    final_df = final_df.set_index('projection_id')
    return final_df, players_df


if __name__ == '__main__':
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shared.project_paths import BOARD_JSON, PLAYERS_CSV, PROJECTIONS_CSV

    final_df, players_df = build_projection_tables(BOARD_JSON)
    players_df.to_csv(PLAYERS_CSV, index=True)
    final_df.to_csv(PROJECTIONS_CSV, index=True)
    final_df.stat_type.value_counts().plot(kind='bar')
    plt.show()
