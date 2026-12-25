"""Rebuild past PrizePicks NFL standard lines from a public daily mirror and grade them against nflverse box scores.

Source: https://github.com/enkday/prizepicks-data-mirror, a third-party bot that saves the PrizePicks board about
once a day (~12:00 UTC). Every past day is in its git history, so the repo is cloned (into data/mirror_repo/, not
committed) and each saved version of the NFL files is read:
  data/prizepicks-nfl.json               the day's board (game-day morning lines)
  data/prizepicks-nfl-next-7-days.json   lines posted for the coming week (earlier in the week)

Each line (player + market + game) keeps its earliest pre-game snapshot as line_score, the line bets are placed on,
plus the latest pre-game snapshot (last_line) so line movement can be studied. Lines are then graded with
label_projections.label_projections, exactly like your own projections.

Usage:
  py evaluation/load_mirror_history.py                                        # all history in the mirror
  py evaluation/load_mirror_history.py --since 2026-08-01 # this season only
  py evaluation/load_mirror_history.py --no-grade                             # rebuild the lines only, skip nflverse grading

Writes data/mirror_lines.csv (one row per line) and data/mirror_labels.csv (the same rows, graded).
Standard lines only; the mirror has no goblin/demon lines. It is someone else's scrape: use it for personal
research, do not republish it.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from evaluation.label_projections import TEAM_NAME_TO_ABBR, label_projections  # noqa: E402
from shared.project_paths import MIRROR_LABELS_CSV, MIRROR_LINES_CSV, MIRROR_REPO_DIR  # noqa: E402

MIRROR_URL = 'https://github.com/enkday/prizepicks-data-mirror.git'
MIRROR_FILES = ('data/prizepicks-nfl.json', 'data/prizepicks-nfl-next-7-days.json')
# PrizePicks team codes that differ from nflverse's.
TEAM_ALIASES = {'JAC': 'JAX', 'LAR': 'LA', 'LA-R': 'LA', 'WSH': 'WAS', 'ARZ': 'ARI', 'BLT': 'BAL', 'CLV': 'CLE', 'HST': 'HOU'}


def git(*args, binary=False):
    result = subprocess.run(['git', '-C', str(MIRROR_REPO_DIR), *args], capture_output=True, check=True)
    return result.stdout if binary else result.stdout.decode('utf-8', errors='replace')


def update_mirror():
    if (MIRROR_REPO_DIR / '.git').is_dir():
        git('fetch', '--quiet', 'origin')
        print(f'Updated the mirror clone in {MIRROR_REPO_DIR}')
    else:
        MIRROR_REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--quiet', '--no-checkout', MIRROR_URL, str(MIRROR_REPO_DIR)], check=True)
        print(f'Cloned {MIRROR_URL} into {MIRROR_REPO_DIR}')


def snapshot_commits(since):
    """(sha, commit time) of every mirror commit that changed an NFL file, oldest first."""
    branch = git('symbolic-ref', '--short', 'refs/remotes/origin/HEAD').strip() or 'origin/main'
    args = ['log', '--format=%H %cI', branch]
    if since:
        args.append(f'--since={since}')
    out = git(*args, '--', *MIRROR_FILES)
    commits = [line.split(' ', 1) for line in out.splitlines() if line.strip()]
    return list(reversed(commits))


def read_snapshot(sha, path):
    try:
        data = json.loads(git('show', f'{sha}:{path}', binary=True))
    except subprocess.CalledProcessError:
        return []  # the file did not exist at that commit
    except json.JSONDecodeError:
        return []
    return data.get('props', []) if isinstance(data, dict) else []


def collect_lines(commits):
    """One row per standard pre-game line, with its earliest and latest snapshot."""
    rows = []
    for sha, committed in commits:
        for path in MIRROR_FILES:
            for prop in read_snapshot(sha, path):
                if prop.get('oddsType', 'standard') != 'standard' or prop.get('sport', 'NFL') != 'NFL':
                    continue
                seen = prop.get('providerFetchedAt') or committed
                rows.append({
                    'projection_id': prop.get('projectionId'), 'player_id': prop.get('playerId'),
                    'player_name': prop.get('player'), 'stat_type': prop.get('stat'),
                    'line_score': pd.to_numeric(prop.get('line'), errors='coerce'),
                    'team_code': prop.get('teamCode'), 'opponent_code': prop.get('opponentCode'),
                    'team_name': prop.get('Team'), 'opponent_name': prop.get('Opponent'),
                    'pp_game_id': prop.get('gameId'), 'game_start_time': prop.get('startTimeIso'),
                    'status': prop.get('status'), 'seen_at': seen, 'source_file': path.rsplit('/', 1)[-1],
                })
    snapshots = pd.DataFrame(rows)
    if snapshots.empty:
        return snapshots
    # Fetch times come in two formats (commit time vs. the newer providerFetchedAt); ISO8601 parses both.
    snapshots['seen_utc'] = pd.to_datetime(snapshots['seen_at'], utc=True, errors='coerce', format='ISO8601')
    snapshots['start_utc'] = pd.to_datetime(snapshots['game_start_time'], utc=True, errors='coerce', format='ISO8601')
    snapshots = snapshots[(snapshots['status'].fillna('pre_game') == 'pre_game')
                          & (snapshots['seen_utc'] < snapshots['start_utc']) & snapshots['line_score'].notna()
                          & snapshots['stat_type'].notna() & snapshots['pp_game_id'].notna()]
    # Snapshots before mid-September 2026 have no playerId; the player's name identifies the line there.
    snapshots['player_key'] = snapshots['player_id'].where(snapshots['player_id'].notna(),
                                                           'name:' + snapshots['player_name'].astype(str))
    key = ['player_key', 'stat_type', 'pp_game_id']
    snapshots = snapshots.sort_values('seen_utc')
    first = snapshots.drop_duplicates(key, keep='first').set_index(key)
    last = snapshots.drop_duplicates(key, keep='last').set_index(key)
    counts = snapshots.groupby(key).size()
    lines = first.drop(columns=['status', 'seen_at']).rename(columns={'seen_utc': 'first_seen'})
    lines['last_line'] = last['line_score']
    lines['last_seen'] = last['seen_utc']
    lines['snapshots'] = counts
    lines['line_move'] = lines['last_line'] - lines['line_score']
    return lines.reset_index().drop(columns='player_key')


def team_code(code, name):
    """nflverse abbreviation from a PrizePicks code, else from the team's name ('Cincinnati Bengals' -> CIN)."""
    code = '' if code is None or pd.isna(code) else str(code).strip().upper()
    if code and '/' not in code:  # 'NE/DEN' style codes belong to combo lines
        return TEAM_ALIASES.get(code, code)
    nickname = name.split()[-1] if isinstance(name, str) and name.strip() else ''
    return TEAM_NAME_TO_ABBR.get(nickname)


def attach_matchups(lines, schedules, max_day_gap=3):
    """Team codes to nflverse abbreviations, and away/home teams from the nflverse schedule.

    Older snapshots lack some team codes (recovered from team names, or from the other team seen in the same
    PrizePicks game) and some playoff snapshots carry placeholder kickoff times, so a game is matched by its two
    teams within max_day_gap days; the nflverse game date then replaces the PrizePicks one for grading.
    """
    lines = lines.copy()
    lines['team_code'] = [team_code(c, n) for c, n in zip(lines['team_code'], lines['team_name'])]
    lines['opponent_code'] = [team_code(c, n) for c, n in zip(lines['opponent_code'], lines['opponent_name'])]
    teams_in_game = {}
    for game, team, opponent in zip(lines['pp_game_id'], lines['team_code'], lines['opponent_code']):
        teams_in_game.setdefault(game, set()).update(code for code in (team, opponent) if code)
    lines['opponent_code'] = [
        opponent if opponent else (next(iter(teams_in_game[game] - {team})) if team and len(teams_in_game[game] - {team}) == 1 else None)
        for game, team, opponent in zip(lines['pp_game_id'], lines['team_code'], lines['opponent_code'])]

    by_pair = {}
    for game in schedules[['gameday', 'gametime', 'away_team', 'home_team']].itertuples(index=False):
        by_pair.setdefault(frozenset((game.away_team, game.home_team)), []).append(
            (pd.Timestamp(str(game.gameday)[:10]), game.away_team, game.home_team, game.gametime))
    away, home, start = [], [], []
    for value, team, opponent in zip(lines['game_start_time'], lines['team_code'], lines['opponent_code']):
        day = pd.Timestamp(pd.Timestamp(value).date()) if pd.notna(value) else None  # Eastern date, as nflverse
        candidates = by_pair.get(frozenset((team, opponent)), []) if team and opponent and day is not None else []
        best = min(candidates, key=lambda c: abs((c[0] - day).days), default=None)
        if best is None or abs((best[0] - day).days) > max_day_gap:
            away.append(None), home.append(None), start.append(value)
            continue
        away.append(best[1]), home.append(best[2])
        start.append(value if best[0] == day else f"{best[0].date().isoformat()}T{best[3] or '13:00'}:00-05:00")
    lines['away_team'], lines['home_team'] = away, home
    lines['pp_start_time'] = lines['game_start_time']
    lines['game_start_time'] = start
    lines['team_abbreviation'] = lines['team_code']
    unmatched = lines[lines['away_team'].isna()]
    if len(unmatched):
        codes = sorted({str(code) for code in set(unmatched['team_code']) | set(unmatched['opponent_code'])})
        print(f'Warning: {len(unmatched):,} lines matched no nflverse game (team codes involved: {codes})')
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--since', help='only mirror commits on or after this date (YYYY-MM-DD)')
    parser.add_argument('--no-grade', action='store_true', help='write mirror_lines.csv only')
    args = parser.parse_args()
    try:
        import truststore  # nflverse downloads behind Norton's SSL scanning
        truststore.inject_into_ssl()
    except ImportError:
        pass

    update_mirror()
    commits = snapshot_commits(args.since)
    print(f'{len(commits)} mirror commits with NFL files ({commits[0][1][:10]} to {commits[-1][1][:10]})' if commits
          else 'No mirror commits found.')
    lines = collect_lines(commits)
    if lines.empty:
        raise SystemExit('No pre-game standard NFL lines found.')

    import nflreadpy as nfl
    seasons = sorted({ts.year for ts in lines['start_utc']} | {ts.year - 1 for ts in lines['start_utc'] if ts.month < 3})
    schedules = pd.DataFrame(nfl.load_schedules(seasons=seasons).to_dicts())
    lines = attach_matchups(lines, schedules)
    lines.to_csv(MIRROR_LINES_CSV, index=False)
    moved = (lines['line_move'].fillna(0) != 0).mean()
    print(f'Saved {len(lines):,} lines over {lines["pp_game_id"].nunique()} games to {MIRROR_LINES_CSV.name} '
          f'({moved:.0%} moved between first and last snapshot)')
    if args.no_grade:
        return

    played = lines['start_utc'] < pd.Timestamp(datetime.now(timezone.utc))
    stat_seasons = sorted({int(s) for s in schedules.loc[schedules['home_score'].notna(), 'season'].unique()})
    player_stats = pd.DataFrame(nfl.load_player_stats(seasons=stat_seasons, summary_level='week').to_dicts())
    graded = label_projections(lines[played].drop(columns=['start_utc']), schedules, player_stats)
    graded.to_csv(MIRROR_LABELS_CSV, index=False)
    labeled = graded[graded['label_status'] == 'labeled']
    print(f'Saved {len(graded):,} played lines to {MIRROR_LABELS_CSV.name}; {len(labeled):,} graded '
          f'(over {(labeled["actual_side"] == "over").mean():.1%}, push {(labeled["actual_side"] == "push").mean():.1%})')
    print('Label statuses:')
    print(graded['label_status'].value_counts().to_string())


if __name__ == '__main__':
    main()
