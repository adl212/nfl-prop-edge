"""Download the current PrizePicks NFL board into league_projections.json (via the partner API).

Each scrape also saves the injury report and the spreads/totals as they stand at that moment to data/pregame_info/.
nflverse only keeps the final version of both, so this is the only record of what was known when a line was posted.
"""
import collections
import importlib.util
import json
import sys
from pathlib import Path

import cloudscraper
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from shared.project_paths import BOARD_JSON, LEAGUE_IDS_CSV, PREGAME_INFO_DIR  # noqa: E402

OUTPUT_PATH = BOARD_JSON
PARTNER_URL = 'https://partner-api.prizepicks.com/projections'
PREGAME_DAYS_AHEAD = 8  # save the injury report and spreads for games kicking off within this many days
GAME_COLUMNS = ['season', 'week', 'game_id', 'gameday', 'gametime', 'away_team', 'home_team', 'spread_line', 'total_line']
INJURY_COLUMNS = ['season', 'week', 'team', 'gsis_id', 'full_name', 'position', 'report_status', 'practice_status',
                  'report_primary_injury', 'practice_primary_injury']

# Only advertise brotli when a decoder is installed; otherwise a "br" response body cannot be decoded.
_BROTLI = any(importlib.util.find_spec(name) is not None for name in ('brotli', 'brotlicffi'))
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br" if _BROTLI else "gzip, deflate",
    "Referer": "https://app.prizepicks.com/",
    "Origin": "https://app.prizepicks.com",
    "Connection": "keep-alive",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
    # sec-ch-ua brand list must match the Chrome version above
    "sec-ch-ua": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"macOS"',
}


def nfl_league_id(path=LEAGUE_IDS_CSV):
    leagues = pd.read_csv(path).set_index('League Name')
    return int(leagues.loc['NFL', 'League ID'])


def get_league_projections(league_id, session):
    params = {'per_page': 1000, 'single_stat': 'true', 'league_id': league_id}
    return session.get(PARTNER_URL, params=params, headers=HEADERS, timeout=30)


def save_pregame_info(now=None, folder=PREGAME_INFO_DIR):
    """Save games_<UTC time>.csv and injuries_<UTC time>.csv for the coming games; returns the two paths."""
    import nflreadpy as nfl

    now = pd.Timestamp.now(tz='UTC') if now is None else now
    today = now.tz_convert('America/New_York').tz_localize(None).normalize()
    season = today.year if today.month >= 3 else today.year - 1  # January and February belong to last year's season
    games = nfl.load_schedules(seasons=[season]).to_pandas()
    days_ahead = (pd.to_datetime(games['gameday']) - today).dt.days
    games = games[days_ahead.between(0, PREGAME_DAYS_AHEAD) & games['home_score'].isna()]
    if games.empty:
        print(f'No NFL games in the next {PREGAME_DAYS_AHEAD} days; no injury report or spreads saved.')
        return None
    injuries = nfl.load_injuries(seasons=[season]).to_pandas()
    injuries = injuries.merge(pd.concat([  # one row per team and week that still has a game to play
        games[['week', side]].rename(columns={side: 'team'}) for side in ('away_team', 'home_team')
    ]).drop_duplicates(), on=['week', 'team'])
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame, columns in (('games', games, GAME_COLUMNS), ('injuries', injuries, INJURY_COLUMNS)):
        path = folder / f'{name}_{now:%Y-%m-%dT%H%M%SZ}.csv'
        frame.reindex(columns=columns).assign(saved_utc=f'{now:%Y-%m-%dT%H:%M:%SZ}').to_csv(path, index=False)
        paths.append(path)
    print(f"Saved the injury report ({len(injuries):,} players, {injuries['report_status'].notna().sum():,} with a game status) and "
          f"{games['spread_line'].notna().sum()} of {len(games)} spreads to {folder.relative_to(folder.parents[1])}")
    return paths


def main():
    try:
        import truststore  # use the Windows certificate store (Norton's HTTPS scanning breaks the bundled CA list)
        truststore.inject_into_ssl()
    except ImportError:
        pass
    league_id = nfl_league_id()
    session = cloudscraper.create_scraper(browser={'browser': 'chrome', 'platform': 'darwin', 'mobile': False})
    response = get_league_projections(league_id, session)
    print(f'GET {response.url} -> HTTP {response.status_code}')
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if response.status_code != 200 or not isinstance(payload, dict) or not isinstance(payload.get('data'), list):
        # Keep the previous league_projections.json rather than overwriting it with an error page.
        print('Request failed or was blocked; league_projections.json was not changed. Response starts with:')
        print(response.text[:500])
        sys.exit(1)

    projections = [item for item in payload['data'] if item.get('type') == 'projection']
    odds_types = collections.Counter(item.get('attributes', {}).get('odds_type') for item in projections)
    with_probability = sum(item.get('attributes', {}).get('probability_of_more') is not None for item in projections)
    print(f'{len(projections):,} projections | odds types: {dict(odds_types)} | with probability_of_more: {with_probability:,}')
    total_pages = (payload.get('meta') or {}).get('total_pages', 1)
    if total_pages and total_pages > 1:
        print(f'Warning: the API reports {total_pages} pages; only page 1 was saved.')

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as file:
        json.dump(payload, file, indent=4)
    print(f'Saved {OUTPUT_PATH.relative_to(OUTPUT_PATH.parents[1])}')
    try:
        save_pregame_info()
    except Exception as error:  # the board is saved; a problem with nflverse must not stop the pipeline
        print(f'Warning: could not save the injury report and spreads ({type(error).__name__}: {error}).')


if __name__ == '__main__':
    main()
