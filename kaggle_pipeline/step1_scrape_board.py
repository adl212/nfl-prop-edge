"""Download the current PrizePicks NFL board into league_projections.json (via the partner API)."""
import collections
import importlib.util
import json
import sys
from pathlib import Path

import cloudscraper
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from shared.project_paths import BOARD_JSON, LEAGUE_IDS_CSV  # noqa: E402

OUTPUT_PATH = BOARD_JSON
PARTNER_URL = 'https://partner-api.prizepicks.com/projections'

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


if __name__ == '__main__':
    main()
