import cloudscraper, json
import pandas as pd
from cookies_test import get_cookies
requests = cloudscraper.create_scraper(browser='firefox')
df = pd.read_csv('league_ids.csv')
df = df.set_index('League Name')
#print(df)
#print(df.loc[["NFL", 'EPL', "UCL"]])
nfl_id = df.loc["NFL"]['League ID']
def get_league_projections(league_id):
    url = f"https://api.prizepicks.com/projections?league_id={league_id}&per_page=250&single_stat=false"
    return requests.get(url, cookies=get_cookies(None))
print(nfl_id)
print(get_league_projections(nfl_id).text)

with open('league_projections.json', 'w') as f:
    json.dump(get_league_projections(nfl_id).json(), f, indent=4)