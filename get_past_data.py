import nflreadpy as nfl
import pandas as pd
import polars as pl
player_stats = nfl.load_player_stats()
print(player_stats.filter(player_stats['player_id'] == '00-0029604'))
print(player_stats.columns)
projections_df = pl.read_csv('projections.csv')
projections_and_stats = (projections_df.join(player_stats, left_on='player_name', right_on='player_display_name', how='left'))
projections_and_stats.write_csv('projections_and_stats.csv')