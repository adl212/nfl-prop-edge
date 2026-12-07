import pandas as pd
df = pd.read_csv('bet_probabilities.csv').dropna()
print(df[['player_name', 'stat_type', 'line_score', 'predicted_stat', 'best_side_probability']])