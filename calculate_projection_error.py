import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress, norm
import warnings

from project_paths import HISTORY_CSV, LABELS_CSV, PREDICTIONS_CSV
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
predictions = pd.read_csv(PREDICTIONS_CSV)
labels = pd.read_csv(LABELS_CSV)
history = pd.read_csv(HISTORY_CSV, index_col="projection_id")
# Repair rows recorded under the old NaN-probability bug: no p_over means the side comes from the edge's sign.
missing_probability = history['p_over'].isna() & history['edge_vs_line'].notna()
history.loc[missing_probability, 'chosen_side'] = np.where(history.loc[missing_probability, 'edge_vs_line'] > 0, 'over', 'under')
merged = (predictions[predictions['position'] != 'K'].merge(labels, on='projection_id', how='inner'))
labeled = (merged[merged['label_status'] == 'labeled'])
if 'p_over' in labeled.columns:
    # Newer prediction files carry the model's own P(over): empirical residual distribution, volume-dependent spread.
    p_over = labeled['p_over'].astype(float)
else:
    mu = labeled["validation_residual_mean"]
    sigma = labeled["validation_residual_std"]
    z = (labeled["predicted_stat"] + mu - labeled["line_score_x"]) / sigma
    p_over = pd.Series(norm.cdf(z), index=labeled.index)
labeled["p_over"] = p_over
labeled["p_under"] = 1 - p_over
# Where no probability exists (e.g. combined markets in older files), use the sign of the edge. Previously a NaN
# z fell through np.where(z > 0, ...) and every such row was recorded as 'under'.
side_from_edge = np.where(labeled['edge_vs_line'] > 0, 'over', 'under')
labeled["chosen_side"] = np.where(p_over.notna(), np.where(p_over > 0.5, 'over', 'under'), side_from_edge)
df = (labeled[['projection_id', 'player_id_x', 'game_id_x', 'player_name_x', 'stat_type_x', 'line_score_x', 'predicted_stat', 'chosen_side', 'p_over', 'p_under','actual_stat', 'actual_side', 'standardized_line_edge', 'edge_vs_line']])
df = df.set_index('projection_id')
non_overlapping = df.loc[df.index.difference(history.index)]
df = pd.concat([history, non_overlapping])
df.to_csv(HISTORY_CSV)
hit_prop = df[df['chosen_side'] == df['actual_side']].shape[0] / df.shape[0]
print(f"Hit proportion: {hit_prop}")
mse = df.assign(mse=(df['actual_stat'] - df['predicted_stat']) ** 2)
markets_mse = (mse[['stat_type_x', 'mse']].groupby('stat_type_x').mean())
markets_mse = markets_mse.assign(rmse = markets_mse['mse'] ** 0.5)
print(markets_mse.sort_values('rmse', ascending=True))
df = df.assign(hit_leg = df['chosen_side'] == df['actual_side'])
over_under_group = (df.groupby(['chosen_side', 'hit_leg']).count()['player_name_x'])
over_prop = (over_under_group.loc['over', True] / over_under_group.loc['over'].sum())
under_prop = (over_under_group.loc['under', True] / over_under_group.loc['under'].sum())
print(f"Over hit proportion: {over_prop}")
print(f"Under hit proportion: {under_prop}")

def calculate_residual_stats(g):
    result = linregress(
        g['standardized_line_edge'],
        g['edge_vs_line']
    )
    return pd.Series({
        'validation_residual_std': result.slope,
        'validation_residual_mean': -result.intercept,
        'r_squared': result.rvalue ** 2
    })


residual_stats = (
    df.groupby('stat_type_x')
      .apply(calculate_residual_stats)
      .reset_index()
)
residual_stats['validation_residual_std'] = residual_stats['validation_residual_std'].fillna(1)
residual_stats['validation_residual_mean'] = residual_stats['validation_residual_mean'].fillna(0)

df = df.merge(residual_stats, on='stat_type_x', how='left')
df['error_standardized'] = np.abs(df['actual_stat'] - df['predicted_stat']) / df['validation_residual_std']

#df['p_over'].plot(kind='hist', bins=10, alpha=0.5, title='Over/Under Projections: Confidence Distribution', color='blue')
#df['p_under'].plot(kind='hist', bins=10, alpha=0.5, color='red')

cm = pd.crosstab(
    df['actual_side'],
    df['chosen_side']
)
print(cm)
print(df[['stat_type_x', 'hit_leg']].groupby(['stat_type_x']).mean()['hit_leg'])
_, ax = plt.subplots(ncols=2, figsize=(10, 6))
df[(df['p_over'] > 0.5) & (df['hit_leg'])].plot(kind='scatter', x='p_over', y='error_standardized', ax=ax[0], label='Hit', color='green')
df[(df['p_under'] > 0.5) & (df['hit_leg'])].plot(kind='scatter', x='p_under', y='error_standardized', ax=ax[1], label='Hit', color='green')
df[(df['p_over'] > 0.5) & (~df['hit_leg'])].plot(kind='scatter', x='p_over', y='error_standardized', title='Over Projections: Confidence vs Standardized Error', label='Missed', ax=ax[0], color='red', marker='x')
df[(df['p_under'] > 0.5) & (~df['hit_leg'])].plot(kind='scatter', x='p_under', y='error_standardized', title='Under Projections: Confidence vs Standardized Error', label='Missed', ax=ax[1], color='red', marker='x')


plt.show()