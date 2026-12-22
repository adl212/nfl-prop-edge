"""Figures for docs/how_it_works.md, built from the project's own data files.

  py docs/build_explainer_figures.py

Reads data/projection_predictions.csv, walk_forward_predictions.csv, p_over_calibration.json, mirror_labels.csv and
(when present) line_models.json. Nothing is trained: the figures apply numbers fitted on Kaggle, run bootstrap
summaries and simulate entries. Re-run after each Kaggle pull to refresh them.
"""
import json
import sys
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402
from scipy.stats import nbinom, norm, poisson, rankdata  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared.project_paths import (CALIBRATION_JSON, LINE_MODELS_JSON, MIRROR_LABELS_CSV, PREDICTIONS_CSV,  # noqa: E402
                           WALK_FORWARD_CSV)

OUT = ROOT / 'docs' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
EXAMPLE_PLAYER, EXAMPLE_MARKET = 'Jonah Coleman', 'Rush Yards'

BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9a9a9a'
LIGHT_BLUE = '#a3c9f3'
INK, MUTED, GRID = '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'axes.titlecolor': INK, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.spines.top': False,
    'axes.spines.right': False, 'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight',
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print('saved', OUT / name)


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


predictions = pd.read_csv(PREDICTIONS_CSV, low_memory=False)
calibration = json.loads(CALIBRATION_JSON.read_text(encoding='utf-8'))
walk = pd.read_csv(WALK_FORWARD_CSV)
walk = walk[walk['actual_side'].isin(['over', 'under']) & walk['p_over_raw'].notna()].copy()
walk['y'] = (walk['actual_side'] == 'over').astype(int)
line_models = json.loads(LINE_MODELS_JSON.read_text(encoding='utf-8')) if LINE_MODELS_JSON.is_file() else None
example = predictions[(predictions['player_name'] == EXAMPLE_PLAYER) & (predictions['stat_type'] == EXAMPLE_MARKET)].iloc[0]


# ---- 1. The projection against the player's recent games -------------------------------------------------------
labels = pd.read_csv(MIRROR_LABELS_CSV, low_memory=False)
games = labels[(labels['player_name'] == EXAMPLE_PLAYER) & (labels['stat_type'] == EXAMPLE_MARKET)
               & (labels['label_status'] == 'labeled')].sort_values(['nfl_season', 'nfl_week'])
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(games))
ax.plot(x, games['actual_stat'], color=BLUE, lw=2, marker='o', ms=8, mec='white', mew=2, label='Actual rush yards', zorder=3)
ax.plot(x, games['line_score'], color=GRAY, lw=1.5, ls='--', marker='s', ms=5, label='PrizePicks line that week')
ax.axhline(example['predicted_stat'], color=ORANGE, lw=2)
ax.axhline(example['line_score'], color=INK, lw=1, ls=':')
ax.text(len(games) - 0.3, example['predicted_stat'] - 2, f"model projection {example['predicted_stat']:.1f}", color=INK, va='top')
ax.text(len(games) - 0.3, example['line_score'] + 2, f"this week's line {example['line_score']:g}", color=INK, va='bottom')
ax.set_xticks(x, [f"Wk {int(w)}\n{o}" for w, o in zip(games['nfl_week'], games['opponent_code'])])
ax.set_xlim(-0.5, len(games) + 2.4)
ax.set_ylim(0, games['actual_stat'].max() * 1.3)
ax.set_ylabel('Rush yards')
ax.set_title(f'{EXAMPLE_PLAYER}: projection vs. recent games')
ax.legend(loc='upper left')
save(fig, '01_projection_vs_games.png')


# ---- 2. From projection to P(over): the predictive distribution ------------------------------------------------
def empirical_z(row):
    if line_models is None or pd.isna(row.get('line_model')) or pd.isna(row.get('residual_bin')):
        return None
    model = line_models['models'].get(row['line_model'])
    if not model or model['kind'] != 'binned':
        return None
    return np.asarray(model['bins'][int(row['residual_bin'])], dtype=float)


mean, sigma, pred, line = (example['validation_residual_mean'], example['validation_residual_std'],
                           example['predicted_stat'], example['line_score'])
z = empirical_z(example)
fig, ax = plt.subplots(figsize=(8, 4.2))
grid = np.linspace(0, pred + 4 * sigma, 600)
if z is not None:
    outcomes = pred + mean + sigma * z
    bins = np.arange(0, outcomes.max() + 10, 10)
    heights, edges = np.histogram(outcomes, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    ax.bar(centers, heights, width=9.2, color=np.where(centers > line, BLUE, LIGHT_BLUE), label='Model outcome distribution')
    p_raw = float((outcomes > line).mean())
    shape_note = 'shape: past errors of similar projections'
else:
    density = norm.pdf(grid, pred + mean, sigma)
    ax.fill_between(grid, density, where=grid > line, color=BLUE, alpha=0.9, label='P(over) area')
    ax.fill_between(grid, density, where=grid <= line, color=LIGHT_BLUE, label='P(under) area')
    p_raw = float(1 - norm.cdf(line, pred + mean, sigma))
    shape_note = 'normal sketch; the real shape is skewed'
ax.axvline(line, color=INK, lw=1.2, ls=':')
ax.axvline(pred, color=ORANGE, lw=2)
ax.text(line + 2, ax.get_ylim()[1] * 0.92, f'line {line:g}\nP(over) ≈ {p_raw:.0%}', color=INK, va='top')
ax.text(pred - 2, ax.get_ylim()[1] * 0.92, f'projection\n{pred:.1f}', color=INK, va='top', ha='right')
ax.set_xlim(0, pred + 3.5 * sigma)
ax.set_yticks([])
ax.set_xlabel('Rush yards')
ax.set_title(f'{EXAMPLE_PLAYER}: range of outcomes the model expects')
ax.text(0, -0.16, shape_note, transform=ax.transAxes, color=MUTED, fontsize=9)
save(fig, '02_outcome_distribution.png')


# ---- 3. Count markets: negative binomial and pushes -----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
mu, alpha = 0.64, 0.25
size = 1 / alpha
k = np.arange(0, 5)
pmf = nbinom.pmf(k, size, size / (size + mu))
axes[0].bar(k, pmf, color=np.where(k >= 1, BLUE, LIGHT_BLUE), width=0.7)
axes[0].set_title('Anytime TD, line 0.5 (mean 0.64)')
axes[0].set_xlabel('Touchdowns')
axes[0].text(1.4, pmf[1] * 0.95, f'P(over) = P(1+) = {1 - pmf[0]:.0%}', color=INK)
mu2 = 4.6
k2 = np.arange(0, 12)
pmf2 = poisson.pmf(k2, mu2)
colors = np.where(k2 > 5, BLUE, np.where(k2 == 5, GRAY, LIGHT_BLUE))
axes[1].bar(k2, pmf2, color=colors, width=0.7)
over, push = pmf2[k2 > 5].sum(), pmf2[k2 == 5].sum()
axes[1].set_title('Whole-number line 5.0 (mean 4.6)')
axes[1].set_xlabel('Count')
axes[1].text(6.3, pmf2.max() * 0.9, f'push (gray) {push:.0%} is refunded\nP(over) = {over:.0%} / (1 - {push:.0%}) = {over / (1 - push):.0%}', color=INK)
for ax in axes:
    ax.set_yticks([])
save(fig, '03_count_markets.png')


# ---- 4. Calibration: the mapping and the reliability check ----------------------------------------------------
a, b = calibration['intercept_a'], calibration['slope_b']
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
raw = np.linspace(0.05, 0.95, 200)
axes[0].plot(raw, raw, color=GRAY, lw=1, ls='--', label='no calibration')
axes[0].plot(raw, sigmoid(a + b * logit(raw)), color=BLUE, lw=2, label=f'calibrated: σ({a:.3f} + {b:.3f}·logit p)')
axes[0].set_xlabel('Raw model P(over)')
axes[0].set_ylabel('Calibrated P(over)')
axes[0].set_title('The calibration pulls extreme probabilities in')
axes[0].legend(loc='upper left')
walk['bucket'] = pd.qcut(walk['p_over_raw'], 10, labels=False, duplicates='drop')
binned = walk.groupby('bucket').agg(p=('p_over_raw', 'mean'), y=('y', 'mean'), n=('y', 'size'))
intercepts = calibration.get('market_intercepts', {})
walk['p_cal'] = sigmoid(a + b * logit(walk['p_over_raw']) + walk['stat_type'].map(intercepts).fillna(0.0))
cal_binned = walk.groupby('bucket').agg(p=('p_cal', 'mean'), y=('y', 'mean'), n=('y', 'size'))
err = 1.96 * np.sqrt(binned['y'] * (1 - binned['y']) / binned['n'])
axes[1].plot([0.2, 0.8], [0.2, 0.8], color=GRAY, lw=1, ls='--', label='perfectly calibrated')
axes[1].errorbar(binned['p'], binned['y'], yerr=err, fmt='o', color=ORANGE, ms=7, mec='white', mew=1.5, label='raw P(over)')
axes[1].errorbar(cal_binned['p'], cal_binned['y'], yerr=err, fmt='o', color=BLUE, ms=7, mec='white', mew=1.5, label='calibrated')
axes[1].set_xlim(0.2, 0.8)
axes[1].set_ylim(0.3, 0.7)
axes[1].set_xlabel('Predicted P(over), tenths of past lines')
axes[1].set_ylabel('Share that went over')
axes[1].set_title(f'Reliability on {len(walk):,} past lines (calibration fitted on these)', fontsize=10)
axes[1].legend(loc='upper left')
save(fig, '04_calibration.png')


# ---- 5. Market and line-context terms ----------------------------------------------------------------------
terms = calibration.get('context_terms', {})
names = {'line_raised_catch': 'Line raised (catch markets)', 'line_raised_other': 'Line raised (other markets)',
         'line_size': 'Line size (top vs. middle of market)', 'division_game': 'Division game',
         'big_spread': 'Spread 7+ points'}
effects = {names[key]: 100 * (sigmoid(value * (0.5 if key == 'line_size' else 1.0)) - 0.5) for key, value in terms.items()}
market_effects = {m: 100 * (sigmoid(u) - 0.5) for m, u in intercepts.items() if abs(u) >= 0.02}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1, 1.1], 'wspace': 0.75})
for ax, data, title in ((axes[0], effects, 'Line-context terms'), (axes[1], market_effects, 'Market terms (|shift| ≥ 0.02)')):
    items = sorted(data.items(), key=lambda kv: kv[1])
    labels_, values = zip(*items) if items else ([], [])
    ax.barh(labels_, values, color=[BLUE if v > 0 else ORANGE for v in values], height=0.6)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel('Change in P(over) at 50%, percentage points')
    ax.set_title(title)
save(fig, '05_calibration_terms.png')


# ---- 6. Does confidence pay? Walk-forward hit rate by confidence ---------------------------------------------
walk['confidence'] = (walk['p_cal'] - 0.5).abs()
walk['hit'] = ((walk['p_cal'] > 0.5) == (walk['y'] == 1)).astype(int)
walk['tier'] = pd.qcut(walk['confidence'].rank(method='first'), 5, labels=['Bottom 20%', '20-40%', '40-60%', '60-80%', 'Top 20%'])
walk['under_hit'] = 1 - walk['y']
walk['week_id'] = walk['season'] * 100 + walk['week']
tier_names = list(walk['tier'].cat.categories)
week_groups = [g for _, g in walk.groupby('week_id')]


def tier_rates(frame):
    rates = frame.groupby('tier', observed=False)[['hit', 'under_hit']].mean()
    return rates.reindex(tier_names)


# Lines in one week move together, so error bars resample whole weeks (2,000 draws), not single lines.
boot_rng = np.random.default_rng(11)
draws = np.stack([tier_rates(pd.concat([week_groups[i] for i in boot_rng.integers(0, len(week_groups), len(week_groups))])).to_numpy()
                  for _ in range(2000)])
rates = tier_rates(walk)
low, high = np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(tier_names))
width = 0.38
model, under = rates['hit'].to_numpy(), rates['under_hit'].to_numpy()
ax.bar(x - width / 2, model, width, color=BLUE, label='model pick',
       yerr=[model - low[:, 0], high[:, 0] - model], ecolor=MUTED, capsize=3)
ax.bar(x + width / 2, under, width, color=GRAY, label='always take the under (same lines)',
       yerr=[under - low[:, 1], high[:, 1] - under], ecolor=MUTED, capsize=3)
for i in range(len(x)):
    ax.text(x[i] - width / 2, high[i, 0] + 0.004, f'{model[i]:.1%}', ha='center', color=INK, fontsize=9)
ax.axhline(0.5, color=INK, lw=0.8, ls='--')
ax.set_xticks(x, tier_names)
ax.set_ylim(0.44, 0.64)
ax.set_ylabel('Hit rate')
ax.set_xlabel('Model confidence tier (error bars: 95%, resampling whole weeks)')
ax.set_title('Past lines by model confidence: model vs. always-under')
ax.legend(loc='upper left')
save(fig, '06_hit_rate_by_confidence.png')


# ---- 7. Which markets are trusted (week-bootstrap AUC) --------------------------------------------------------
def auc(p, y):
    pos, neg = y.sum(), len(y) - y.sum()
    return (rankdata(p)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else np.nan


rng = np.random.default_rng(7)
rows = []
walk['week_id'] = walk['season'] * 100 + walk['week']
for market, group in walk.groupby('stat_type'):
    parts = [(g['p_over_raw'].to_numpy(), g['y'].to_numpy()) for _, g in group.groupby('week_id')]
    if len(group) < 100 or len(parts) < 6:
        continue
    boot = []
    for _ in range(1000):
        pick = [parts[i] for i in rng.integers(0, len(parts), len(parts))]
        boot.append(auc(np.concatenate([c[0] for c in pick]), np.concatenate([c[1] for c in pick])))
    rows.append((market, auc(group['p_over_raw'].to_numpy(), group['y'].to_numpy()), np.nanpercentile(boot, 5), len(group)))
skill = pd.DataFrame(rows, columns=['market', 'auc', 'low', 'lines']).sort_values('low')
fig, ax = plt.subplots(figsize=(8, 0.32 * len(skill) + 1.2))
used = skill['low'] > 0.5
y = np.arange(len(skill))
ax.hlines(y, skill['low'], skill['auc'], color=np.where(used, BLUE, GRAY), lw=2)
ax.scatter(skill['auc'], y, color=np.where(used, BLUE, GRAY), s=40, zorder=3, edgecolor='white')
ax.axvline(0.5, color=INK, lw=0.8, ls='--')
ax.set_yticks(y, [f"{m} ({n:,})" for m, n in zip(skill['market'], skill['lines'])])
ax.set_xlabel('AUC (dot) and its 5th-percentile week bootstrap (line end); 0.5 = coin flip')
ax.set_title(f'Model skill by market (blue: reliably above a coin flip, {used.sum()} of {len(skill)})')
save(fig, '07_market_skill.png')


# ---- 8. Entries: break-even, correlation, and Kelly growth -----------------------------------------------------
PAYOUTS = {'Power 2': {2: 3.0}, 'Power 3': {3: 6.0}, 'Power 4': {4: 10.0}, 'Power 5': {5: 20.0}, 'Power 6': {6: 37.5},
           'Flex 3': {3: 3.0, 2: 1.0}, 'Flex 4': {4: 6.0, 3: 1.5}, 'Flex 5': {5: 10.0, 4: 2.0, 3: 0.4},
           'Flex 6': {6: 25.0, 5: 2.0, 4: 0.4}}


def entry_return(p, payout):
    legs = max(payout)
    return sum(m * comb(legs, h) * p ** h * (1 - p) ** (legs - h) for h, m in payout.items())


from scipy.optimize import brentq  # noqa: E402
breakeven = {name: brentq(lambda p: entry_return(p, pay) - 1, 0.3, 0.99) for name, pay in PAYOUTS.items()}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
order = sorted(breakeven, key=breakeven.get)
axes[0].barh(order, [breakeven[n] for n in order], color=[BLUE if n.startswith('Flex') else ORANGE for n in order], height=0.6)
for i, name in enumerate(order):
    axes[0].text(breakeven[name] + 0.002, i, f'{breakeven[name]:.1%}', va='center', color=INK)
axes[0].set_xlim(0.5, 0.62)
axes[0].set_xlabel('Each leg must hit at least this often (independent legs)')
axes[0].set_title('Break-even hit rate per leg')

normals = np.random.default_rng(7).standard_normal((200_000, 5))


def hit_distribution(p, rho):
    cov = np.full((5, 5), rho) + np.eye(5) * (1 - rho)
    latent = normals @ np.linalg.cholesky(cov).T
    return np.bincount((latent < ndtri(p)).sum(axis=1), minlength=6) / len(latent)


independent, correlated = hit_distribution(0.56, 0.0), hit_distribution(0.56, 0.10)
width = 0.38
k = np.arange(6)
axes[1].bar(k - width / 2, independent, width, color=LIGHT_BLUE, label='independent legs')
axes[1].bar(k + width / 2, correlated, width, color=BLUE, label='correlated legs (ρ = 0.10)')
ev = lambda dist: sum(m * dist[h] for h, m in PAYOUTS['Flex 5'].items()) - 1
axes[1].set_xticks(k, ['0', '1', '2', '3\n0.4x', '4\n2x', '5\n10x'])
axes[1].set_xlabel('Legs hit (Flex 5 payout)')
axes[1].set_title(f"Flex 5, 56% per leg: EV {ev(independent):+.0%} independent, {ev(correlated):+.0%} correlated", fontsize=10)
axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2)
axes[1].set_yticks([])
save(fig, '08_entries.png')

stakes = np.linspace(0.0005, 0.2, 400)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for p, color in ((0.55, LIGHT_BLUE), (0.57, BLUE)):
    dist = hit_distribution(p, 0.0)
    profit = np.array([PAYOUTS['Flex 5'].get(h, 0.0) - 1 for h in range(6)])
    growth = (dist[None, :] * np.log1p(stakes[:, None] * profit[None, :])).sum(axis=1)
    best = int(np.argmax(growth))
    ax.plot(100 * stakes, 100 * growth, color=color, lw=2, label=f'{p:.0%} per leg: Kelly {100 * stakes[best]:.1f}%')
    quarter = np.argmin(np.abs(stakes - stakes[best] / 4))
    ax.scatter(100 * stakes[quarter], 100 * growth[quarter], color=color, s=50, zorder=3, edgecolor='white')
ax.axhline(0, color=INK, lw=0.8)
ax.set_xlabel('Stake, % of bankroll per Flex 5 entry (dot = quarter Kelly)')
ax.set_ylabel('Bankroll growth per entry, %')
ax.set_title('Why stakes stay small: growth turns negative when you overbet')
ax.set_ylim(-0.6, None)
ax.legend()
save(fig, '09_kelly.png')


# ---- 9. Rescoring a moved line ---------------------------------------------------------------------------------
move = calibration.get('line_move') or {}
lines = np.arange(line - 15, line + 15.5, 0.5)
if z is not None:
    raw_curve = np.array([1 - np.searchsorted(z, (l - pred - mean) / sigma, side='right') / len(z) for l in lines])
else:
    raw_curve = 1 - ndtr((lines - pred - mean) / sigma)
ctx = sum(terms.get(name, 0.0) * example.get(f'ctx_{name}', 0.0) for name in terms if name != 'line_size')
base = a + b * logit(raw_curve) + intercepts.get(EXAMPLE_MARKET, 0.0) + ctx + terms.get('line_size', 0.0) * example['ctx_line_size']
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.plot(lines, raw_curve, color=GRAY, lw=1.5, ls='--', label='raw model P(over)')
ax.plot(lines, sigmoid(base), color=BLUE, lw=2, label='calibrated P(over)')
if move.get('used'):
    shifted = sigmoid(base + move['term'] * np.sign(lines - line))
    ax.plot(lines, shifted, color=ORANGE, lw=2, label=f"with line-move term ({move['term']:+.3f})")
ax.axvline(line, color=INK, lw=1, ls=':')
ax.text(line + 0.3, 0.75, f'Kaggle-run line {line:g}', color=INK)
ax.set_xlabel(f'{EXAMPLE_PLAYER} rush yards line')
ax.set_ylabel('P(over)')
ax.set_ylim(0.05, 0.85)
ax.set_title('Rescoring: same projection, P(over) read off at the new line')
ax.legend(loc='lower left')
save(fig, '10_rescoring.png')
