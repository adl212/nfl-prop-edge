"""Every file location the scripts and notebooks share, relative to the project root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / 'data'
SNAPSHOT_DIR = DATA_DIR / 'snapshots'              # one archived board JSON per distinct scrape
BOARD_JSON = DATA_DIR / 'league_projections.json'  # latest scraped/pasted PrizePicks board
LEAGUE_IDS_CSV = DATA_DIR / 'league_ids.csv'
PROJECTIONS_CSV = DATA_DIR / 'projections.csv'      # standard lines, uploaded to Kaggle
PLAYERS_CSV = DATA_DIR / 'players.csv'
FEATURE_IMPORTANCE_CSV = DATA_DIR / 'feature_importance.csv'
PREDICTIONS_CSV = DATA_DIR / 'projection_predictions.csv'  # downloaded from the Kaggle notebook
LABELS_CSV = DATA_DIR / 'projections_with_labels.csv'
HISTORY_CSV = DATA_DIR / 'projections_history.csv'

NOTEBOOK_DIR = ROOT / 'notebooks'
EDGE_NOTEBOOK = NOTEBOOK_DIR / 'nfl-prizepicks-line-edge.ipynb'

OUTPUT_DIR = ROOT / 'outputs'
PROBABILITY_FIGURE_DIR = OUTPUT_DIR / 'probability_figures'
