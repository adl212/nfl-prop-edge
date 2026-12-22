"""Every file location the scripts and notebooks share, relative to the project root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / 'data'
SNAPSHOT_DIR = DATA_DIR / 'snapshots'              # one archived board JSON per distinct scrape
BOARD_JSON = DATA_DIR / 'league_projections.json'  # latest scraped/pasted PrizePicks board
PREGAME_INFO_DIR = DATA_DIR / 'pregame_info'       # injury report + spreads/totals as they stood at each scrape
LEAGUE_IDS_CSV = DATA_DIR / 'league_ids.csv'
PROJECTIONS_CSV = DATA_DIR / 'projections.csv'      # standard lines, uploaded to Kaggle
PLAYERS_CSV = DATA_DIR / 'players.csv'
FEATURE_IMPORTANCE_CSV = DATA_DIR / 'feature_importance.csv'
PREDICTIONS_CSV = DATA_DIR / 'projection_predictions.csv'  # downloaded from the Kaggle notebook
CALIBRATION_JSON = DATA_DIR / 'p_over_calibration.json'  # the notebook's P(over) calibration, downloaded with it
LINE_MODELS_JSON = DATA_DIR / 'line_models.json'  # residual distributions + line sizes, for predictions/rescore_lines.py
KAGGLE_PREDICTIONS_CSV = DATA_DIR / 'projection_predictions_kaggle.csv'  # the Kaggle run's predictions, kept when rescoring
MODEL_BUNDLE = DATA_DIR / 'model_bundle.pkl'  # fitted models from the last full Kaggle run, for predict-only runs (not committed)
MIRROR_REPO_DIR = DATA_DIR / 'mirror_repo'          # clone of the public PrizePicks mirror (not committed)
MIRROR_LINES_CSV = DATA_DIR / 'mirror_lines.csv'     # past standard lines rebuilt from the mirror's history
MIRROR_LABELS_CSV = DATA_DIR / 'mirror_labels.csv'   # the same lines graded against nflverse box scores
WALK_FORWARD_CSV = DATA_DIR / 'walk_forward_predictions.csv'  # out-of-sample P(over) for past lines (Kaggle notebook)
WALK_FORWARD_SUMMARY_JSON = DATA_DIR / 'walk_forward_summary.json'
LABELS_CSV = DATA_DIR / 'projections_with_labels.csv'
HISTORY_CSV = DATA_DIR / 'projections_history.csv'
PREDICTION_ARCHIVE_DIR = DATA_DIR / 'prediction_archive'  # every pulled Kaggle prediction file, kept for grading
PP_PROBABILITIES_CSV = DATA_DIR / 'pp_standard_probabilities.csv'  # PrizePicks ladder P(over) per standard line

EDGE_NOTEBOOK = ROOT / 'kaggle_pipeline' / 'nfl-prizepicks-line-edge.ipynb'  # the notebook that runs on Kaggle

OUTPUT_DIR = ROOT / 'outputs'
PROBABILITY_FIGURE_DIR = OUTPUT_DIR / 'probability_figures'
PROJECTION_ERROR_DIR = OUTPUT_DIR / 'projection_error'
PAIR_RESULTS_CSV = PROJECTION_ERROR_DIR / 'position_market_side.csv'  # graded hit rate per position/market/side
