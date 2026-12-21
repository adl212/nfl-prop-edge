# nfl-prop-edge

Predicts NFL PrizePicks standard lines with a model trained on Kaggle (GPU), then compares those
predictions with PrizePicks' own goblin/demon probabilities.

How every number is calculated, step by step with figures: [docs/how_it_works.md](docs/how_it_works.md).

## Layout

```
main.py                       scrape the NFL board -> data/league_projections.json
projections.py                board JSON -> data/projections.csv + data/players.csv
kaggle_push_projections.py    upload projections.csv, league_projections.json, feature_importance.csv to the Kaggle dataset
kaggle_run_notebook.py        start "Save & Run All" on the Kaggle notebook (optionally wait + download)
kaggle_pull_predictions.py    download projection_predictions.csv from the latest notebook run
run_pipeline.py               all of the above in order
rescore_lines.py              reprice a newer board with the week's Kaggle model (no retraining)
label_projections.py          grade finished lines against nflverse box scores
calculate_projection_error.py label every archived prediction (data/prediction_archive/) and track hit rates
load_mirror_history.py        rebuild + grade past PrizePicks NFL lines from a public daily mirror (data/mirror_*.csv)
project_paths.py              every shared file location

data/                         inputs and results (snapshots/ = one archived board per scrape, git-ignored)
notebooks/                    nfl-prizepicks-line-edge (runs on Kaggle), prizepicks_probabilities, feature engineering
outputs/                      generated figures and feature tables
tests/
```

## Weekly run

```
py run_pipeline.py                 # scrape -> push dataset -> run notebook on Kaggle -> pull predictions
py run_pipeline.py --skip-scrape   # same, using a board pasted into data/league_projections.json
```

Then open `notebooks/prizepicks_probabilities.ipynb` and run it to archive the board and rate the picks.
Bet the earliest lines: re-scraping replaces `data/league_projections.json`, so run the notebook's archive
cell (section 1) before scraping again.

### Mid-week line moves

Train once a week; when lines move, rescore instead of re-running Kaggle:

```
py main.py            # fresh board
py rescore_lines.py   # same projections, P(over) repriced at the new lines -> data/projection_predictions.csv
```

The projections stay as of the Kaggle run (the original file is kept as `data/projection_predictions_kaggle.csv`);
only P(over) changes, using the residual distributions and calibration the run exported (`data/line_models.json`,
`data/p_over_calibration.json`). A moved line also gets the line-move term, fitted on Kaggle from past lines priced at
their last pre-game line. Lines the Kaggle run never saw are listed, not priced. After big injury news, re-run the pipeline.

### Tacos and suspicious lines

- **Tacos** (promo lines) are priced at the discounted number, over only, and marked `is_taco` in
  `data/projection_predictions.csv` (`tacos.py`). They stay out of the automatic entries, the ladders and the graded history.
- Lines more than 1.5 residual standard deviations from the projection are marked `model_suspect` (`line_outliers.py`): the
  model is probably missing something. The entry builder leaves them out (`EXCLUDE_SUSPECT_LINES`).

### Predict-only runs

For new lines, new games or injury news, a predict-only run re-scores the whole board without training:

```
py run_pipeline.py --predict-only
```

Every full run saves its fitted models, residual distributions and calibration as `model_bundle.pkl`, which the pull
copies to `data/` (not committed). `--predict-only` uploads that file with the dataset and runs the notebook with
`PREDICT_ONLY = True`. The notebook rebuilds the features from the latest nflverse data and the current board, then
loads the saved models. It does not run the walk-forward or the hold-out check. The models only learn from new games in
a full run, so run one weekly (`py run_pipeline.py --local-code`). If the feature code has changed since the bundle was
saved, the run stops and asks for a full run.

`notebooks/historical_lines.ipynb` analyses the past lines from `load_mirror_history.py` and the walk-forward
predictions: base rates, line movement, game context, same-game correlations and an entry backtest
(figures in `outputs/historical_figures/`).

### One-time setup

* `py -m pip install cloudscraper pandas polars kaggle six truststore`
* Kaggle token: kaggle.com -> Settings -> API -> Generate New Token, saved to `%USERPROFILE%\.kaggle\access_token`.
* `truststore` makes Python trust the Windows certificate store (Norton's HTTPS scanning breaks Python's default one).

## Notes

* Models are trained only on Kaggle's GPU, never locally.
* If the Kaggle run sits in "queued", the pipeline prints a link; cancel there and re-run with `--skip-scrape`
  (Kaggle's API cannot cancel runs).
