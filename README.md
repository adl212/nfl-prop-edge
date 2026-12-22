# nfl-prop-edge

Predicts NFL PrizePicks standard lines with a model trained on Kaggle (GPU), then compares those
predictions with PrizePicks' own goblin/demon probabilities.

How every number is calculated, step by step with figures: [docs/how_it_works.md](docs/how_it_works.md).

## What to run

Each part has its own folder. Run the commands from the project folder.

| Part | When | Run |
|---|---|---|
| **1. Kaggle pipeline** (train and predict) | once a week | `py kaggle_pipeline/run_pipeline.py --local-code` |
| **2. Predictions with the trained model** (no training) | new games or injury news | `py kaggle_pipeline/run_pipeline.py --predict-only` |
| | only the lines moved | `py kaggle_pipeline/step1_scrape_board.py`, then `py predictions/rescore_lines.py` |
| | after any of the above, to pick bets | open and run `predictions/prizepicks_probabilities.ipynb` |
| **3. Evaluation of past predictions** | after games finish | `py evaluation/calculate_projection_error.py` |

```
kaggle_pipeline/                    PART 1
  run_pipeline.py                     RUN THIS: steps 1-4 in order
  step1_scrape_board.py               scrape the NFL board -> data/league_projections.json, and save the injury report
                                      and spreads as they stand -> data/pregame_info/
  step2_push_projections.py           board -> data/projections.csv, uploaded to the Kaggle dataset
  step3_run_notebook.py               start the notebook on Kaggle (optionally wait + download)
  step4_pull_predictions.py           download projection_predictions.csv from the latest notebook run
  nfl-prizepicks-line-edge.ipynb      the model itself; runs on Kaggle, not locally

predictions/                        PART 2
  rescore_lines.py                    reprice a newer board with the week's model
  prizepicks_probabilities.ipynb      archive the board, compare with PrizePicks, build entries -> outputs/

evaluation/                         PART 3
  calculate_projection_error.py       RUN THIS: grade every archived prediction and chart the hit rates
  label_projections.py                match lines to nflverse box scores (used by the other scripts)
  load_mirror_history.py              rebuild + grade past PrizePicks lines from a public mirror
  historical_lines.ipynb              what those past lines say: base rates, line moves, entry backtest
  holdout_check.py                    test the calibration choices on held-out weeks
  second_stage.py                     experiment: a richer calibration, tested on the same held-out weeks

shared/                             code the parts import: file locations (project_paths.py), board parsing,
                                    line pricing, tacos, suspicious-line flags
data/                               inputs and results (snapshots/ = one archived board per scrape, git-ignored;
                                    pregame_info/ = injury report + spreads per scrape, worth committing)
outputs/                            generated figures and tables
docs/                               the how-it-works guide and its figures
tests/                              py -m unittest discover tests
archive/                            old feature-engineering notebook, no longer used
```

## Part 1: Kaggle pipeline

```
py kaggle_pipeline/run_pipeline.py                 # scrape -> push dataset -> run notebook on Kaggle -> pull predictions
py kaggle_pipeline/run_pipeline.py --local-code    # same, with the local notebook instead of the code saved on Kaggle
py kaggle_pipeline/run_pipeline.py --skip-scrape   # same, using a board pasted into data/league_projections.json
```

Every pull saves the predictions to `data/projection_predictions.csv` and keeps a copy in `data/prediction_archive/`,
which Part 3 grades. A full run also saves its fitted models, residual distributions and calibration as
`model_bundle.pkl`, which the pull copies to `data/` (not committed); Part 2 uses it.

* Models are trained only on Kaggle's GPU, never locally.
* Past lines are scored with what was public when they were posted: the injury report only counts once it is out. The run
  prints a table of hit rates at the first line, at the last line before kickoff, and without spreads and totals
  (also in `data/walk_forward_summary.json`, under `timing`).
* Scoring without spreads and totals about doubles the walk-forward part of the run. Once you have that answer, set
  `WALK_FORWARD_WITHOUT_SPREADS = False` in the notebook.
* nflverse keeps only the final injury report and spread of each game. The copies in `data/pregame_info/` cannot be
  rebuilt later, so commit them.
* If the Kaggle run sits in "queued", the pipeline prints a link; cancel there and re-run with `--skip-scrape`
  (Kaggle's API cannot cancel runs).

## Part 2: Predictions with the trained model

### Score a new board: predict-only

```
py kaggle_pipeline/run_pipeline.py --predict-only
```

For new lines, new games or injury news. This uploads `data/model_bundle.pkl` with the dataset and runs the notebook
with `PREDICT_ONLY = True`: it rebuilds the features from the latest nflverse data and the current board, then loads
the saved models. It does not run the walk-forward or the hold-out check. The models only learn from new games in a
full run, so do one weekly. If the feature code has changed since the bundle was saved, the run stops and asks for a
full run. Until a game's final injury report is out, its lines are scored as "report not published yet"
(`injury_report_public` is False in the predictions); run this again once the report is out.

### Reprice moved lines: rescore

```
py kaggle_pipeline/step1_scrape_board.py   # fresh board
py predictions/rescore_lines.py            # same projections, P(over) repriced at the new lines -> data/projection_predictions.csv
```

The projections stay as of the Kaggle run (the original file is kept as `data/projection_predictions_kaggle.csv`);
only P(over) changes, using the residual distributions and calibration the run exported (`data/line_models.json`,
`data/p_over_calibration.json`). A moved line also gets the line-move term, fitted on Kaggle from past lines priced at
their last pre-game line. Lines the Kaggle run never saw are listed, not priced. After big injury news, re-run the pipeline.

### Pick bets

Run `predictions/prizepicks_probabilities.ipynb` to archive the board, rate the picks and build entries.
Bet the earliest lines: re-scraping replaces `data/league_projections.json`, so run the notebook's archive
cell (section 1) before scraping again.

- **Tacos** (promo lines) are priced at the discounted number, over only, and marked `is_taco` in
  `data/projection_predictions.csv` (`shared/tacos.py`). They stay out of the automatic entries, the ladders and the graded history.
- Lines more than 1.5 residual standard deviations from the projection are marked `model_suspect` (`shared/line_outliers.py`): the
  model is probably missing something. The entry builder leaves them out (`EXCLUDE_SUSPECT_LINES`).

## Part 3: Evaluation of past predictions

```
py evaluation/calculate_projection_error.py             # grade finished games, show and save the hit-rate figures
py evaluation/calculate_projection_error.py --no-show   # save the figures without opening windows
```

This grades every file in `data/prediction_archive/` against nflverse box scores, adds the results to
`data/projections_history.csv` and saves figures to `outputs/projection_error/`. The next Kaggle run uses that history,
and the entry notebook reads the winning position/market/side pairs.

To study the model on past lines as well:

```
py evaluation/load_mirror_history.py   # first: rebuild + grade past lines (data/mirror_*.csv, not committed)
py evaluation/holdout_check.py         # calibration choices scored on held-out weeks
py evaluation/second_stage.py          # richer calibration, same held-out weeks
```

`evaluation/historical_lines.ipynb` analyses those lines and the walk-forward predictions: base rates, line movement,
game context, same-game correlations and an entry backtest (figures in `outputs/historical_figures/`). The next Kaggle
run also uses the graded past lines for its walk-forward.

## One-time setup

* `py -m pip install cloudscraper pandas polars scipy matplotlib nflreadpy kaggle six truststore`
* Kaggle token: kaggle.com -> Settings -> API -> Generate New Token, saved to `%USERPROFILE%\.kaggle\access_token`.
* `truststore` makes Python trust the Windows certificate store (Norton's HTTPS scanning breaks Python's default one).
