"""Run the whole weekly loop: scrape -> push dataset -> run Kaggle notebook -> pull predictions.

Usage:
  py kaggle_pipeline/run_pipeline.py                     # all four steps
  py kaggle_pipeline/run_pipeline.py --skip-scrape       # use the data/league_projections.json already on disk (e.g. pasted by hand)
  py kaggle_pipeline/run_pipeline.py --local-code        # run the local notebook code instead of the code saved on Kaggle
  py kaggle_pipeline/run_pipeline.py --predict-only      # no training: score the new board with the models of the last full run
                                                         # (uploads data/model_bundle.pkl with the dataset; run a full version weekly)
  py kaggle_pipeline/run_pipeline.py --max-wait-hours 4
  py kaggle_pipeline/run_pipeline.py --force             # start a new Kaggle version even if one is still running

Each step is also a standalone script in this folder (step1_ to step4_); step 3 pulls the predictions itself when it
waits for the run. The pipeline stops at the first step that fails, so a blocked scrape never uploads stale data and a
failed run never overwrites your predictions.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from shared.project_paths import BOARD_JSON, MODEL_BUNDLE, ROOT  # noqa: E402

STEP_DIR = Path(__file__).resolve().parent


def run_step(title, script, *options):
    print(f'\n=== {title} ===', flush=True)
    started = time.time()
    result = subprocess.run([sys.executable, str(STEP_DIR / script), *options], cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f'\nStopped: "{title}" failed (exit code {result.returncode}). Later steps were not run.')
    print(f'--- {title} done in {time.time() - started:.0f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--skip-scrape', action='store_true', help='use the existing league_projections.json')
    parser.add_argument('--local-code', action='store_true', help='push the local notebook code to Kaggle before running')
    parser.add_argument('--predict-only', action='store_true',
                        help='score with the saved models of the last full run instead of training (local code)')
    parser.add_argument('--acc', help='accelerator override for the Kaggle run, e.g. NvidiaTeslaT4')
    parser.add_argument('--force', action='store_true', help='start a new Kaggle version even if one is still running')
    parser.add_argument('--max-wait-hours', type=float, default=6.0)
    parser.add_argument('--queue-alert-minutes', type=float, default=1.0,
                        help='warn when the Kaggle run is still queued after this long')
    args = parser.parse_args()
    if args.predict_only and not MODEL_BUNDLE.is_file():  # checked before the scrape, so nothing runs for nothing
        raise SystemExit(f'--predict-only needs {MODEL_BUNDLE}: run a full version (py kaggle_pipeline/run_pipeline.py --local-code) first.')

    if args.skip_scrape:
        print(f'Skipping scrape; using the existing {BOARD_JSON.name}')
    else:
        run_step('Step 1: scrape the PrizePicks board', 'step1_scrape_board.py')

    # Name the file explicitly so the push uses this board, not whichever JSON was modified last.
    push_command = ['step2_push_projections.py', '--json', str(BOARD_JSON)]
    if args.predict_only:
        push_command.append('--with-model-bundle')
    run_step('Step 2: push projections to the Kaggle dataset', *push_command)

    run_command = ['step3_run_notebook.py', '--wait', '--max-wait-hours', str(args.max_wait_hours),
                   '--queue-alert-minutes', str(args.queue_alert_minutes)]
    if args.predict_only:
        run_command.append('--predict-only')
    elif args.local_code:
        run_command.append('--local-code')
    if args.acc:
        run_command += ['--acc', args.acc]
    if args.force:
        run_command.append('--force')
    run_step('Steps 3-4: run the notebook on Kaggle and pull predictions', *run_command)

    print('\nPipeline finished: projection_predictions.csv is up to date.')


if __name__ == '__main__':
    main()
