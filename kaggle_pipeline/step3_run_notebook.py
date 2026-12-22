"""Start a new Save & Run All version of the Kaggle notebook (it trains on Kaggle's GPU, not locally).

Usage:
  py kaggle_pipeline/step3_run_notebook.py                 # re-run the code currently saved on Kaggle
  py kaggle_pipeline/step3_run_notebook.py --wait          # ...then wait for it to finish and download projection_predictions.csv
  py kaggle_pipeline/step3_run_notebook.py --local-code    # run the local kaggle_pipeline/nfl-prizepicks-line-edge.ipynb instead (overwrites Kaggle's code)
  py kaggle_pipeline/step3_run_notebook.py --predict-only  # local code with PREDICT_ONLY = True: score the board with the saved models,
                                                           # no training (needs model_bundle.pkl in the dataset; see kaggle_pipeline/run_pipeline.py)

The notebook's settings (GPU, internet, attached datasets) are pulled from Kaggle and sent back
unchanged, so the run matches "Save Version -> Save & Run All" in the web editor.
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from kaggle_pipeline.step2_push_projections import DATASET  # noqa: E402
from kaggle_pipeline.step4_pull_predictions import KERNEL, download_predictions, kaggle_api  # noqa: E402
from shared.project_paths import EDGE_NOTEBOOK, PREDICTIONS_CSV  # noqa: E402

LOCAL_NOTEBOOK = EDGE_NOTEBOOK
POLL_SECONDS = 60
QUEUE_REMINDER_MINUTES = 10
KERNEL_URL = f'https://www.kaggle.com/code/{KERNEL}'
PREDICT_ONLY_LINE = 'PREDICT_ONLY = False'


def status_text(status):
    return str(getattr(status, 'status', status)).split('.')[-1].lower()


def wait_for_dataset(api, timeout=900):
    """A just-uploaded dataset version is processed before notebooks can attach it."""
    deadline = time.time() + timeout
    while True:
        status = str(api.dataset_status(DATASET)).lower()
        if 'ready' in status or 'complete' in status:
            return
        if 'error' in status or 'fail' in status:
            raise SystemExit(f'Dataset {DATASET} is in state {status!r}; fix it before running the notebook.')
        if time.time() > deadline:
            raise SystemExit(f'Dataset {DATASET} is still {status!r} after {timeout}s.')
        print(f'Dataset {DATASET} is {status!r}; waiting...')
        time.sleep(15)


def predict_only_notebook():
    """The local notebook with its PREDICT_ONLY switch turned on (the local file is not changed)."""
    notebook = json.loads(LOCAL_NOTEBOOK.read_text(encoding='utf-8'))
    switched = 0
    for cell in notebook['cells']:
        lines = cell.get('source', [])
        if isinstance(lines, str):
            lines = lines.splitlines(keepends=True)
        for index, line in enumerate(lines):
            if line.rstrip('\n') == PREDICT_ONLY_LINE:
                lines[index] = line.replace('False', 'True')
                switched += 1
        cell['source'] = lines
    if switched != 1:
        raise SystemExit(f'Expected one line {PREDICT_ONLY_LINE!r} in {LOCAL_NOTEBOOK.name}, found {switched}.')
    return json.dumps(notebook, indent=1, ensure_ascii=False) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--local-code', action='store_true', help=f'push {LOCAL_NOTEBOOK.name} instead of the code on Kaggle')
    parser.add_argument('--predict-only', action='store_true',
                        help='push the local notebook with PREDICT_ONLY = True (no training; implies --local-code)')
    parser.add_argument('--acc', help='accelerator override, e.g. NvidiaTeslaT4 (default: the notebook\'s saved setting)')
    parser.add_argument('--wait', action='store_true', help='wait for the run to finish, then download the predictions')
    parser.add_argument('--max-wait-hours', type=float, default=6.0)
    parser.add_argument('--queue-alert-minutes', type=float, default=1.0,
                        help='warn (and repeat every 10 min) when the run is still queued after this long')
    parser.add_argument('--force', action='store_true',
                        help='start a new version even if one is still queued/running (the API then tracks only the new one)')
    args = parser.parse_args()
    args.local_code = args.local_code or args.predict_only

    api = kaggle_api()
    wait_for_dataset(api)

    current = status_text(api.kernels_status(KERNEL))
    if current in {'queued', 'running'}:
        if not args.force:
            raise SystemExit(f'{KERNEL} already has a version {current}; wait for it (or cancel it on Kaggle) first, '
                             'or pass --force to start a new version alongside it.')
        print(f'A version is still {current}; starting a new one anyway (--force). Only the new version is tracked.')
        time.sleep(1)

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        api.kernels_pull(KERNEL, path=str(folder), metadata=True)
        metadata_path = folder / 'kernel-metadata.json'
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if args.predict_only:
            (folder / metadata['code_file']).write_text(predict_only_notebook(), encoding='utf-8')
        elif args.local_code:
            shutil.copyfile(LOCAL_NOTEBOOK, folder / metadata['code_file'])
        if DATASET not in metadata.get('dataset_sources', []):
            print(f'Warning: {DATASET} is not attached to the notebook; it will run on whatever input it has.')
        if not (metadata.get('enable_gpu') or metadata.get('machine_shape') or args.acc):
            raise SystemExit('The saved notebook settings have no GPU; pass --acc NvidiaTeslaT4 (or enable a GPU on Kaggle).')
        mode = 'local predict-only' if args.predict_only else 'local' if args.local_code else 'Kaggle'
        print(f"Pushing {mode} code with GPU={metadata.get('enable_gpu')} "
              f"shape={args.acc or metadata.get('machine_shape')} internet={metadata.get('enable_internet')} "
              f"datasets={metadata.get('dataset_sources')}")
        response = api.kernels_push(str(folder), acc=args.acc)

    if getattr(response, 'error', None):
        raise SystemExit(f'Kaggle rejected the push: {response.error}')
    print(f'Started version {getattr(response, "version_number", "?")}: {getattr(response, "url", "")}')
    if not args.wait:
        print('When it finishes, run: py kaggle_pipeline/step4_pull_predictions.py')
        return

    started = time.time()
    deadline = started + args.max_wait_hours * 3600
    next_queue_alert = started + args.queue_alert_minutes * 60
    time.sleep(POLL_SECONDS)
    while True:
        try:
            status = api.kernels_status(KERNEL)
        except Exception as error:  # a network blip here must not abandon a run that is still going on Kaggle
            print(f'{time.strftime("%H:%M:%S")} status check failed ({type(error).__name__}); retrying', flush=True)
            if time.time() > deadline:
                raise SystemExit(f'Kaggle unreachable after {args.max_wait_hours}h; run kaggle_pipeline/step4_pull_predictions.py later.')
            time.sleep(POLL_SECONDS)
            continue
        state = status_text(status)
        print(f'{time.strftime("%H:%M:%S")} {state}', flush=True)
        # Kaggle's API cannot cancel a run, so a stuck queue needs a manual cancel + re-save.
        if state == 'queued' and time.time() >= next_queue_alert:
            minutes = (time.time() - started) / 60
            print(f'STUCK IN QUEUE for {minutes:.0f} min. Cancel this version at {KERNEL_URL} '
                  '(this script then stops), and re-run: py kaggle_pipeline/run_pipeline.py --skip-scrape'
                  + (' --predict-only' if args.predict_only else ' --local-code' if args.local_code else ''), flush=True)
            next_queue_alert = time.time() + QUEUE_REMINDER_MINUTES * 60
        if state == 'complete':
            break
        if state in {'error', 'cancel_requested', 'cancel_acknowledged', 'cancelled'}:
            raise SystemExit(f'Run ended as {state}: {getattr(status, "failure_message", "")}')
        if time.time() > deadline:
            raise SystemExit(f'Still {state} after {args.max_wait_hours}h; check Kaggle, then run kaggle_pipeline/step4_pull_predictions.py.')
        time.sleep(POLL_SECONDS)
    for attempt in range(5):
        try:
            download_predictions(api, PREDICTIONS_CSV)
            return
        except Exception as error:
            if attempt == 4:
                raise SystemExit(f'Run finished but the download failed ({error}); run kaggle_pipeline/step4_pull_predictions.py.')
            print(f'Download failed ({type(error).__name__}); retrying in {POLL_SECONDS}s', flush=True)
            time.sleep(POLL_SECONDS)


if __name__ == '__main__':
    main()
