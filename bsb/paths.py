"""All file locations in one place. Override with environment variables if needed.

BSB_DATA_ROOT : folder that contains the cloned CNC_Machining repository (the one with the 'data' sub-folder)
BSB_WORK      : working folder for the index, features, raw results, tables and figures
BSB_RESULTS   : name of the results folder inside BSB_WORK (default 'results'; scripts/50_r1_experiments.py uses 'results_r1')
"""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # package folder
DATA_ROOT = os.path.abspath(os.environ.get('BSB_DATA_ROOT', os.path.join(_ROOT, 'CNC_Machining')))
WORK = os.path.abspath(os.environ.get('BSB_WORK', os.path.join(_ROOT, 'work')))

INDEX_CSV = os.path.join(WORK, 'bosch_index.csv')
FEAT_DIR = os.path.join(WORK, 'features')
RESULTS = os.environ.get('BSB_RESULTS', 'results')      # revision R1 writes to 'results_r1' (set by scripts 50 and 60)
RAW_DIR = os.path.join(WORK, RESULTS, 'raw')        # one CSV per experiment, one row per (method, k, seed, machine)
SCORE_DIR = os.path.join(WORK, RESULTS, 'scores')   # per-recording scores (npz) for per-operation analysis
TABLE_DIR = os.path.join(WORK, RESULTS, 'tables')   # paper tables (CSV + one Excel workbook)
FIG_DIR = os.path.join(WORK, 'figures')                # PNG (300 dpi) + PDF

for _d in (WORK, FEAT_DIR, RAW_DIR, SCORE_DIR, TABLE_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)


def code_version(files=('cfg', 'data', 'features', 'harness', 'methods_linear', 'methods_deep', 'methods_dtw', 'methods_recording', 'nested', 'fixedtest', 'crossop')):
    """Revision R1: short fingerprint of the modules that determine the results. Stored with selections, trimmed features and
    result rows, so that files written by an earlier version of the code are recognised."""
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__)); h = hashlib.sha256()
    for f in files:
        h.update(open(os.path.join(here, f + '.py'), encoding='utf-8').read().replace('\r\n', '\n').encode())
    return 'v' + h.hexdigest()[:10]        # the letter keeps pandas from reading an all-digit fingerprint as a number
