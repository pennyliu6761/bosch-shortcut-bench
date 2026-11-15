"""All file locations in one place. Override with environment variables if needed.

BSB_DATA_ROOT : folder that contains the cloned CNC_Machining repository (the one with the 'data' sub-folder)
BSB_WORK      : working folder for the index, features, raw results, tables and figures
"""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # package folder
DATA_ROOT = os.path.abspath(os.environ.get('BSB_DATA_ROOT', os.path.join(_ROOT, 'CNC_Machining')))
WORK = os.path.abspath(os.environ.get('BSB_WORK', os.path.join(_ROOT, 'work')))

INDEX_CSV = os.path.join(WORK, 'bosch_index.csv')
FEAT_DIR = os.path.join(WORK, 'features')
RAW_DIR = os.path.join(WORK, 'results', 'raw')        # one CSV per experiment, one row per (method, k, seed, machine)
SCORE_DIR = os.path.join(WORK, 'results', 'scores')   # per-recording scores (npz) for per-operation analysis
TABLE_DIR = os.path.join(WORK, 'results', 'tables')   # paper tables (CSV + one Excel workbook)
FIG_DIR = os.path.join(WORK, 'figures')                # PNG (300 dpi) + PDF

for _d in (WORK, FEAT_DIR, RAW_DIR, SCORE_DIR, TABLE_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)
