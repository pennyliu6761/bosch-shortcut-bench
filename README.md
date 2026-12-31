# Shortcut-Aware Few-Shot Cross-Machine Anomaly Detection on CNC Vibration Data

Code and results of the paper by C.-H. Liu, submitted to *IEEE Access*.

## Data

The Bosch CNC Machining dataset is not included. Clone it from https://github.com/boschresearch/CNC_Machining into this folder.

## Run

Python 3.14, CPU only.

```bash
git clone https://github.com/boschresearch/CNC_Machining.git
pip install -r requirements.txt
python scripts/00_build_index.py
python scripts/01_extract_features.py
python scripts/50_r1_experiments.py      # all experiments, about 6-10 h on a laptop
python scripts/60_r1_statistics.py
python scripts/70_r1_paper_tables.py     # tables
python scripts/71_r1_figures.py          # result figures
python scripts/52_r1_additional.py       # additional exploratory runs
python scripts/43_flowcharts_ieee.py     # schematic figures
```

Outputs are written to `work/`. Small numerical differences between computers are possible.

To rebuild the tables without running the experiments, copy `results_r1/` into `work/`, then run scripts 70, 71 and `52_r1_additional.py --tables`.

## Folders

- `results_r1/`: results of the paper (scores of every recording, raw results, tables)
- `results/`: results of the first submission
- `docs/`: the two dated protocol files

## License

Code: MIT. Results: CC BY 4.0. The dataset has its own license (CC BY 4.0, Robert Bosch GmbH).
