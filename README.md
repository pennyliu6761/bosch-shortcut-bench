# Shortcut-Aware Few-Shot Cross-Machine Anomaly Detection on CNC Vibration Data

Code, results, and protocol document for the paper

> C.-H. Liu, "Shortcut-Aware Few-Shot Cross-Machine Anomaly Detection on CNC Vibration Data: A Controlled Benchmark and Empirical-Bayes Normalization," submitted to *IEEE Access*, 2026.

The repository covers everything from the raw `.h5` files of the Bosch CNC Machining dataset to every table and figure in the paper.

| Folder / file | Content |
|---|---|
| `bsb/` | Feature extraction, leave-one-machine-out protocol, trimming control, all eleven methods, statistics |
| `scripts/` | Numbered steps that run the experiments and produce every table and figure |
| `run_all.py` | Runs the steps in order |
| `resources/bosch_index_reference.csv` | Recording index (fixes the record order, and therefore the random shot sets) |
| `results/` | Raw results, tables, and recording scores of the run reported in the paper |
| `docs/PREREGISTRATION.md` | Dated protocol for the confirmation experiments (methods, criteria C1–C4), written before they were run; it was not deposited in a public registry at that time |

## 1. Setup

```bash
git clone https://github.com/boschresearch/CNC_Machining.git      # dataset (CC BY 4.0), not included here
pip install -r requirements.txt
```

By default the code looks for `CNC_Machining/` inside this folder and writes to `work/`. Other locations can be set with environment variables:

```bash
# Windows (PowerShell)
$env:BSB_DATA_ROOT = "D:\data\CNC_Machining"
$env:BSB_WORK      = "D:\bsb_work"
# Linux / macOS
export BSB_DATA_ROOT=/path/to/CNC_Machining  BSB_WORK=/path/to/bsb_work
```

## 2. Reproduce

```bash
python run_all.py --quick      # smoke test (1 seed, k in {0, 3}); outputs get the suffix _quick
python run_all.py              # full run as in the paper (about 2-3 h on a desktop CPU)
python run_all.py --from 30    # statistics, tables and figures only, from existing raw results
```

**Without running any experiment:** copy the folder `results/` into `work/` (or into `BSB_WORK`) and run `python run_all.py --from 30`. This rebuilds every table and figure from the raw results of the paper.

| Step | Script | Paper (IEEE Access numbering) |
|---|---|---|
| 00 | `00_build_index.py` | recording index |
| 01 | `01_extract_features.py` | Section III-B (features) |
| 20 | `20_analysis.py` | Tables II, IV, XI; Figs. 4, 12; Fig. S1 |
| 10 | `10_main.py` | E3: Tables VII, IX; Tables S1, S4; Figs. 6, 8, 10 |
| 11 | `11_trim_sensitivity.py` | E4: Table S2; Fig. 9 |
| 12 | `12_c_sweep.py` | E6: Table S5, Fig. S2 |
| 13 | `13_eb_ablation.py` | E5: Table X; Fig. 11 |
| 14 | `14_representation.py` | E7: Table S6, Fig. S3 |
| 15 | `15_fusion.py` | E9: Table XII, Table S7; Figs. 13, S4 |
| 16 | `16_confirmations.py` | E10–E12: Tables XIII, XIV; Fig. 14 |
| 30 | `30_statistics.py` | Table VIII, Table S3; Fig. 7 |
| 31 | `31_export_tables.py` | all data tables (`results/tables/paper_tables.xlsx` and CSV) |
| 40 | `40_figures.py` | supplementary Figs. S1–S4 (files `figS3_eb_weights` = Fig. S1, `figS1_c_sensitivity` = Fig. S2, `figS4_representation` = Fig. S3, `figS2_per_operation` = Fig. S4) |
| 42 | `42_figures_ieee.py` | Figs. 3, 4, 6–14 at one-column width (`figures_ieee/liu*.png/.pdf`) |
| 43 | `43_flowcharts_ieee.py` | Figs. 1, 2, 5 (schematics, no data needed) |
| 44 | `44_graphical_abstract.py` | Graphical abstract (`figures_ieee/gagraphic.jpg`, no data needed) |

Fig. 3 needs the raw `.h5` files. Sheet names in `paper_tables.xlsx` follow an earlier numbering of the tables; for example, `T11_AP_main` is Table VII, `T12_AUROC_main` is Table S1, `T17_TS3_operating_point` is Table S4, and `TS1_C_sweep` is Table S5 of the IEEE Access version.

## 3. Reproducibility notes

- **Record order.** `00_build_index.py` copies the record order from `resources/bosch_index_reference.csv` after checking that every file exists, so the random shot sets match the paper.
- **Seeds.** Shot sampling uses seeds 0–4; the trimming control uses 1000 + seed and 5000 + seed; Confirmation 1 groups operations with seed 2026; Confirmation 3 permutes labels with seed 7.
- **Environment.** The paper's numbers were computed on an Intel Core i5-13500HX laptop (16 GB RAM), CPU only, with Python 3.14.6, scikit-learn 1.9.0, PyTorch 2.15.0 (CPU build), and tslearn 0.10.0; the full run took about 2.2 h after feature extraction.
- **CPU vs GPU.** The paper's numbers were computed on CPU. `--device cuda` is faster for DANN and the MLP, but GPU kernels are not bit-identical, so expect differences in the third decimal.
- **k values.** k ∈ {1, 3, 5} is the pre-specified range and k = 0 the no-target-data baseline; k = 10 is exploratory and reported separately.

## 4. Adding a method

A new method needs `fit_fold`, `prepare`, `score`, and `ref` (see the docstring in `bsb/harness.py`). Passed to `harness.evaluate(...)`, it is evaluated under the same protocol and receives the trimming control automatically.

## 5. License and citation

Code: MIT License (see `LICENSE`). Results in `results/`: CC BY 4.0.
The Bosch CNC Machining dataset is © Robert Bosch GmbH and the original authors, under CC BY 4.0. If you use it, please cite
M.-A. Tnani, M. Feil, and K. Diepold, "Smart data collection system for brownfield CNC milling machines: A new benchmark dataset for data-driven machine monitoring," *Procedia CIRP*, vol. 107, pp. 131–136, 2022.
