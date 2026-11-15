"""Run the whole pipeline in order (cross-platform; works on Windows, Linux and macOS).

    python run_all.py                    # everything, as in the paper (several hours on a 2-core CPU)
    python run_all.py --quick            # smoke test: 1 seed, k in {0, 3}, no DTW in the main run (~1 h)
    python run_all.py --from 30          # only statistics, tables and figures from existing raw results
    python run_all.py --device cuda      # DANN / MLP on the GPU (numbers can differ slightly from the paper)

Set BSB_DATA_ROOT to the cloned CNC_Machining folder and, optionally, BSB_WORK to the output folder.
"""
import argparse, os, subprocess, sys, time

STEPS = [
    ('00', '00_build_index.py', []),
    ('01', '01_extract_features.py', []),
    ('20', '20_analysis.py', ['Q']),
    ('10', '10_main.py', ['Q', 'D', 'SKIPDTW_IF_QUICK']),
    ('11', '11_trim_sensitivity.py', ['Q', 'D']),
    ('12', '12_c_sweep.py', ['Q']),
    ('13', '13_eb_ablation.py', ['Q']),
    ('14', '14_representation.py', ['Q']),
    ('15', '15_fusion.py', ['Q', 'D']),
    ('16', '16_confirmations.py', ['Q', 'D']),
    ('30', '30_statistics.py', ['S']),
    ('31', '31_export_tables.py', ['S']),
    ('40', '40_figures.py', ['S']),
    ('41', '41_flowcharts.py', []),
    ('42', '42_figures_ieee.py', []),
    ('43', '43_flowcharts_ieee.py', []),
    ('44', '44_graphical_abstract.py', []),
]

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quick', action='store_true'); p.add_argument('--device', default='cpu')
    p.add_argument('--from', dest='start', default='00', help='first step number, e.g. 10 or 30')
    p.add_argument('--only', nargs='*', help='run only these step numbers')
    a = p.parse_args()
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scripts')
    for num, script, opts in STEPS:
        if (a.only and num not in a.only) or (not a.only and num < a.start):
            continue
        cmd = [sys.executable, os.path.join(here, script)]
        if 'Q' in opts and a.quick: cmd.append('--quick')
        if 'D' in opts: cmd += ['--device', a.device]
        if 'SKIPDTW_IF_QUICK' in opts and a.quick: cmd.append('--skip-dtw')
        if 'S' in opts and a.quick: cmd += ['--suffix', '_quick']
        print(f'\n=== step {num}: {" ".join(cmd[1:])}', flush=True); t0 = time.time()
        rc = subprocess.call(cmd, cwd=here)
        print(f'=== step {num} finished in {time.time() - t0:.0f} s (exit code {rc})', flush=True)
        if rc != 0:
            sys.exit(rc)
