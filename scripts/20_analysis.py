"""Shortcut analysis, duration-only baseline, EB weights, worked example and mechanism analysis
(Tables 3-5, 8, 20 and Section 3.4). No detector training; takes a few minutes."""
import _common, os
from _common import parser, settings
from bsb import harness as H, analysis as A, paths

if __name__ == '__main__':
    a = parser(__doc__).parse_args(); _, seeds, sfx = settings(a)
    H.setup('main')
    T = paths.TABLE_DIR
    t_mach, t_op, summ, d = A.shortcut_tables()
    t_mach.to_csv(os.path.join(T, 'analysis_dataset_per_machine.csv'), index=False)
    t_op.to_csv(os.path.join(T, 'analysis_duration_per_operation.csv'), index=False)
    summ.to_csv(os.path.join(T, 'analysis_duration_summary.csv'), index=False)
    d[['m', 'op', 'label', 'tf', 'n', 'y', 'delta']].to_csv(os.path.join(T, 'analysis_relative_duration_per_recording.csv'), index=False)
    print(summ.T)
    db = A.duration_baseline(seeds=seeds); db.to_csv(os.path.join(paths.RAW_DIR, 'duration_baseline' + sfx + '.csv'), index=False)
    print(db.groupby('k')[['auroc', 'ap']].mean())
    A.eb_weight_table().to_csv(os.path.join(T, 'analysis_eb_weights.csv'), index=False)
    A.eb_t_values().to_csv(os.path.join(T, 'analysis_eb_t_per_feature.csv'), index=False)
    A.worked_example().T.to_csv(os.path.join(T, 'analysis_worked_example.csv'), header=['value'])
    mech = A.mechanism(seeds=seeds); mech.to_csv(os.path.join(T, 'analysis_mechanism' + sfx + '.csv'), index=False)
    print(mech)
