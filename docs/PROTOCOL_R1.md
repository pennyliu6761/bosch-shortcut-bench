# Protocol for the revision experiments (R1)

- Manuscript: IEEE Access, Access-2026-59694 (resubmission)
- Drafted: 2026-12-28 (Asia/Taipei)
- Frozen: 2026-12-29 15:30 (Asia/Taipei)
- Time evidence outside the author's computer: file uploaded to the public repository github.com/pennyliu6761/bosch-shortcut-bench on the same day

This is a dated protocol, not a registration in a public registry.

## 1. Status and what was known when it was written

- The revision answers the reviewers of the submitted version. The results of the submitted version, including the confirmation
  results and the failed criterion C4, were known. The revised main analysis is therefore **not** a new independent confirmation.
- While the code was written, a smoke test (`--quick`: one shot seed, k = 0 and 3, reduced grids, one permutation) was run to find
  programming errors, and its output was seen. The settings in this document were already in the code at that point and were not
  changed because of the output. Smoke-test numbers are not reported anywhere.
- The reading of the trimming control and the frequency limit in X6 were changed while drafting, before freezing. The reasons are
  given in Sections 4 and 5. For the first, scores of the submitted settings were used (calibration in Section 5).
- An independent code review followed, also before freezing. The reviewer ran the smoke test again and saw the AP of LR-global in its
  full setting and the spread of DANN over five initialization seeds at the submitted setting. Changes made after the review, with
  reasons: neural models get a new initialization for every seed (the spread was as large as differences between methods, and the
  submitted version always used one initialization); the primary reading of the trimming control and the wording of mixed outcomes
  were fixed (they were left open); the reference with randomly removed windows was corrected (window order, number of windows);
  LR-global is selected once per fold (it uses no shots); step X5 was added, because the code of
  the development trials in Table III of the submitted version was not kept. Its variant (a) was added after the smoke test had shown
  that variant (b) passes the control; all variants are reported. No grid, shot number or detector was changed. The
  smoke test was run once more after these changes to check that the programs run.
- A second independent review followed, also before freezing. The reviewer ran the smoke test, and saw AUROC, AP and TC of the X5
  representations in their full setting, including a version with the energy divided by the squared length. That version removed the
  length effect: the failure of X5(a) came from an energy sum that grows with segment length, not from the spectrum. Changes made
  afterwards, with reasons: the case of a TC interval that contains 0.5 was linked to the AP comparison (a detector without any length
  effect could never pass before; this was noticed with X5(a2)); X5(a) is reported in both forms (one form alone would mislead); the C grid of X5 was extended upwards
  (it ended at its upper edge); a primary shortening for the AP comparison and the wording of all outcomes were fixed (smoke-test
  variants disagreed); the rule that compared the range over ten initializations with differences of averages was removed (the two
  are not on the same scale). The main comparison, detectors and grids of the other steps were not changed.
- A third independent review followed, also before freezing. The reviewer ran the smoke test, saw AUROC, AP, TC and the AP comparison
  of the four X5 representations in their full setting, and ran some methods of X0 and X4 in the full setting to check the structure
  of the tables without looking at the values. A smoke test of the "15-85%, mean" setting of X1P gave TC intervals that contain 0.5.
  Changes made afterwards: the AP comparison was added to all methods in X4 and to X1P and X7, because the reading rule needs it and
  these steps did not have it. Labels in the result tables and the handling of interrupted runs were corrected. No detector, grid or
  test set was changed.
- The protocol of the submitted version (`PREREGISTRATION.md`, dated 2026-11-07) and its results stay as they are. Its criteria
  C1-C4 are not re-judged with new thresholds.
- All results of steps X0-X8 are reported, whether or not they support the submitted conclusions.

## 2. Evaluation

| Item | Setting |
|---|---|
| Folds | leave one machine out (M01, M02, M03) |
| Shots | k = 0, 1, 3, 5 (main range); k = 10 exploratory |
| Seeds | 0-4. A seed fixes the shots, the test set (also for k = 0) and the initialization and batch order of the neural models (DANN, MLP-norm, and DANN inside Ours-C). In the submitted version the initialization was the same in every run; step X0S keeps it that way |
| Fixed test set | For each seed, the first five normal recordings of the shuffled list of a (machine, operation) cell form the shot pool. The k shots are the first k of them. The whole pool is left out of the test set for k = 0, 1, 3, 5 |
| k = 10 | The ten shots are left out. This test set is smaller, so k = 10 is not compared with the other k as a trend |
| Test-set effect | AP on the k-dependent test set of the submitted version is computed from the same scores (columns `*_var`). LR-global uses no shots, so its change with k on that test set measures the effect of the test set alone |
| Metrics | AP (primary), AUROC (secondary), averaged over the three machines |

**Features.** Windows and spectra are unchanged (2,048 samples, 48 logarithmic bands per axis, 4-1,000 Hz). Bands 1 and 3 of every
axis contain no FFT bin. They are merged with the neighboring band, which leaves 46 bands per axis (138 features). In the submitted
code these empty bands were constant, but rounding in single precision gave them z-scores of up to about -1 that depended on the
number of windows. Which bands are empty follows from the band edges and the FFT grid alone (bin spacing 2,000/2,048 = 0.98 Hz), not
from labels or results. The merged version is the main version for this reason; the original 144 features are run in X6.

**Window scoring** is unchanged: windows in the central 15-85%, mean of the three highest window scores, robust z-score with the
median and IQR of the source normal recordings of the same operation.

## 3. Hyper-parameter selection (one rule for all supervised methods)

For target machine m, each source machine is used once as an inner target and the other source machine is the only labeled source.
The inner run repeats the final procedure: k normal shots per operation from the inner target, the same normalization, pooling and
robust z-score, and the remaining recordings of the inner target as the test set. For k >= 1 the inner AP is averaged over five shot
draws (seeds 100-104) and then over the two inner targets. The setting with the highest average is used; ties go to the first setting
in the grid. The target machine is hidden during selection.

| Method | Grid | Settings | Selected |
|---|---|---|---|
| LR-global | the same C grid as below | 9 | per fold |
| Ours-A, Ours-B, all shrinkage variants | C in {1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2} | 9 | per fold and k |
| CORAL + LR | the same C grid; alpha in {0.03, 0.1, 0.3, 1.0} | 36 | per fold and k |
| DANN | lambda in {0.1, 0.3, 1.0}; epochs in {6, 12, 24} | 9 | per fold, at k = 3, used for all k |
| MLP-norm | epochs in {6, 12, 24} | 3 | per fold, at k = 3, used for all k |
| Ours-C | robust z-scores of Ours-B and DANN added with equal weights; each part with its own selected setting | - | - |
| Z-distance, PCA reconstruction, kNN bank, DTW, EB norm only | no tuning, because they use no anomaly labels | - | - |

- **Grid edge.** If the selected value of a parameter is at the end of its grid, one further value on that side is tried once with the
  other parameters unchanged (C: 3e-7 or 3e-2; alpha: 0.01, while 1.0 is its natural limit; lambda: 0.03 or 3.0; epochs: 3 or 48).
  It replaces the selected value only if its inner AP is higher. Selections at an edge, including alpha = 1.0, are reported.
- **Neural models** use one initialization per inner shot draw (seeds 100-104), so a setting is not selected for a lucky initialization.
- **LR-global.** It uses no shots and is therefore selected once per fold and used for all k. Training and inner target windows are both standardized with the global statistics of the inner training machine.
- **Variance ratio.** With one inner source machine the between-machine variance cannot be estimated. The inner run uses the ratio
  of the outer fold, which comes from the two source machines. It uses normal recordings of the inner target, but never data of the
  real target.
- **DANN in the inner run** has one labeled source machine, so its discriminator separates this machine from the shots only.
- At k = 0, Ours-A and Ours-B are the same method and are reported as one entry.

## 4. Experiments

| Step | Question | Content |
|---|---|---|
| X0 | Main comparison under one consistent setting | Eleven methods of the submitted version, EB norm only (below), duration-only rule |
| X0S | How much do the changes of Sections 2 and 3 matter? | Submitted settings on the fixed test set (Ours-C with C = 1e-5 for its Ours-B part, as in the submitted main run); submitted inner selection of C with the shared grid (LR-global, Ours-A, Ours-B) |
| X0D | Does DANN converge? | Selected lambda, 30 epochs, k = 3, five runs: training loss, inner AP, and accuracy of the discriminator after every epoch, given separately for source and target windows and averaged over the domains, next to the chance level |
| X0I | How much do results depend on the initialization alone? | DANN, MLP-norm and Ours-C at k = 3 with the shots of seed 0 fixed and ten initialization seeds (0-9) |
| X1 | Which part of the shrinkage matters? | k = 1, 3, 5, 10. Rules of the submitted version, plus: variance only (shot mean, EB scale); EB with the between-recording variance that k shots miss (source estimate divided by k) added to the shot variance; the same corrected shot variance without shrinkage. Each rule selects its own C |
| X1F, X1C, X1P | Fusion pairs and weights; fixed C; window range and pooling | The submitted sensitivity analyses under the revised setting |
| X3 | Role of the source labels | 20 independent permutations within each machine (generator seeds [2027, p], p = 0-19), k = 0 and 3, shot seeds 0-1. Scope "classifier": permuted labels for training and selection only, as submitted. Scope "whole method": on the source machines, permuted labels also define the normal recordings used for statistics, variance ratio and reference scores. Ours-B, CORAL + LR, DANN, Ours-C, and EB norm only (whole method). DANN keeps lambda = 0.3 and 6 epochs in this step, with the shot seed as initialization seed. Weight vectors under true and permuted labels are compared by cosine similarity at the selected C and at the C selected with true labels |
| X4 | Length control, k = 3 | Submitted trims; the raw signal cut before windowing versus windows removed afterwards (same cuts); retained fraction drawn from the relative durations of the 70 anomalous recordings, with a random start or with equal cuts at both ends (the same fraction for a recording in every variant); AP when the normal test recordings are replaced by these trimmed versions; the same number of windows removed at random positions, order kept (reference for the effect of having fewer windows); AP with only the anomalies of relative duration >= 0.9 (12 recordings: 5, 5 and 2 on M01-M03) |
| X5 | Do representations that can see length fail the control? | (a) Band energies computed once over the whole central 70% of a recording, in two forms: (a1) total energy, calculated as for the windows. Because it is a sum over samples, it grows with the square of the segment length; the main features do not have this property, because all their windows have the same length. (a2) the same energy divided by the squared segment length. (b) Mean, standard deviation and maximum of every band over the windows of a recording. (c) Position-aligned windows (five parts of equal relative length). Each with the logistic classifier and the selection rule of the other methods, with C up to 1 (one further value: 3), because there is one sample per recording instead of many windows; k = 0; the raw-signal trims of X4, one draw per recording (seed 0), so the five seeds change the test set only. The submitted version reported development trials of this kind (Table III), whose code was not kept. All four are reported and replace the submitted values. X5 is a check of the control, not a comparison of detectors |
| X6 | Parameters of the representation | Original 48 bands per axis. Only bands that reach above 75 Hz: the dataset paper gives 75 Hz to 1 kHz as the relevant range (Tnani et al., 2022, p. 132). 24 bands per axis. Windows of 4,096 samples, the length used in the dataset paper (p. 134), for which no band is empty. The last two without the neural models. k = 0, 1, 3, 5 |
| X7 | Confirmations 1 and 2 with the revised setting | Same operation groups and alternative features as in November. Per-machine differences, intervals, TC and AP comparison as in the main run. Reported next to the original results, labeled as not pre-specified in the original protocol |
| X8 | Run time | Selection and training (offline) separately from features and scoring per recording (online) |

**EB norm only.** Label-free baseline in the feature space of Ours-B: window score = mean squared z-score after EB normalization, then
the same pooling and robust z-score. It has no classifier.

**Computing time.** If the timing of X0 shows that the plan cannot be finished in time, the reductions are, in this order: 10 instead
of 20 permutations in X3; X1P left out; the 24-band variant of X6 left out. This is decided before X1 starts and noted below.

## 5. Statistical analysis

- **Primary evidence:** mean AP difference per target machine, averaged over k = 1, 3, 5 and the five seeds, with the range over seeds
  and a 95% bootstrap interval. The bootstrap (2,000 samples) resamples normal and anomalous test recordings separately within the
  machine, one draw for all seeds, k and methods, and resamples the seeds, which includes the initialization of the neural models.
  With five seeds the contribution of the seeds is estimated roughly; X0I shows the part caused by initialization.
- The mean over the three machines gets an interval from the same samples. Machines are not resampled. The intervals describe the
  random choice of shots and recordings on these three machines. They do not support statements about other machines (n = 3).
- **Descriptive only:** Friedman ranks and Wilcoxon tests with Holm correction over the 45 blocks. The word "significant" is not used.
- **Comparisons:** the eight pairs of the submitted version, and Ours-B and Ours-C against EB norm only. In X1, each rule against EB.

**Trimming control (TC).**
- The interval 0.40-0.55 of the submitted version was fixed before the confirmations but had no derivation. The original judgment of C3 stays.
- **Primary TC:** the trim of the submitted version (random start, 85% kept), averaged over k = 1, 3, 5. Values per k and all other trims
  are sensitivity analyses.
- Each TC gets a 95% interval from the bootstrap above. The trimmed and untrimmed score of a recording are resampled together.
- Reference without any effect of trimming: the two scores of each recording are exchanged at random. (Repeating the comparison with a
  retained fraction of 1 is of no use, because both scores are then equal and TC is exactly 0.5.)
- Reading. The shortcut can only help a detector if shortening raises the score, so the question is one-sided and 0.5 is its natural
  reference: *pass* if the upper limit is at most 0.5; *length-dependent* if the lower limit is above 0.5; *undecided by TC* if the interval
  contains 0.5 in its interior. A detector that length does not affect at all has a TC of 0.5 and falls into the last group, so in
  this case the primary AP comparison below decides: if its interval is not below 0, there is no sign of length dependence;
  otherwise the method is read as length-dependent. No tolerance is used.
- **Pairing of TC and AP comparison.** X0: the TC averaged over k = 1, 3, 5 is read together with the AP comparison of X4 at k = 3, which
  covers every method of X0. X7: the same average with the AP comparison at k = 3 of the same confirmation. X1P (submitted trim,
  k = 0 and 3) and X5 (k = 0): both at the same k. In all other steps TC values are listed without a reading.
- Why no tolerance: adding an artificial length cue to the scores of the submitted settings (k = 3) until TC reached 0.55 raised AP by
  0.06 to 0.12 for Ours-B, CORAL + LR, DANN and LR-global. This is as large as the differences between methods, so 0.55 is too lenient.
  The calibration is repeated with the revised scores and reported.
- Values below 0.5 mean that a shortened recording looks less anomalous. The expected reason is that the mean of the three highest
  scores falls when fewer windows are available. This is tested, not assumed: TC is also computed after removing the same number of
  windows at random positions, and the difference between the two values is reported with its interval. A difference above 0 would
  indicate an effect of shortening beyond the smaller number of windows, which a TC below 0.5 could otherwise hide.
- **X5** uses k = 0, so its primary TC is the raw-signal trim with random start and 85% kept, the only primary trim defined for all four
  representations.
- **AP with shortened normal recordings** (X4, X5) shows the consequence for the primary metric directly. Primary variant: the raw signal
  is cut before windowing, random start, retained fraction drawn from the anomalous recordings (`r:rand:delta`). It is the closest to
  the documented cutting of both ends (Tnani et al., 2022, p. 135) and applies to every representation. The other variants are
  sensitivity analyses.
- **X0I** has no decision rule. Standard deviation and range over the ten initializations are reported, together with the standard
  deviation divided by the square root of 5, which is on the scale of a mean over five seeds. Statements about differences between
  methods rest on the bootstrap intervals, which include the initialization.

## 6. How the results will be described

| Result | Wording |
|---|---|
| Ours-B minus EB norm only (mean of the three machines): interval includes 0 or lies below it | Ours-B is called normalization-driven throughout the paper |
| The interval lies above 0 | The learned layer adds the reported amount. Whether correct labels are needed is judged from X3 only |
| X3: AUROC and AP with true labels above all 20 permutations at k = 0 and 3 | Correct source labels matter for the part tested in that scope |
| X3: otherwise | The result does not show that correct source labels are needed; the overlap is reported |
| X1, k = 1: EB minus variance only, interval includes 0 | "Shrinking the variance is sufficient"; the statement that both must be shrunk together is dropped |
| X1, k = 1: interval above 0 | Joint shrinkage is better for the rules tested |
| Primary TC passes and the difference from the reference with randomly removed windows is not above 0 (lower limit <= 0) | "We found no sign that shortening raises the score" |
| Primary TC passes but this difference is above 0 (lower limit > 0) | "Shortening does not raise the score overall, but it has an effect beyond the smaller number of windows." The method is not called independent of length, and the AP with shortened normal recordings is given next to its AP |
| Primary TC passes, but another trim is length-dependent | The trim is named in the text next to the primary result |
| Primary TC is undecided and the AP interval is not below 0 | "We found no sign of length dependence"; both intervals are given |
| Primary TC is length-dependent, or undecided with an AP interval below 0 | The method is flagged in all tables and not used to support a claim about detection |
| AP with shortened normal recordings minus AP (primary variant): interval below 0 | "The length difference contributes to the AP of this method"; the amount is reported |
| Same, interval includes 0 | "We found no sign that the length difference contributes to AP" |
| Same, interval above 0 | "Shorter normal recordings are easier to separate, so the length difference does not inflate AP" |
| Primary TC and primary AP comparison disagree | Both are reported in the same sentence. "Passes the control" is used only together with the AP result, and a method with an AP interval below 0 is not called free of the length cue |
| Another variant of the AP comparison leads to a different reading | The variant is named next to the primary result |
| X5: primary TC passes or is undecided, and the AP interval is not below 0 | The statement that this representation is unsuitable because of length is withdrawn |
| X5: (a1) is length-dependent and (a2) shows no sign of it | "The control detects an energy sum that contains the recording length; dividing by the squared length removes the effect." It is not written that spectra of whole recordings are unsuitable |
| A method pair: same sign on all three machines and overall interval without 0 | "Consistent difference on the three machines" |
| A method pair: otherwise | Per-machine values are reported without an overall claim |
| C1 or C2 fails with the revised setting | The corresponding claim is withdrawn or limited to the setting in which it holds |

## Amendments

1. **2026-12-29, after X0.** Correction of the freezing time in the header. The file was committed to the public repository at 14:32
   (Asia/Taipei), commit 0c3a269. The entry "15:30" is a clerical error; the content was not changed after the commit.
2. **2026-12-29, after X0.** The results of X0 differ from the submitted ones, mainly for DANN and Ours-C. To find the reason, steps X1,
   X1C and X0S and a part of X0I were run on a second computer, and their output was seen before the remaining steps were run on the
   author's computer. In addition, DANN with the submitted lambda and epochs was run with a new initialization for every seed. No
   setting of any step was changed because of this. All reported numbers come from the author's computer.
3. **2026-12-29, after X0.** Step X0V added (exploratory, not pre-specified): the submitted settings of DANN and Ours-C on the fixed test
   set, initialized with the shot seed instead of always seed 0. It separates the effect of the initialization from that of the
   hyper-parameter selection. It does not enter the main comparison.
4. **2026-12-29, after X0.** None of the reductions listed under "Computing time" is used.
5. **2026-12-30, after all steps (exploratory, not pre-specified).** `scripts/52_r1_additional.py` adds runs of linear models to check
   statements in the text: an EB weight computed from averaged variances and the factor 1.5, the fixed weight applied to the mean or to
   the variance only, Ours-B with C selected under a ratio of 1, CORAL + LR with a wider grid (its selected alpha was at the edge of the
   grid), Ours-A with the 48 original bands and with the bands above 75 Hz, and the label permutation of the original confirmation with
   20 further permutations under the original settings. They were chosen after the main results were known, and their output was first
   seen on a second computer. They do not replace any main result and are reported whatever their outcome.
