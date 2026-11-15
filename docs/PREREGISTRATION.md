# Confirmation protocol (written 2026-11-07 11:15 Asia/Taipei, BEFORE running any confirmation experiment)

Purpose: check whether the gains of the proposed methods are an artefact of having been designed on the
leave-one-machine-out (LOMO) benchmark itself.

## Frozen methods (no changes to code or hyper-parameters after this point)
- Ours-B: LR + EB-shrunk domain normalisation, C chosen by nested leave-one-source-machine-out from grid {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}
- Ours-C: late fusion of Ours-B and DANN (equal weights)
- Ours-A: LR + plain domain normalisation (same nested C grid)
- Baselines: DANN (lambda 0.3, 6 epochs), CORAL + LR (C = 1e-3), window kNN bank
- Window scoring: central 70 % of windows, file score = mean of top-3 window scores; per-op robust normalisation with source-normal reference

## Confirmation 1 — unseen machine AND unseen operations
LOMO x 5 fixed operation groups (3 ops each, grouping fixed by seed 2026 before looking at results).
For each target machine and each held-out op group, ALL training (classifier, nested C, DANN, EB variance ratio)
uses only source machines and only the other 12 operations. Target shots (k normal files per op) come from the held-out ops.

## Confirmation 2 — alternative representation
Same LOMO protocol, new window representation never used during design:
512-sample windows (0.256 s), 40 linearly spaced bands 0–1000 Hz per axis (log energy).

## Confirmation 3 — label permutation sanity check
Source anomaly labels shuffled across source files (same count). Supervised methods should drop to chance (AUROC ~0.5).

## Success criteria (decided now)
1. Ours-C has higher mean AP than DANN at each of k = 1, 3, 5 in Confirmation 1 AND in Confirmation 2.
2. Ours-B has higher mean AP than Ours-A at each of k = 1, 3 in both confirmations.
3. Trim-control AUROC stays within [0.40, 0.55] for all methods.
4. Permutation check: supervised methods' AUROC within 0.40–0.60.
If criterion 1 or 2 fails, the corresponding claim is NOT supported and will be reported as such.

## Amendment (11:25, still before any confirmation run)
While implementing Confirmation 1 it became clear that per-operation normalisation and the score reference
need NORMAL statistics of the test operation; without them no method (including baselines) can be scored at k=0.
Clarified rule: for a held-out op group, its ANOMALY LABELS are never used for training (classifier, nested C,
DANN label loss, CORAL classifier). Normal-only statistics of the held-out ops on source machines remain available,
as they would be in deployment. This tests whether the learned anomaly knowledge transfers to operations whose
anomalies were never seen.

## Amendment 2 (11:30, before Confirmation 2 is run)
To keep compute comparable, Confirmation 2 takes one 512-sample window every 2048 samples (same window count as the
design representation), 40 linear bands 0–1000 Hz per axis, log energy. Nothing else changes.
