**Representations with one vector per recording (k = 0)**

| Method | AUROC | TC | 95% interval | AP | ΔAP, matched length | 95% interval  |
|---|---|---|---|---|---|---|
| Window statistics per recording | 0.875 | 0.511 | [0.503, 0.519] | 0.523 | −0.033 | [−0.066, −0.006] |
| Position-aligned windows | 0.921 | 0.512 | [0.500, 0.523] | 0.565 | −0.105 | [−0.158, −0.043] |
| Spectrum of the whole segment, total energy | 0.949 | 0.881 | [0.871, 0.890] | 0.717 | −0.633 | [−0.717, −0.544] |
| Spectrum of the whole segment, energy / length² | 0.863 | 0.500 | [0.499, 0.501] | 0.413 | +0.007 | [−0.013, 0.031] |

Note. TC from raw-signal trims (random start, 85% kept). ΔAP: normal test recordings shortened to the lengths of anomalous ones, minus unchanged.
