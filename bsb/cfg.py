"""Switches used by the confirmation experiments.

LABEL_OPS : operations whose anomaly labels may be used for supervised training (None = all). Confirmation 1.
TRAIN_Y   : labels used ONLY for supervised training (None = true labels). Confirmation 3 (permuted labels).
"""
LABEL_OPS = None
TRAIN_Y = None


def label_ops(all_ops):
    return [g for g in all_ops if LABEL_OPS is None or g in LABEL_OPS]


def train_y(y):
    return y if TRAIN_Y is None else TRAIN_Y
