"""Switches used by the confirmation experiments.

LABEL_OPS : operations whose anomaly labels may be used for supervised training (None = all). Confirmation 1.
TRAIN_Y   : labels used ONLY for supervised training (None = true labels). Confirmation 3 (permuted labels).
FULL_Y    : revision R1 only. Permuted labels used for EVERYTHING on the source machines (choice of normal recordings,
            normalisation statistics, variance ratio, reference scores, training, model selection). The target machine
            keeps its true labels (needed for the shots and for scoring). None = off.
TAG       : revision R1 only. Text that identifies the label state in the cache of nested selections.
"""
LABEL_OPS = None
TRAIN_Y = None
FULL_Y = None
TAG = ''


def label_ops(all_ops):
    return [g for g in all_ops if LABEL_OPS is None or g in LABEL_OPS]


def train_y(y):
    return y if TRAIN_Y is None else TRAIN_Y
