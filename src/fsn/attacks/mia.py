"""Membership inference by loss threshold (Yeom et al. 2018): how well can someone holding the final model tell whether
a patient was in training? Advantage = best TPR - FPR over thresholds; 0 means no leakage this attack can find."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def advantage(member_loss: np.ndarray, nonmember_loss: np.ndarray) -> float:
    y = np.r_[np.ones(len(member_loss)), np.zeros(len(nonmember_loss))]
    score = -np.r_[member_loss, nonmember_loss]
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))
