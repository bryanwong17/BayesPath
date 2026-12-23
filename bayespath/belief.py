import numpy as np


def normalize(log_belief):
    p = np.exp(log_belief - log_belief.max())
    return p / p.sum()


def verdict(p_yes):
    p = np.clip(np.asarray(p_yes, dtype=np.float64), 1e-6, 1.0)
    return p / p.sum(-1, keepdims=True)


def likelihood_ratio(q, bias=None):
    return q * q.shape[-1] if bias is None else q / np.asarray(bias)


def bounded_evidence(ratios, budget):
    return np.log(np.maximum(1.0 + (np.asarray(ratios) - 1.0).sum(0) / budget, 1e-12))


def confusion_aware_evidence(votes, confusion, budget):
    return np.log(np.asarray(confusion)[:, votes]).sum(1) / budget


def estimate_confusion(prior, votes, iterations):
    K = prior.shape[1]
    W = prior.copy()
    for _ in range(iterations):
        # M-step: confusion matrix B given the answer posterior W of each slide
        B = W.T @ votes + 1.0 / K
        B /= B.sum(1, keepdims=True)
        # E-step: answer posterior W given the confusion matrix B
        log_w = np.log(np.maximum(prior, 1e-12)) + votes @ np.log(B).T
        W = np.exp(log_w - log_w.max(1, keepdims=True))
        W /= W.sum(1, keepdims=True)
    return B
