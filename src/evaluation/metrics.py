import numpy as np


def far_frr_curve(genuine, impostor):
    """Scores are DISTANCES (lower = more likely genuine). Accept if score <= t."""
    genuine, impostor = np.asarray(genuine), np.asarray(impostor)
    t = np.unique(np.concatenate([[0.0], genuine, impostor, [max(genuine.max(), impostor.max()) * 1.01]]))
    far = np.array([(impostor <= x).mean() for x in t])
    frr = np.array([(genuine > x).mean() for x in t])
    return t, far, frr


def roc_auc(genuine, impostor):
    t, far, frr = far_frr_curve(genuine, impostor)
    tar = 1 - frr
    order = np.argsort(far, kind="stable")
    f, a = far[order], tar[order]
    return f, a, float(np.sum(np.diff(f) * (a[1:] + a[:-1]) / 2))


def eer(genuine, impostor):
    t, far, frr = far_frr_curve(genuine, impostor)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(t[i])


def open_set_report(pred, nn_dist, y_true, unk_dist, threshold):
    """Final decision metrics at a fixed threshold."""
    pred, nn_dist, y_true, unk_dist = map(np.asarray, (pred, nn_dist, y_true, unk_dist))
    accepted = nn_dist <= threshold
    correct = pred == y_true
    return {
        "closed_set_accuracy": float(correct.mean()),
        "known_correct_accepted": float((correct & accepted).mean()),
        "known_falsely_rejected (FRR)": float((~accepted).mean()),
        "known_misidentified": float((~correct & accepted).mean()),
        "unknown_falsely_accepted (FAR)": float((unk_dist <= threshold).mean()),
        "unknown_rejected": float((unk_dist > threshold).mean()),
    }
