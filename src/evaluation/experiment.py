"""Shared experiment helpers used by tuning and evaluation scripts."""
import numpy as np
from src.models.pca import PCAScratch
from src.models.knn import KNNClassifier
from src.preprocessing.preprocess import featurize
from src.evaluation.metrics import eer, roc_auc


def build_features(split, method):
    return {
        "train": featurize(split.x_train, method),
        "val_known": featurize(split.x_val_known, method),
        "val_unknown": featurize(split.x_val_unknown, method),
        "test_known": featurize(split.x_test_known, method),
        "test_unknown": featurize(split.x_test_unknown, method),
    }


def evaluate_config(split, feats, pca, n, k, metric, on="val"):
    knn = KNNClassifier(k, metric).fit(pca.transform(feats["train"], n), split.y_train)
    yk = split.y_val_known if on == "val" else split.y_test_known
    pred, d_known = knn.predict(pca.transform(feats[f"{on}_known"], n))
    _, d_unk = knn.predict(pca.transform(feats[f"{on}_unknown"], n))
    e, thr = eer(d_known, d_unk)
    return {
        "accuracy": float((pred == yk).mean()),
        "eer": e, "eer_threshold": thr,
        "auc": roc_auc(d_known, d_unk)[2],
        "pred": pred, "d_known": d_known, "d_unknown": d_unk,
    }
