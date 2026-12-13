"""Backend facade used by the Streamlit app (and usable from scripts/APIs)."""
import json
import numpy as np
from src import config
from src.data.dataset_loader import ORLDataset
from src.data.split import make_open_set_split
from src.detection.face_detector import FaceDetector
from src.models.recognizer import EigenfacesRecognizer
from src.evaluation.experiment import build_features, evaluate_config
from src.evaluation.metrics import far_frr_curve, roc_auc


def load_split():
    x, y = ORLDataset(config.DATA_DIR).load()
    return make_open_set_split(x, y)


def best_config():
    p = config.RESULTS_DIR / "best_config.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"pca_components": 147, "k": 1, "metric": "cosine", "preprocessing": "Original"}


class RecognitionService:
    def __init__(self, split, n_components, k, metric, preprocessing):
        self.split = split
        self.detector = FaceDetector()
        self.model = EigenfacesRecognizer(n_components, k, metric, preprocessing)
        self.model.fit(split.x_train, split.y_train)
        self.calibrated_threshold = self.model.calibrate_threshold(split.x_val_known, split.x_val_unknown)

    def recognize(self, gray, threshold=None, detect=True):
        if detect:
            face, box, found = self.detector.detect(gray)
        else:
            face, box, found = self.model_resize(gray), None, True
        result = self.model.identify(face, threshold)
        result.update(face=face, box=box, face_found=found,
                      annotated=self.detector.draw(gray, box))
        return result

    @staticmethod
    def model_resize(gray):
        import cv2
        return cv2.resize(gray, (config.IMG_W, config.IMG_H))

    def evaluation(self):
        """Live validation/test metrics + curves for the current configuration."""
        m = self.model
        feats = build_features(self.split, m.preprocessing)
        out = {}
        for part in ("val", "test"):
            r = evaluate_config(self.split, feats, m.pca_, m.n_components, m.k, m.metric, on=part)
            far, tar, auc = roc_auc(r["d_known"], r["d_unknown"])
            t, fa, fr = far_frr_curve(r["d_known"], r["d_unknown"])
            out[part] = {**r, "roc": (far, tar), "curve": (t, fa, fr), "auc": auc}
        return out
