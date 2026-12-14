import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from src import config
from src.data.split import make_open_set_split
from src.detection.face_detector import FaceDetector
from src.evaluation.metrics import eer, roc_auc
from src.models.knn import KNNClassifier
from src.models.pca import PCAScratch
from src.models.recognizer import EigenfacesRecognizer
from src.preprocessing.preprocess import preprocess

rng = np.random.RandomState(0)


def test_pca_matches_full_reconstruction_and_sklearn_variance():
    from sklearn.decomposition import PCA
    X = rng.rand(30, 50)
    p = PCAScratch().fit(X)
    Z = p.transform(X, 29)
    assert np.allclose(p.inverse_transform(Z), X, atol=1e-8)
    assert np.allclose(p.explained_variance_[:5], PCA(5).fit(X).explained_variance_, atol=1e-8)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("k", [1, 3, 5])
def test_knn_matches_sklearn(metric, k):
    centers = rng.randn(6, 8) * 5
    y = np.repeat(np.arange(6), 10)
    X = centers[y] + rng.randn(60, 8) * 0.5          # well separated -> unambiguous votes
    Q = centers[rng.randint(0, 6, 15)] + rng.randn(15, 8) * 0.5
    ours, _ = KNNClassifier(k, metric).fit(X, y).predict(Q)
    ref = KNeighborsClassifier(k, metric=metric, algorithm="brute").fit(X, y).predict(Q)
    assert (ours == ref).all()


def test_metrics_perfect_and_random():
    assert eer(np.array([.1, .2]), np.array([.8, .9]))[0] == 0
    assert roc_auc(np.array([.1, .2]), np.array([.8, .9]))[2] == pytest.approx(1.0)
    g, i = rng.rand(500), rng.rand(500)
    assert 0.4 < roc_auc(g, i)[2] < 0.6


def test_preprocess_shapes_and_dtype():
    img = (rng.rand(config.IMG_H, config.IMG_W) * 255).astype(np.uint8)
    for m in config.PREPROCESSING_GRID:
        out = preprocess(img, m)
        assert out.shape == img.shape and out.dtype == np.uint8


def test_face_detector_retries_with_histogram_equalization():
    class RetryCascade:
        def __init__(self):
            self.calls = 0

        def empty(self):
            return False

        def detectMultiScale(self, image, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return ()
            return np.array([[30, 20, 40, 40]])

    detector = FaceDetector.__new__(FaceDetector)
    detector.cascade = RetryCascade()
    image = np.zeros((100, 100), dtype=np.uint8)

    face, box, found = detector.detect(image)

    assert found
    assert box == (30, 16, 40, 48)
    assert face.shape == (config.IMG_H, config.IMG_W)
    assert detector.cascade.calls == 2


def test_split_is_disjoint_and_open_set():
    y = np.repeat(np.arange(1, 41), 10); x = np.zeros((400, config.IMG_H, config.IMG_W), np.uint8)
    s = make_open_set_split(x, y)
    known, unknown = set(s.known_ids), set(s.unknown_ids)
    assert not known & unknown and len(unknown) == 8
    assert set(s.y_train) <= known and set(s.y_val_known) <= known and set(s.y_test_known) <= known
    assert len(s.x_train) == 32 * 6 and len(s.x_val_known) == 64 and len(s.x_test_known) == 64


def test_recognizer_identifies_training_face_and_rejects_noise():
    from src.data.dataset_loader import ORLDataset
    x, y = ORLDataset(config.DATA_DIR).load()
    s = make_open_set_split(x, y)
    m = EigenfacesRecognizer(91, 1, "cosine", "Original").fit(s.x_train, s.y_train)
    m.calibrate_threshold(s.x_val_known, s.x_val_unknown)
    assert m.identify(s.x_train[0])["predicted"] == s.y_train[0]
    noise = (rng.rand(config.IMG_H, config.IMG_W) * 255).astype(np.uint8)
    assert not m.identify(noise)["is_known"]
