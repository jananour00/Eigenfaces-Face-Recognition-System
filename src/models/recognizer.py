import numpy as np
from src.models.pca import PCAScratch
from src.models.knn import KNNClassifier
from src.preprocessing.preprocess import featurize, preprocess
from src.evaluation.metrics import eer


class EigenfacesRecognizer:
    """Preprocess -> PCA (eigenfaces) -> KNN -> unknown rejection by distance threshold."""

    def __init__(self, n_components=147, k=1, metric="cosine",
                 preprocessing="Original", threshold=None):
        self.n_components, self.k = n_components, k
        self.metric, self.preprocessing, self.threshold = metric.lower(), preprocessing, threshold

    def fit(self, images, labels):
        self.train_images_, self.train_labels_ = np.asarray(images), np.asarray(labels)
        X = featurize(images, self.preprocessing)
        self.pca_ = PCAScratch().fit(X)
        self.knn_ = KNNClassifier(self.k, self.metric).fit(
            self.pca_.transform(X, self.n_components), labels)
        return self

    def _project(self, images):
        return self.pca_.transform(featurize(images, self.preprocessing), self.n_components)

    def nearest_distances(self, images):
        return self.knn_.predict(self._project(images))

    def calibrate_threshold(self, known_images, unknown_images):
        """Pick the EER threshold on validation data (known vs unknown people)."""
        _, d_k = self.nearest_distances(known_images)
        _, d_u = self.nearest_distances(unknown_images)
        _, self.threshold = eer(d_k, d_u)
        self.val_distance_range_ = (float(min(d_k.min(), d_u.min())), float(max(d_k.max(), d_u.max())))
        return self.threshold

    def identify(self, image, threshold=None):
        """image: uint8 gray 112x92. Returns a dict with everything the UI needs."""
        thr = self.threshold if threshold is None else threshold
        z = self._project([image])
        dist, idx = self.knn_.kneighbors(z)
        label, nn = self.knn_.predict(z)
        known = bool(nn[0] <= thr)
        return {
            "predicted": int(label[0]) if known else None,
            "best_guess": int(label[0]),
            "is_known": known,
            "distance": float(nn[0]),
            "threshold": float(thr),
            "similarity": float(1 - nn[0]) if self.metric == "cosine" else float(1 / (1 + nn[0])),
            "neighbors": [
                {"label": int(self.train_labels_[i]), "distance": float(d),
                 "image": self.train_images_[i]} for d, i in zip(dist[0], idx[0])],
            "preprocessed": preprocess(image, self.preprocessing),
            "projection": z[0],
        }
