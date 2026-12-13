import numpy as np


def pairwise_distances(A, B, metric="euclidean"):
    if metric == "euclidean":
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0))
    if metric == "cosine":
        An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
        return 1.0 - An @ Bn.T                        # cosine distance in [0, 2]
    raise ValueError(f"Unknown metric: {metric}")


class KNNClassifier:
    def __init__(self, k=1, metric="euclidean"):
        self.k, self.metric = k, metric.lower()

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X), np.asarray(y)
        return self

    def kneighbors(self, Q):
        D = pairwise_distances(np.asarray(Q), self.X_, self.metric)
        idx = np.argsort(D, axis=1)[:, : self.k]
        return np.take_along_axis(D, idx, axis=1), idx

    def predict(self, Q):
        """Returns (labels, nearest_distance). Majority vote; ties -> smaller summed distance."""
        dist, idx = self.kneighbors(Q)
        labels = []
        for d_row, i_row in zip(dist, idx):
            votes = {}
            for d, i in zip(d_row, i_row):
                c, s = votes.get(self.y_[i], (0, 0.0))
                votes[self.y_[i]] = (c + 1, s + d)
            labels.append(min(votes, key=lambda l: (-votes[l][0], votes[l][1])))
        return np.array(labels), dist[:, 0]
