import numpy as np


class PCAScratch:
    """PCA (eigenfaces) from scratch using SVD of the centred data matrix."""

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.components_ = Vt                         # rows = eigenfaces
        self.explained_variance_ = S ** 2 / (len(X) - 1)
        self.explained_variance_ratio_ = self.explained_variance_ / self.explained_variance_.sum()
        return self

    @property
    def max_components(self):
        return self.components_.shape[0]

    def transform(self, X, n_components=None):
        k = n_components or self.max_components
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ self.components_[:k].T

    def inverse_transform(self, Z):
        k = Z.shape[1]
        return Z @ self.components_[:k] + self.mean_

    def variance_kept(self, n_components):
        return float(self.explained_variance_ratio_[:n_components].sum())
