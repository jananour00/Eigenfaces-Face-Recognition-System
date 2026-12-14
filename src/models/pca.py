
import numpy as np


class PCAScratch:

    def fit(self, X):
        # Step 1: Convert input to NumPy array
        X = np.asarray(X, dtype=np.float64)

        n_samples, n_features = X.shape

        # Step 2: Calculate the mean of each feature
        self.mean_ = np.mean(X, axis=0)

        # Step 3: Center the data
        X_centered = X - self.mean_

        # Step 4: Calculate covariance matrix
        covariance_matrix = (
            X_centered.T @ X_centered
        ) / (n_samples - 1)

        # Step 5: Calculate eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(
            covariance_matrix
        )

        # Step 6: Sort eigenvalues in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1]

        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        # Step 7: Store principal components
        self.components_ = eigenvectors.T

        # Step 8: Store explained variance
        self.explained_variance_ = eigenvalues

        # Step 9: Calculate explained variance ratio
        self.explained_variance_ratio_ = (
            eigenvalues / np.sum(eigenvalues)
        )

        return self

    @property
    def max_components(self):
        return self.components_.shape[0]

    def transform(self, X, n_components=None):

        if n_components is None:
            k = self.max_components
        else:
            k = n_components

        X = np.asarray(X, dtype=np.float64)

        # Center the data
        X_centered = X - self.mean_

        # Project data onto principal components
        Z = X_centered @ self.components_[:k].T

        return Z

    def inverse_transform(self, Z):

        k = Z.shape[1]

        # Reconstruct original data
        X_reconstructed = (
            Z @ self.components_[:k]
        ) + self.mean_

        return X_reconstructed

    def variance_kept(self, n_components):

        return float(
            np.sum(
                self.explained_variance_ratio_[:n_components]
            )
        )
        
