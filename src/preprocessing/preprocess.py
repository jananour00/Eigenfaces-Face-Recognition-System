import cv2
import numpy as np
from src import config


def preprocess(image, method="Original"):
    """image: uint8 grayscale (112x92). Returns uint8 image of the same size."""
    if image.shape != (config.IMG_H, config.IMG_W):
        image = cv2.resize(image, (config.IMG_W, config.IMG_H))
    if method == "Original":
        return image
    if method == "Gaussian Blur":
        return cv2.GaussianBlur(image, (3, 3), 0)
    if method == "Histogram Equalization":
        return cv2.equalizeHist(image)
    if method == "CLAHE":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    raise ValueError(f"Unknown preprocessing: {method}")


def to_vector(image):
    return image.astype(np.float32).ravel() / 255.0


def featurize(images, method="Original"):
    """Batch of raw uint8 images -> (n, 10304) float32 matrix in [0, 1]."""
    return np.stack([to_vector(preprocess(im, method)) for im in images])
