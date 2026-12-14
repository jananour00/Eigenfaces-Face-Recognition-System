import cv2
import numpy as np
from src import config


class FaceDetector:
    """Haar-cascade face detector. Falls back to the whole image if no face is found."""

    def __init__(self):
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def detect(self, gray):
        """Returns (face_crop_112x92, box or None, found_bool)."""
        if self.cascade.empty():                      # cascade file missing -> graceful fallback
            return cv2.resize(gray, (config.IMG_W, config.IMG_H)), None, False

        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=4, minSize=(24, 24))
        if len(faces) == 0:
            enhanced = cv2.equalizeHist(gray)
            faces = self.cascade.detectMultiScale(
                enhanced, scaleFactor=1.05, minNeighbors=4, minSize=(24, 24))
        if len(faces) == 0:
            return cv2.resize(gray, (config.IMG_W, config.IMG_H)), None, False
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])       # largest face
        # ORL faces are ~92x112 (aspect 0.82): expand box to that aspect
        h2 = int(w / config.IMG_W * config.IMG_H)
        y2 = max(0, y - (h2 - h) // 2)
        crop = gray[y2:y2 + h2, x:x + w]
        return cv2.resize(crop, (config.IMG_W, config.IMG_H)), (x, y2, w, h2), True

    @staticmethod
    def draw(gray, box):
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(rgb, (x, y), (x + w, y + h), (0, 200, 0), 2)
        return rgb
