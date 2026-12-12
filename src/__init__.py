
from pathlib import Path
import cv2
import numpy as np


class ORLDataset:

    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)

    def load(self):

        images = []
        labels = []

        # Check whether dataset exists
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                "Dataset folder not found!"
            )

        # Read all subject folders
        subject_folders = sorted(
            self.dataset_path.glob("s*"),
            key=lambda p: int(p.name[1:])
        )

        for folder in subject_folders:

            if not folder.is_dir():
                continue

            person_id = int(folder.name[1:])

            image_files = sorted(folder.glob("*.pgm"))

            for image_path in image_files:

                image = cv2.imread(
                    str(image_path),
                    cv2.IMREAD_GRAYSCALE
                )

                if image is None:
                    continue

                images.append(image)
                labels.append(person_id)

        if not images:
            raise ValueError("No images were loaded!")

        return (
            np.array(images),
            np.array(labels)
        )
