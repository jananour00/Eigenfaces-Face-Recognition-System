from src.data.dataset_loader import ORLDataset
import numpy as np
import matplotlib.pyplot as plt

dataset = ORLDataset("data/raw")
x , y = dataset.load()

# Display 10 images
fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    ax.imshow(x[i], cmap="gray")
    ax.set_title(f"Person: {y[i]}")
    ax.axis("off")

plt.tight_layout()
plt.show()
print("Total images:", len(x))
print("Number of people:", len(np.unique(y)))
print("Image shape:", x[0].shape)
print("Data type:", x.dtype)