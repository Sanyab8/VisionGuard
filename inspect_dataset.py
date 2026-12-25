import pickle
import numpy as np

with open("cifar-10-batches-py/data_batch_1", "rb") as file:
    batch = pickle.load(file, encoding = "bytes")

images = batch[b"data"]
labels = batch[b"labels"]

with open("cifar-10-batches-py/batches.meta", "rb") as file:
    metadata = pickle.load(file, encoding = "bytes")

print(metadata.keys())
print(metadata[b"label_names"])

labels_np = np.array(labels)
mask = np.isin(labels, [1,9])

filtered_images = images[mask]
filtered_labels = labels[mask]

print("Original images:", images.shape)
print("Filtered images:", filtered_images.shape)
print("Remaining classes:", np.unique(filtered_labels))