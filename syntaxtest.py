import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

with open(f"cifar-10-batches-py/{"data_batch_1"}", "rb") as file:
    batch = pickle.load(file, encoding="bytes")

images = batch[b"data"]
labels = np.array(batch[b"labels"])

mask = np.isin(labels, [1,9])

print(images[mask])
print(labels[mask])