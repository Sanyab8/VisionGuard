import pickle
import numpy as np

def load_batch(filename):
    with open(f"cifar-10-batches-py/{filename}", "rb") as file:
        batch = pickle.load(file, encoding="bytes")

    images = batch[b"data"]
    labels = np.array(batch[b"labels"])

    mask = np.isin(labels, [1, 9])

    return images[mask], labels[mask]