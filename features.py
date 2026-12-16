import json

import numpy as np

# Each sample is 21 hand landmarks * (x, y, z) = 63 numbers.
# Every feature is standardized to zero mean and unit variance,
# using the mean/std of the training set (saved next to the model so the demo matches).


def fit_normalization(xs):
    X = np.column_stack(xs)
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True) + 1e-8  # eps so we never divide by 0
    return mean, std


def normalize(x, mean, std):
    return (x - mean) / std


def save_normalization(mean, std, filename):
    with open(filename, 'w') as f:
        json.dump({"mean": mean.ravel().tolist(), "std": std.ravel().tolist()}, f)


def load_normalization(filename):
    with open(filename) as f:
        data = json.load(f)
    return np.array(data["mean"]).reshape(-1, 1), np.array(data["std"]).reshape(-1, 1)
