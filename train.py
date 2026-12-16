# Trains the from-scratch network on the recorded landmark dataset.
# Hyper-parameters are not tuned much, feel free to play with them.
import csv
import gzip
import random

import numpy as np

import network
from features import fit_normalization, normalize, save_normalization

DATASET = 'data/asl_landmarks.csv.gz'
MODEL = 'trained_model.json'
NORMALIZATION = 'normalization.json'

random.seed(0)
np.random.seed(0)

with gzip.open(DATASET, 'rt', newline='') as f:
    reader = csv.reader(f)
    next(reader)  # header
    dataset = [(np.array(row[1:], dtype=np.float64).reshape(63, 1), ord(row[0].strip()) - ord('A'))
               for row in reader]

random.shuffle(dataset)

# 80/10/10 train/val/test split
n = len(dataset)
train_raw = dataset[:int(n * 0.8)]
val_raw = dataset[int(n * 0.8):int(n * 0.9)]
test_raw = dataset[int(n * 0.9):]

mean, std = fit_normalization([x for x, _ in train_raw])
training_data = [(normalize(x, mean, std), network.vectorize(y)) for x, y in train_raw]
validation_data = [(normalize(x, mean, std), y) for x, y in val_raw]
test_data = [(normalize(x, mean, std), y) for x, y in test_raw]
print(f"train: {len(training_data)}, val: {len(validation_data)}, test: {len(test_data)}")

net = network.network([63, 256, 128, 26])

net.sgd(
    training_data=training_data,
    epochs=200,
    mini_batch_size=32,
    eta=0.05,
    lmbda=6.0,  # L2
    evaluation_data=validation_data,
    monitor_evaluation_accuracy=True,
    learning_schedule=True,  # halve eta when validation accuracy stops improving
    learning_patience=25,
)

net.save(MODEL)
save_normalization(mean, std, NORMALIZATION)
correct = net.accuracy(test_data)
print(f"\ntest accuracy: {correct} / {len(test_data)} ({100 * correct / len(test_data):.1f}%)")
print(f"model saved to {MODEL}")
