# ASL from scratch

Real-time American Sign Language (ASL) alphabet recognition from a webcam, using a neural network I wrote from scratch in NumPy. No PyTorch, TensorFlow or scikit-learn: forward pass, backpropagation and training loop are all hand-written.

**93.4% accuracy on a held-out test set** of 2,071 hand poses covering all 26 letters.

<!-- TODO: add a GIF of demo.py running here, e.g. ![demo](docs/demo.gif) -->

## How it works

```
webcam frame ─► MediaPipe hand tracking ─► 21 landmarks × (x, y, z) ─► standardize ─► MLP (NumPy) ─► letter
```

1. **Hand tracking.** Google's MediaPipe Hand Landmarker finds 21 keypoints on the hand (wrist, knuckles, fingertips). I only use it as a feature extractor, so the network sees 63 numbers instead of raw pixels.
2. **Normalization.** Every one of the 63 features is standardized to zero mean and unit variance, using statistics from the training set. They are saved next to the model so the live demo normalizes identically.
3. **Network** ([`network.py`](network.py)): fully connected 63 → 256 → 128 → 26.
   - ReLU hidden layers with He initialization, softmax output
   - cross-entropy loss, so the output error is simply `a - y`
   - backpropagation vectorized over the whole mini-batch
   - mini-batch SGD with L2 regularization (weight decay)
   - learning-rate schedule: halve the learning rate when validation accuracy hasn't improved for 25 epochs, stop after 7 drops
4. **Live demo.** Predictions are smoothed with a majority vote over the last 10 frames so the letter doesn't flicker.

## Dataset

I recorded the dataset myself with [`collect_data.py`](collect_data.py): about 800 frames per letter while moving, tilting and rotating my hand and changing the distance to the camera. Frames where tracking glitched were removed. That leaves 20,700 labelled samples in [`data/asl_landmarks.csv.gz`](data/asl_landmarks.csv.gz) (one row = letter + 63 coordinates).

Split: 80% train / 10% validation / 10% test (fixed seed).

## Results

| Split | Accuracy |
|---|---|
| Validation | 92.8% |
| Test | **93.4%** (1,934 / 2,071) |

Trained for 200 epochs. That takes roughly 15–30 minutes on a laptop CPU, since everything runs in plain NumPy.

One thing I learned: I also tried making the features translation- and scale-invariant (wrist at the origin, scaled by palm size), expecting it to help. With the same network and hyper-parameters it only reached **47%**. My guess is that it removes information the network was using, such as hand orientation in the frame, and that it needs different hyper-parameters.

## Running it

```bash
pip install -r requirements.txt

# hand-tracking model from Google (7.8 MB)
curl -LO https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

python train.py     # trains and writes trained_model.json + normalization.json
python demo.py      # opens the webcam, press q to quit
```

To record more data: `python collect_data.py`, then type a letter and sign it in front of the camera.

## Limitations and ideas

- **J and Z** are signed with motion in ASL, but this model sees one frame at a time, so it only learns a static snapshot of them.
- **One signer.** All data is my own hand, so accuracy on other people's hands and cameras will be lower than the test number.
- The features depend on where the hand is in the frame. Getting the invariant features above to work, or augmenting the data with shifts and rotations, would likely make the live demo more robust.
- Next steps: a sequence model over several frames for J/Z, and data from more people.

## Background

This started as my part of a group project with friends (repo `fit`). I collected the data and built this from-scratch network. Later the group moved to a PyTorch Transformer that also handles motion. This repo contains only my part, cleaned up.

## License

MIT
