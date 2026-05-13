# Deepfake Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![License](https://img.shields.io/badge/license-MIT-green)

A real-time face detection and deepfake classification pipeline. OpenCV locates faces in each frame, then a compact PyTorch CNN classifies each face crop as real or fake.

## Pipeline

```
webcam frame → OpenCV Haar cascade → face bounding boxes
            → crop & resize to 96x96 RGB
            → 5-block CNN (32→64→128 channels, ~102k params)
            → softmax(real, fake)
            → labeled overlay on frame
```

## Quick start

### 1. Install dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Try it with synthetic data
```bash
python scripts/make_synthetic_data.py --output data/raw --per-class 80
python scripts/train.py --data data/raw --output models/deepfake.pt --epochs 8
```

Expected output:
```
Train: 128 | Val: 32
Params: 102,082
Epoch 08/8  loss=0.0048  val_acc=1.000
Best val accuracy: 1.000
```

### 3. Train on a real dataset
Download a face dataset with `real/` and `fake/` subdirectories (e.g. [FaceForensics++](https://github.com/ondyari/FaceForensics) frames, or [Kaggle's Deepfake Detection Challenge](https://www.kaggle.com/c/deepfake-detection-challenge) preview). Arrange as:
```
data/raw/
    real/  *.jpg
    fake/  *.jpg
```
Then:
```bash
python scripts/train.py --data data/raw --output models/deepfake.pt --epochs 20
```

### 4. Real-time webcam demo
```bash
python scripts/predict_webcam.py --model models/deepfake.pt
```
Show your face to the camera; the predicted class and confidence appear on each detected face. Press `q` to quit.

## Project structure
```
src/
    face_detector.py   OpenCV Haar cascade face detection + cropping
    model.py           PyTorch DeepfakeCNN + checkpoint helpers
    dataset.py         Loads image folders, runs face detection, returns tensors
scripts/
    train.py                Train and save checkpoints
    predict_webcam.py       Live webcam inference
    make_synthetic_data.py  Generates fake training data for smoke testing
```

## Model architecture

| Block | Output shape (B, C, H, W) | Notes |
|---|---|---|
| Input | (B, 3, 96, 96) | RGB face crop |
| Conv1 + BN + ReLU + MaxPool | (B, 32, 48, 48) | |
| Conv2 + BN + ReLU + MaxPool | (B, 64, 24, 24) | |
| Conv3 + BN + ReLU + AdaptivePool | (B, 128, 1, 1) | |
| FC1 + ReLU | (B, 64) | dropout 0.3 |
| FC2 | (B, 2) | softmax → real / fake |

~102k parameters. Trains in a few minutes on a laptop CPU.

## Notes on real-world performance

This repo trains a competent classifier on a curated dataset, but production deepfake detection is an active research problem:

- **Domain shift** — a model trained on FaceForensics generally underperforms on unseen deepfake generators
- **Compression artifacts** — JPEG and video codecs can blur the high-frequency artifacts the model relies on
- **Adversarial examples** — attackers can fine-tune generators to evade specific detectors

This project is structured so you can swap in a stronger backbone (ResNet, EfficientNet) by editing `src/model.py`.

## Author

**Aylin Kirbas** — ECE & GIS @ The Ohio State University. [aylinnkirbas_@outlook.com](mailto:aylinnkirbas_@outlook.com) · [LinkedIn](https://www.linkedin.com/in/aylin-kirbas-200139267)

## License

MIT — see [LICENSE](LICENSE).
