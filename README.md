# 🔥 Forest Fire Detection using CNN

A convolutional neural network (CNN) that classifies forest and outdoor images as **fire** or **no fire**, with a Streamlit web app for instant predictions.

🔥 **Live demo:** https://forest-fire-detection-cnn-chxqh8usodnboxh2ml7k5x.streamlit.app/

## Features
- CNN built with TensorFlow/Keras (3 conv blocks, data augmentation, dropout)
- Stratified 70/15/15 train / validation / test split
- Evaluation with scikit-learn: accuracy, precision, recall, F1, confusion matrix
- Streamlit app (FireGuard): upload or webcam input, prediction with confidence, adjustable threshold
- Grad-CAM heatmap showing which regions of the image the CNN used for its decision
- Model performance tab with test metrics, confusion matrix and training curves

## Results (held-out test set)
| Metric | Score |
|---|---|
| Accuracy | 95.1% |
| Precision | 95.2% |
| Recall | 94.0% |
| F1-score | 94.6% |

Dataset: 4,611 forest/outdoor images (2,111 fire, 2,500 no fire) from [Forest Fire Images by Mohnish Sai Prasad (Kaggle)](https://www.kaggle.com/datasets/mohnishsaiprasad/forest-fire-images). 389 empty/corrupted files were skipped automatically. Split: 3,227 train / 692 validation / 692 test.

![confusion matrix](models/confusion_matrix.png)

## Project structure
```
forest-fire-detection-cnn/
├── app.py            # Streamlit web app (FireGuard)
├── utils.py          # prediction + Grad-CAM helpers
├── train.py          # training + evaluation script
├── requirements.txt
├── data/             # dataset goes here (not committed)
├── models/           # saved model, metrics and plots
└── assets/           # screenshots
```

## Setup
```bash
git clone https://github.com/revathi9925/forest-fire-detection-cnn.git
cd forest-fire-detection-cnn
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Quick start (no training needed)
The trained model is included in `models/`, so you can run the app straight away:
```bash
streamlit run app.py
```
Open http://localhost:8501

## Train it yourself (optional)
1. Download a forest fire image dataset from Kaggle and sort it into `data/fire/` and `data/no_fire/` (see `data/README.md`).
2. Run:
```bash
python train.py --data-dir data --epochs 15
```
This saves `models/fire_cnn.keras`, `models/metrics.json`, `models/confusion_matrix.png` and `models/training_curves.png`.

## Limitations
- Built for forest and outdoor scenes. It may misclassify other images (faces, indoor rooms) and fire-coloured scenes such as sunsets or red lights.
- Image classification only: it does not locate the fire in the image.
- A demonstration project, not a certified safety system.

## Future work
- Transfer learning (MobileNetV2) for higher accuracy
- Training on more varied non-fire images to reduce false alarms
- Fire localisation with object detection
- Video / webcam stream support

## Tech stack
Python, TensorFlow/Keras, NumPy, scikit-learn, Matplotlib, Streamlit