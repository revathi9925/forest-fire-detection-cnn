"""FireGuard: fire detection with a trained CNN, Grad-CAM heatmaps and test results."""
import json
from pathlib import Path

import streamlit as st
import tensorflow as tf
from PIL import Image

from utils import make_gradcam, overlay_heatmap, predict_fire_probability, prepare_image

MODEL_PATH = Path("models/fire_cnn.keras")
METRICS_PATH = Path("models/metrics.json")
CM_PATH = Path("models/confusion_matrix.png")
CURVES_PATH = Path("models/training_curves.png")

st.set_page_config(page_title="FireGuard | Forest Fire Detection", page_icon="🔥", layout="wide")

st.markdown("""
<style>
  .stApp { background: linear-gradient(135deg, #FFE3D8 0%, #FDF1E3 35%, #DDEBF7 70%, #E6F4EA 100%); background-attachment: fixed; }
  .main .block-container { background: rgba(255,255,255,0.93); border-radius: 22px; padding: 2rem 2.5rem;
        margin-top: 1.2rem; box-shadow: 0 18px 40px rgba(0,0,0,0.08); max-width: 1150px; }
  .block-container h1, .block-container h2, .block-container h3, .block-container p,
  .block-container label, .block-container li, .block-container span { color: #1f2430; }
  section[data-testid="stSidebar"] > div { background: rgba(255,255,255,0.96); }
  section[data-testid="stSidebar"] * { color: #1f2430; }
  .hero { text-align: center; margin-bottom: 0.3rem; }
  .hero h1 { font-size: 3rem; font-weight: 800; margin: 0; }
  .hero p { font-size: 1.1rem; color: #4a5160 !important; margin-top: 0.2rem; }
  .result { padding: 1.4rem 1.6rem; border-radius: 16px; margin: 0.5rem 0 1rem 0; color: white !important; }
  .result * { color: white !important; }
  .result h2 { margin: 0 0 0.3rem 0; font-size: 1.7rem; }
  .result p { margin: 0.1rem 0; font-size: 1.05rem; }
  .danger { background: linear-gradient(135deg, #ff6b6b, #e8453c); box-shadow: 0 8px 22px rgba(232,69,60,0.30); }
  .safe { background: linear-gradient(135deg, #51cf66, #2fa84f); box-shadow: 0 8px 22px rgba(47,168,79,0.28); }
  .stTabs [data-baseweb="tab"] { font-size: 1.05rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def load_metrics():
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None


st.markdown('<div class="hero"><h1>🔥 FireGuard</h1>'
            '<p>Forest fire detection with a convolutional neural network, plus a heatmap of what it looks at</p></div>',
            unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python train.py --data-dir data` first (see README).")
    st.stop()

model = load_model()
metrics = load_metrics()

with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider("Detection threshold", 0.1, 0.9, 0.5, 0.05,
                          help="Lower = more sensitive (more false alarms). Higher = stricter (may miss small fires).")
    show_cam = st.checkbox("Show Grad-CAM heatmap", value=True,
                           help="Highlights the regions that pushed the CNN towards 'fire'.")
    st.caption("🌲 Trained on forest and outdoor scenes. It is not designed for faces, indoor rooms or close-ups.")
    st.divider()
    if metrics:
        st.subheader("Test-set performance")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        c2.metric("Recall", f"{metrics['recall']:.1%}")
        st.caption(f"Measured on {metrics['test_size']} images the model never saw in training.")
    with st.expander("How it works"):
        st.markdown("1. Your image is resized to 128×128.\n"
                    "2. A 3-block CNN outputs the probability of fire.\n"
                    "3. If it is above the threshold, FireGuard raises an alert.\n"
                    "4. Grad-CAM shows which areas drove the decision.")

tab_detect, tab_perf = st.tabs(["🔍 Detect fire", "📊 Model performance"])

with tab_detect:
    source = st.radio("Input", ["Upload image", "Use webcam"], horizontal=True, label_visibility="collapsed")
    image = None
    if source == "Upload image":
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed")
        if uploaded is not None:
            image = prepare_image(Image.open(uploaded))
    else:
        shot = st.camera_input("Point the camera at the scene", label_visibility="collapsed")
        if shot is not None:
            image = prepare_image(Image.open(shot))

    if image is None:
        st.info("👆 Upload a forest or outdoor photo to check it for fire. Best results with landscapes, trees and wildfire scenes.")
    else:
        with st.spinner("Analysing image..."):
            p_fire = predict_fire_probability(model, image)
            cam = make_gradcam(model, image) if show_cam else None
            cam_img = overlay_heatmap(image, cam) if cam is not None and cam.max() > 0 else None
        is_fire = p_fire >= threshold

        left, right = st.columns(2, gap="large")
        with left:
            st.image(image, caption="Your image", width="stretch")
        with right:
            if is_fire:
                st.markdown(f'<div class="result danger"><h2>🚨 FIRE DETECTED</h2>'
                            f'<p>Fire probability: <b>{p_fire:.1%}</b></p>'
                            f'<p>Threshold: {threshold:.0%}</p></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result safe"><h2>✅ NO FIRE DETECTED</h2>'
                            f'<p>Fire probability: <b>{p_fire:.1%}</b></p>'
                            f'<p>Threshold: {threshold:.0%}</p></div>', unsafe_allow_html=True)
            st.progress(min(max(p_fire, 0.0), 1.0), text=f"Fire probability: {p_fire:.1%}")
            if cam_img is not None:
                st.image(cam_img, caption="Grad-CAM: warm colours = regions that increased the fire score",
                         width="stretch")
            elif show_cam:
                st.caption("No fire-like regions found, so there is no heatmap to show.")
        if is_fire:
            st.warning("This is a demo model, not a safety system. In a real fire, call your local emergency number.")

with tab_perf:
    if not metrics:
        st.info("Train the model first to see its performance here.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        m2.metric("Precision", f"{metrics['precision']:.1%}")
        m3.metric("Recall", f"{metrics['recall']:.1%}")
        m4.metric("F1-score", f"{metrics['f1_score']:.1%}")
        st.caption(f"Dataset: {metrics['num_images']} images "
                   f"({metrics['train_size']} train / {metrics['val_size']} validation / {metrics['test_size']} test).")
        c1, c2 = st.columns(2)
        if CM_PATH.exists():
            c1.image(str(CM_PATH), caption="Confusion matrix (test set)", width="stretch")
        if CURVES_PATH.exists():
            c2.image(str(CURVES_PATH), caption="Training curves", width="stretch")
        st.markdown("**Limitations:** trained on a limited dataset, so it can raise false alarms on fire-coloured scenes "
                    "such as sunsets, red lights, faces or indoor rooms. It is built for forest and outdoor images and classifies "
                    "the whole image without locating the fire exactly.")

st.divider()
st.caption("FireGuard · Forest fire detection · Built with TensorFlow/Keras and Streamlit")