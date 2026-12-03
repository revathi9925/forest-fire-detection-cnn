"""Helper functions: preprocessing, prediction and Grad-CAM heatmaps."""
import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image, ImageOps

IMG_SIZE = (128, 128)


def prepare_image(image):
    """Fix phone-photo rotation and make sure the image is RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


def to_batch(image):
    arr = np.asarray(image.resize(IMG_SIZE), dtype="float32")
    return arr[None, ...]  # the model rescales pixels itself


def predict_fire_probability(model, image):
    return float(model(to_batch(image), training=False).numpy()[0][0])


def _last_conv_name(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in the model")


def make_gradcam(model, image):
    """Grad-CAM: which regions of the image pushed the model towards 'fire'."""
    x = tf.convert_to_tensor(to_batch(image))
    conv_name = _last_conv_name(model)
    with tf.GradientTape() as tape:
        conv_out = None
        for layer in model.layers:  # run layer by layer so we can grab the last conv output
            x = layer(x, training=False)
            if layer.name == conv_name:
                conv_out = x
        score = x[:, 0]  # fire probability
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


def overlay_heatmap(image, cam, alpha=0.45):
    """Blend the heatmap over the original image and return a PIL image."""
    heat = Image.fromarray(np.uint8(cam * 255)).resize(image.size, Image.BICUBIC)
    heat = np.asarray(heat, dtype="float32") / 255.0
    colored = colormaps["jet"](heat)[..., :3]
    base = np.asarray(image, dtype="float32") / 255.0
    blended = (1 - alpha) * base + alpha * colored
    return Image.fromarray(np.uint8(np.clip(blended, 0, 1) * 255))
