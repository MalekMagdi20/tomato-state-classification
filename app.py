import base64
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from ui import render_empty_state, render_hero, render_input, render_result, setup_page

setup_page()

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
CLASS_ORDER = ["Unripe", "Ripe", "Old", "Damaged"]
IMAGE_SIZE = 256
SMOOTH_KERNEL = 5
CLOSE_SIZE = 9
RGB_BINS = (4, 4, 4)
GLCM_LEVELS = 8
GLCM_OFFSETS = ((0, 1), (-1, 1), (-1, 0), (-1, -1))

SAMPLE_PATHS = {
    "Unripe": BASE_DIR / "dataset/content/ieee-mbl-cls/val/Unripe/u (1107).jpg",
    "Ripe": BASE_DIR / "dataset/content/ieee-mbl-cls/val/Ripe/r (1240).jpg",
    "Old": BASE_DIR / "dataset/content/ieee-mbl-cls/val/Old/o (1842).jpg",
    "Damaged": BASE_DIR / "dataset/content/ieee-mbl-cls/val/Damaged/d (182).png",
}


# ---- Notebook 02 & 03: Smoothing + Otsu Segmentation ----

def orient_mask(mask):
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    return cv2.bitwise_not(mask) if border.mean() > 127 else mask


def otsu_segment(image):
    smoothed = cv2.GaussianBlur(image, (SMOOTH_KERNEL, SMOOTH_KERNEL), 0)
    gray = cv2.cvtColor(smoothed, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return orient_mask(mask)


# ---- Notebook 04: Morphological Cleanup ----

def fill_holes(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=-1)
    return filled


def keep_largest(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return mask
    largest_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == largest_id).astype(np.uint8)) * 255


def clean_mask(mask, close_size=CLOSE_SIZE):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return keep_largest(fill_holes(closed))


# ---- Notebook 05: Color & Texture Features ----

def color_features(image, mask):
    n_bins = int(np.prod(RGB_BINS))
    if np.count_nonzero(mask) == 0:
        return {f"color_rgb_hist_{i:02d}": 0.0 for i in range(n_bins)}
    hist = cv2.calcHist([image], [0, 1, 2], mask, list(RGB_BINS), [0, 256, 0, 256, 0, 256]).ravel()
    total = float(hist.sum())
    if total > 0:
        hist = hist / total
    return {f"color_rgb_hist_{i:02d}": float(val) for i, val in enumerate(hist)}


def quantize_image(gray_image, levels=GLCM_LEVELS):
    return (gray_image.astype(np.uint16) * levels // 256).astype(np.uint8)


def glcm_matrix(level_image, mask, row_step, col_step, levels=GLCM_LEVELS):
    height, width = level_image.shape
    r1 = slice(max(-row_step, 0), height - max(row_step, 0))
    r2 = slice(max(row_step, 0), height - max(-row_step, 0))
    c1 = slice(max(-col_step, 0), width - max(col_step, 0))
    c2 = slice(max(col_step, 0), width - max(-col_step, 0))
    valid = (mask[r1, c1] > 0) & (mask[r2, c2] > 0)
    if not valid.any():
        return np.eye(levels, dtype=np.float64) / levels
    first = level_image[r1, c1][valid].astype(np.int64)
    second = level_image[r2, c2][valid].astype(np.int64)
    counts = np.bincount(first * levels + second, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    symmetric = counts + counts.T
    total = symmetric.sum()
    return symmetric / total if total > 0 else np.eye(levels, dtype=np.float64) / levels


def glcm_properties(matrix):
    rows, cols = np.indices(matrix.shape)
    nonzero = matrix[matrix > 0]
    return {
        "contrast": np.sum((rows - cols) ** 2 * matrix),
        "homogeneity": np.sum(matrix / (1 + (rows - cols) ** 2)),
        "entropy": -np.sum(nonzero * np.log(nonzero)),
    }


def texture_features(image, mask):
    names = ["contrast", "homogeneity", "entropy"]
    if np.count_nonzero(mask) < 100:
        return {f"texture_{name}": 0.0 for name in names}

    x, y, width, height = cv2.boundingRect(mask)
    crop_mask = mask[y:y + height, x:x + width]
    gray = cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_RGB2GRAY)
    levels = quantize_image(gray, GLCM_LEVELS)

    props_d1 = [glcm_properties(glcm_matrix(levels, crop_mask, r, c)) for r, c in GLCM_OFFSETS]
    return {f"texture_{k}": float(np.mean([p[k] for p in props_d1])) for k in names}


# ---- Image I/O & Model Inference ----

def decode_image(file_bytes):
    image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4] / 255.0
        image = (image[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def image_to_data_uri(image):
    _, buffer = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('ascii')}"


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_DIR / "best_model.joblib")
    with open(MODEL_DIR / "model_settings.json") as f:
        settings = json.load(f)
    return model, settings


def classify(image, model, settings):
    raw_mask = otsu_segment(image)
    clean = clean_mask(raw_mask)
    ratio = np.count_nonzero(clean) / clean.size
    features = {**color_features(image, clean), **texture_features(image, clean)}
    row = pd.DataFrame([features])[settings["columns"]]
    probabilities = pd.Series(model.predict_proba(row)[0], index=model.classes_).reindex(CLASS_ORDER)
    return ratio, probabilities


# ---- App Flow ----

try:
    model, settings = load_model()
except Exception as error:
    st.error(f"Could not load the model from the models folder: {error}")
    st.stop()

render_hero(settings)
file_bytes, source_label = render_input(SAMPLE_PATHS)

if file_bytes is None:
    render_empty_state()
    st.stop()

image = decode_image(file_bytes)
if image is None:
    st.error("This file could not be read as an image.")
    st.stop()

with st.spinner("Segmenting and classifying..."):
    ratio, probabilities = classify(image, model, settings)

render_result(
    thumb_uri=image_to_data_uri(image),
    source_label=source_label,
    predicted=probabilities.idxmax(),
    confidence=float(probabilities.max()),
    ratio=ratio,
    chosen_method="otsu",
)
