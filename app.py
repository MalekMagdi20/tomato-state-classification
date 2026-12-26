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
CLOSE_SIZE = 9
SEED = 42

SAMPLE_PATHS = {
    "Unripe": BASE_DIR / "dataset/content/ieee-mbl-cls/val/Unripe/u (1016).jpg",
    "Ripe": BASE_DIR / "dataset/content/ieee-mbl-cls/val/Ripe/r (1010).jpg",
    "Old": BASE_DIR / "dataset/content/ieee-mbl-cls/val/Old/o (1008).jpg",
    "Damaged": BASE_DIR / "dataset/content/ieee-mbl-cls/val/Damaged/d (115).jpg",
}


# ---- Notebooks 03 to 05: the same functions, applied to one image ----

def gray_channel(image, kernel_size=5):
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (kernel_size, kernel_size), 0)


def saturation_channel(image, kernel_size=9):
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 1], (kernel_size, kernel_size), 0)


def lab_a_channel(image, kernel_size=5):
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[:, :, 1], (kernel_size, kernel_size), 0)


segmentation_methods = {}


def border_of(array):
    return np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])


def orient_mask(mask):
    return cv2.bitwise_not(mask) if border_of(mask).mean() > 127 else mask


def otsu_gray(image):
    return orient_mask(cv2.threshold(gray_channel(image), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])


def otsu_saturation(image):
    return cv2.threshold(saturation_channel(image), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def otsu_lab_a(image):
    return orient_mask(cv2.threshold(lab_a_channel(image), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])


def flood_border(image, tolerance=14):
    height, width = image.shape[:2]
    blurred_lab = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2LAB), (5, 5), 0)
    mask = np.zeros((height + 2, width + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    positions_x = np.linspace(1, width - 2, 5).astype(int)
    positions_y = np.linspace(1, height - 2, 5).astype(int)
    seeds = [(x, 1) for x in positions_x[:4]] + [(x, height - 2) for x in positions_x[1:]]
    seeds += [(1, y) for y in positions_y[1:]] + [(width - 2, y) for y in positions_y[:4]]
    for seed in seeds:
        if mask[seed[1] + 1, seed[0] + 1] == 0:
            cv2.floodFill(blurred_lab, mask, seed, 0, (tolerance,) * 3, (tolerance,) * 3, flags)
    return ((mask[1:-1, 1:-1] == 0).astype(np.uint8)) * 255


def kmeans_lab(image, clusters=3, size=96, band=6):
    cv2.setRNGSeed(SEED)
    small_image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    small_hsv = cv2.cvtColor(small_image, cv2.COLOR_RGB2HSV)
    lab_pixels = cv2.cvtColor(small_image, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(lab_pixels, clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(size, size)
    border_band = np.zeros((size, size), bool)
    border_band[:band], border_band[-band:], border_band[:, :band], border_band[:, -band:] = True, True, True, True
    tomato = np.zeros((size, size), bool)
    for cluster in range(clusters):
        cluster_pixels = labels == cluster
        if not cluster_pixels.any():
            continue
        touches_border = (cluster_pixels & border_band).sum() / border_band.sum() > 0.15
        is_paper = small_hsv[:, :, 1][cluster_pixels].mean() < 25 and small_hsv[:, :, 2][cluster_pixels].mean() > 150
        if not touches_border and not is_paper:
            tomato |= cluster_pixels
    return cv2.resize(tomato.astype(np.uint8) * 255, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)


def valid_region(image):
    near_black = (image.max(axis=2) < 20).astype(np.uint8)
    region_count, labels = cv2.connectedComponents(near_black, connectivity=4)
    border_labels = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
    corners = np.isin(labels, list(border_labels)).astype(np.uint8)
    corners = cv2.dilate(corners, np.ones((5, 5), np.uint8))
    return corners == 0


def border_ring_distance_map(image, ring_width=20):
    valid = valid_region(image)
    if not valid.any():
        return np.zeros(image.shape[:2], dtype=np.uint8), valid
    padded = np.pad(valid.astype(np.uint8), ring_width)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_width + 1, 2 * ring_width + 1))
    eroded = cv2.erode(padded, ring_kernel)[ring_width:-ring_width, ring_width:-ring_width]
    ring = valid & (eroded == 0)
    if ring.sum() < 50:
        ring = valid
    lab_image = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2LAB), (5, 5), 0).astype(np.float32)
    background_color = np.median(lab_image[ring], axis=0)
    distance = np.linalg.norm(lab_image - background_color, axis=2)
    distance[~valid] = 0
    return np.clip(distance, 0, 255).astype(np.uint8), valid


def border_ring_distance(image, minimum_threshold=12):
    distance, valid = border_ring_distance_map(image)
    if not valid.any():
        return np.zeros(image.shape[:2], dtype=np.uint8)
    threshold = cv2.threshold(distance[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    return ((distance > max(threshold, minimum_threshold)) & valid).astype(np.uint8) * 255


def fill_holes(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=-1)
    return filled


def mask_quality(mask, colored, saturation, paper):
    empty = {"quality": 0.0, "coverage": 0.0, "solidity": 0.0, "main_share": 0.0, "border_white": 0.0, "color_gap": 0.0, "paper_share": 0.0, "ratio": 0.0, "specks": 0}
    region_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if region_count < 2:
        return empty
    areas = stats[1:, cv2.CC_STAT_AREA]
    main_mask = ((labels == 1 + int(np.argmax(areas))).astype(np.uint8)) * 255
    main_share = float(areas.max() / areas.sum())
    filled_main = fill_holes(main_mask)
    contours, _ = cv2.findContours(filled_main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = cv2.contourArea(cv2.convexHull(np.vstack(contours)))
    solidity = min(np.count_nonzero(filled_main) / hull_area, 1.0) if hull_area > 0 else 0.0
    inside = filled_main > 0
    colored_total = colored.sum()
    coverage = float((colored & inside).sum() / colored_total) if colored_total > 0.01 * colored.size else 1.0
    color_gap = float(saturation[inside].mean() - saturation[~inside].mean()) if (~inside).any() else 0.0
    border_white = float((border_of(mask) > 0).mean())
    paper_share = float(paper[mask > 0].mean())
    ratio = np.count_nonzero(mask) / mask.size
    valid = 0.02 <= ratio <= 0.9 and color_gap > 0
    quality = coverage * solidity * main_share * (1 - border_white) * (1 - paper_share) if valid else 0.0
    return {"quality": quality, "coverage": coverage, "solidity": solidity, "main_share": main_share,
            "border_white": border_white, "color_gap": color_gap, "paper_share": paper_share, "ratio": ratio, "specks": region_count - 2}


def image_color_information(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    paper = (hsv_image[:, :, 1] < 25) & (hsv_image[:, :, 2] > 150)
    return (hsv_image[:, :, 1] > 50) & (hsv_image[:, :, 2] > 40), hsv_image[:, :, 1].astype(np.float32), paper


segmentation_methods.update({
    "otsu_gray": otsu_gray,
    "otsu_saturation": otsu_saturation,
    "otsu_lab_a": otsu_lab_a,
    "flood_border": flood_border,
    "kmeans_lab": kmeans_lab,
    "border_ring_distance": border_ring_distance,
})

FAST_CANDIDATES = ["otsu_gray", "otsu_saturation", "otsu_lab_a", "flood_border", "kmeans_lab", "border_ring_distance"]


def best_of_fast(image):
    colored, saturation, paper = image_color_information(image)
    candidate_masks = {name: segmentation_methods[name](image) for name in FAST_CANDIDATES}
    scores = {name: mask_quality(mask, colored, saturation, paper)["quality"] for name, mask in candidate_masks.items()}
    best_name = max(scores, key=scores.get)
    return candidate_masks[best_name], best_name, scores


def keep_largest(mask):
    region_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if region_count < 2:
        return mask
    return ((labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)) * 255


def clean_mask(mask, close_size=9, open_size=0):
    if close_size:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size)))
    mask = keep_largest(fill_holes(mask))
    if open_size:
        mask = keep_largest(cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))))
    return mask


def mask_box(mask):
    x, y, width, height = cv2.boundingRect(mask)
    return slice(y, y + height), slice(x, x + width)


def color_features(image, mask):
    names = [
        "sat_mean", "sat_std", "val_mean", "val_std", "hue_sin", "hue_cos",
        "L_mean", "L_std", "a_mean", "a_std", "b_mean", "b_std",
        "red_share", "orange_share", "yellow_share", "green_share", "dark_share", "colorless_share",
        "L_p10", "L_p50", "L_p90",
        "a_p10", "a_p50", "a_p90",
        "b_p10", "b_p50", "b_p90",
        "sat_p10", "sat_p90",
        "val_p10", "val_p90",
        "hue_resultant",
        "deep_red_share", "brown_rot_share", "highlight_share",
    ]
    inside = mask > 0
    if not inside.any():
        return {f"color_{name}": 0.0 for name in names}
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lab_image = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    hue = hsv_image[:, :, 0][inside].astype(np.float32)
    saturation = hsv_image[:, :, 1][inside].astype(np.float32)
    value = hsv_image[:, :, 2][inside].astype(np.float32)
    lightness, green_red, blue_yellow = (lab_image[:, :, channel][inside] for channel in range(3))
    angle = hue * np.pi / 90.0
    sin_mean = float(np.sin(angle).mean())
    cos_mean = float(np.cos(angle).mean())
    hue_resultant = float(np.hypot(sin_mean, cos_mean))
    L_p10, L_p50, L_p90 = np.percentile(lightness, [10, 50, 90])
    a_p10, a_p50, a_p90 = np.percentile(green_red, [10, 50, 90])
    b_p10, b_p50, b_p90 = np.percentile(blue_yellow, [10, 50, 90])
    sat_p10, sat_p90 = np.percentile(saturation, [10, 90])
    val_p10, val_p90 = np.percentile(value, [10, 90])
    is_red = (hue < 8) | (hue > 171)
    deep_red_share = float((is_red & (lightness < 120) & (saturation > 120)).mean())
    brown_rot_share = float(((lightness < 95) & (green_red < 145) & (saturation < 160)).mean())
    highlight_share = float(((lightness > 210) & (saturation < 90)).mean())
    values = [
        saturation.mean(), saturation.std(), value.mean(), value.std(),
        sin_mean, cos_mean,
        lightness.mean(), lightness.std(), green_red.mean(), green_red.std(), blue_yellow.mean(), blue_yellow.std(),
        is_red.mean(), ((hue >= 8) & (hue <= 20)).mean(),
        ((hue >= 21) & (hue <= 37)).mean(), ((hue >= 38) & (hue <= 90)).mean(),
        (value < 60).mean(), (saturation < 40).mean(),
        L_p10, L_p50, L_p90,
        a_p10, a_p50, a_p90,
        b_p10, b_p50, b_p90,
        sat_p10, sat_p90,
        val_p10, val_p90,
        hue_resultant,
        deep_red_share, brown_rot_share, highlight_share,
    ]
    return {f"color_{name}": float(value) for name, value in zip(names, values)}


GLCM_LEVELS = 8
GLCM_OFFSETS = {"0": (0, 1), "45": (-1, 1), "90": (-1, 0), "135": (-1, -1)}


def quantize_tomato(gray_image, mask, levels=GLCM_LEVELS):
    low, high = np.percentile(gray_image[mask > 0], [1, 99])
    scaled = np.clip((gray_image.astype(np.float32) - low) / max(high - low, 1), 0, 0.999)
    return (scaled * levels).astype(np.uint8)


def glcm_matrix(level_image, mask, row_step, column_step, levels=GLCM_LEVELS):
    height, width = level_image.shape
    first_rows = slice(max(-row_step, 0), height - max(row_step, 0))
    second_rows = slice(max(row_step, 0), height - max(-row_step, 0))
    first_columns = slice(max(-column_step, 0), width - max(column_step, 0))
    second_columns = slice(max(column_step, 0), width - max(-column_step, 0))
    valid = (mask[first_rows, first_columns] > 0) & (mask[second_rows, second_columns] > 0)
    first = level_image[first_rows, first_columns][valid].astype(np.int64)
    second = level_image[second_rows, second_columns][valid].astype(np.int64)
    pair_counts = np.bincount(first * levels + second, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    symmetric_counts = pair_counts + pair_counts.T
    return symmetric_counts / max(symmetric_counts.sum(), 1)


def glcm_properties(matrix):
    row_levels, column_levels = np.indices(matrix.shape)
    nonzero = matrix[matrix > 0]
    return {
        "contrast": np.sum((row_levels - column_levels) ** 2 * matrix),
        "homogeneity": np.sum(matrix / (1 + (row_levels - column_levels) ** 2)),
        "energy": np.sum(matrix ** 2),
        "entropy": -np.sum(nonzero * np.log(nonzero)),
    }


def inner_tomato(image, mask):
    box = mask_box(mask)
    crop_rgb = image[box]
    crop_mask = mask[box]
    gray_image = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    height, width = crop_mask.shape
    kernel_size = max(3, min(11, int(min(height, width) * 0.06) | 1))
    inner_mask = cv2.erode(crop_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)))
    if np.count_nonzero(inner_mask) < 200:
        inner_mask = crop_mask
    return crop_rgb, gray_image, inner_mask


def local_std_map(channel, ksize=9):
    values = channel.astype(np.float32)
    mean = cv2.blur(values, (ksize, ksize))
    sq_mean = cv2.blur(values * values, (ksize, ksize))
    return np.sqrt(np.maximum(sq_mean - mean * mean, 0.0))


def texture_features(image, mask):
    names = [
        "contrast", "homogeneity", "energy", "entropy", "dark_share", "edge_density",
        "glcm_contrast_d3", "glcm_homogeneity_d3",
        "laplacian_std", "local_gray_std_mean", "local_gray_std_p90",
        "local_a_std_mean", "local_a_std_p90",
        "dark_blob_ratio", "grad_p90",
    ]
    if np.count_nonzero(mask) < 100:
        return {f"texture_{name}": 0.0 for name in names}
    crop_rgb, gray_image, inner_mask = inner_tomato(image, mask)
    level_image = quantize_tomato(gray_image, inner_mask)
    properties_d1 = [glcm_properties(glcm_matrix(level_image, inner_mask, row, column)) for row, column in GLCM_OFFSETS.values()]
    features = {f"texture_{name}": float(np.mean([values[name] for values in properties_d1])) for name in ["contrast", "homogeneity", "energy", "entropy"]}
    properties_d3 = [glcm_properties(glcm_matrix(level_image, inner_mask, row * 3, column * 3)) for row, column in [(0, 1), (-1, 0)]]
    features["texture_glcm_contrast_d3"] = float(np.mean([values["contrast"] for values in properties_d3]))
    features["texture_glcm_homogeneity_d3"] = float(np.mean([values["homogeneity"] for values in properties_d3]))
    inside = inner_mask > 0
    dark_mask = inside & (gray_image < 0.6 * np.median(gray_image[inside]))
    features["texture_dark_share"] = float(dark_mask.sum() / max(inside.sum(), 1))
    region_count, _, stats, _ = cv2.connectedComponentsWithStats(dark_mask.astype(np.uint8), connectivity=8)
    largest_dark = float(stats[1:, cv2.CC_STAT_AREA].max()) if region_count > 1 else 0.0
    features["texture_dark_blob_ratio"] = largest_dark / max(float(inside.sum()), 1.0)
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    features["texture_edge_density"] = float((edges[inside] > 0).mean())
    features["texture_laplacian_std"] = float(cv2.Laplacian(blurred, cv2.CV_32F)[inside].std())
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    features["texture_grad_p90"] = float(np.percentile(np.hypot(gx, gy)[inside], 90))
    loc_gray = local_std_map(gray_image, ksize=9)[inside]
    features["texture_local_gray_std_mean"] = float(loc_gray.mean())
    features["texture_local_gray_std_p90"] = float(np.percentile(loc_gray, 90))
    lab_a = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB)[:, :, 1]
    loc_a = local_std_map(lab_a, ksize=9)[inside]
    features["texture_local_a_std_mean"] = float(loc_a.mean())
    features["texture_local_a_std_p90"] = float(np.percentile(loc_a, 90))
    return features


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
    encoded = base64.b64encode(buffer).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_DIR / "best_model.joblib")
    with open(MODEL_DIR / "model_settings.json") as settings_file:
        settings = json.load(settings_file)
    return model, settings


def classify(image, model, settings):
    raw_mask, chosen_method, scores = best_of_fast(image)
    clean = clean_mask(raw_mask, CLOSE_SIZE, 0)
    ratio = np.count_nonzero(clean) / clean.size
    features = {**color_features(image, clean), **texture_features(image, clean)}
    row = pd.DataFrame([features])[settings["columns"]]
    probabilities = model.predict_proba(row)[0]
    probability_table = pd.Series(probabilities, index=model.classes_).reindex(CLASS_ORDER)
    return raw_mask, clean, chosen_method, scores, ratio, probability_table, row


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

with st.spinner("Running segmentation, morphology, feature extraction, and classification..."):
    raw_mask, clean, chosen_method, scores, ratio, probabilities, feature_row = classify(image, model, settings)

render_result(
    thumb_uri=image_to_data_uri(image),
    source_label=source_label,
    predicted=probabilities.idxmax(),
    confidence=float(probabilities.max()),
    ratio=ratio,
    chosen_method=chosen_method,
)
