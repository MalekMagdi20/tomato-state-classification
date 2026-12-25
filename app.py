import base64
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Tomato State Classifier",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
CLASS_ORDER = ["Unripe", "Ripe", "Old", "Damaged"]
IMAGE_SIZE = 256
CLOSE_SIZE = 9
SEED = 42

CLASS_META = {
    "Unripe": {
        "color": "#2E7D4F",
        "soft": "#ECFDF3",
        "border": "#A7F3D0",
        "icon": "🟢",
        "desc": "Firm green-to-yellow skin with early-stage pigment and smooth surface texture.",
    },
    "Ripe": {
        "color": "#E05A1E",
        "soft": "#FFF7ED",
        "border": "#FED7AA",
        "icon": "🟠",
        "desc": "Vibrant orange-red coloration with uniform, healthy surface texture.",
    },
    "Old": {
        "color": "#B91C1C",
        "soft": "#FEF2F2",
        "border": "#FECACA",
        "icon": "🔴",
        "desc": "Deep red overripe coloration with softer texture and higher surface variation.",
    },
    "Damaged": {
        "color": "#881337",
        "soft": "#FFF1F2",
        "border": "#FECDD3",
        "icon": "⚠️",
        "desc": "Visible surface defects, dark spots, or high-contrast irregular texture.",
    },
}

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


# ---- Styling ----

st.markdown(
    """
    <style>
        /* Hide sidebar, collapse control, and top Streamlit toolbar clutter */
        [data-testid="stSidebar"],
        [data-testid="stSidebarNav"],
        [data-testid="collapsedControl"],
        header[data-testid="stHeader"] {
            display: none !important;
        }

        /* Clean page container sized to fit comfortably on one screen */
        .block-container {
            max-width: 980px;
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        /* Hero banner */
        .hero-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #FFF5F2 55%, #F4FBF6 100%);
            border: 1px solid #EAE4DC;
            border-radius: 20px;
            padding: 1.65rem 2rem 1.45rem 2rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 8px 30px rgba(30, 36, 33, 0.04);
        }
        .hero-kicker {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #D93829;
            background: #FEECE9;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            margin-bottom: 0.6rem;
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            color: #1E2421;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.025em;
            line-height: 1.15;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            color: #57605B;
            margin: 0 0 1rem 0;
            line-height: 1.48;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .meta-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.8rem;
            font-weight: 600;
            color: #37413C;
            background: #FFFFFF;
            border: 1px solid #E5DFD6;
            border-radius: 999px;
            padding: 0.28rem 0.75rem;
        }
        .meta-pill strong {
            color: #1E2421;
        }

        /* Uploader container polish */
        [data-testid="stFileUploader"] {
            background: #FFFFFF;
            border: 1.5px dashed #D7CFC4;
            border-radius: 16px;
            padding: 0.65rem 1rem;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        [data-testid="stFileUploader"]:hover {
            border-color: #D93829;
            box-shadow: 0 4px 16px rgba(217, 56, 41, 0.08);
        }

        /* Sample buttons */
        .sample-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #6B726E;
            margin: 0.55rem 0 0.35rem 0;
        }
        div.stButton > button {
            border-radius: 999px;
            border: 1px solid #E4DDD4;
            background: #FFFFFF;
            color: #2B332F;
            font-weight: 600;
            font-size: 0.84rem;
            padding: 0.35rem 0.85rem;
            transition: all 0.15s ease;
        }
        div.stButton > button:hover {
            border-color: #D93829;
            color: #D93829;
            background: #FFF7F5;
        }

        /* Result hero card */
        .result-card {
            border-radius: 18px;
            padding: 1.3rem 1.55rem;
            margin: 1.1rem 0 0.5rem 0;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1.25rem;
            box-shadow: 0 6px 24px rgba(30, 36, 33, 0.04);
        }
        .result-left {
            display: flex;
            align-items: center;
            gap: 1.15rem;
            flex: 1 1 360px;
        }
        .result-thumb {
            width: 118px;
            height: 118px;
            object-fit: cover;
            border-radius: 14px;
            border: 3px solid #FFFFFF;
            box-shadow: 0 4px 14px rgba(30, 36, 33, 0.10);
            flex-shrink: 0;
            background: #FFFFFF;
        }
        .result-badge {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.25rem;
        }
        .result-class {
            font-size: 2rem;
            font-weight: 800;
            margin: 0;
            letter-spacing: -0.02em;
            line-height: 1.15;
        }
        .result-desc {
            font-size: 0.92rem;
            color: #4B5550;
            margin: 0.35rem 0 0 0;
            max-width: 520px;
        }
        .stat-group {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .stat-box {
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid rgba(0, 0, 0, 0.07);
            border-radius: 14px;
            padding: 0.65rem 1rem;
            min-width: 118px;
            text-align: center;
        }
        .stat-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #6B726E;
        }
        .stat-value {
            font-size: 1.16rem;
            font-weight: 800;
            color: #1E2421;
            margin-top: 0.15rem;
        }

        /* Empty state */
        .empty-state {
            background: #FFFFFF;
            border: 1px solid #EAE4DC;
            border-radius: 16px;
            padding: 1.6rem;
            text-align: center;
            color: #57605B;
            margin-top: 1rem;
        }
        .empty-state h4 {
            margin: 0 0 0.35rem 0;
            color: #1E2421;
            font-weight: 700;
        }
        .empty-state p {
            margin: 0;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---- Load Model ----

try:
    model, settings = load_model()
except Exception as error:
    st.error(f"Could not load the model from the models folder: {error}")
    st.stop()


# ---- Hero Header ----

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-kicker">Classical Digital Image Processing · No Deep Learning</div>
        <h1 class="hero-title">🍅 Tomato State Classifier</h1>
        <p class="hero-subtitle">
            Automated ripeness and defect inspection using adaptive multi-method segmentation,
            morphological cleanup, HSV/Lab color statistics, GLCM texture descriptors, and a Random Forest classifier.
        </p>
        <div class="pill-row">
            <span class="meta-pill">Model: <strong>{settings['model']}</strong></span>
            <span class="meta-pill">Features: <strong>{len(settings['columns'])} ({settings['feature_set']})</strong></span>
            <span class="meta-pill">CV Macro F1: <strong>{settings['cv_macro_f1']:.1%}</strong></span>
            <span class="meta-pill">Training Set: <strong>{settings['training_images']:,} images</strong></span>
            <span class="meta-pill">Classes: <strong>Unripe · Ripe · Old · Damaged</strong></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---- Input Area (Uploader + Optional Sample Picker) ----

uploaded = st.file_uploader(
    "Upload a tomato photograph (single tomato on a plain background works best)",
    type=["jpg", "jpeg", "png", "jfif", "bmp", "webp"],
)

available_samples = {label: path for label, path in SAMPLE_PATHS.items() if path.exists()}
if available_samples:
    st.markdown('<div class="sample-label">Or test instantly with a validation sample:</div>', unsafe_allow_html=True)
    sample_cols = st.columns(len(available_samples) + 1)
    for col, (label, path) in zip(sample_cols, available_samples.items()):
        meta = CLASS_META[label]
        if col.button(f"{meta['icon']} {label}", key=f"sample_{label}", width="stretch"):
            st.session_state["selected_sample"] = label
    if st.session_state.get("selected_sample"):
        if sample_cols[-1].button("✕ Clear", key="clear_sample", width="stretch"):
            st.session_state.pop("selected_sample", None)
            st.rerun()

file_bytes = None
source_label = None

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    source_label = uploaded.name
    st.session_state.pop("selected_sample", None)
elif st.session_state.get("selected_sample") in available_samples:
    sample_name = st.session_state["selected_sample"]
    file_bytes = available_samples[sample_name].read_bytes()
    source_label = f"Sample ({sample_name})"

if file_bytes is None:
    st.markdown(
        """
        <div class="empty-state">
            <h4>Ready to inspect a tomato</h4>
            <p>Drop an image above or pick one of the sample buttons to predict its state.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

image = decode_image(file_bytes)
if image is None:
    st.error("This file could not be read as an image.")
    st.stop()


# ---- Run Pipeline ----

with st.spinner("Running segmentation, morphology, feature extraction, and classification..."):
    raw_mask, clean, chosen_method, scores, ratio, probabilities, feature_row = classify(image, model, settings)

predicted = probabilities.idxmax()
confidence = float(probabilities.max())
meta = CLASS_META[predicted]
method_label = chosen_method.replace("_", " ").title()

if ratio < 0.02 or ratio > 0.9:
    st.warning(
        f"The segmented mask covers {ratio:.0%} of the frame, which suggests the segmentation may have struggled with this background. Treat the prediction with caution."
    )


# ---- Prediction Hero Card ----

thumb_uri = image_to_data_uri(image)

st.markdown(
    f"""
    <div class="result-card" style="background: {meta['soft']}; border: 1.5px solid {meta['border']};">
        <div class="result-left">
            <img class="result-thumb" src="{thumb_uri}" alt="Uploaded tomato" />
            <div>
                <div class="result-badge" style="color: {meta['color']};">Predicted Tomato State · {source_label}</div>
                <div class="result-class" style="color: {meta['color']};">{meta['icon']} {predicted}</div>
                <p class="result-desc">{meta['desc']}</p>
            </div>
        </div>
        <div class="stat-group">
            <div class="stat-box">
                <div class="stat-label">Confidence</div>
                <div class="stat-value" style="color: {meta['color']};">{confidence:.1%}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Mask Coverage</div>
                <div class="stat-value">{ratio:.1%}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Best Method</div>
                <div class="stat-value" style="font-size: 0.95rem;">{method_label}</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
