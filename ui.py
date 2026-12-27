import base64

import streamlit as st


# ---- Configuration & Class Metadata ----

ACCEPTED_IMAGE_TYPES = ["jpg", "jpeg", "png", "jfif", "bmp", "webp"]
MASK_COVERAGE_BOUNDS = (0.02, 0.90)

CLASS_META = {
    "Unripe": {
        "color": "green",
        "icon": "🟢",
        "desc": "Firm green-to-yellow skin with early-stage pigment and smooth surface texture.",
    },
    "Ripe": {
        "color": "orange",
        "icon": "🟠",
        "desc": "Vibrant orange-red coloration with uniform, healthy surface texture.",
    },
    "Old": {
        "color": "red",
        "icon": "🔴",
        "desc": "Deep red overripe coloration with softer texture and higher surface variation.",
    },
    "Damaged": {
        "color": "red",
        "icon": "⚠️",
        "desc": "Visible surface defects, dark spots, or high-contrast irregular texture.",
    },
}

PAGE_CSS = """
[data-testid="stSidebar"],
[data-testid="stSidebarNav"],
[data-testid="collapsedControl"],
header[data-testid="stHeader"] {
    display: none !important;
}

.block-container {
    max-width: 980px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}
"""


# ---- Helpers ----

def _decode_thumbnail(thumb_uri):
    if thumb_uri.startswith("data:"):
        return base64.b64decode(thumb_uri.split(",", 1)[1])
    return thumb_uri


def _render_sample_picker(available_samples):
    st.caption("Or test instantly with a validation sample:")
    columns = st.columns(len(available_samples) + 1)

    for col, label in zip(columns, available_samples):
        icon = CLASS_META[label]["icon"]
        if col.button(f"{icon} {label}", key=f"sample_{label}", width="stretch"):
            st.session_state["selected_sample"] = label

    if st.session_state.get("selected_sample"):
        if columns[-1].button("✕ Clear", key="clear_sample", width="stretch"):
            st.session_state.pop("selected_sample", None)
            st.rerun()


# ---- Page Sections ----

def setup_page():
    st.set_page_config(
        page_title="Tomato State Classifier",
        page_icon="🍅",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(f"<style>{PAGE_CSS}</style>", unsafe_allow_html=True)


def render_hero(settings):
    badges = [
        f":gray-badge[Model: {settings['model']}]",
        f":gray-badge[Features: {len(settings['columns'])} ({settings['feature_set']})]",
        f":gray-badge[CV Macro F1: {settings['cv_macro_f1']:.1%}]",
        f":gray-badge[Training Set: {settings['training_images']:,} images]",
        ":gray-badge[Classes: Unripe · Ripe · Old · Damaged]",
    ]
    with st.container(border=True):
        st.badge("Classical Digital Image Processing · No Deep Learning", color="red")
        st.title("🍅 Tomato State Classifier")
        st.caption(
            "Automated ripeness and defect inspection using Gaussian smoothing, Otsu segmentation, "
            "morphological cleanup, 3D RGB color histograms, uniform 8-level GLCM texture descriptors, and a Random Forest classifier."
        )
        st.markdown(" ".join(badges))


def render_input(sample_paths):
    uploaded = st.file_uploader(
        "Upload a tomato photograph (single tomato on a plain background works best)",
        type=ACCEPTED_IMAGE_TYPES,
    )
    available_samples = {label: path for label, path in sample_paths.items() if path.exists()}

    if available_samples:
        _render_sample_picker(available_samples)

    if uploaded is not None:
        st.session_state.pop("selected_sample", None)
        return uploaded.getvalue(), uploaded.name

    selected = st.session_state.get("selected_sample")
    if selected in available_samples:
        return available_samples[selected].read_bytes(), f"Sample ({selected})"

    return None, None


def render_empty_state():
    st.info("Ready to inspect a tomato. Drop an image above or pick one of the sample buttons to predict its state.")


def render_result(thumb_uri, source_label, predicted, confidence, ratio, chosen_method):
    meta = CLASS_META[predicted]
    method_label = chosen_method.replace("_", " ").title()
    min_ratio, max_ratio = MASK_COVERAGE_BOUNDS

    if ratio < min_ratio or ratio > max_ratio:
        st.warning(
            f"The segmented mask covers {ratio:.0%} of the frame, which suggests the segmentation may have struggled with this background. Treat the prediction with caution."
        )

    with st.container(border=True):
        image_col, info_col = st.columns([1, 4], vertical_alignment="center")
        image_col.image(_decode_thumbnail(thumb_uri), width=120)
        info_col.caption(f"Predicted Tomato State · {source_label}")
        info_col.subheader(f":{meta['color']}[{meta['icon']} {predicted}]")
        info_col.write(meta["desc"])

        st.divider()
        conf_col, mask_col, method_col = st.columns(3)
        conf_col.metric("Confidence", f"{confidence:.1%}")
        mask_col.metric("Mask Coverage", f"{ratio:.1%}")
        method_col.metric("Best Method", method_label)
