import base64

import streamlit as st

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

CSS = """
[data-testid="stSidebar"], [data-testid="stSidebarNav"],
[data-testid="collapsedControl"], header[data-testid="stHeader"] { display: none !important; }
.block-container { max-width: 980px; padding-top: 2rem; padding-bottom: 2rem; }
"""


def setup_page():
    st.set_page_config(
        page_title="Tomato State Classifier",
        page_icon="🍅",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def render_hero(settings):
    with st.container(border=True):
        st.badge("Classical Digital Image Processing · No Deep Learning", color="red")
        st.title("🍅 Tomato State Classifier")
        st.caption(
            "Automated ripeness and defect inspection using adaptive multi-method segmentation, "
            "morphological cleanup, HSV/Lab color statistics, GLCM texture descriptors, and a Random Forest classifier."
        )
        st.markdown(
            " ".join([
                f":gray-badge[Model: {settings['model']}]",
                f":gray-badge[Features: {len(settings['columns'])} ({settings['feature_set']})]",
                f":gray-badge[CV Macro F1: {settings['cv_macro_f1']:.1%}]",
                f":gray-badge[Training Set: {settings['training_images']:,} images]",
                ":gray-badge[Classes: Unripe · Ripe · Old · Damaged]",
            ])
        )


def render_input(sample_paths):
    uploaded = st.file_uploader(
        "Upload a tomato photograph (single tomato on a plain background works best)",
        type=["jpg", "jpeg", "png", "jfif", "bmp", "webp"],
    )

    available_samples = {label: path for label, path in sample_paths.items() if path.exists()}
    if available_samples:
        st.caption("Or test instantly with a validation sample:")
        sample_cols = st.columns(len(available_samples) + 1)
        for col, label in zip(sample_cols, available_samples):
            meta = CLASS_META[label]
            if col.button(f"{meta['icon']} {label}", key=f"sample_{label}", width="stretch"):
                st.session_state["selected_sample"] = label
        if st.session_state.get("selected_sample"):
            if sample_cols[-1].button("✕ Clear", key="clear_sample", width="stretch"):
                st.session_state.pop("selected_sample", None)
                st.rerun()

    if uploaded is not None:
        st.session_state.pop("selected_sample", None)
        return uploaded.getvalue(), uploaded.name

    sample_name = st.session_state.get("selected_sample")
    if sample_name in available_samples:
        return available_samples[sample_name].read_bytes(), f"Sample ({sample_name})"

    return None, None


def render_empty_state():
    st.info("Ready to inspect a tomato. Drop an image above or pick one of the sample buttons to predict its state.")


def render_result(thumb_uri, source_label, predicted, confidence, ratio, chosen_method):
    meta = CLASS_META[predicted]
    method_label = chosen_method.replace("_", " ").title()

    if ratio < 0.02 or ratio > 0.9:
        st.warning(
            f"The segmented mask covers {ratio:.0%} of the frame, which suggests the segmentation may have struggled with this background. Treat the prediction with caution."
        )

    thumb_bytes = base64.b64decode(thumb_uri.split(",", 1)[1]) if thumb_uri.startswith("data:") else thumb_uri

    with st.container(border=True):
        img_col, info_col = st.columns([1, 4], vertical_alignment="center")
        img_col.image(thumb_bytes, width=120)
        info_col.caption(f"Predicted Tomato State · {source_label}")
        info_col.subheader(f":{meta['color']}[{meta['icon']} {predicted}]")
        info_col.write(meta["desc"])

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Confidence", f"{confidence:.1%}")
        c2.metric("Mask Coverage", f"{ratio:.1%}")
        c3.metric("Best Method", method_label)
