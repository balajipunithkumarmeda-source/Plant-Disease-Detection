"""
Streamlit web application for Plant Disease Detection.

UI only: all model loading and inference live in src/predict.py.

Run from the project root:
    venv\\Scripts\\streamlit.exe run app.py
"""

from pathlib import Path
import json
import sys

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import InvalidImageError, PlantDiseasePredictor, open_image  # noqa: E402

TEST_METRICS_PATH = PROJECT_ROOT / "reports" / "evaluation" / "official_test" / "test_metrics.json"
LOW_CONFIDENCE = 0.70      # below this, flag the result as uncertain (heuristic)
DISCLAIMER = (
    "This model was trained and evaluated using the PlantVillage dataset. Images captured "
    "under real field conditions may produce different results. Predictions are for "
    "educational and research purposes and should not replace expert agricultural diagnosis."
)

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .app-subtitle {color: #5f6b66; font-size: 1.05rem; margin-top: -0.6rem;}
      .result-label {color: #5f6b66; font-size: 0.85rem; text-transform: uppercase;
                     letter-spacing: 0.04em; margin-bottom: 0.1rem;}
      .result-value {font-size: 1.45rem; font-weight: 600; line-height: 1.25;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 1. CACHED RESOURCES
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading the EfficientNet-B0 model...")
def load_predictor() -> PlantDiseasePredictor:
    """Load the model once per server process and warm it up."""
    predictor = PlantDiseasePredictor()
    predictor.predict(Image.new("RGB", (224, 224), "green"))   # first-call warm-up
    return predictor


@st.cache_data
def load_test_metrics() -> dict | None:
    """Official test results, if the report is available (display only)."""
    try:
        return json.loads(TEST_METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


try:
    predictor = load_predictor()
except (FileNotFoundError, ValueError, RuntimeError) as error:
    st.error(f"The model could not be loaded: {error}")
    st.info("Expected files: checkpoints/efficientnet_b0/best.pt and "
            "data/processed/official_benchmark/class_to_idx.json")
    st.stop()


# --------------------------------------------------
# 2. SIDEBAR: MODEL INFORMATION
# --------------------------------------------------

with st.sidebar:
    st.header("About the model")
    metrics = load_test_metrics()
    st.markdown("**Architecture:** EfficientNet-B0 (ImageNet-pretrained, fine-tuned)")
    if metrics:
        col1, col2 = st.columns(2)
        col1.metric("Test accuracy", f"{metrics['accuracy']:.2%}")
        col2.metric("Macro F1", f"{metrics['f1_macro']:.4f}")
        st.caption(f"Official PlantVillage test split: {metrics['samples']:,} images, "
                   f"{metrics['correct']:,} correct, {metrics['errors']} incorrect.")
    st.markdown(f"**Classes:** {predictor.num_classes} (crop + condition)  \n"
                f"**Running on:** {predictor.device.type.upper()}")

    crops = sorted({p[0] for p in predictor._parsed.values()})
    with st.expander(f"Supported crops ({len(crops)})"):
        st.markdown("\n".join(f"- {crop}" for crop in crops))
    st.caption("Images of other plants will still be assigned one of these classes.")


# --------------------------------------------------
# 3. HEADER
# --------------------------------------------------

st.title("🌿 Plant Disease Detection using Deep Learning")
st.markdown(
    '<p class="app-subtitle">Upload a photo of a single plant leaf to identify the crop '
    "and whether it shows one of 26 diseases or is healthy.</p>",
    unsafe_allow_html=True,
)
with st.expander("How it works"):
    st.markdown(
        "- The image is converted to RGB, resized to 224×224 pixels and normalized with "
        "ImageNet statistics, exactly as during validation and testing.\n"
        "- An **EfficientNet-B0** convolutional neural network, pretrained on ImageNet and "
        "fine-tuned on the PlantVillage dataset, scores the image against "
        f"{predictor.num_classes} crop-condition classes.\n"
        "- A softmax converts the scores into values that sum to 100%; the three highest "
        "are shown. These are model scores, not calibrated probabilities."
    )

st.divider()

# --------------------------------------------------
# 4. UPLOAD AND PREDICTION
# --------------------------------------------------

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.subheader("1. Upload a leaf image")
    uploaded = st.file_uploader(
        "Choose a JPG or PNG image. Best results: one leaf, centred, on a plain background.",
        type=["jpg", "jpeg", "png"],
    )

    image_bytes = None
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        try:
            preview, size, mode = open_image(image_bytes)
        except InvalidImageError as error:
            st.error(f"This file can't be used: {error}")
            image_bytes = None
        else:
            st.image(preview, caption=f"{uploaded.name} · {size[0]}×{size[1]} · {mode}",
                     width="stretch")

    # Drop a stale result when a different file is uploaded or the file is removed.
    current_id = uploaded.file_id if uploaded is not None else None
    if st.session_state.get("result_for") != current_id:
        st.session_state.pop("result", None)

with right:
    st.subheader("2. Predict")
    predict_clicked = st.button("Predict Disease", type="primary", width="stretch",
                                disabled=image_bytes is None)
    if image_bytes is None:
        st.caption("Upload a valid image to enable prediction.")

    if predict_clicked and image_bytes is not None:
        try:
            with st.spinner("Analysing the leaf..."):
                st.session_state["result"] = predictor.predict(image_bytes)
                st.session_state["result_for"] = current_id
        except InvalidImageError as error:
            st.error(f"This file can't be used: {error}")
        except RuntimeError as error:
            st.error(f"Prediction failed: {error}")

    result = st.session_state.get("result")
    if result is not None:
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            for col, label, value in [(c1, "Crop", result.crop),
                                      (c2, "Condition", result.disease),
                                      (c3, "Model confidence", f"{result.confidence:.1%}")]:
                col.markdown(f'<div class="result-label">{label}</div>'
                             f'<div class="result-value">{value}</div>',
                             unsafe_allow_html=True)

        # ---------- Interpretation ----------
        if result.is_healthy:
            st.success(f"**Healthy class.** The model's top match is a healthy "
                       f"**{result.crop}** leaf.", icon="✅")
        else:
            st.warning(f"**Disease class.** The model's top match is **{result.disease}** "
                       f"on **{result.crop}**.", icon="⚠️")

        runner_up = result.top_k[1]
        if result.confidence < LOW_CONFIDENCE:
            st.info(f"The model is uncertain ({result.confidence:.1%}). The image may differ "
                    "from the PlantVillage training images, or the leaf may not belong to a "
                    "supported crop. Treat this result with extra caution.", icon="ℹ️")
        elif result.confidence - runner_up.confidence < 0.2:
            st.info(f"The second-ranked class ({runner_up.crop}: {runner_up.disease}) scored "
                    f"close to the top class.", icon="ℹ️")

        # ---------- Top 3 ----------
        st.markdown("**Top 3 predictions**")
        for rank, item in enumerate(result.top_k, start=1):
            status = "healthy" if item.is_healthy else "disease"
            st.progress(min(max(item.confidence, 0.0), 1.0),
                        text=f"{rank}. {item.crop}: {item.disease} ({status}): "
                             f"{item.confidence:.2%}")
        st.caption(f"Raw class label: `{result.label}` · inference "
                   f"{result.inference_ms:.0f} ms on {result.device.upper()}")

st.divider()
st.warning(f"**Disclaimer.** {DISCLAIMER}", icon="🔬")
