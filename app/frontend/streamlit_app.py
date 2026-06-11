from __future__ import annotations

import base64
import io

import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Smart Manufacturing Defect Detection", layout="wide")

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        margin-bottom: 0.15rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #666;
        margin-bottom: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">Smart Manufacturing Defect Detection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-powered industrial inspection with classification and segmentation support</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    dataset = st.selectbox(
        "Choose dataset/model",
        ["neu", "severstal"],
    )

    st.info(
        "NEU = classification with highlighted attention area\n\n"
        "Severstal = segmentation with predicted defect mask"
    )

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.image(image, caption="Uploaded image", width="stretch")

    with col_b:
        st.markdown("### Selected model")
        st.write(dataset.upper())

        if st.button("Run inspection", use_container_width=True):
            files = {
                "file": (
                    uploaded.name,
                    uploaded.getvalue(),
                    uploaded.type or "image/png",
                )
            }
            data = {"dataset": dataset}

            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    files=files,
                    data=data,
                    timeout=120,
                )
            except Exception as exc:
                st.error("Could not reach the backend.")
                st.text(str(exc))
                st.stop()

            try:
                result = response.json()
            except Exception:
                st.error(f"Backend returned status {response.status_code}")
                st.text(response.text)
                st.stop()

            if response.status_code != 200:
                st.error(f"Backend returned status {response.status_code}")
                st.json(result)
                st.stop()

            if "error" in result:
                st.error(result["error"])
                st.stop()

            st.session_state["result"] = result
            st.session_state["uploaded_image_name"] = uploaded.name

if "result" in st.session_state:
    result = st.session_state["result"]

    st.markdown("---")
    st.subheader("Inspection results")

    status = result.get("status", "Completed")
    severity = result.get("severity", "N/A")
    processing_time = result.get("processing_time", 0.0)
    model_used = result.get("model_used", "N/A")
    explanation = result.get("explanation", "")

    if status == "No defect detected":
        st.success(f"Status: {status} | Severity: {severity}")
    elif status == "Defect detected":
        st.error(f"Status: {status} | Severity: {severity}")
    else:
        st.warning(f"Status: {status} | Severity: {severity}")

    info1, info2 = st.columns(2)
    with info1:
        st.write(f"**Model used:** {model_used}")
    with info2:
        st.write(f"**Processing time:** {processing_time:.3f} seconds")

    if explanation:
        st.info(explanation)

    if result["dataset"] == "neu":
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Prediction", result.get("prediction", "N/A"))
        with c2:
            st.metric("Confidence", f'{result.get("confidence", 0.0):.4f}')
        with c3:
            st.metric("Severity", severity)

        st.markdown("### Confidence")
        st.progress(min(max(float(result.get("confidence", 0.0)), 0.0), 1.0))

        if result.get("prediction") == "uncertain":
            st.warning("The model is not confident enough to make a reliable decision.")

        probs = result.get("probabilities", {})
        if probs:
            st.markdown("### Class probabilities")
            sorted_probs = dict(sorted(probs.items(), key=lambda x: x[1], reverse=True))
            st.json(sorted_probs)

        top3 = result.get("top3")
        if top3:
            st.markdown("### Top 3 predictions")
            for item in top3:
                st.write(f'- {item["class"]}: {item["probability"]:.4f}')

        if "highlight_base64" in result and "overlay_base64" in result:
            col1, col2 = st.columns(2)
            highlight = Image.open(io.BytesIO(base64.b64decode(result["highlight_base64"])))
            overlay = Image.open(io.BytesIO(base64.b64decode(result["overlay_base64"])))
            with col1:
                st.image(highlight, caption="Highlighted attention area", width="stretch")
            with col2:
                st.image(overlay, caption="Inspection overlay", width="stretch")

                overlay_buffer = io.BytesIO()
                overlay.save(overlay_buffer, format="PNG")
                st.download_button(
                    "Download result image",
                    data=overlay_buffer.getvalue(),
                    file_name="neu_result_overlay.png",
                    mime="image/png",
                    use_container_width=True,
                )

    elif result["dataset"] == "severstal":
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Prediction", result.get("prediction", "N/A"))
        with c2:
            st.metric("Defect score", f'{result.get("defect_score", 0.0):.4f}')
        with c3:
            st.metric("Severity", severity)

        st.markdown("### Defect score")
        defect_score = float(result.get("defect_score", 0.0))
        st.progress(min(max(defect_score, 0.0), 1.0))

        if "mask_base64" in result and "overlay_base64" in result:
            col1, col2 = st.columns(2)
            mask = Image.open(io.BytesIO(base64.b64decode(result["mask_base64"])))
            overlay = Image.open(io.BytesIO(base64.b64decode(result["overlay_base64"])))
            with col1:
                st.image(mask, caption="Predicted defect mask", width="stretch")
            with col2:
                st.image(overlay, caption="Defect highlighted", width="stretch")

                overlay_buffer = io.BytesIO()
                overlay.save(overlay_buffer, format="PNG")
                st.download_button(
                    "Download result image",
                    data=overlay_buffer.getvalue(),
                    file_name="severstal_result_overlay.png",
                    mime="image/png",
                    use_container_width=True,
                )

        scores = result.get("class_area_scores", {})
        if scores:
            st.markdown("### Class area scores")
            st.json(scores)

    else:
        st.write("Raw result:")
        st.json(result)