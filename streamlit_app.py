"""Streamlit interface for car-color detection and traffic summaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

import car_color_detection as car_model


def _render_results(
    original_bgr: np.ndarray,
    annotated_bgr: np.ndarray,
    summary: dict,
    source_name: str,
) -> None:
    original_column, result_column = st.columns(2)
    with original_column:
        st.image(
            original_bgr,
            channels="BGR",
            caption="Original image",
            width="stretch",
        )
    with result_column:
        st.image(
            annotated_bgr,
            channels="BGR",
            caption="Detection result",
            width="stretch",
        )

    metrics = st.columns(4)
    metrics[0].metric("Cars", summary["car_count"])
    metrics[1].metric("People", summary["person_count"])
    metrics[2].metric("Blue cars", summary["blue_car_count"])
    metrics[3].metric("Blue-car alert", "Yes" if summary["blue_car_alert"] else "No")

    st.subheader("Traffic signal state")
    st.info(summary["signal_phase"])
    st.caption(
        f"Detector: {summary['detector_mode_used']} | "
        f"Color classifier: {summary['color_mode_used']}"
    )

    breakdown = summary["color_breakdown"]
    if breakdown:
        st.subheader("Car color breakdown")
        st.dataframe(
            [
                {"Color": color.title(), "Cars": count}
                for color, count in sorted(breakdown.items())
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No cars were detected.")

    success, encoded_image = cv2.imencode(".jpg", annotated_bgr)
    if not success:
        st.error("Could not encode the annotated image for download.")
        return

    image_stem = Path(source_name.replace("\\", "/")).stem or "image"
    download_column, report_column = st.columns(2)
    download_column.download_button(
        "Download annotated image",
        data=encoded_image.tobytes(),
        file_name=f"{image_stem}_detected.jpg",
        mime="image/jpeg",
        width="stretch",
    )
    report_column.download_button(
        "Download detection report",
        data=json.dumps(summary, indent=2),
        file_name=f"{image_stem}_report.json",
        mime="application/json",
        width="stretch",
    )


def main() -> None:
    st.set_page_config(
        page_title="Car Color Detection",
        page_icon="🚗",
        layout="wide",
    )
    st.title("Car Color Detection & People Counter")
    st.write(
        "Detect cars and pedestrians, classify car colors, and view the "
        "traffic-signal simulation summary."
    )

    with st.sidebar:
        st.header("Detection settings")
        confidence = st.slider(
            "Confidence threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05,
        )
        detector_mode = st.selectbox(
            "Detector",
            ("auto", "pretrained", "custom"),
            help="Auto uses custom detector weights when present, otherwise YOLOv8n.",
        )
        color_mode = st.selectbox(
            "Color classifier",
            ("auto", "hsv", "cnn"),
            help="Auto uses the trained CNN when available, otherwise HSV classification.",
        )

        if not Path(car_model.DET_WEIGHTS_PATH).is_file():
            st.caption("No custom detector weights found; auto mode uses pretrained YOLOv8n.")
        if not Path(car_model.COLOR_MODEL_PATH).is_file():
            st.caption("No trained color CNN found; auto mode uses the HSV classifier.")

    source = st.radio(
        "Image source",
        ("Upload image", "Synthetic sample scene"),
        horizontal=True,
    )

    if source == "Synthetic sample scene":
        original_bgr = car_model.generate_synthetic_traffic_scene()
        source_name = "synthetic_sample.jpg"
        effective_detector_mode = "sim_fallback"
        image_bytes = original_bgr.tobytes()
        st.caption("The sample scene uses the built-in simulation detector.")
    else:
        image_file = st.file_uploader(
            "Choose an image",
            type=("jpg", "jpeg", "png", "bmp", "webp"),
        )
        if image_file is None:
            st.info("Upload an image or choose the synthetic sample scene to begin.")
            return

        image_bytes = image_file.getvalue()
        source_name = image_file.name
        effective_detector_mode = detector_mode
        try:
            with Image.open(image_file) as uploaded_image:
                rgb_image = np.asarray(uploaded_image.convert("RGB"))
            original_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        except (UnidentifiedImageError, OSError, cv2.error) as exc:
            st.error(f"Could not open this image: {exc}")
            return

    st.image(
        original_bgr,
        channels="BGR",
        caption=source_name,
        width="stretch",
    )

    signature = (
        hashlib.sha256(image_bytes).hexdigest(),
        confidence,
        effective_detector_mode,
        color_mode,
    )
    if st.button("Run detection", type="primary"):
        try:
            with st.spinner("Running car and pedestrian detection..."):
                annotated_bgr, summary = car_model.run_pipeline(
                    original_bgr,
                    conf=confidence,
                    detector_mode=effective_detector_mode,
                    color_mode=color_mode,
                )
            st.session_state["car_color_result"] = {
                "signature": signature,
                "original": original_bgr,
                "annotated": annotated_bgr,
                "summary": summary,
            }
        except Exception as exc:
            st.error(f"Detection failed: {exc}")

    stored_result = st.session_state.get("car_color_result")
    if stored_result and stored_result["signature"] == signature:
        _render_results(
            stored_result["original"],
            stored_result["annotated"],
            stored_result["summary"],
            source_name,
        )


if __name__ == "__main__":
    main()
