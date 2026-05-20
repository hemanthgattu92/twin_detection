import time
from typing import Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from pretrained_face_comparator import PretrainedFaceComparator


st.set_page_config(
    page_title="Twin Face Comparator",
    page_icon="TF",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    :root {
        --bg-card: #f4f6fb;
        --accent: #1f4fb2;
        --good: #117a48;
        --warn: #9d6f00;
        --bad: #ad1d1d;
    }

    .title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0f1f4d;
        margin-bottom: 0.25rem;
    }

    .subtitle {
        color: #334155;
        margin-bottom: 1rem;
    }

    .result-box {
        border-radius: 0.75rem;
        padding: 0.9rem 1rem;
        border-left: 6px solid var(--accent);
        margin-top: 0.8rem;
        margin-bottom: 0.8rem;
        font-weight: 600;
    }

    .result-good {
        background: #e9f7ef;
        color: var(--good);
        border-left-color: var(--good);
    }

    .result-warn {
        background: #fff7e5;
        color: var(--warn);
        border-left-color: var(--warn);
    }

    .result-bad {
        background: #fdeeee;
        color: var(--bad);
        border-left-color: var(--bad);
    }
</style>
""",
    unsafe_allow_html=True,
)


def rerun_app() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


def uploaded_file_to_bgr(uploaded_file) -> np.ndarray:
    image_rgb = np.array(Image.open(uploaded_file).convert("RGB"))
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def draw_bbox(image_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    annotated = image_bgr.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (28, 116, 255), 3)
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


@st.cache_resource(show_spinner=False)
def load_pretrained_comparator():
    start = time.time()
    comparator = PretrainedFaceComparator()
    return comparator, time.time() - start


def result_style(decision: str) -> str:
    decision_lower = decision.lower()
    # Treat twin matches and same person as successful/good outcomes
    if "twins" in decision_lower or "same person" in decision_lower:
        return "result-box result-good"
    if "look-alike" in decision_lower:
        return "result-box result-warn"
    return "result-box result-bad"


def main() -> None:
    st.markdown('<div class="title">Twin Face Comparator</div>', unsafe_allow_html=True)

    with st.spinner("Loading pretrained model..."):
        try:
            comparator, load_time = load_pretrained_comparator()
        except Exception as error:
            st.error(f"Failed to load pretrained model: {error}")
            st.stop()

    with st.sidebar:
        st.caption(f"Model loaded in {load_time:.2f}s")
        if st.button("Reload Pretrained Model"):
            st.cache_resource.clear()
            rerun_app()

    threshold = st.slider(
        "Ensemble Similarity Threshold",
        min_value=0.20,
        max_value=0.60,
        value=float(comparator.thresholds["fusion"]),
        step=0.001,
        help="Higher threshold makes twin matching stricter.",
    )

    left_col, right_col = st.columns(2)
    with left_col:
        file1 = st.file_uploader("Upload image 1", type=["jpg", "jpeg", "png"], key="image_1")
    with right_col:
        file2 = st.file_uploader("Upload image 2", type=["jpg", "jpeg", "png"], key="image_2")

    if not file1 or not file2:
        st.info("Upload both images to run comparison.")
        return

    image1_bgr = uploaded_file_to_bgr(file1)
    image2_bgr = uploaded_file_to_bgr(file2)

    preview_col1, preview_col2 = st.columns(2)
    with preview_col1:
        st.image(bgr_to_rgb(image1_bgr), caption="Image 1", use_container_width=True)
    with preview_col2:
        st.image(bgr_to_rgb(image2_bgr), caption="Image 2", use_container_width=True)

    if not st.button("Detect Twin Match", type="primary", use_container_width=True):
        return

    compare_start = time.time()
    with st.spinner("Running twin detection..."):
        results = comparator.compare_images(
            image1_bgr=image1_bgr,
            image2_bgr=image2_bgr,
            similarity_threshold=threshold,
            image1_name=file1.name,
            image2_name=file2.name,
        )
    elapsed = time.time() - compare_start

    if "error" in results:
        st.error(results["error"])
        st.write(
            f"Image 1 face detected: {'Yes' if results.get('face1_detected') else 'No'} | "
            f"Image 2 face detected: {'Yes' if results.get('face2_detected') else 'No'}"
        )
        return

    st.markdown(
        f'<div class="{result_style(results["decision"])}">{results["decision"]}</div>',
        unsafe_allow_html=True,
    )

    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
    metric_col1.metric("Twin Similarity", f'{results["similarity"]:.4f}')
    metric_col2.metric("SFace Score", "N/A" if results["sface_score"] is None else f'{results["sface_score"]:.4f}')
    metric_col3.metric("FaceNet Score", "N/A" if results["facenet_score"] is None else f'{results["facenet_score"]:.4f}')
    metric_col4.metric("Confidence", f'{results["confidence"]:.4f}')
    metric_col5.metric("Processing Time", f"{elapsed:.3f}s")

    if results.get("face1_bbox") is not None and results.get("face2_bbox") is not None:
        face1_crop = comparator.crop_face(image1_bgr, results["face1_bbox"])
        face2_crop = comparator.crop_face(image2_bgr, results["face2_bbox"])

        face_col1, face_col2 = st.columns(2)
        with face_col1:
            st.image(draw_bbox(image1_bgr, results["face1_bbox"]), caption="Detected Face 1", use_container_width=True)
            st.image(bgr_to_rgb(face1_crop), caption="Face 1 Crop", use_container_width=True)
            if results.get("face1_detection_score") is not None:
                st.caption(f"Detection score: {results['face1_detection_score']:.4f}")
        with face_col2:
            st.image(draw_bbox(image2_bgr, results["face2_bbox"]), caption="Detected Face 2", use_container_width=True)
            st.image(bgr_to_rgb(face2_crop), caption="Face 2 Crop", use_container_width=True)
            if results.get("face2_detection_score") is not None:
                st.caption(f"Detection score: {results['face2_detection_score']:.4f}")

    with st.expander("Technical Details"):
        st.write(f"Distance (1 - fusion): {results['distance']:.4f}")
        st.write(f"Threshold used: {results['threshold_used']:.4f}")
        st.write("Ensemble: OpenCV Zoo `YuNet+SFace` + `FaceNet (facenet-pytorch)`")


if __name__ == "__main__":
    main()
