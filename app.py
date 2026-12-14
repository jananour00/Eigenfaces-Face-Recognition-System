import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src import config
from src.backend.service import RecognitionService, load_split, best_config

st.set_page_config(page_title="Eigenfaces Recognition", page_icon="👤", layout="wide")

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(ellipse at 12% 0%, rgba(108, 99, 255, 0.12), transparent 34%),
        radial-gradient(ellipse at 92% 10%, rgba(0, 190, 170, 0.11), transparent 30%),
        #f7f8ff;
}
[data-testid="stAppViewContainer"] { background: transparent; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #eeedff 0%, #e4f8f5 100%);
    border-right: 1px solid rgba(108, 99, 255, 0.12);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong { color: #5146c8; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; }
.hero {
    padding: 2rem 2.2rem;
    margin: 0 0 1.5rem;
    border-radius: 24px;
    color: white;
    background: linear-gradient(115deg, #5146c8 0%, #7569ed 48%, #16a995 100%);
    box-shadow: 0 14px 36px rgba(81, 70, 200, 0.22);
}
.hero-kicker {
    margin-bottom: .45rem;
    color: #dcd9ff;
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .14em;
    text-transform: uppercase;
}
.hero h1 { margin: 0; color: white; font-size: clamp(2rem, 4vw, 3rem); }
.hero p { margin: .55rem 0 0; color: #edfdfa; font-size: 1.05rem; }
[data-testid="stMetric"] {
    padding: 1rem 1.1rem;
    border: 1px solid rgba(108, 99, 255, 0.13);
    border-radius: 18px;
    background: rgba(255, 255, 255, 0.82);
    box-shadow: 0 7px 22px rgba(57, 65, 120, 0.07);
}
[data-testid="stMetricLabel"] { color: #5d6380; }
[data-testid="stMetricValue"] { color: #5146c8; }
[data-baseweb="tab-list"] { gap: .55rem; }
[data-baseweb="tab"] {
    padding: .65rem 1rem;
    border-radius: 12px 12px 0 0;
    background: rgba(108, 99, 255, 0.07);
}
[data-baseweb="tab"][aria-selected="true"] {
    color: #5146c8;
    background: white;
}
[data-testid="stImage"] img {
    border-radius: 14px;
    box-shadow: 0 6px 18px rgba(35, 44, 90, 0.12);
}
div[data-testid="stAlert"] { border-radius: 14px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_split():
    return load_split()


@st.cache_resource
def get_service(n, k, metric, prep):
    return RecognitionService(get_split(), n, k, metric, prep)


@st.cache_data
def get_eval(n, k, metric, prep):
    return get_service(n, k, metric, prep).evaluation()


best = best_config()
split = get_split()

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Model Configuration")
n = st.sidebar.selectbox("PCA Components", config.PCA_GRID, index=config.PCA_GRID.index(best["pca_components"]))
k = st.sidebar.selectbox("Number of Neighbors", config.K_GRID, index=config.K_GRID.index(best["k"]))
metric = st.sidebar.selectbox("Distance Metric", ["Euclidean", "Cosine"],
                              index=["euclidean", "cosine"].index(best["metric"])).lower()
prep = st.sidebar.selectbox("Preprocessing", config.PREPROCESSING_GRID,
                            index=config.PREPROCESSING_GRID.index(best["preprocessing"]))

with st.spinner("Training PCA + calibrating threshold..."):
    service = get_service(n, k, metric, prep)

cal = service.calibrated_threshold
lo, hi = service.model.val_distance_range_
use_cal = st.sidebar.checkbox("Use calibrated threshold", value=True,
                              help="Calibrated on validation data (EER point).")
if use_cal:
    threshold = cal
else:
    threshold = st.sidebar.slider("Unknown Face Threshold (max distance to accept)",
                                  0.0, float(hi * 1.2), float(cal), step=float(hi / 200),
                                  key=f"thr-{n}-{k}-{metric}-{prep}")
detect = st.sidebar.checkbox("Run face detection (Haar cascade)", value=False,
                             help="Turn on for photos with background. ORL-style cropped faces don't need it.")

st.sidebar.markdown(f"""**Selected configuration**
- PCA: {n} components ({service.model.pca_.variance_kept(n):.1%} variance)
- KNN: {k} neighbor(s)
- Metric: {metric.title()}
- Preprocessing: {prep}
- Threshold: {threshold:.3f} (calibrated {cal:.3f})""")

st.markdown("""
<div class="hero">
    <div class="hero-kicker">Computer vision · PCA + KNN</div>
    <h1>Eigenfaces Face Recognition</h1>
    <p>Explore face matching, tune the model, and evaluate open-set recognition.</p>
</div>
""", unsafe_allow_html=True)
tab_rec, tab_eval = st.tabs(["Recognition", "Evaluation Dashboard"])

# ------------------------------------------------------------------ recognition
with tab_rec:
    left, right = st.columns([1, 2])
    with left:
        source = st.radio("Image source", ["Upload image", "Sample: known person (test)",
                                           "Sample: unknown person"], horizontal=False)
        gray, truth = None, None
        if source == "Upload image":
            up = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "pgm", "bmp"])
            if up:
                arr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
                gray = arr
        else:
            pool, ys = ((split.x_test_known, split.y_test_known) if "known" in source and "unknown" not in source
                        else (split.x_test_unknown, split.y_test_unknown))
            i = st.slider("Sample index", 0, len(pool) - 1, 0)
            gray, truth = pool[i], int(ys[i])

    if gray is None:
        right.info("Upload a face image or pick a sample to start.")
    else:
        r = service.recognize(gray, threshold, detect=detect)
        with left:
            st.image(r["annotated"], caption="Input" + (" (face detected)" if detect and r["face_found"] else ""))
            if detect and not r["face_found"]:
                st.warning(
                    "No face detected. The whole image was used; try a clear, front-facing "
                    "photo with good lighting, or turn detection off for an already-cropped face."
                )
        with right:
            if r["is_known"]:
                st.success(f"Predicted person: **s{r['predicted']}**")
            else:
                st.error(f"Unknown person (closest guess s{r['best_guess']} is too far)")
            if truth is not None:
                st.caption(f"Ground truth: s{truth}" + (" (not in gallery)" if "unknown" in source else ""))
            c1, c2, c3 = st.columns(3)
            c1.metric(f"{metric.title()} distance", f"{r['distance']:.4f}")
            c2.metric("Threshold", f"{r['threshold']:.4f}")
            c3.metric("Similarity", f"{r['similarity']:.3f}")

            a, b = st.columns(2)
            a.image(r["face"], caption="Face (112x92)", width=150)
            b.image(r["preprocessed"], caption=f"Preprocessed: {prep}", width=150)

            st.subheader("Nearest matching faces")
            cols = st.columns(len(r["neighbors"]))
            for col, nb in zip(cols, r["neighbors"]):
                col.image(nb["image"], caption=f"s{nb['label']} - d={nb['distance']:.3f}")

            with st.expander("PCA walkthrough for this image"):
                pca = service.model.pca_
                input_vector = r["preprocessed"].astype(np.float64).ravel() / 255.0
                centered = input_vector - pca.mean_
                projection = np.asarray(r["projection"])
                reconstruction = pca.inverse_transform(projection.reshape(1, -1))[0]
                effective_components = projection.size
                image_shape = (config.IMG_H, config.IMG_W)

                st.markdown("#### Step 1 · Prepare the face")
                st.caption(
                    "The face sent to the model is resized/cropped, then the selected "
                    f"preprocessing ({prep}) is applied."
                )
                step1a, step1b = st.columns(2)
                step1a.image(r["face"], caption="Face used by the model")
                step1b.image(r["preprocessed"], caption=f"Preprocessed: {prep}")

                st.markdown("#### Step 2 · Subtract the training mean")
                st.caption(
                    "PCA centers the image by subtracting the average training face. "
                    "The heatmap shows pixel differences from that mean."
                )
                step2a, step2b = st.columns(2)
                mean_face = np.clip(pca.mean_.reshape(image_shape) * 255, 0, 255).astype(np.uint8)
                step2a.image(mean_face, caption="Mean training face")
                centered_fig, centered_ax = plt.subplots(figsize=(3.2, 3.2))
                centered_ax.imshow(centered.reshape(image_shape), cmap="coolwarm", vmin=-0.5, vmax=0.5)
                centered_ax.set_title("Centered face")
                centered_ax.axis("off")
                step2b.pyplot(centered_fig, clear_figure=True)

                st.markdown("#### Step 3 · Project onto eigenfaces")
                variance = pca.variance_kept(effective_components)
                st.caption(
                    f"The image is represented by {effective_components} available PCA "
                    f"components ({variance:.1%} of training variance retained). "
                    "Bars show the first 10 component scores."
                )
                score_count = min(10, effective_components)
                score_fig, score_ax = plt.subplots(figsize=(7, 2.5))
                score_ax.bar(
                    [f"PC{i + 1}" for i in range(score_count)],
                    projection[:score_count],
                    color=["#6257D9" if value >= 0 else "#17A995"
                           for value in projection[:score_count]],
                )
                score_ax.set_ylabel("Projection score")
                score_ax.axhline(0, color="#64748b", linewidth=0.8)
                st.pyplot(score_fig, clear_figure=True)

                st.markdown("#### Step 4 · Reconstruct from the selected components")
                st.caption(
                    "PCA rebuilds an approximation using the selected eigenfaces. "
                    "With fewer components, fine detail is lost."
                )
                reconstructed_face = np.clip(reconstruction.reshape(image_shape) * 255, 0, 255).astype(np.uint8)
                step4a, step4b = st.columns(2)
                step4a.image(r["preprocessed"], caption="Input to PCA")
                step4b.image(reconstructed_face, caption="PCA reconstruction")

# ------------------------------------------------------------------ dashboard
with tab_eval:
    ev = get_eval(n, k, metric, prep)
    st.caption("Metrics for the *current sidebar configuration*. Threshold = calibrated EER threshold "
               "from the validation set; test numbers use only unseen images / unseen people.")
    t = ev["test"]
    thr = cal
    known_ok = t["d_known"] <= thr
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Closed-set accuracy", f"{t['accuracy']:.1%}")
    m2.metric("AUC (test)", f"{t['auc']:.3f}")
    m3.metric("EER (test)", f"{t['eer']:.1%}")
    m4.metric("FAR @ threshold", f"{(t['d_unknown'] <= thr).mean():.1%}")
    m5.metric("FRR @ threshold", f"{(~known_ok).mean():.1%}")

    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 4))
    for part, ls in (("val", "--"), ("test", "-")):
        ax.plot(*ev[part]["roc"], ls, label=f"{part} (AUC={ev[part]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], ":", c="gray"); ax.set(xlabel="FAR", ylabel="TAR", title="ROC"); ax.legend()
    c1.pyplot(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    tt, fa, fr = t["curve"]
    ax.plot(tt, fa, label="FAR"); ax.plot(tt, fr, label="FRR"); ax.axvline(thr, ls="--", c="k")
    ax.set(xlabel="distance threshold", title="FAR / FRR (test)"); ax.legend()
    c2.pyplot(fig)

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(t["d_known"], bins=25, alpha=.6, label="known people")
    ax.hist(t["d_unknown"], bins=25, alpha=.6, label="unknown people")
    ax.axvline(thr, ls="--", c="k"); ax.set(title="Nearest-neighbor distance distribution (test)"); ax.legend()
    st.pyplot(fig)

    st.subheader("Hyperparameter tuning results (validation)")
    p = config.RESULTS_DIR / "tuning_results.csv"
    if p.exists():
        st.dataframe(pd.read_csv(p), width='stretch', height=300)
    else:
        st.info("Run `python scripts/tune.py` to generate tuning results.")
    for name, title in (("confusion_matrix.png", "Confusion matrix"), ("error_examples.png", "Error examples"),
                        ("preprocessing_comparison.png", "Preprocessing comparison")):
        f = config.RESULTS_DIR / name
        if f.exists():
            st.subheader(title); st.image(str(f))
