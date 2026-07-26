import os
import tempfile

import cv2
import matplotlib.pyplot as plt
import streamlit as st

from predict import predict
from utils.analysis import analyze_mask
from utils.recommendations import generate_recommendations
from utils.report import generate_report
from utils.visualizations import save_results

# --------------------------------------------------
# Page Config
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Urban Planning using AI",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# Custom CSS
# --------------------------------------------------

st.markdown(
    """
<style>

.main{
    background-color:#F5F7FB;
}

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

/* Header */
.title{
    font-size:42px;
    font-weight:bold;
    color:#1f3c88;
    text-align:center;
}

.subtitle{
    text-align:center;
    font-size:18px;
    color:#555;
    margin-bottom:25px;
}

/* Cards */

.card{
background:white;
padding:20px;
border-radius:15px;
box-shadow:0px 4px 12px rgba(0,0,0,0.12);
margin-bottom:20px;
transition:0.3s;
}

.card:hover{
transform:translateY(-5px);
box-shadow:0px 10px 20px rgba(0,0,0,0.15);
}

/* Recommendation Card */

.recommend{
    background:#ffffff;
    color:#222222;
    padding:18px;
    border-left:8px solid #1f77b4;
    border-radius:10px;
    margin-bottom:15px;
    box-shadow:0px 2px 8px rgba(0,0,0,0.1);
    font-size:18px;
    font-weight:500;
}

/* Image */

.image-card{
background:white;
padding:15px;
border-radius:15px;
box-shadow:0px 4px 12px rgba(0,0,0,0.12);
}

/* Footer */

.footer{
text-align:center;
font-size:15px;
color:gray;
margin-top:40px;
}

</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    """
<div class="title">
🛰️ Smart Urban Planning using AI
</div>

<div class="subtitle">
AI-powered Road Segmentation and Urban Infrastructure Analysis
</div>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("⚙️ Settings")

threshold = st.sidebar.slider(
    "Prediction Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05
)

overlay_opacity = st.sidebar.slider(
    "Overlay Opacity", min_value=0.20, max_value=1.00, value=0.70, step=0.05
)

road_color = st.sidebar.selectbox(
    "Road Highlight Color", ["Red", "Green", "Blue", "Yellow"]
)

traffic_density = st.sidebar.slider(
    "🚗 Traffic Density (%)",
    min_value=0,
    max_value=100,
    value=50,
    step=5,
    help="Simulated traffic density used for urban planning recommendations."
)

st.sidebar.markdown("---")

st.sidebar.info("""
### About

This application uses a U-Net Deep Learning Model
to detect roads from satellite images.

The road analysis is combined with a
user-provided traffic density parameter
to generate urban planning recommendations.
""")

# --------------------------------------------------
# Helper Function
# --------------------------------------------------


def color_to_bgr(color):

    colors = {
        "Red": (0, 0, 255),
        "Green": (0, 255, 0),
        "Blue": (255, 0, 0),
        "Yellow": (0, 255, 255),
    }

    return colors[color]


uploaded_file = st.file_uploader(
    "📤 Upload a Satellite Image", type=["png", "jpg", "jpeg"]
)

# --------------------------------------------------
# Prediction
# --------------------------------------------------

if uploaded_file is not None:

    # Save uploaded image temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp:
        temp.write(uploaded_file.read())
        image_path = temp.name

    with st.spinner("🤖 AI is analyzing the satellite image..."):

        # Prediction
        original, mask = predict(image_path)

        # --------------------------------------------
        # Create Interactive Overlay
        # --------------------------------------------

        overlay = original.copy()

        resized_mask = cv2.resize(
            mask.squeeze(), (original.shape[1], original.shape[0])
        )

        road_bgr = color_to_bgr(road_color)

        colored_layer = overlay.copy()
        colored_layer[resized_mask == 1] = road_bgr

        overlay = cv2.addWeighted(
            original, 1 - overlay_opacity, colored_layer, overlay_opacity, 0
        )

        save_results(mask, overlay)

        # --------------------------------------------
        # Analysis
        # --------------------------------------------

        analysis = analyze_mask(mask)

        recommendations = generate_recommendations(analysis, traffic_density)

    st.success("✅ Analysis Completed Successfully!")

    st.markdown("---")

    # --------------------------------------------------
    # Image Display
    # --------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("<div class='image-card'>", unsafe_allow_html=True)

        st.subheader("🛰️ Original")

        st.image(
            cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
            use_container_width=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:

        st.markdown("<div class='image-card'>", unsafe_allow_html=True)

        st.subheader("🛣️ Predicted Mask")

        st.image(
            mask.squeeze() * 255,
            use_container_width=True,
            clamp=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with col3:

        st.markdown("<div class='image-card'>", unsafe_allow_html=True)

        st.subheader("🎨 Overlay")

        st.image(
            cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
            use_container_width=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    # --------------------------------------------------
    # Dashboard
    # --------------------------------------------------

    st.markdown("## 📊 Road Analysis Dashboard")

    road = analysis["road_percentage"]
    background = analysis["background_percentage"]

    # ---------------- KPI Cards ----------------

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.markdown(
            f"""
        <div class="card">
            <h3 style="text-align:center;">🛣️ Road Coverage</h3>
            <h1 style="text-align:center;color:#1f77b4;">
                {road:.2f}%
            </h1>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with metric2:
        st.markdown(
            f"""
        <div class="card">
            <h3 style="text-align:center;">🌍 Background Coverage</h3>
            <h1 style="text-align:center;color:#28a745;">
                {background:.2f}%
            </h1>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with metric3:
        st.markdown(
            f"""
            <div class="card">
                <h3 style="text-align:center;">🚗 Traffic Density</h3>
                <h1 style="text-align:center;color:#ff9800;">
                    {traffic_density}%
                </h1>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Road Coverage")

    st.progress(int(road))

    st.write(f"**Road Coverage:** {road:.2f}%")

    st.markdown("### Background Coverage")

    st.progress(int(background))

    st.write(f"**Background Coverage:** {background:.2f}%")

    st.markdown("### Traffic Density")

    st.progress(traffic_density)

    st.write(f"**Traffic Density:** {traffic_density}%")

    st.markdown("---")

    # ---------------- Pie Chart ----------------

    left, right = st.columns([1, 1])

    with left:

        fig, ax = plt.subplots(figsize=(5, 5))

        ax.pie(
            [road, background],
            labels=["Road", "Background"],
            autopct="%1.1f%%",
            startangle=90,
        )

        ax.set_title("Land Distribution")

        st.pyplot(fig)

    with right:

        st.markdown(
            """
        <div class="card">
        <h3>📌 Analysis Summary</h3>
        """,
            unsafe_allow_html=True,
        )

        if road < 10:
            if traffic_density >= 70:
                st.error(
                    "Low road coverage with high traffic density detected. Road expansion should be considered."
                )

            else:
                st.warning(
                    "Low road coverage detected. Additional transportation infrastructure may be required."
                )

        elif road < 30:
            if traffic_density >= 70:
                st.warning(
                    "Moderate road coverage with heavy traffic. Traffic optimization is recommended."
                )

            else:
                st.success(
                    "Road infrastructure appears balanced for the current traffic demand."
                )

        else:
            if traffic_density >= 70:
                st.info(
                    "Extensive road network detected, but traffic demand is high. Focus on congestion management."
                )

            else:
                st.success(
                    "Road infrastructure sufficiently supports the current traffic demand."
                )

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    # --------------------------------------------------
    # Recommendations
    # --------------------------------------------------

    st.markdown("## 💡 Urban Planning Recommendations")

    for recommendation in recommendations:

        st.markdown(
            f"""
        <div class="recommend">
            ✅ {recommendation}
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # --------------------------------------------------
    # Generate Report
    # --------------------------------------------------

    report_path = generate_report(
        image_path,
        analysis,
        traffic_density,
        recommendations,
    )

    st.markdown("## 📥 Downloads")

    col1, col2, col3 = st.columns(3)

    with col1, open(
        "outputs/predictions/predicted_mask.png",
        "rb",
    ) as file:

        st.download_button(
            "⬇ Download Mask",
            file,
            file_name="predicted_mask.png",
        )

    with col2, open(
        "outputs/overlays/overlay.png",
        "rb",
    ) as file:

        st.download_button(
            "⬇ Download Overlay",
            file,
            file_name="overlay.png",
        )

    with col3, open(
        report_path,
        "rb",
    ) as file:

        st.download_button(
            "⬇ Download Report",
            file,
            file_name="analysis_report.txt",
        )

    st.success("🎉 Prediction completed successfully!")

    os.remove(image_path)

# --------------------------------------------------
# Project Information
# --------------------------------------------------

with st.expander("ℹ️ About This Project"):

    st.markdown("""
### 🛰️ Smart Urban Planning using AI

This application uses a **U-Net Deep Learning Model** to perform **road segmentation**
on satellite imagery.

### Workflow

1. Upload a satellite image.
2. The trained U-Net model predicts the road mask.
3. Road coverage is calculated.
4. User provides simulated traffic density.
5. AI combines both inputs to generate urban planning recommendations.
6. Results can be downloaded as:
   - Predicted Mask
   - Overlay Image
   - Analysis Report

---

### Technologies Used

- Python
- TensorFlow / Keras
- U-Net
- OpenCV
- NumPy
- Matplotlib
- Streamlit

---

### Model

Binary Semantic Segmentation

Input:
- 256 × 256 RGB Satellite Image

Output:
- Binary Road Mask
""")

# --------------------------------------------------
# How It Works
# --------------------------------------------------

st.markdown("---")

st.subheader("⚙️ AI Workflow")

flow_col1, flow_col2, flow_col3, flow_col4, flow_col5, flow_clo6 = st.columns(6)

with flow_col1:
    st.markdown("""
### 📤

Upload

Satellite Image
""")

with flow_col2:
    st.markdown("""
### 🧠

U-Net

Prediction
""")

with flow_col3:
    st.markdown("""
### 🛣️

Road

Segmentation
""")

with flow_col4:
    st.markdown("""
### 🚗

Traffic

Density Input
""")

with flow_col5:
    st.markdown("""
### 📊

Combined

Analysis
""")

with flow_col5:
    st.markdown("""
### 💡

Urban Planning

Recommendations
""")

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
<div class="footer">

<h3>🛰️ Smart Urban Planning using AI</h3>

Developed as a Deep Learning Project using
TensorFlow, U-Net, OpenCV and Streamlit.

</div>
""",
    unsafe_allow_html=True,
)
