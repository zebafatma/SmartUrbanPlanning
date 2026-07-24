import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("road_model.h5")

st.title("AI-Based Urban Planning System")
st.write("Upload a satellite image to detect roads")

# Upload image
uploaded_file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
st.subheader("Sensor Input (Traffic Simulation)")

traffic_level = st.slider(
    "Traffic Level (Vehicles per minute)",
    min_value=0,
    max_value=100,
    value=30
)

if uploaded_file is not None:
    # Convert file to OpenCV format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    # Show original
    st.subheader("Original Image")
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_column_width=True)

    # Preprocess
    img_resized = cv2.resize(img, (256, 256)) / 255.0

    # Predict
    pred = model.predict(np.expand_dims(img_resized, axis=0))[0]

    # Threshold (same as your test.py)
    binary_mask = (pred > 0.8).astype(np.uint8) * 255

    # Resize mask to original image size
    binary_mask = cv2.resize(binary_mask, (img.shape[1], img.shape[0]))

    # Morphological cleaning
    kernel = np.ones((3,3), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

    # Overlay
    overlay = img.copy()
    overlay[binary_mask == 255] = [0, 255, 0]

    # 🔥 ROAD DENSITY CALCULATION
    road_pixels = np.sum(binary_mask == 255)
    total_pixels = binary_mask.size

    density = road_pixels / total_pixels
    traffic_density = traffic_level / 100
    combined_score = (density * 0.6) + (traffic_density * 0.4)
    # Show results
    st.subheader("Binary Road Mask")
    st.image(binary_mask, use_column_width=True)

    st.subheader("Overlay Output")
    st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), use_column_width=True)
    # 🔥 DECISION MAKING
    if combined_score > 0.5:
        result = "Highly Developed but Congested Area"
    elif combined_score > 0.3:
        result = "Moderately Developed Area"
    else:
        result = "Underdeveloped Area"

    st.subheader("Analysis")
    st.write(f"Road Density: {density:.2f}")
    st.write(f"Area Status: {result}")
    st.subheader("Smart Urban Analysis")
    st.write(f"Road Density: {density:.2f}")
    st.write(f"Traffic Density: {traffic_density:.2f}")
    st.write(f"Combined Score: {combined_score:.2f}")
    st.write(f"Final Area Status: {result}")