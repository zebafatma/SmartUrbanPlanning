import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

from utils.analysis import analyze_mask
from utils.metrics import bce_dice_loss, dice_coefficient, dice_loss, iou_metric
from utils.preprocessing import load_image
from utils.recommendations import generate_recommendations
from utils.report import generate_report
from utils.visualizations import create_overlay, display_results, save_results

# ---------------------------------------
# Load Trained Model
# ---------------------------------------

MODEL_PATH = "best_model.keras"


@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "dice_coefficient": dice_coefficient,
            "dice_loss": dice_loss,
            "bce_dice_loss": bce_dice_loss,
            "iou_metric": iou_metric,
        },
    )


model = load_trained_model()

print("Model loaded successfully!")

# ---------------------------------------
# Prediction Function
# ---------------------------------------


def predict(image_path):
    """
    Predict road segmentation mask for an input image.
    """

    original = cv2.imread(image_path)

    if original is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = load_image(image_path)
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)[0]

    mask = (prediction > 0.5).astype(np.uint8)

    return original, mask


# ---------------------------------------
# Main
# ---------------------------------------

if __name__ == "__main__":

    image_path = input("Enter image path: ").strip()

    # Prediction
    original, mask = predict(image_path)

    # Visualization
    overlay = create_overlay(original, mask)
    save_results(mask, overlay)
    display_results(original, mask, overlay)

    # Analysis
    analysis = analyze_mask(mask)

    print("\n========== Road Analysis ==========")
    print(f"Road Coverage       : {analysis['road_percentage']}%")
    print(f"Background Coverage : {analysis['background_percentage']}%")

    # Recommendations
    traffic_density = int(input("Enter Traffic Density (0-100): "))

    recommendations = generate_recommendations(
        analysis,
        traffic_density
    )

    print("\n====== Urban Planning Recommendations ======")

    for i, recommendation in enumerate(recommendations, start=1):
        print(f"{i}. {recommendation}")

    # Report
    report_path = generate_report(
        image_path,
        analysis,
        traffic_density,
        recommendations,
    )

    print("\nPrediction completed successfully!")

    print("\nGenerated Files")
    print("-------------------------------")
    print("Prediction Mask : outputs/predictions/predicted_mask.png")
    print("Overlay Image   : outputs/overlays/overlay.png")
    print(f"Report          : {report_path}")
