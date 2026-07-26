import os

import cv2
import matplotlib.pyplot as plt


def create_overlay(original, mask):
    """
    Create an overlay by highlighting detected roads in red.
    """

    resized_mask = cv2.resize(mask.squeeze(), (original.shape[1], original.shape[0]))

    overlay = original.copy()

    # Highlight road pixels in red (BGR)
    overlay[resized_mask == 1] = [0, 0, 255]

    return overlay


def save_results(mask, overlay):
    """
    Save predicted mask and overlay images.
    """

    os.makedirs("outputs/predictions", exist_ok=True)
    os.makedirs("outputs/overlays", exist_ok=True)

    mask_image = mask.squeeze() * 255

    cv2.imwrite(
        "outputs/predictions/predicted_mask.png",
        mask_image,
    )

    cv2.imwrite(
        "outputs/overlays/overlay.png",
        overlay,
    )

    print("\nResults saved successfully!")
    print("Prediction : outputs/predictions/predicted_mask.png")
    print("Overlay    : outputs/overlays/overlay.png")


def display_results(original, mask, overlay):
    """
    Display original image, predicted mask and overlay.
    """

    plt.figure(figsize=(15, 5))

    # Original Image
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    # Predicted Mask
    plt.subplot(1, 3, 2)
    plt.imshow(mask.squeeze(), cmap="gray")
    plt.title("Predicted Road Mask")
    plt.axis("off")

    # Overlay
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title("Road Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
