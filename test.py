import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("road_model.h5")

# Correct path based on your structure
img_path = "test_set_images/test_1/test_1.png"

# Read image
img = cv2.imread(img_path)

# Safety check
if img is None:
    print("❌ Image not found. Check path.")
    exit()

# Resize + normalize
img_resized = cv2.resize(img, (256, 256)) / 255.0

# Predict
pred = model.predict(np.expand_dims(img_resized, axis=0))[0]

# Convert prediction to binary (clean roads)
binary_mask = (pred > 0.8).astype(np.uint8) * 255

binary_mask = cv2.resize(binary_mask, (img.shape[1], img.shape[0]))
# Remove small noise using morphology
kernel = np.ones((3, 3), np.uint8)
binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)


# Overlay roads on original image
overlay = img.copy()
overlay[binary_mask.squeeze() == 255] = [0, 255, 0]

# Show outputs
cv2.imshow("Original Image", img)
cv2.imshow("Binary Roads", binary_mask)
cv2.imshow("Overlay Output", overlay)

cv2.waitKey(0)
cv2.destroyAllWindows()
