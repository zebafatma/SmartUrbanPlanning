from model.unet import unet_model
from utils.data_loader import load_dataset

X, y = load_dataset("dataset/images", "dataset/masks")

print("Data shape:", X.shape, y.shape)

model = unet_model()
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.fit(X, y, epochs=40, batch_size=8, validation_split=0.1)

model.save("road_model.h5")