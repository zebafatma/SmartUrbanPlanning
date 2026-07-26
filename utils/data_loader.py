import os

import numpy as np

from utils.preprocessing import load_image, load_mask


def load_dataset(img_dir, mask_dir):
    images = []
    masks = []

    files = os.listdir(img_dir)

    for file in files:
        img_path = os.path.join(img_dir, file)
        mask_path = os.path.join(mask_dir, file)

        if os.path.exists(mask_path):
            images.append(load_image(img_path))
            masks.append(load_mask(mask_path))

    return np.array(images), np.array(masks)
