import os
import shutil

src1_img = "training/images"
src1_mask = "training/groundtruth"

src2_img = "training/images_generated"
src2_mask = "training/groundtruth_generated"

dst_img = "dataset/images"
dst_mask = "dataset/masks"

os.makedirs(dst_img, exist_ok=True)
os.makedirs(dst_mask, exist_ok=True)


def copy_files(src_img, src_mask):
    for file in os.listdir(src_img):
        img_path = os.path.join(src_img, file)
        mask_path = os.path.join(src_mask, file)

        if os.path.exists(mask_path):
            shutil.copy(img_path, os.path.join(dst_img, file))
            shutil.copy(mask_path, os.path.join(dst_mask, file))
        else:
            print("Missing mask:", file)


copy_files(src1_img, src1_mask)
copy_files(src2_img, src2_mask)

print("Dataset merged successfully!")
