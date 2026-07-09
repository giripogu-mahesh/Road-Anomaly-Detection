import os
import random
import shutil

# Source folder (test images)
source_folder = r"dataset\RDD_SPLIT\test\images"

# Destination folder
destination_folder = r"sample_test_30"

# Number of images to copy
num_images = 30

# Create destination folder if it doesn't exist
os.makedirs(destination_folder, exist_ok=True)

# Get all image files
image_files = [
    f for f in os.listdir(source_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

# Randomly select images
selected_images = random.sample(image_files, num_images)

# Copy images
for image in selected_images:
    shutil.copy(
        os.path.join(source_folder, image),
        os.path.join(destination_folder, image)
    )

print(f"Copied {num_images} images to '{destination_folder}'")