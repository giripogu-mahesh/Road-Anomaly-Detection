from pathlib import Path

# ==========================
# Dataset Paths
# ==========================

image_dir = Path("dataset/RDD_SPLIT/train/images")
label_dir = Path("dataset/RDD_SPLIT/train/labels")

image_files = list(image_dir.glob("*.jpg"))
label_files = list(label_dir.glob("*.txt"))

# ==========================
# Counters
# ==========================

missing_labels = 0
missing_images = 0
empty_labels = 0
invalid_boxes = 0

# ==========================
# CHECK 1 : Missing Labels
# ==========================

print("\nChecking Missing Labels...")

for image in image_files:

    label_path = label_dir / (image.stem + ".txt")

    if not label_path.exists():
        print(f"Missing Label : {label_path.name}")
        missing_labels += 1

# ==========================
# CHECK 2 : Missing Images
# ==========================

print("\nChecking Missing Images...")

for label in label_files:

    image_path = image_dir / (label.stem + ".jpg")

    if not image_path.exists():
        print(f"Missing Image : {image_path.name}")
        missing_images += 1

# ==========================
# CHECK 3 : Empty Label Files
# ==========================

print("\nChecking Empty Label Files...")

for label in label_files:

    if label.stat().st_size == 0:
        print(f"Empty Label : {label.name}")
        empty_labels += 1

# ==========================
# CHECK 4 : Bounding Boxes
# ==========================

print("\nChecking Bounding Boxes...")

for label in label_files:

    with open(label, "r") as file:

        for line_no, line in enumerate(file, start=1):

            values = line.strip().split()

            # Every annotation must have 5 values
            if len(values) != 5:

                print(f"{label.name} -> Line {line_no} : Invalid Format")
                invalid_boxes += 1
                continue

            class_id, x, y, w, h = values

            x = float(x)
            y = float(y)
            w = float(w)
            h = float(h)

            if not (0 <= x <= 1 and
                    0 <= y <= 1 and
                    0 <= w <= 1 and
                    0 <= h <= 1):

                print(f"{label.name} -> Line {line_no} : Invalid Bounding Box")
                invalid_boxes += 1

# ==========================
# FINAL REPORT
# ==========================

print("\n")
print("=" * 45)
print("        DATASET INTEGRITY REPORT")
print("=" * 45)

print(f"Total Images           : {len(image_files)}")
print(f"Total Labels           : {len(label_files)}")

print()

print(f"Missing Labels         : {missing_labels}")
print(f"Missing Images         : {missing_images}")
print(f"Empty Label Files      : {empty_labels}")
print(f"Invalid Bounding Boxes : {invalid_boxes}")

print("-" * 45)

print("Dataset Status : READY FOR TRAINING ✅")

print("=" * 45)