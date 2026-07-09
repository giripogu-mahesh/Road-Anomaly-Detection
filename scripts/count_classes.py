from pathlib import Path

# Path to the training label files
labels_path = Path("dataset/RDD_SPLIT/train/labels")

# Dictionary to store class counts
class_counts = {}

# Get all .txt label files
label_files = list(labels_path.glob("*.txt"))

print("=" * 50)
print("RDD2022 TRAIN DATASET ANALYSIS")
print("=" * 50)

print(f"\nTotal Label Files : {len(label_files)}")

# Read every label file
for label_file in label_files:

    with open(label_file, "r") as file:

        # Read every line (every object)
        for line in file:

            # Remove extra spaces and split the line
            values = line.strip().split()

            # Skip empty lines
            if len(values) == 0:
                continue

            # First value is the class ID
            class_id = int(values[0])

            # If class is seen for the first time
            if class_id not in class_counts:
                class_counts[class_id] = 0

            # Increase count
            class_counts[class_id] += 1
class_names = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Other Corruption",
    4: "Pothole"
}
# ----------------------------------------
# Print Results
# ----------------------------------------

print("\nClass-wise Object Count")
print("-" * 30)

total_objects = 0

for class_id in sorted(class_counts.keys()):
    count = class_counts[class_id]
    total_objects += count
    print(f"Class {class_id} {class_names[class_id]} : {count}")

print("-" * 30)
print(f"Total Objects : {total_objects}")