from pathlib import Path

labels_path = Path("dataset/RDD_SPLIT/train/labels")

for label_file in labels_path.glob("*.txt"):

    with open(label_file, "r") as file:

        for line in file:

            class_id = int(line.split()[0])

            if class_id == 3:
                print("Found:", label_file.name)
                print(line)
                exit()