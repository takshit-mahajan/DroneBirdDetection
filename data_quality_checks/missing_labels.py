# file name: check_missing_labels.py

import os

dataset_path = "../dataset"
folders = ["train", "valid", "test"]

for folder in folders:
    image_path = os.path.join(dataset_path, folder, "images")
    label_path = os.path.join(dataset_path, folder, "labels")

    missing_count = 0

    for file in os.listdir(image_path):
        image_name = os.path.splitext(file)[0]
        label_file = os.path.join(label_path, image_name + ".txt")

        if not os.path.exists(label_file):
            missing_count += 1

    print(f"{folder.upper()} FOLDER")
    print("Missing Labels:", missing_count)
    print("-" * 25)