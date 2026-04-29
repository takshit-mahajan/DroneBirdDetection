# file name: check_empty_labels.py

import os

dataset_path = "../dataset"
folders = ["train", "valid", "test"]

for folder in folders:
    label_path = os.path.join(dataset_path, folder, "labels")

    empty_count = 0

    for file in os.listdir(label_path):
        file_path = os.path.join(label_path, file)

        if os.path.isfile(file_path) and os.path.getsize(file_path) == 0:
            empty_count += 1

    print(f"{folder.upper()} FOLDER")
    print("Empty Labels:", empty_count)
    print("-" * 25)