# file name: check_duplicate_images.py

import os
import hashlib

dataset_path = "../dataset"
folders = ["train", "valid", "test"]

def get_hash(file_path):
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

for folder in folders:
    image_path = os.path.join(dataset_path, folder, "images")

    hashes = {}
    duplicate_count = 0

    print(f"{folder.upper()} FOLDER")

    for file in os.listdir(image_path):
        file_path = os.path.join(image_path, file)

        if os.path.isfile(file_path):
            file_hash = get_hash(file_path)

            if file_hash in hashes:
                print(file, "is duplicate of", hashes[file_hash])
                duplicate_count += 1
            else:
                hashes[file_hash] = file

    print("Total Duplicate Images:", duplicate_count)
    print("-" * 25)