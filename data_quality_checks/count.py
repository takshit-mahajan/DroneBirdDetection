import os

dataset_path = "../dataset"
folders = ["train", "valid", "test"]

for folder in folders:
    image_path = os.path.join(dataset_path, folder, "images")
    label_path = os.path.join(dataset_path, folder, "labels")

    image_count = len(os.listdir(image_path))
    label_count = len(os.listdir(label_path))

    print(f"{folder.upper()} FOLDER")
    print("Images:", image_count)
    print("Labels:", label_count)
    print("-" * 25)
    