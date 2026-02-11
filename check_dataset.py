import os

dataset_dir = "dataset/Training"
classes = ["glioma", "meningioma", "notumor", "pituitary"]

total_images = 0
class_counts = {}

if not os.path.exists(dataset_dir):
    print(f"Dataset directory '{dataset_dir}' not found.")
else:
    for cls in classes:
        cls_path = os.path.join(dataset_dir, cls)
        if os.path.exists(cls_path):
            count = len(os.listdir(cls_path))
            class_counts[cls] = count
            total_images += count
        else:
            class_counts[cls] = 0

    print(f"Total images: {total_images}")
    print("Class counts:", class_counts)

    if total_images > 0:
        print("\nSuggested Class Weights (heuristic: total / (n_classes * count)):")
        for cls, count in class_counts.items():
            if count > 0:
                weight = total_images / (len(classes) * count)
                print(f"  {cls}: {weight:.4f}")
