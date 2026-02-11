import os
import shutil
import random

# Define paths
base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, 'dataset', 'Training')
sample_data_dir = os.path.join(base_dir, 'sample_data')

# Classes to process
classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

def create_sample_data():
    # Create sample_data directory if it doesn't exist
    if os.path.exists(sample_data_dir):
        shutil.rmtree(sample_data_dir)
    os.makedirs(sample_data_dir)
    
    print(f"Created directory: {sample_data_dir}")

    for class_name in classes:
        source_class_dir = os.path.join(dataset_dir, class_name)
        dest_class_dir = os.path.join(sample_data_dir, class_name)
        
        if not os.path.exists(source_class_dir):
            print(f"Warning: Source directory not found: {source_class_dir}")
            continue
            
        os.makedirs(dest_class_dir)
        
        # Get list of files
        files = [f for f in os.listdir(source_class_dir) if os.path.isfile(os.path.join(source_class_dir, f))]
        
        # Select 4 images
        selected_files = files[:4] # Just take the first 4 for consistency, or use random.sample(files, 4)
        
        print(f"Processing class '{class_name}': Copied {len(selected_files)} images.")
        
        for file_name in selected_files:
            shutil.copy(os.path.join(source_class_dir, file_name), os.path.join(dest_class_dir, file_name))

    print("\nSample data extraction complete!")

if __name__ == "__main__":
    create_sample_data()
