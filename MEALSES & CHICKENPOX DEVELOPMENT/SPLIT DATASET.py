import os
import shutil
from sklearn.model_selection import train_test_split

# --- CONFIGURATION - DEFINE YOUR PATHS HERE ---
original_dataset_dir = r"C:\Users\eloan\PycharmProjects\pythonProject2\MEALSES & CHICKENPOX DEVELOPMENT\DATASETS"  # Path to your original dataset with 3 folders
base_dir = r"C:\Users\eloan\PycharmProjects\pythonProject2\MEALSES & CHICKENPOX DEVELOPMENT\Split_Dataset"  # Path where the new split dataset will be created

# Define the ratios for splitting (must add up to 1.0)
train_ratio = 0.70
validation_ratio = 0.15
test_ratio = 0.15

# Create the base directory and subdirectories
os.makedirs(base_dir, exist_ok=True)
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
test_dir = os.path.join(base_dir, 'test')

# Create class subdirectories inside train, val, test
class_names = ['Chickenpox', 'Measles', 'Healthy_Or_Unrelated']  # Must match your folder names exactly!
for subset in [train_dir, val_dir, test_dir]:
    for class_name in class_names:
        os.makedirs(os.path.join(subset, class_name), exist_ok=True)

# --- SPLIT THE DATA FOR EACH CLASS ---
for class_name in class_names:
    print(f"Processing class: {class_name}")

    # Path to the original class folder
    class_original_path = os.path.join(original_dataset_dir, class_name)

    # Get the list of all image files
    images = os.listdir(class_original_path)
    images = [img for img in images if img.lower().endswith(('.png', '.jpg', '.jpeg'))]  # Filter for images

    # First, split: 70% for temporary train, 30% for temporary test+val
    train_files, temp_files = train_test_split(images, train_size=train_ratio, random_state=42)

    # Then, split the 30%: half for validation (15% of total), half for test (15% of total)
    val_files, test_files = train_test_split(temp_files, train_size=0.5, random_state=42)  # 0.5 of 0.3 is 0.15


    # Function to copy files to their new destination
    def copy_files(file_list, destination_dir):
        for fname in file_list:
            src = os.path.join(class_original_path, fname)
            dst = os.path.join(destination_dir, class_name, fname)
            shutil.copyfile(src, dst)


    # Copy the files to the new directories
    copy_files(train_files, train_dir)
    copy_files(val_files, val_dir)
    copy_files(test_files, test_dir)

    print(f"  Copied {len(train_files)} to train.")
    print(f"  Copied {len(val_files)} to val.")
    print(f"  Copied {len(test_files)} to test.")

print("Dataset splitting complete!")