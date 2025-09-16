import cv2
import os

# Folder containing your original images
input_folder = r"C:\Users\eloan\PycharmProjects\pythonProject2\MEALSES & CHICKENPOX DEVELOPMENT\DATASETS\Chickenpox_resized"  # Change this to "Measles" or "Normal" for other folders

# Folder where resized images will be saved
output_folder = "Chickenpox_original resized"  # This folder will be created automatically

# Create the output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Loop through all images in the input folder
for image_name in os.listdir(input_folder):
    # Read the image
    image_path = os.path.join(input_folder, image_name)
    image = cv2.imread(image_path)

    # Resize the image to 224x224 pixels
    image = cv2.resize(image, (224, 224))

    # Save the resized image in the output folder
    save_path = os.path.join(output_folder, image_name)
    cv2.imwrite(save_path, image)

print("Images resized and saved in:", output_folder)