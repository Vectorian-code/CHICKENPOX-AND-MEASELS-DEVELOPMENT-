# ============================================================
# Skin Disease Model Tester
# Updated for simplified model without custom loss
# ============================================================

import tensorflow as tf
import numpy as np
import cv2
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==================== CONFIGURATION ====================
MODEL_PATH = r"C:\Users\eloan\PycharmProjects\pythonProject2\MEALSES & CHICKENPOX DEVELOPMENT\skin_disease_model_production.keras"
TEST_IMAGE_PATH = r"C:\Users\eloan\PycharmProjects\pythonProject2\MEALSES & CHICKENPOX DEVELOPMENT\samples\dsa.jpg"
TEST_DIRECTORY_PATH = r"C:\Users\eloan\PycharmProjects\pythonProject2\MEALSES & CHICKENPOX DEVELOPMENT\Split_Dataset\test"
CONFIG_PATH = "model_config.json"


# =======================================================

class SkinDiseaseTester:
    def __init__(self, model_path):
        """Initialize tester with model and configuration"""
        print("🧪 Initializing Skin Disease Tester...")

        # Load configuration first
        self.config = self._load_config()
        if not self.config:
            raise ValueError("❌ Failed to load configuration")

        # Setup model
        self.model = self._load_model(model_path)
        if not self.model:
            raise ValueError("❌ Failed to load model")

        print("✅ Skin Disease Tester initialized successfully")

    def _load_config(self):
        """Load configuration from JSON file with proper error handling"""
        try:
            if not os.path.exists(CONFIG_PATH):
                print(f"❌ Config file not found: {CONFIG_PATH}")
                return None

            with open(CONFIG_PATH, 'r') as f:
                config = json.load(f)

            # Extract and validate configuration
            self.class_names = config.get("class_names", ["Chickenpox", "Measles", "Healthy_Or_Unrelated"])
            self.confidence_threshold = config.get("confidence_threshold", 0.75)
            self.ood_threshold = config.get("ood_threshold", 0.95)

            # Handle input_size
            input_size_config = config.get("input_size", [224, 224])
            if isinstance(input_size_config, list) and len(input_size_config) >= 2:
                self.target_size = tuple(input_size_config[:2])
            else:
                self.target_size = (224, 224)

            print("✅ Configuration loaded successfully")
            print(f"   Classes: {self.class_names}")
            print(f"   Confidence threshold: {self.confidence_threshold}")
            print(f"   OOD threshold: {self.ood_threshold}")
            print(f"   Target size: {self.target_size}")

            return config

        except Exception as e:
            print(f"❌ Error loading config: {e}")
            return None

    def _load_model(self, model_path):
        """Load model without custom objects"""
        try:
            if not os.path.exists(model_path):
                print(f"❌ Model file not found: {model_path}")
                return None

            # Load model without custom objects (since we're not using weighted loss anymore)
            model = tf.keras.models.load_model(model_path, compile=False)

            # Compile with standard loss for testing
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

            print("✅ Model loaded and compiled successfully")
            return model

        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return None

    def _enhance_contrast(self, image):
        """Apply CLAHE contrast enhancement"""
        try:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            enhanced = cv2.merge((cl, a, b))
            return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        except Exception as e:
            print(f"⚠️  Contrast enhancement failed: {e}")
            return image

    def preprocess_image(self, image):
        """Preprocess image for model inference"""
        try:
            # Convert to RGB
            if len(image.shape) == 2:  # Grayscale
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Enhance contrast
            image = self._enhance_contrast(image)

            # Resize and preprocess
            image = cv2.resize(image, self.target_size)
            image = preprocess_input(image.astype(np.float32))

            return image

        except Exception as e:
            print(f"❌ Image preprocessing failed: {e}")
            return None

    def predict_image(self, image_array):
        """Make prediction on preprocessed image array"""
        try:
            # Add batch dimension
            image_batch = np.expand_dims(image_array, axis=0)

            # Predict
            predictions = self.model.predict(image_batch, verbose=0)[0]

            # Get results
            class_idx = np.argmax(predictions)
            confidence = float(np.max(predictions))
            predicted_class = self.class_names[class_idx]

            # Get confidence status
            if confidence < self.confidence_threshold:
                conf_status = "LOW"
            elif confidence > self.ood_threshold:
                conf_status = "VERY_HIGH"
            else:
                conf_status = "HIGH"

            # Get all class probabilities
            class_probs = {self.class_names[i]: float(predictions[i]) for i in range(len(self.class_names))}

            return {
                "class": predicted_class,
                "confidence": confidence,
                "confidence_status": conf_status,
                "class_probabilities": class_probs,
                "raw_predictions": predictions
            }

        except Exception as e:
            print(f"❌ Prediction failed: {e}")
            return None

    def test_single_image(self, img_path, show_image=True, save_result=False):
        """Test a single image with comprehensive analysis"""
        print(f"\n🔍 Testing single image: {os.path.basename(img_path)}")

        # Load image
        if not os.path.exists(img_path):
            print(f"❌ Image not found: {img_path}")
            return None

        image = cv2.imread(img_path)
        if image is None:
            print(f"❌ Could not load image: {img_path}")
            return None

        # Preprocess
        processed_image = self.preprocess_image(image)
        if processed_image is None:
            return None

        # Predict
        result = self.predict_image(processed_image)
        if result is None:
            return None

        # Display results
        print(f"📊 Prediction: {result['class']}")
        print(f"📊 Confidence: {result['confidence']:.3f} ({result['confidence_status']})")
        print("📊 Class Probabilities:")
        for cls, prob in result['class_probabilities'].items():
            print(f"   {cls}: {prob:.3f}")

        # Visualize
        if show_image:
            self._visualize_prediction(image, result, img_path)

        # Save result if requested
        if save_result:
            self._save_prediction_result(img_path, result)

        return result

    def _visualize_prediction(self, image, result, img_path):
        """Visualize prediction results"""
        plt.figure(figsize=(12, 5))

        # Original image
        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title(f"Original Image\n{os.path.basename(img_path)}", fontsize=10)
        plt.axis('off')

        # Prediction results
        plt.subplot(1, 2, 2)
        classes = list(result['class_probabilities'].keys())
        probabilities = list(result['class_probabilities'].values())

        colors = ['red' if prob == max(probabilities) else 'blue' for prob in probabilities]
        bars = plt.bar(classes, probabilities, color=colors, alpha=0.7)

        plt.title(
            f"Prediction: {result['class']}\nConfidence: {result['confidence']:.3f} ({result['confidence_status']})")
        plt.ylabel('Probability')
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, 1)

        # Add value labels on bars
        for bar, prob in zip(bars, probabilities):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{prob:.3f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.show()

    def _save_prediction_result(self, img_path, result):
        """Save prediction results to file"""
        try:
            output_dir = "prediction_results"
            os.makedirs(output_dir, exist_ok=True)

            filename = os.path.splitext(os.path.basename(img_path))[0] + "_result.txt"
            output_path = os.path.join(output_dir, filename)

            with open(output_path, 'w') as f:
                f.write(f"Image: {os.path.basename(img_path)}\n")
                f.write(f"Predicted Class: {result['class']}\n")
                f.write(f"Confidence: {result['confidence']:.3f}\n")
                f.write(f"Confidence Status: {result['confidence_status']}\n")
                f.write("\nClass Probabilities:\n")
                for cls, prob in result['class_probabilities'].items():
                    f.write(f"  {cls}: {prob:.3f}\n")

            print(f"✅ Results saved to: {output_path}")

        except Exception as e:
            print(f"⚠️  Could not save results: {e}")

    def test_with_directory(self, test_dir, batch_size=32):
        """Comprehensive evaluation on test directory"""
        print(f"\n📁 Testing on directory: {test_dir}")

        if not os.path.exists(test_dir):
            print(f"❌ Test directory not found: {test_dir}")
            return None

        try:
            # Create data generator
            datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
            generator = datagen.flow_from_directory(
                test_dir,
                target_size=self.target_size,
                batch_size=batch_size,
                class_mode="categorical",
                shuffle=False
            )

            if generator.samples == 0:
                print("❌ No images found in test directory")
                return None

            print(f"✅ Found {generator.samples} images in {generator.num_classes} classes")

            # Get predictions
            print("🔍 Running predictions...")
            predictions = self.model.predict(generator, verbose=1)
            predicted_classes = np.argmax(predictions, axis=1)
            true_classes = generator.classes

            # Calculate metrics
            accuracy = accuracy_score(true_classes, predicted_classes)
            confidences = np.max(predictions, axis=1)

            print(f"\n📊 Overall Accuracy: {accuracy:.4f}")
            print(f"📊 Average Confidence: {np.mean(confidences):.4f}")
            print(f"📊 Min Confidence: {np.min(confidences):.4f}")
            print(f"📊 Max Confidence: {np.max(confidences):.4f}")

            # Confusion matrix
            self._plot_confusion_matrix(true_classes, predicted_classes)

            # Classification report
            print("\n📋 Detailed Classification Report:")
            print(classification_report(true_classes, predicted_classes,
                                        target_names=self.class_names, digits=3))

            # Confidence analysis
            self._analyze_confidence(confidences, true_classes, predicted_classes)

            return {
                "accuracy": accuracy,
                "predictions": predictions,
                "true_classes": true_classes,
                "predicted_classes": predicted_classes
            }

        except Exception as e:
            print(f"❌ Directory testing failed: {e}")
            return None

    def _plot_confusion_matrix(self, true_classes, predicted_classes):
        """Plot and display confusion matrix"""
        cm = confusion_matrix(true_classes, predicted_classes)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label', fontweight='bold')
        plt.ylabel('True Label', fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

        # Print confusion matrix values
        print("\n📊 Confusion Matrix Values:")
        for i, true_class in enumerate(self.class_names):
            for j, pred_class in enumerate(self.class_names):
                print(f"  {true_class} → {pred_class}: {cm[i, j]}")

    def _analyze_confidence(self, confidences, true_classes, predicted_classes):
        """Analyze prediction confidence"""
        print("\n🎯 Confidence Analysis:")

        low_conf_mask = confidences < self.confidence_threshold
        high_conf_mask = confidences >= self.confidence_threshold
        very_high_conf_mask = confidences >= self.ood_threshold

        print(f"   Low confidence (<{self.confidence_threshold}): {np.sum(low_conf_mask)} samples")
        print(f"   High confidence (≥{self.confidence_threshold}): {np.sum(high_conf_mask)} samples")
        print(f"   Very high confidence (≥{self.ood_threshold}): {np.sum(very_high_conf_mask)} samples")

        # Accuracy by confidence level
        if np.sum(high_conf_mask) > 0:
            high_conf_accuracy = accuracy_score(true_classes[high_conf_mask],
                                                predicted_classes[high_conf_mask])
            print(f"   High confidence accuracy: {high_conf_accuracy:.4f}")

        if np.sum(low_conf_mask) > 0:
            low_conf_accuracy = accuracy_score(true_classes[low_conf_mask],
                                               predicted_classes[low_conf_mask])
            print(f"   Low confidence accuracy: {low_conf_accuracy:.4f}")


# ==================== MAIN FUNCTION ====================
def main():
    """Main testing function"""
    print("=" * 60)
    print("🧪 SKIN DISEASE MODEL TESTER")
    print("=" * 60)

    try:
        # Initialize tester
        tester = SkinDiseaseTester(MODEL_PATH)

        # Test single image
        if os.path.exists(TEST_IMAGE_PATH):
            print("\n" + "=" * 40)
            print("📷 SINGLE IMAGE TEST")
            print("=" * 40)
            tester.test_single_image(TEST_IMAGE_PATH, show_image=True, save_result=True)
        else:
            print(f"❌ Test image not found: {TEST_IMAGE_PATH}")

        # Test directory
        if os.path.exists(TEST_DIRECTORY_PATH):
            print("\n" + "=" * 40)
            print("📁 DIRECTORY TEST")
            print("=" * 40)
            tester.test_with_directory(TEST_DIRECTORY_PATH)
        else:
            print(f"❌ Test directory not found: {TEST_DIRECTORY_PATH}")

        print("\n✅ Testing completed successfully!")

    except Exception as e:
        print(f"❌ Testing failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()