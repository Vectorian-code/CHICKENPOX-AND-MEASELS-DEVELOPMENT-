# ============================================================
# Skin Disease Detection System with Temperature Monitoring
# and Email Notifications
# ============================================================

import tensorflow as tf
import numpy as np
import cv2
import os
import json
import smtplib
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==================== CONFIGURATION ====================
MODEL_PATH = "skin_disease_model_production.keras"
CONFIG_PATH = "model_config.json"

# Email Configuration - Updated for your Gmail
EMAIL_CONFIG = {
    'smtp_server': 'smtp.gmail.com',
    'smtp_port': 465,  # SSL port
    'sender_email': 'eloanyiemmanuel@gmail.com',
    'sender_password': 'duni tzje ayog nvpl',
    'admin_email': 'eloanyiemmanuel@gmail.com'  # Send to yourself for testing
}

# Temperature Threshold (in Celsius)
FEVER_THRESHOLD = 37.5  # Considered fever above this temperature

# Disease classes that require monitoring
DISEASE_CLASSES = ['Chickenpox', 'Measles']


# =======================================================

class SkinDiseaseMonitoringSystem:
    def __init__(self, model_path):
        """Initialize the monitoring system"""
        print("🚀 Initializing Skin Disease Monitoring System...")

        # Load configuration
        self.config = self._load_config()
        if not self.config:
            raise ValueError("❌ Failed to load configuration")

        # Load model
        self.model = self._load_model(model_path)
        if not self.model:
            raise ValueError("❌ Failed to load model")

        print("✅ Monitoring System initialized successfully")

    def _load_config(self):
        """Load configuration from JSON file"""
        try:
            if not os.path.exists(CONFIG_PATH):
                print(f"❌ Config file not found: {CONFIG_PATH}")
                return None

            with open(CONFIG_PATH, 'r') as f:
                config = json.load(f)

            self.class_names = config.get("class_names", ["Chickenpox", "Measles", "Healthy_Or_Unrelated"])
            self.confidence_threshold = config.get("confidence_threshold", 0.75)
            self.target_size = tuple(config.get("input_size", [224, 224])[:2])

            return config

        except Exception as e:
            print(f"❌ Error loading config: {e}")
            return None

    def _load_model(self, model_path):
        """Load the trained model"""
        try:
            if not os.path.exists(model_path):
                print(f"❌ Model file not found: {model_path}")
                return None

            model = tf.keras.models.load_model(model_path, compile=False)
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

            return model

        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return None

    def preprocess_image(self, image):
        """Preprocess image for model inference"""
        try:
            if len(image.shape) == 2:  # Grayscale
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            image = cv2.resize(image, self.target_size)
            image = preprocess_input(image.astype(np.float32))

            return image

        except Exception as e:
            print(f"❌ Image preprocessing failed: {e}")
            return None

    def predict_image(self, image_array):
        """Make prediction on image"""
        try:
            image_batch = np.expand_dims(image_array, axis=0)
            predictions = self.model.predict(image_batch, verbose=0)[0]

            class_idx = np.argmax(predictions)
            confidence = float(np.max(predictions))
            predicted_class = self.class_names[class_idx]

            class_probs = {self.class_names[i]: float(predictions[i]) for i in range(len(self.class_names))}

            return {
                "class": predicted_class,
                "confidence": confidence,
                "class_probabilities": class_probs,
                "is_disease": predicted_class in DISEASE_CLASSES,
                "requires_action": False  # Will be set based on temperature
            }

        except Exception as e:
            print(f"❌ Prediction failed: {e}")
            return None

    def send_email_alert(self, prediction_result, temperature, image_info=None):
        """Send email alert to admin using SSL"""
        try:
            # Create email content
            subject = f"🚨 HEALTH ALERT: {prediction_result['class']} Detected"

            message = f"""
            <html>
            <body>
                <h2>🚨 Health Monitoring System Alert</h2>
                <p><strong>Time:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                <p><strong>Condition Detected:</strong> {prediction_result['class']}</p>
                <p><strong>Confidence Level:</strong> {prediction_result['confidence']:.2%}</p>
                <p><strong>Temperature Reading:</strong> {temperature}°C</p>
                <p><strong>Status:</strong> {'FEVER DETECTED' if temperature > FEVER_THRESHOLD else 'No fever'}</p>

                <h3>Detailed Probabilities:</h3>
                <ul>
            """

            for cls, prob in prediction_result['class_probabilities'].items():
                message += f"<li>{cls}: {prob:.2%}</li>"

            message += f"""
                </ul>

                <p><strong>Action Required:</strong> Immediate medical attention recommended</p>
                <p><strong>Note:</strong> This is an automated alert from the health monitoring system.</p>
            </body>
            </html>
            """

            # Setup email - CORRECTED: Use MIMEMultipart and MIMEText
            msg = MIMEMultipart()
            msg['From'] = EMAIL_CONFIG['sender_email']
            msg['To'] = EMAIL_CONFIG['admin_email']
            msg['Subject'] = subject

            msg.attach(MIMEText(message, 'html'))

            # Send email using SSL (your preferred method)
            with smtplib.SMTP_SSL(EMAIL_CONFIG['smtp_server'], EMAIL_CONFIG['smtp_port']) as server:
                server.login(EMAIL_CONFIG['sender_email'], EMAIL_CONFIG['sender_password'])
                server.send_message(msg)

            print(f"✅ Email alert sent to {EMAIL_CONFIG['admin_email']}")
            return True

        except Exception as e:
            print(f"❌ Failed to send email: {e}")
            return False

    def process_detection(self, image, temperature, image_source="camera"):
        """
        Main processing function that implements your scenario:
        - If disease detected AND high temperature → Send email
        - If disease detected BUT normal temperature → Do nothing
        - If healthy → Do nothing
        """
        print(f"\n🔍 Processing detection from {image_source}...")
        print(f"🌡️  Temperature reading: {temperature}°C")

        # Preprocess and predict
        processed_image = self.preprocess_image(image)
        if processed_image is None:
            return None

        prediction = self.predict_image(processed_image)
        if prediction is None:
            return None

        print(f"📊 Prediction: {prediction['class']} (Confidence: {prediction['confidence']:.3f})")

        # Check conditions based on your scenario
        if prediction['is_disease']:
            print("⚠️  Disease detected! Checking temperature...")

            if temperature > FEVER_THRESHOLD:
                print("🔥 FEVER DETECTED! Sending email alert...")
                prediction['requires_action'] = True
                self.send_email_alert(prediction, temperature, image_source)
            else:
                print("✅ Disease detected but normal temperature. No action needed.")
                prediction['requires_action'] = False
        else:
            print("✅ Healthy person detected. No action needed.")
            prediction['requires_action'] = False

        return prediction

    def simulate_esp32_camera_capture(self):
        """Simulate receiving an image from ESP32-Cam (for testing)"""
        # This would normally receive image from ESP32-Cam
        # For testing, we'll use a sample image
        test_image_path = "test_sample.jpg"  # Replace with actual image path

        if os.path.exists(test_image_path):
            image = cv2.imread(test_image_path)
            return image
        else:
            print("❌ Test image not found")
            return None

    def read_temperature_sensor(self):
        """Simulate reading temperature from sensor (for testing)"""
        # This would normally read from actual temperature sensor
        # For testing, we'll simulate random temperatures
        import random

        # Simulate different scenarios:
        # 70% chance of normal temp, 30% chance of fever
        if random.random() < 0.7:
            temperature = round(random.uniform(36.0, 37.4), 1)  # Normal temp
        else:
            temperature = round(random.uniform(37.5, 39.5), 1)  # Fever temp

        return temperature


# ==================== TEST FUNCTION ====================

def test_email_system():
    """Test the email system separately"""
    print("🧪 Testing email system...")

    # Create monitoring system instance
    monitoring_system = SkinDiseaseMonitoringSystem(MODEL_PATH)

    # Create a test prediction result
    test_prediction = {
        "class": "Chickenpox",
        "confidence": 0.92,
        "class_probabilities": {
            "Chickenpox": 0.92,
            "Measles": 0.05,
            "Healthy_Or_Unrelated": 0.03
        },
        "is_disease": True,
        "requires_action": True
    }

    test_temperature = 38.2  # Fever temperature

    # Test sending email
    success = monitoring_system.send_email_alert(test_prediction, test_temperature, "Test Image")

    if success:
        print("✅ Email test successful! Check your inbox.")
    else:
        print("❌ Email test failed.")


# ==================== SIMPLIFIED TEST ====================

def simple_email_test():
    """Simple test without loading the model"""
    print("🧪 Simple email test...")

    try:
        # Create email content
        subject = "🚨 TEST: Health Monitoring System Test"

        message = """
        <html>
        <body>
            <h2>🚨 Test Email from Health Monitoring System</h2>
            <p><strong>Time:</strong> TEST TIME</p>
            <p><strong>Status:</strong> This is a test email to verify the system is working.</p>
            <p>If you receive this, the email system is configured correctly!</p>
        </body>
        </html>
        """

        # Setup email
        msg = MIMEMultipart()
        msg['From'] = EMAIL_CONFIG['sender_email']
        msg['To'] = EMAIL_CONFIG['admin_email']
        msg['Subject'] = subject

        msg.attach(MIMEText(message, 'html'))

        # Send email using SSL
        with smtplib.SMTP_SSL(EMAIL_CONFIG['smtp_server'], EMAIL_CONFIG['smtp_port']) as server:
            server.login(EMAIL_CONFIG['sender_email'], EMAIL_CONFIG['sender_password'])
            server.send_message(msg)

        print(f"✅ Test email sent to {EMAIL_CONFIG['admin_email']}")
        return True

    except Exception as e:
        print(f"❌ Failed to send test email: {e}")
        return False


# ==================== MAIN ====================

if __name__ == "__main__":
    print("=" * 60)
    print("🏥 SKIN DISEASE MONITORING SYSTEM")
    print("=" * 60)

    # First test the email system without loading the model
    print("1. Testing email system only...")
    email_success = simple_email_test()

    if email_success:
        print("\n2. Now testing with model...")
        test_email_system()
    else:
        print("\n❌ Email test failed. Please check your email configuration.")