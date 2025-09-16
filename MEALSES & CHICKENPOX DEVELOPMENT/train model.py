# ============================================================
# Skin Disease Classifier (Chickenpox / Measles / Healthy)
# Fixed Implementation - Removed class_weight from fit()
# ============================================================

import os
import json
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
from sklearn.metrics import classification_report, confusion_matrix

# -------------------------
# Reproducibility
# -------------------------
tf.random.set_seed(42)
np.random.seed(42)

# -------------------------
# PATHS
# -------------------------
base_dir = r"C:\Users\eloan\PycharmProjects\pythonProject2\MEALSES & CHICKENPOX DEVELOPMENT\Split_Dataset"
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
test_dir = os.path.join(base_dir, 'test')

model_save_path = "skin_disease_model_production.keras"

# -------------------------
# Hyperparameters
# -------------------------
TARGET_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_LEARNING_RATE = 1e-4
EPOCHS = 40
CONFIDENCE_THRESHOLD = 0.75
OOD_THRESHOLD = 0.85

expected_classes = ['Chickenpox', 'Measles', 'Healthy_Or_Unrelated']

# ============================================================
# DATA GENERATORS
# ============================================================
def custom_preprocess_input(x):
    """Consistent preprocessing for all generators"""
    x = preprocess_input(x)
    return x

# Simplified augmentation
train_datagen = ImageDataGenerator(
    preprocessing_function=custom_preprocess_input,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.9, 1.1],
    fill_mode='constant',
    cval=0
)

test_val_datagen = ImageDataGenerator(preprocessing_function=custom_preprocess_input)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=TARGET_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    classes=expected_classes
)

validation_generator = test_val_datagen.flow_from_directory(
    val_dir,
    target_size=TARGET_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    classes=expected_classes
)

# Class mapping
class_indices = train_generator.class_indices
class_names = list(class_indices.keys())
num_classes = len(class_names)

print(f"\n✅ Class mapping confirmed:")
for i, class_name in enumerate(class_names):
    print(f"  {class_name} -> Index {i}")
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {validation_generator.samples}")

# Save class_indices
with open('class_indices.json', 'w') as f:
    json.dump(class_indices, f, indent=4)

# ============================================================
# MODEL ARCHITECTURE
# ============================================================
print("\n" + "=" * 60)
print("BUILDING EfficientNetB0 MODEL")
print("=" * 60)

# Use pretrained EfficientNet
base_model = EfficientNetB0(
    input_shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3),
    include_top=False,
    weights='imagenet',
    pooling=None
)

# Freeze base model initially
base_model.trainable = False

inputs = tf.keras.Input(shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
x = Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
outputs = Dense(num_classes, activation='softmax')(x)
model = Model(inputs, outputs)

# -------------------------
# Callbacks
# -------------------------
checkpoint = ModelCheckpoint(
    filepath=model_save_path,
    monitor='val_accuracy',
    mode='max',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.7,
    patience=8,
    min_lr=1e-7,
    verbose=1
)

csv_logger = CSVLogger('training_log.csv', append=True)

callbacks_list = [checkpoint, early_stop, reduce_lr, csv_logger]

# -------------------------
# Training Strategy
# -------------------------
steps_per_epoch = math.ceil(train_generator.samples / BATCH_SIZE)
val_steps = math.ceil(validation_generator.samples / BATCH_SIZE)

# Phase 1: Train only the head
print("Phase 1: Training head...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

history_head = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=10,
    validation_data=validation_generator,
    validation_steps=val_steps,
    verbose=1
)

# Phase 2: Fine-tuning
print("Phase 2: Fine-tuning...")
base_model.trainable = True

# Freeze first 100 layers, unfreeze the rest
for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=INITIAL_LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine_tune = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS - 10,
    validation_data=validation_generator,
    validation_steps=val_steps,
    callbacks=callbacks_list,
    verbose=1
)

# Combine history
history = {}
for k in history_head.history.keys():
    history[k] = history_head.history[k] + history_fine_tune.history[k]

# ============================================================
# EVALUATION ON TEST SET
# ============================================================
# Load best model
final_model = tf.keras.models.load_model(model_save_path, compile=False)
final_model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

test_generator = test_val_datagen.flow_from_directory(
    test_dir,
    target_size=TARGET_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    classes=expected_classes
)

test_results = final_model.evaluate(test_generator, verbose=1)
print(f"\n📊 Test Results:")
print(f"Test Loss: {test_results[0]:.4f}")
print(f"Test Accuracy: {test_results[1]:.4f}")

# Predictions
test_generator.reset()
test_preds = final_model.predict(test_generator, verbose=1)
test_pred_classes = np.argmax(test_preds, axis=1)
test_true_classes = test_generator.classes

# ============================================================
# ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("DETAILED PERFORMANCE ANALYSIS")
print("=" * 60)

# Confusion Matrix
cm = confusion_matrix(test_true_classes, test_pred_classes)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix (Test Set)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('test_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# Classification Report
print("\n--- Classification Report ---")
report = classification_report(test_true_classes, test_pred_classes,
                               target_names=class_names)
print(report)

# Confidence Analysis
confidences = np.max(test_preds, axis=1)
print(f"\n--- Confidence Analysis ---")
print(f"Average confidence: {np.mean(confidences):.4f}")
print(f"Min confidence: {np.min(confidences):.4f}")
print(f"Max confidence: {np.max(confidences):.4f}")

low_confidence_mask = confidences < CONFIDENCE_THRESHOLD
high_confidence_mask = confidences >= CONFIDENCE_THRESHOLD
very_high_confidence_mask = confidences >= OOD_THRESHOLD

print(f"\nConfidence Distribution:")
print(f"Low confidence (<{CONFIDENCE_THRESHOLD}): {np.sum(low_confidence_mask)} samples")
print(f"High confidence (≥{CONFIDENCE_THRESHOLD}): {np.sum(high_confidence_mask)} samples")
print(f"Very high confidence (≥{OOD_THRESHOLD}): {np.sum(very_high_confidence_mask)} samples")

# Disease detection accuracy
disease_indices = [class_indices[cls] for cls in ['Chickenpox', 'Measles']]
disease_mask = np.isin(test_true_classes, disease_indices)
disease_accuracy = np.mean(test_pred_classes[disease_mask] == test_true_classes[disease_mask])

print(f"\n🎯 Disease Detection Accuracy: {disease_accuracy:.4f}")
print(f"🎯 Overall Test Accuracy: {test_results[1]:.4f}")

# ============================================================
# SAVE CONFIG
# ============================================================
config = {
    'class_names': class_names,
    'class_indices': class_indices,
    'confidence_threshold': CONFIDENCE_THRESHOLD,
    'ood_threshold': OOD_THRESHOLD,
    'preprocessing': 'efficientnet preprocess_input',
    'input_size': list(TARGET_SIZE)
}
with open('model_config.json', 'w') as f:
    json.dump(config, f, indent=4)

print("\n✅ Training complete!")
print("✅ Best model saved to:", model_save_path)

# ============================================================
# PLOT TRAINING HISTORY
# ============================================================
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history['accuracy'], label='Training Accuracy')
plt.plot(history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history['loss'], label='Training Loss')
plt.plot(history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
plt.show()