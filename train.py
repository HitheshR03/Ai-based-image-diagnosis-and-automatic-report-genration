import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os
import matplotlib.pyplot as plt
import numpy as np

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50  # Increased for better convergence
LEARNING_RATE = 0.0001
TRAIN_DIR = os.path.join('dataset', 'train')
VAL_DIR = os.path.join('dataset', 'val')

# Enhanced class weight calculation
def calculate_class_weights():
    fractured_dir = os.path.join(TRAIN_DIR, 'fractured')
    normal_dir = os.path.join(TRAIN_DIR, 'normal')
    num_fractured = len(os.listdir(fractured_dir))
    num_normal = len(os.listdir(normal_dir))
    
    # Smooth inverse frequency weighting
    weight_for_0 = (1 / num_normal) * (num_fractured + num_normal) / 2.0  # normal
    weight_for_1 = (1 / num_fractured) * (num_fractured + num_normal) / 2.0  # fractured
    return {0: weight_for_0, 1: weight_for_1}

class_weights = calculate_class_weights()

# Enhanced data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,  # Increased range
    width_shift_range=0.25,
    height_shift_range=0.25,
    shear_range=0.2,
    zoom_range=0.3,  # Increased zoom range
    horizontal_flip=True,
    vertical_flip=True,  # Added vertical flip
    brightness_range=[0.8, 1.2],  # Brightness adjustment
    fill_mode='reflect'  # Better for medical images
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Data generators with balanced class sampling
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True,
    seed=42
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# Enhanced model architecture
def create_model():
    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    
    # Feature extraction
    x = layers.Conv2D(32, (3, 3), activation='relu')(inputs)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Conv2D(128, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Conv2D(256, (3, 3), activation='relu')(x)
    x = layers.GlobalAveragePooling2D()(x)  # Better than Flatten for feature extraction
    
    # Classification head
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    return keras.Model(inputs=inputs, outputs=outputs)

model = create_model()

# Enhanced compilation with focal loss for class imbalance
def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        return -tf.reduce_mean(alpha * tf.pow(1.0 - pt, gamma) * tf.math.log(pt + 1e-7))
    return loss

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss=focal_loss(),  # Better for imbalanced data
    metrics=[
        'accuracy',
        keras.metrics.Precision(name='precision'),
        keras.metrics.Recall(name='recall'),
        keras.metrics.AUC(name='auc')  # Added AUC metric
    ]
)

# Enhanced callbacks
callbacks = [
    ModelCheckpoint(
        'models/best_model.keras',  # Updated to .keras format
        save_best_only=True,
        monitor='val_auc',  # Monitoring AUC now
        mode='max',
        save_weights_only=False
    ),
    EarlyStopping(
        patience=10,  # Increased patience
        restore_best_weights=True,
        monitor='val_auc',
        mode='max'
    ),
    ReduceLROnPlateau(  # Added learning rate reduction
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=1e-7
    )
]

# Training with validation
history = model.fit(
    train_generator,
    steps_per_epoch=max(1, train_generator.samples // BATCH_SIZE),
    validation_data=val_generator,
    validation_steps=max(1, val_generator.samples // BATCH_SIZE),
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)

# Save final model in .keras format
model.save('models/final_model.keras')

# Enhanced visualization
def plot_training_history(history):
    metrics = ['loss', 'accuracy', 'precision', 'recall', 'auc']
    plt.figure(figsize=(15, 10))
    
    for i, metric in enumerate(metrics):
        plt.subplot(2, 3, i+1)
        plt.plot(history.history[metric], label=f'Train {metric}')
        if f'val_{metric}' in history.history:
            plt.plot(history.history[f'val_{metric}'], label=f'Validation {metric}')
        plt.title(metric.capitalize())
        plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_metrics.png', dpi=300)
    plt.show()

plot_training_history(history)