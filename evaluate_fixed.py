# evaluate_fixed.py
import tensorflow as tf
from sklearn.metrics import classification_report
import numpy as np

# Load fixed model
model = tf.keras.models.load_model('models/best_model_fixed.keras')

# Test data generator
test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
test_gen = test_datagen.flow_from_directory(
    'dataset/test',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# Evaluate
y_true = test_gen.classes
y_pred = model.predict(test_gen) > 0.5
print(classification_report(y_true, y_pred))