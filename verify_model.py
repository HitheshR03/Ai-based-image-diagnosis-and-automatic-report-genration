import tensorflow as tf
import numpy as np

# Load the model
model = tf.keras.models.load_model('models/best_model.keras')
print("Model architecture:")
model.summary()  # Prints layer details

# Test with random input (simulates an image)
dummy_input = np.random.rand(1, 224, 224, 3)  # Batch of 1, 224x224 RGB image
prediction = model.predict(dummy_input)
print(f"Prediction output: {prediction[0][0]:.4f}")  # Prints sigmoid score