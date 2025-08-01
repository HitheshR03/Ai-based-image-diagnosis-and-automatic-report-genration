import tensorflow as tf
import numpy as np

# Load the repaired model
model = tf.keras.models.load_model('models/model_repaired.keras')

# Test prediction
dummy_input = np.random.rand(1, 224, 224, 3)  # Replace with actual image
prediction = model.predict(dummy_input)
print(f"Prediction output: {prediction[0][0]:.4f}")