# test_final_model.py
import tensorflow as tf
import numpy as np

# Load the model with custom objects (if needed)
try:
    model = tf.keras.models.load_model('models/model_final.keras')
    print("✅ Model loaded successfully!")
    
    # Test prediction (replace with real image later)
    dummy_input = np.random.rand(1, 224, 224, 3)  # (Batch, Height, Width, Channels)
    prediction = model.predict(dummy_input)
    print(f"Sample prediction: {prediction[0][0]:.4f}")  # Should output 0-1 probability
except Exception as e:
    print(f"❌ Error loading model: {str(e)}")