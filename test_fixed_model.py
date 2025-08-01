import tensorflow as tf
import numpy as np

try:
    model = tf.keras.models.load_model('models/best_model_fixed.keras')
    print("✅ Model loaded successfully!")
    
    # Test prediction
    dummy_input = np.random.rand(1, 224, 224, 3)
    prediction = model.predict(dummy_input)
    print(f"Test prediction: {prediction[0][0]:.4f}")
    
except Exception as e:
    print(f"❌ Error: {str(e)}")