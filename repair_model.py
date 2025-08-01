import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
import numpy as np

# 1. Define the focal loss with version-agnostic registration
try:
    # For TF 2.6+
    register_serializable = tf.keras.saving.register_keras_serializable
except AttributeError:
    # For older versions
    register_serializable = tf.keras.utils.register_keras_serializable

@register_serializable(package="CustomLosses")
def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    return -tf.reduce_mean(alpha * tf.pow(1.0 - pt, gamma) * tf.math.log(pt + 1e-7))

# 2. Create custom objects dictionary
custom_objects = {
    'focal_loss': focal_loss,
    'Adam': Adam  # Include optimizer if custom
}

# 3. Load model with custom objects
try:
    print("Attempting to load model with custom objects...")
    model = load_model(
        'models/best_model.keras',
        custom_objects=custom_objects,
        compile=False
    )
    
    # 4. Recompile if needed
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss=focal_loss,
        metrics=['accuracy']
    )
    
    # 5. Save fixed version
    model.save('models/model_repaired.keras')
    print("✅ Model successfully repaired and saved as 'model_repaired.keras'")
    
except Exception as e:
    print(f"❌ Error: {str(e)}")
    print("Trying alternative loading method...")
    
    # Alternative: Rebuild model architecture and load weights
    model = build_model_architecture()  # You'll need to define this
    model.load_weights('models/best_model.keras')
    model.save('models/model_repaired.keras')