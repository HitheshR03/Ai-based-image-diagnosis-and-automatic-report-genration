# repair_final.py
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

# 1. Define the focal loss with EXPLICIT registration
@tf.keras.utils.register_keras_serializable(package="CustomLosses", name="focal_loss")
def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    return -tf.reduce_mean(alpha * tf.pow(1.0 - pt, gamma) * tf.math.log(pt + 1e-7))

# 2. Create comprehensive custom objects
custom_objects = {
    'focal_loss': focal_loss,
    'Adam': Adam,
    'CustomLosses>focal_loss': focal_loss  # Explicitly handle the packaged version
}

# 3. Load with custom objects and compile=False
try:
    print("Loading model with explicit custom objects...")
    model = load_model(
        'models/model_repaired.keras',
        custom_objects=custom_objects,
        compile=False  # Critical to avoid immediate compilation
    )
    
    # 4. Manually recompile
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss=focal_loss,
        metrics=['accuracy']
    )
    
    # 5. Save in a new format
    model.save('models/model_final.keras', save_format='keras')
    print("✅ Successfully created 'model_final.keras'")
    
except Exception as e:
    print(f"❌ Failed to repair: {str(e)}")
    print("Attempting weight transfer...")
    
    # Fallback: Transfer weights to new model
    new_model = build_model_architecture()  # From previous steps
    new_model.load_weights('models/model_repaired.keras')
    new_model.save('models/model_final.keras')