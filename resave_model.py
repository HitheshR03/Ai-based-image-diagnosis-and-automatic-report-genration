import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam

# Version-compatible registration
try:
    register_serializable = tf.keras.saving.register_keras_serializable
except AttributeError:
    register_serializable = tf.keras.utils.register_keras_serializable

@register_serializable
def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    return -tf.reduce_mean(alpha * tf.pow(1.0 - pt, gamma) * tf.math.log(pt + 1e-7))

def fix_model():
    try:
        # 1. Load model without compilation
        model = load_model('models/best_model.keras', compile=False)
        
        # 2. Recompile with registered loss
        model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss=focal_loss,
            metrics=['accuracy']
        )
        
        # 3. Save fixed model
        model.save('models/best_model_fixed.keras')
        print("✅ Model successfully resaved with proper serialization")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("Try loading with custom_objects:")
        model = load_model(
            'models/best_model.keras',
            custom_objects={'focal_loss': focal_loss}
        )
        model.save('models/best_model_fixed.keras')

if __name__ == '__main__':
    fix_model()