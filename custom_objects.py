# custom_objects.py
import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package="CustomLosses", name="focal_loss")
def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    return -tf.reduce_mean(alpha * tf.pow(1.0 - pt, gamma) * tf.math.log(pt + 1e-7))

CUSTOM_OBJECTS = {
    'focal_loss': focal_loss,
    'CustomLosses>focal_loss': focal_loss,
    'Adam': tf.keras.optimizers.Adam
}