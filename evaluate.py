import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load model
model = load_model('models/fracture_model_final.h5')

# Test dataset
TEST_DIR = 'dataset/test'
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(224,224),
    batch_size=32,
    class_mode='binary',
    color_mode='grayscale',
    shuffle=False)

# Evaluate
results = model.evaluate(test_generator)
print(f"Test Loss: {results[0]:.4f}")
print(f"Test Accuracy: {results[1]:.4f}")
print(f"Test Precision: {results[2]:.4f}")
print(f"Test Recall: {results[3]:.4f}")

# Predictions
y_pred = model.predict(test_generator)
y_pred = (y_pred > 0.5).astype(int)

# Classification report
print("\nClassification Report:")
print(classification_report(test_generator.classes, y_pred))

# Confusion matrix
cm = confusion_matrix(test_generator.classes, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Normal', 'Fracture'],
            yticklabels=['Normal', 'Fracture'])
plt.title('Confusion Matrix')
plt.savefig('static/confusion_matrix.png')
plt.close()