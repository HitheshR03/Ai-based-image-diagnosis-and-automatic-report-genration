import os

class Config:
    # Model
    MODEL_PATH = 'models/fracture_model.h5'
    INPUT_SHAPE = (224, 224, 1)
    THRESHOLD = 0.5
    
    # Directories
    UPLOAD_FOLDER = 'static/uploads'
    GRADCAM_FOLDER = 'static/gradcam'
    DATASET_DIR = 'dataset'
    
    # Allowed file uploads
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
    
    @staticmethod
    def init_app(app):
        # Create required directories
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.GRADCAM_FOLDER, exist_ok=True)
        os.makedirs('models', exist_ok=True)