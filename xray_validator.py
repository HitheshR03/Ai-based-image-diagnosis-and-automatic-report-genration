from flask import Flask, request, jsonify
import cv2
import numpy as np
import os
from werkzeug.utils import secure_filename
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)

# ===== Configuration =====
app.config.update({
    'UPLOAD_FOLDER': 'secure_uploads',
    'MAX_CONTENT_LENGTH': 16 * 1024 * 1024,  # 16MB
    'SECRET_KEY': os.getenv('FLASK_SECRET_KEY')
})

ALLOWED_EXTENSIONS = {'dcm', 'jpg', 'jpeg', 'png'}
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ===== Helper Functions =====
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def validate_xray(image_path):
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return {"error": "Invalid image file"}, 400

        metrics = {
            'brightness': float(np.mean(img)),
            'sharpness': float(cv2.Laplacian(img, cv2.CV_64F).var()),
            'contrast': float(np.std(img))
        }
        
        # Your validation logic here
        return {"status": "success", "metrics": metrics}
    
    except Exception as e:
        app.logger.error(f"Validation error: {str(e)}")
        return {"error": "Processing error"}, 500

# ===== Routes =====
@app.route('/')
def api_info():
    return jsonify({
        "service": "X-ray Validation API",
        "endpoint": "/upload-xray",
        "methods": ["POST"],
        "allowed_formats": list(ALLOWED_EXTENSIONS),
        "max_file_size": "16MB"
    })

@app.route('/upload-xray', methods=['POST'])
def upload_xray():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    try:
        filename = secure_filename(file.filename)
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(temp_path)
        
        result = validate_xray(temp_path)
        os.remove(temp_path)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # For development only (without HTTPS)
    app.run(host='0.0.0.0', port=5000, debug=True)
    
    # For production, use a proper WSGI server like:
    # gunicorn --bind 0.0.0.0:5000 xray_validator:app