import os
import cv2
import numpy as np
from flask import Flask, request, render_template, send_from_directory
from werkzeug.utils import secure_filename
from datetime import datetime
import pandas as pd

app = Flask(__name__)

# === Configuration ===
UPLOAD_FOLDER = 'uploads'
REPORT_FOLDER = 'reports'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['REPORT_FOLDER'] = REPORT_FOLDER

# === Helper: File type check ===
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# === Mock Fracture Detection ===
def detect_fractures(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    height, width = img.shape
    mask = np.zeros((height, width), dtype=np.uint8)

    for _ in range(3):  # Simulate 3 random fracture spots
        x, y = np.random.randint(0, width), np.random.randint(0, height)
        size = np.random.randint(30, 100)
        cv2.circle(mask, (x, y), size, 255, -1)

    return mask

# === Heatmap Generator ===
def generate_heatmap(image_path, mask):
    img = cv2.imread(image_path)
    if img is None:
        return None

    heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(heatmap, 0.5, img, 0.5, 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(superimposed, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(superimposed, 'Fracture', (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return superimposed

# === CSV Report Generator ===
def generate_report(image_path, mask):
    img = cv2.imread(image_path)
    if img is None:
        return None

    fracture_pixels = np.count_nonzero(mask)
    total_pixels = mask.size
    percentage = (fracture_pixels / total_pixels) * 100
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    report_data = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Image File": os.path.basename(image_path),
        "Image Dimensions": f"{img.shape[1]}x{img.shape[0]}",
        "Fracture Area (%)": f"{percentage:.2f}%",
        "Fracture Locations": len(contours),
        "Severity": "Moderate" if percentage > 5 else "Minor"
    }

    report_filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    report_path = os.path.join(app.config['REPORT_FOLDER'], report_filename)
    pd.DataFrame([report_data]).to_csv(report_path, index=False)

    return report_filename, len(contours)

# === Routes ===
@app.route('/')
def index():
    return render_template('upload.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return "No file uploaded", 400

    file = request.files['file']
    if file.filename == '':
        return "No selected file", 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # Step 1: Detect fractures
            mask = detect_fractures(filepath)
            if mask is None:
                return "Error processing image", 500

            # Step 2: Generate heatmap
            result_img = generate_heatmap(filepath, mask)
            if result_img is None:
                return "Heatmap generation failed", 500

            result_filename = f"result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
            cv2.imwrite(result_path, result_img)

            # Step 3: Generate report
            report_filename, fracture_count = generate_report(filepath, mask)

            # Step 4: Display result
            return render_template(
                'result.html',
                result_image=result_filename,
                input_image=filename,
                report_file=report_filename,
                message="Analysis complete",
                fracture_count=fracture_count
            )

        except Exception as e:
            return f"Error: {str(e)}", 500

        finally:
            # Optionally clean up input file
            if os.path.exists(filepath):
                os.remove(filepath)

    else:
        return "Invalid file type", 400

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/reports/<filename>')
def report_file(filename):
    return send_from_directory(app.config['REPORT_FOLDER'], filename, as_attachment=True)

# === Launch ===
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
