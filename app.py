# pyright: reportMissingImports=false, reportMissingModuleSource=false
import base64
import io
import cv2  # type: ignore
import numpy as np  # type: ignore
import tensorflow as tf  # type: ignore
from flask import Flask, render_template, request, jsonify  # type: ignore
from tensorflow.keras.models import load_model  # type: ignore
from PIL import Image  # type: ignore

app = Flask(__name__)

# Load trained model
model = load_model('static/gesture_model.h5')
CLASS_NAMES = ['01_palm', '02_l', '03_fist', '04_fist_moved', '05_thumb', '06_index', '07_ok', '08_palm_moved', '09_c', '10_down']
IMG_SIZE = 150

def preprocess_image(image_array):
    """
    The leapGestRecog dataset consists of infrared images (black background, bright hand).
    To make a normal webcam work with this model, we need to extract the hand and black out the background.
    """
    # 1. Convert RGB to HSV for skin detection
    hsv = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
    
    # 2. Define skin color range in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # 3. Create a binary mask (hand becomes white, background becomes black)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # 4. Clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    
    # 5. Convert back to 3 channels to match model input
    simulated_ir = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    
    # 6. Apply original TensorFlow preprocessing
    img = tf.cast(simulated_ir, tf.float32) / 255.0
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.expand_dims(img, axis=0)
    return img

def predict_gesture(image_array):
    processed = preprocess_image(image_array)
    
    # Generate debug image (what the model actually sees)
    debug_img = (processed[0].numpy() * 255).astype(np.uint8)
    _, buffer = cv2.imencode(".jpg", cv2.cvtColor(debug_img, cv2.COLOR_RGB2BGR))
    debug_base64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')

    preds = model.predict(processed, verbose=0)[0]
    idx = np.argmax(preds)
    confidence = float(preds[idx])
    return CLASS_NAMES[idx], confidence, debug_base64

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get image from request (file upload or base64 from webcam)
    if 'file' in request.files:
        file = request.files['file']
        img = Image.open(file.stream).convert('RGB')
        img_array = np.array(img)
    else:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        img_data = data['image'].split(',')[1]  # remove base64 header
        img_bytes = base64.b64decode(img_data)
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img_array = np.array(img)

    gesture, confidence, debug_base64 = predict_gesture(img_array)
    return jsonify({
        'gesture': gesture, 
        'confidence': confidence,
        'debug_image': debug_base64
    })

if __name__ == '__main__':
    app.run(debug=True)