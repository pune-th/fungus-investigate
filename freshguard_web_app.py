#!/usr/bin/env python3
"""
FreshGuard Web Application for High Accuracy Fruit Rotten Classifier
"""

import os
import sys
from flask import Flask, request, render_template, jsonify
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Set the template directory explicitly
template_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'templates')
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'static')

# Verify the paths exist
if not os.path.exists(template_dir):
    print(f"Template directory not found: {template_dir}")
    # Fallback to relative paths
    template_dir = 'web/templates'
    static_dir = 'web/static'

if not os.path.exists(template_dir):
    print(f"Fallback template directory not found: {template_dir}")
    # Try current directory approach
    template_dir = os.path.join(os.getcwd(), 'web', 'templates')
    static_dir = os.path.join(os.getcwd(), 'web', 'static')

print(f"Using template directory: {template_dir}")
print(f"Using static directory: {static_dir}")

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

# Create uploads directory if it doesn't exist
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global variables for model
model = None
class_names = [
    'apple_healthy', 'apple_rotten', 
    'banana_healthy', 'banana_rotten',
    'bellpepper_healthy', 'bellpepper_rotten',
    'cucumber_healthy', 'cucumber_rotten',
    'orange_healthy', 'orange_rotten',
    'tomato_healthy', 'tomato_rotten'
]

def load_high_accuracy_model():
    """Load the high accuracy model"""
    global model
    try:
        # Configure GPU
        if tf.config.experimental.list_physical_devices('GPU'):
            gpu_devices = tf.config.experimental.list_physical_devices('GPU')
            tf.config.experimental.set_memory_growth(gpu_devices[0], True)
            print("GPU configured for model loading")
        
        # Try loading the best model first
        model_path = 'models/best_high_accuracy_model.h5'
        if not os.path.exists(model_path):
            model_path = 'models/final_high_accuracy_model.h5'
            
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            print(f"High accuracy model loaded successfully from {model_path}!")
            return True
        else:
            print("No high accuracy model found!")
            return False
            
    except Exception as e:
        print(f"Model loading error: {e}")
        return False

# Load the model when the application starts
print("Loading high accuracy model...")
model_loaded = load_high_accuracy_model()

def preprocess_image(img_path):
    """Preprocess the image for prediction"""
    # Resize to 128x128 as used in training
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalize to [0,1]
    return img_array

def model_predict(img_path):
    """Make prediction using the high accuracy model"""
    if model is None:
        return {"error": "Model not available"}
    
    try:
        img_array = preprocess_image(img_path)
        
        # Make prediction
        preds = model.predict(img_array)
        
        # Get the predicted class index
        predicted_class_index = np.argmax(preds[0])
        predicted_class_name = class_names[predicted_class_index]
        confidence = preds[0][predicted_class_index]
        
        # Extract fruit name and condition
        parts = predicted_class_name.split('_')
        fruit_name = parts[0].capitalize()
        condition = parts[1]
        
        # Determine if it's fungus infected
        is_infected = condition in ['rotten']
        
        # Format the result
        result = {
            "fruit": fruit_name,
            "condition": condition.capitalize(),
            "is_infected": is_infected,
            "confidence": float(confidence),
            "confidence_percentage": f"{confidence:.2%}"
        }
        
        return result
    except Exception as e:
        return {"error": f"Prediction error: {str(e)}"}

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file:
        try:
            # Save the file temporarily
            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Make prediction
            if model is not None:
                prediction = model_predict(filepath)
                # Remove the file after prediction
                os.remove(filepath)
                return jsonify(prediction)
            else:
                # Remove the file
                os.remove(filepath)
                return jsonify({'error': 'Model not available'})
        except Exception as e:
            # Clean up the file if an error occurred
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file'}), 400

if __name__ == '__main__':
    print("Starting FreshGuard Fruit Classifier Web App...")
    print(f"Model loaded: {model_loaded}")
    if model_loaded:
        print("Model can classify 12 classes:")
        for name in class_names:
            print(f"  - {name}")
    
    app.run(debug=True, host='0.0.0.0', port=5000)