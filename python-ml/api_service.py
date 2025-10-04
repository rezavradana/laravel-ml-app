from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# === KONFIGURASI PATH MODEL ===
# Path ke model yang sudah dilatih (relative dari folder python-ml)
MODEL_PATH = os.path.join('createModel', 'poverty_model_excel.pkl')
# ==============================

# Load model ML
try:
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded successfully from: {os.path.abspath(MODEL_PATH)}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("💡 Please train the model first by running: python createModel/train_model.py")
    exit()

# Features yang digunakan
features = [
    'Penghasilan', 'Pendidikan', 'Dinding', 'Lantai', 'Atap', 
    'Listrik', 'Luas_lantai_rumah', 'Air_Minum', 'Makanan', 
    'Kesehatan', 'Pakaian'
]

@app.route('/predict-single', methods=['POST'])
def predict_single():
    try:
        data = request.get_json()
        
        # Validasi input
        for feature in features:
            if feature not in data:
                return jsonify({
                    'error': f'Missing field: {feature}',
                    'required_fields': features
                }), 400
        
        if data['Pendidikan'] == 5:
            data['Pendidikan'] = 4
        
        # Prepare data untuk prediction
        input_data = [data[feature] for feature in features]
        
        # Prediction
        prediction = model.predict([input_data])[0]
        probability = model.predict_proba([input_data])[0]
        
        result = {
            'status': 'success',
            'prediction': int(prediction),
            'prediction_label': 'Miskin' if prediction == 0 else 'Tidak Miskin',
            'probabilities': {
                'miskin': float(probability[0]),
                'tidak_miskin': float(probability[1])
            },
            'confidence': float(max(probability))
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'message': 'Terjadi kesalahan saat memproses prediksi'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'message': 'Python ML API is running',
        'model_loaded': True,
        'model_path': os.path.abspath(MODEL_PATH)
    })

if __name__ == '__main__':
    print("🚀 Starting Python ML API on http://localhost:5000")
    print("📍 Model path:", os.path.abspath(MODEL_PATH))
    print("📋 Available endpoints:")
    print("   POST /predict-single - Untuk prediksi single data")
    print("   GET  /health         - Untuk cek status API")
    app.run(host='0.0.0.0', port=5000, debug=True)