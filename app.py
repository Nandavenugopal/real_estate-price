# app.py
from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load Conformal Model Artifacts
art = joblib.load("house_price_model_conformal.joblib")
pipeline = art['pipeline']             # trained Ridge pipeline
loc_price_mean = art['location_price_mean']
feature_lists = art['feature_lists']
q = art['conformal_q']                 # conformal quantile

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400

    required = ['area_sqft','location','bhk','bath','balcony','parking','furnishing','property_type','age']
    for r in required:
        if r not in data:
            return jsonify({"error": f"Missing field {r}"}), 400

    df = pd.DataFrame([{
        'area_sqft': float(data['area_sqft']),
        'bhk': int(data['bhk']),
        'bath': int(data['bath']),
        'balcony': int(data['balcony']),
        'parking': int(data['parking']),
        'furnishing': data['furnishing'],
        'property_type': data['property_type'],
        'age': int(data['age']),
        'location': data['location']
    }])

    # Derived features (must match training logic)
    df['area_per_bhk'] = df['area_sqft'] / df['bhk'].replace({0:1})
    df['loc_mean_pps'] = df['location'].map(loc_price_mean)
    df['loc_mean_pps'] = df['loc_mean_pps'].fillna(np.mean(list(loc_price_mean.values())))

    numeric_features = feature_lists['numeric']
    cat_one = feature_lists['categorical_onehot']
    cat_ord = feature_lists['categorical_ord']
    X = df[numeric_features + cat_one + cat_ord]

    # *** Prediction (log-scale) ***
    pred_log = pipeline.predict(X)[0]

    # *** Apply Conformal Interval ***
    lower_log = pred_log - q
    upper_log = pred_log + q

    pred_price = np.exp(pred_log)
    lower_price = np.exp(lower_log)
    upper_price = np.exp(upper_log)

    return jsonify({
        "predicted_price": float(pred_price),
        "predicted_price_rounded": int(round(pred_price)),
        "lower_price": int(round(lower_price)),
        "upper_price": int(round(upper_price))
    })

@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
