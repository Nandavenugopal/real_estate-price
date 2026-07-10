# app.py
from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
from flask import send_from_directory
app = Flask(__name__)

# Load saved artifacts
art = joblib.load("house_price_model_ridge.joblib")
pipeline = art['pipeline']  # this is the sklearn Pipeline
loc_price_mean = art.get('location_price_mean', {})
feature_lists = art.get('feature_lists', {})

@app.route('/predict', methods=['POST'])
def predict():
    """
    Expects JSON body with keys:
      area_sqft, location, bhk, bath, balcony, parking, furnishing, property_type, age
    Returns JSON: { "predicted_price": <float>, "predicted_price_rounded": <int> }
    """
    data = request.get_json()
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400

    # Required fields and basic validation
    required = ['area_sqft','location','bhk','bath','balcony','parking','furnishing','property_type','age']
    for r in required:
        if r not in data:
            return jsonify({"error": f"Missing field {r}"}), 400

    # Create dataframe with same columns used in training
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

    # Derived features same as in training
    df['area_per_bhk'] = df['area_sqft'] / df['bhk'].replace({0:1})
    df['loc_mean_pps'] = df['location'].map(loc_price_mean)
    df['loc_mean_pps'].fillna(np.mean(list(loc_price_mean.values())), inplace=True)

    # Select same columns used during training
    numeric_features = feature_lists['numeric']
    cat_one = feature_lists['categorical_onehot']
    cat_ord = feature_lists['categorical_ord']
    X = df[numeric_features + cat_one + cat_ord]

    # Predict
    pred_log = pipeline.predict(X)           # pipeline predicts log_price if trained that way
    pred_price = float(np.exp(pred_log[0]))  # convert back to rupees
    return jsonify({
        "predicted_price": pred_price,
        "predicted_price_rounded": int(round(pred_price))
    })


@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
