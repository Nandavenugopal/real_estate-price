import pandas as pd
import numpy as np
import joblib
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Load previous model
model_data = joblib.load("house_price_model_ridge.joblib")
model = model_data['pipeline']

# Load dataset again
df = pd.read_excel("newhouseprice.xlsx").copy()

# Same feature engineering (must match your train code)
df['price_per_sqft'] = df['price'] / df['area_sqft']
low, high = df['price_per_sqft'].quantile([0.01, 0.99])
df = df[(df['price_per_sqft'] >= low) & (df['price_per_sqft'] <= high)]

df['log_price'] = np.log(df['price'])
df['area_per_bhk'] = df['area_sqft'] / df['bhk'].replace({0:1})
df['loc_mean_pps'] = df.groupby('location')['price_per_sqft'].transform('mean')

features = ['area_sqft','bhk','bath','balcony','parking','age',
            'area_per_bhk','loc_mean_pps','property_type','furnishing','location']

X = df[features]
y = df['log_price']

# Split into train + calibration set
X_train, X_cal, y_train, y_cal = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit model again on full training
model.fit(X_train, y_train)

# Predict on calibration
y_cal_pred = model.predict(X_cal)

# Conformal: Absolute residuals in log-space
residuals = np.abs(y_cal - y_cal_pred)

# Compute quantile = uncertainty interval
q = np.quantile(residuals, 0.90)  # 90% prediction interval

print("Conformal calibration quantile (log scale):", q)

# Save q into the joblib file
model_data['conformal_q'] = float(q)
joblib.dump(model_data, "house_price_model_conformal.joblib")

print("\n✅ Saved → house_price_model_conformal.joblib")
