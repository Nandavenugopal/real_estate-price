# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
from math import sqrt

# -------------- load data ----------------
df = pd.read_excel("newhouseprice.xlsx")  # adjust path if needed

# -------------- basic feature engineering ----------------
df = df.copy()
df['price_per_sqft'] = df['price'] / df['area_sqft']
# Optionally remove extreme price_per_sqft outliers (example rule)
lower = df['price_per_sqft'].quantile(0.01)
upper = df['price_per_sqft'].quantile(0.99)
df = df[(df['price_per_sqft'] >= lower) & (df['price_per_sqft'] <= upper)].reset_index(drop=True)

# Example target transformation: log to stabilize variance
df['log_price'] = np.log(df['price'])

# Create area_per_bhk
df['area_per_bhk'] = df['area_sqft'] / df['bhk'].replace({0:1})

# neighborhood aggregated features (smoothed mean)
nb_means = df.groupby('location')['price_per_sqft'].mean().to_dict()
df['loc_mean_pps'] = df['location'].map(nb_means)
# if location has NaN mapping, fill with overall mean
df['loc_mean_pps'].fillna(df['price_per_sqft'].mean(), inplace=True)

# -------------- feature lists ----------------
numeric_features = ['area_sqft', 'bhk', 'bath', 'balcony', 'parking', 'age', 'area_per_bhk', 'loc_mean_pps']
categorical_onehot = ['property_type']     # small cardinality
categorical_ord = ['furnishing']           # if we want an ordering (Optional)

# Preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_ohe_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

categorical_ord_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unfurnished')),
    ('ord', OrdinalEncoder(categories=[['Unfurnished','Semi-Furnished','Fully-Furnished']]))  # order must match data
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('ptype', categorical_ohe_transformer, categorical_onehot),
    ('furn', categorical_ord_transformer, categorical_ord)
], remainder='drop')

# -------------- pipeline with model ----------------
# Try Ridge first (fast). Later tune or replace with RandomForest
pipeline = Pipeline([
    ('pre', preprocessor),
    ('model', Ridge())   # placeholder
])

# Train/test split
X = df[numeric_features + categorical_onehot + categorical_ord + ['location']]  # keep location if needed externally
y = df['log_price']  # using log target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Grid search for Ridge alpha
param_grid = {'model__alpha': [0.1, 1.0, 10.0, 50.0]}
cv = KFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='neg_root_mean_squared_error', n_jobs=-1)
search.fit(X_train, y_train)

print("Best params:", search.best_params_)
best_model = search.best_estimator_

# Evaluate on test set
y_pred_log = best_model.predict(X_test)

rmse = sqrt(mean_squared_error(y_test, y_pred_log))

print("Test RMSE on log scale:", rmse)
# Convert back to price scale for a check
y_test_price = np.exp(y_test)
y_pred_price = np.exp(y_pred_log)
rmse_price = sqrt(mean_squared_error(y_test_price, y_pred_price))

print("Test RMSE (price):", rmse_price)

# -------------- Save model and extra artifacts ----------------
joblib.dump({
    'pipeline': best_model,
    'location_price_mean': nb_means,
    'feature_lists': {
        'numeric': numeric_features,
        'categorical_onehot': categorical_onehot,
        'categorical_ord': categorical_ord
    }
}, "house_price_model.joblib")

print("Saved pipeline to house_price_model.joblib")
