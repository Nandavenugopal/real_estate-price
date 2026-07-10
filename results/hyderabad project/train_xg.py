# train_xgb.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from math import sqrt
import joblib

# ---------------- Load Data ----------------
df = pd.read_excel("newhouseprice.xlsx")

# ---------------- Feature Engineering ----------------
df['price_per_sqft'] = df['price'] / df['area_sqft']
lower = df['price_per_sqft'].quantile(0.01)
upper = df['price_per_sqft'].quantile(0.99)
df = df[(df['price_per_sqft'] >= lower) & (df['price_per_sqft'] <= upper)].reset_index(drop=True)

df['log_price'] = np.log(df['price'])
df['area_per_bhk'] = df['area_sqft'] / df['bhk'].replace({0:1})
nb_means = df.groupby('location')['price_per_sqft'].mean().to_dict()
df['loc_mean_pps'] = df['location'].map(nb_means)
df['loc_mean_pps'].fillna(df['price_per_sqft'].mean(), inplace=True)

# ---------------- Feature Lists ----------------
numeric_features = ['area_sqft', 'bhk', 'bath', 'balcony', 'parking', 'age', 'area_per_bhk', 'loc_mean_pps']
categorical_onehot = ['property_type']
categorical_ord = ['furnishing']

# ---------------- Preprocessor ----------------
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_ohe_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

categorical_ord_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unfurnished')),
    ('ord', OrdinalEncoder(categories=[['Unfurnished','Semi-Furnished','Fully-Furnished']]))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('ptype', categorical_ohe_transformer, categorical_onehot),
    ('furn', categorical_ord_transformer, categorical_ord)
])

# ---------------- Pipeline + XGBoost ----------------
pipeline = Pipeline([
    ('pre', preprocessor),
    ('model', XGBRegressor(
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    ))
])

# ---------------- Train/Test Split ----------------
X = df[numeric_features + categorical_onehot + categorical_ord + ['location']]
y = df['log_price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------- Grid Search ----------------
param_grid = {
    'model__n_estimators': [200, 400],
    'model__max_depth': [4, 6, 8],
    'model__learning_rate': [0.05, 0.1, 0.2],
    'model__subsample': [0.8, 1.0]
}
cv = KFold(n_splits=3, shuffle=True, random_state=42)
search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='neg_root_mean_squared_error', n_jobs=-1, verbose=1)
search.fit(X_train, y_train)

print("Best Params:", search.best_params_)
best_model = search.best_estimator_

# ---------------- Evaluation ----------------
y_pred_log = best_model.predict(X_test)
rmse = sqrt(mean_squared_error(y_test, y_pred_log))
print("Test RMSE (log):", rmse)

y_test_price = np.exp(y_test)
y_pred_price = np.exp(y_pred_log)
rmse_price = sqrt(mean_squared_error(y_test_price, y_pred_price))
print("Test RMSE (price):", rmse_price)

# ---------------- Save Model ----------------
joblib.dump({
    'pipeline': best_model,
    'location_price_mean': nb_means
}, "house_price_model_xgb.joblib")

print("Saved XGBoost model to house_price_model_xgb.joblib")
