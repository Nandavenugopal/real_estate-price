import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from math import sqrt
import joblib

from lightgbm import LGBMRegressor

# -------------- Load Data ----------------
df = pd.read_excel("newhouseprice.xlsx").copy()

# -------------- Feature Engineering ----------------
df['price_per_sqft'] = df['price'] / df['area_sqft']
low, high = df['price_per_sqft'].quantile([0.01, 0.99])
df = df[(df['price_per_sqft'] >= low) & (df['price_per_sqft'] <= high)].reset_index(drop=True)

df['log_price'] = np.log(df['price'])
df['area_per_bhk'] = df['area_sqft'] / df['bhk'].replace({0:1})

nb_means = df.groupby('location')['price_per_sqft'].mean().to_dict()
df['loc_mean_pps'] = df['location'].map(nb_means).fillna(df['price_per_sqft'].mean())

numeric = ['area_sqft','bhk','bath','balcony','parking','age','area_per_bhk','loc_mean_pps']
onehot = ['property_type']
ordinal = ['furnishing']

num_tf = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())])
ohe_tf = Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='missing')),
                   ('ohe', OneHotEncoder(handle_unknown='ignore'))])
ord_tf = Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='Unfurnished')),
                   ('ord', OrdinalEncoder(categories=[['Unfurnished','Semi-Furnished','Fully-Furnished']]))])

pre = ColumnTransformer([
    ('num', num_tf, numeric),
    ('ohe', ohe_tf, onehot),
    ('ord', ord_tf, ordinal)
])

X = df[numeric + onehot + ordinal]
y = df['log_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------- LightGBM Model ----------------
pipeline = Pipeline([
    ('pre', pre),
    ('model', LGBMRegressor(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=-1,
        num_leaves=31,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

y_pred_log = pipeline.predict(X_test)
y_true = np.exp(y_test)
y_pred = np.exp(y_pred_log)

rmse = sqrt(mean_squared_error(y_true, y_pred))
print("LightGBM RMSE (price):", rmse)

joblib.dump({'pipeline': pipeline, 'location_price_mean': nb_means}, "house_price_model_lgbm.joblib")
print("Saved → house_price_model_lgbm.joblib")
