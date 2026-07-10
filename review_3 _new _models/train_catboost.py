import pandas as pd, numpy as np, joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from math import sqrt
from catboost import CatBoostRegressor

# ------------ Load ------------
df = pd.read_excel("newhouseprice.xlsx").copy()

# ------------ Feature engineering ------------
df['price_per_sqft'] = df['price'] / df['area_sqft']
lower, upper = df['price_per_sqft'].quantile([0.01, 0.99])
df = df[(df['price_per_sqft'] >= lower) & (df['price_per_sqft'] <= upper)].reset_index(drop=True)
df['log_price'] = np.log(df['price'])
df['area_per_bhk'] = df['area_sqft'] / df['bhk'].replace({0:1})

nb_means = df.groupby('location')['price_per_sqft'].mean().to_dict()
df['loc_mean_pps'] = df['location'].map(nb_means).fillna(df['price_per_sqft'].mean())

numeric_features = ['area_sqft','bhk','bath','balcony','parking','age','area_per_bhk','loc_mean_pps']
categorical_onehot = ['property_type']
categorical_ord = ['furnishing']

num_tf = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())])
ohe_tf = Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='missing')),
                   ('ohe', OneHotEncoder(handle_unknown='ignore'))])
ord_tf = Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='Unfurnished')),
                   ('ord', OrdinalEncoder(categories=[['Unfurnished','Semi-Furnished','Fully-Furnished']]))])

pre = ColumnTransformer([
    ('num', num_tf, numeric_features),
    ('ohe', ohe_tf, categorical_onehot),
    ('ord', ord_tf, categorical_ord)
])

X = df[numeric_features + categorical_onehot + categorical_ord]
y = df['log_price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# CatBoost handles categoricals internally, but we keep our pipeline consistent.
model = CatBoostRegressor(
    iterations=1000,
    depth=8,
    learning_rate=0.05,
    loss_function='RMSE',
    random_seed=42,
    verbose=False
)

pipe = Pipeline([('pre', pre), ('model', model)])
pipe.fit(X_train, y_train)

y_pred_log = pipe.predict(X_test)
rmse_log = sqrt(mean_squared_error(y_test, y_pred_log))
y_pred = np.exp(y_pred_log); y_true = np.exp(y_test)
rmse_price = sqrt(mean_squared_error(y_true, y_pred))
print("CatBoost RMSE (log):", rmse_log)
print("CatBoost RMSE (price):", rmse_price)

joblib.dump({'pipeline': pipe, 'location_price_mean': nb_means,
             'feature_lists': {'numeric': numeric_features,
                               'categorical_onehot': categorical_onehot,
                               'categorical_ord': categorical_ord}},
            "house_price_model_catboost.joblib")
print("Saved → house_price_model_catboost.joblib")
